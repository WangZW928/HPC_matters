// Isolated method replay for rotation_replay.py. Includes generated files
// from the read-only native and AMReX sources. All comparisons run on host.
#include "AVWiSIBShaft.H"
#include "AVWiSIBStructure.H"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>

namespace amrex {
using Real = double;
template<class T, std::size_t N> using GpuArray = std::array<T,N>;
}
#define AMREX_GPU_HOST_DEVICE
namespace avwis::ibm::detail {
#include "wall_trace.inc"
}
#undef AMREX_GPU_HOST_DEVICE

namespace native {
using PetscReal = double;
using PetscInt = int;
using PetscErrorCode = int;
using PetscBool = int;
using Vec = int*;
struct Cmpnts { double x,y,z; };
#include "rotation_types.inc"

constexpr int PETSC_COMM_WORLD = 0;
void MPI_Comm_rank(int, int* rank) { *rank = 0; }
void MPI_Barrier(int) {}
void VecSet(Vec dest, double value) { *dest = int(value); }
template<class... T>
void PetscFPrintf(int, FILE* file, char const* format, T... values)
{
    if (!file || std::fprintf(file,format,values...) < 0) throw std::runtime_error("native log");
}

struct Clock {
    int global = 7, local = 7;
    double dt = 0.125;
    double getDt() const { return dt; }
    int get_tistart() const { return 3; }
    Vec getNvert() { return &global; }
    Vec getlNvert() { return &local; }
};
struct Search {
    IBMNodes mesh[3]{};
    int mask = 0;
    IBMNodes* getIBMNodes() { return mesh; }
    void IBMSearchAdvanced1(IBMNodes* node, int i, int)
    {
        if (node != mesh+i || (mask & (1<<i))) throw std::runtime_error("native search dispatch");
        mask |= 1<<i;
    }
};
struct FSI {
    Search search;
    Search* d_ib = &search;
    Clock clock;
    Clock* d_data = &clock;
    FSInfo d_fsi[3]{};
    const char* d_fsipath = ".";
    int d_changefsi = 1, d_rotatefsi = 1, d_rotatefsi_noIBsearch = 0;
    int d_NumberOfBodies = 1, d_NumberOfRotatingBodies = 0;
    int d_sisteps = 0, d_rotdir = 1, d_prescribed_rotation = 1;
    int d_ti_lastsave = 2, d_rstart_fsi = 0;
    double d_angvel = 0;
    PetscErrorCode CalculateRotation(PetscInt,PetscReal);
    PetscErrorCode CalculateFSIRotation(FSInfo*);
    PetscErrorCode ElementMoveFSIRotation(FSInfo*,IBMNodes*,PetscInt);
    PetscErrorCode RotateXYZ(double,double,double,double,double,double,double,double,double,
                             double*,double*,double*,double*);
    PetscErrorCode CopyLastStep();
};
#include "rotation_methods.inc"
} // namespace native

namespace {
using namespace avwis::ibm;
constexpr Vec center{-.3,.7,.25};
constexpr Vec current{.75,-.8,1.};
constexpr Vec previous{.25,-.4,.4};
constexpr Vec applied{.4,-.6,.9};
constexpr double tolerance = 2.e-13;

void check(bool condition, char const* message)
{
    if (!condition) throw std::runtime_error(message);
}

struct TriangleFixture {
    double x0[3]{1.2,-.8,.3}, y0[3]{.4,-.7,.9}, z0[3]{-.2,.8,1.4};
    double x[3]{}, y[3]{}, z[3]{};
    native::Cmpnts u[3]{}, old[3]{};
    Vec norm{}, tangent{}, second{}, centroid{};
    double area = 0;
    int a = 0, b = 1, c = 2;

    explicit TriangleFixture(native::IBMNodes& mesh)
    {
        mesh.n_v = 3;
        mesh.n_elmt = 1;
        mesh.nv1=&a; mesh.nv2=&b; mesh.nv3=&c;
        mesh.x_bp0=x0; mesh.y_bp0=y0; mesh.z_bp0=z0;
        mesh.x_bp=x; mesh.y_bp=y; mesh.z_bp=z;
        mesh.u=u; mesh.uold=old;
        mesh.nf_x=&norm[0]; mesh.nf_y=&norm[1]; mesh.nf_z=&norm[2];
        mesh.ns_x=&tangent[0]; mesh.ns_y=&tangent[1]; mesh.ns_z=&tangent[2];
        mesh.nt_x=&second[0]; mesh.nt_y=&second[1]; mesh.nt_z=&second[2];
        mesh.cent_x=&centroid[0]; mesh.cent_y=&centroid[1]; mesh.cent_z=&centroid[2];
        mesh.dA=&area;
    }

    Vec initial(int i) const { return {x0[i],y0[i],z0[i]}; }
    Vec position(int i) const { return {x[i],y[i],z[i]}; }
};

Vec vector(native::Cmpnts const& u) { return {u.x,u.y,u.z}; }

double error(Vec const& a, Vec const& b)
{
    double result = 0;
    for (int i=0; i<3; ++i) {
        check(std::isfinite(a[i]) && std::isfinite(b[i]),"nonfinite coordinate");
        result = std::max(result,std::abs(a[i]-b[i]));
    }
    return result;
}

Vec wall(Rotor const& rotor, Vec const& x)
{
    int const a=rotor.first(), b=rotor.second();
    detail::WallField const field{{},{},{},rotor.omega,a,b};
    Vec velocity{};
    for (int i=0; i<3; ++i) {
        velocity[i] = field.trace(i,x[a]-rotor.center[a],x[b]-rotor.center[b]);
    }
    return velocity;
}

double difference_factor(double angle, double fraction)
{
    return angle == 0 ? fraction : std::sin(angle*fraction)/angle;
}

void run_case(std::ostream& csv, std::string const& mode, int axis, double speed)
{
    native::FSI f;
    TriangleFixture fixture(f.search.mesh[0]);
    auto& data = f.d_fsi[0];
    f.d_rotdir = axis;
    f.d_angvel = speed;
    f.d_prescribed_rotation = mode=="positive" || mode=="negative" || mode=="restart";
    f.d_rstart_fsi = mode=="restart";
    data.x_c=center[0]; data.y_c=center[1]; data.z_c=center[2];
    data.M_x=current[0]; data.M_y=current[1]; data.M_z=current[2];
    data.M_x_real=previous[0]; data.M_y_real=previous[1]; data.M_z_real=previous[2];
    data.Mx_applied=applied[0]; data.My_applied=applied[1]; data.Mz_applied=applied[2];
    data.mu_s=.8;
    data.damp=.2;
    StructureOptions options;
    options.rotation_axis=axis;
    options.mu_s=data.mu_s;
    options.damp=data.damp;
    options.applied_moment=applied;
    StructureHistory history;
    history.accepted.angle=data.S_ang_r[2*axis]=-.21;
    history.accepted.omega=data.S_ang_r[2*axis+1]=.35;
    history.previous_moment=previous;
    double const dt=f.clock.getDt();
    int const start=f.clock.get_tistart();
    Rotor fixed{true,center,speed*dt*(start+f.d_ti_lastsave-1),speed,axis};
    Vec const p=fixture.initial(0), q=fixture.initial(1), r=fixture.initial(2);
    Vec normal{}, mid{};
    double length=0;
    for (int i=0; i<3; ++i) {
        int const j=(i+1)%3, k=(i+2)%3;
        normal[i]=(q[j]-p[j])*(r[k]-p[k])-(q[k]-p[k])*(r[j]-p[j]);
        length+=normal[i]*normal[i];
        mid[i]=(p[i]+q[i]+r[i])/3.;
    }
    length=std::sqrt(length);
    for (double& x : normal) x/=length;
    for (int ti=start; ti<=start+1; ++ti) {
        Rotor const last=fixed;
        fixed=advance_shaft(last,dt,0,0,std::nullopt).rotor;
        auto const trial=structure_trial(options,history,dt,{},current);
        auto reversed=history;
        for (double& x : reversed.previous_moment) x=-x;
        auto const flipped=structure_trial(options,reversed,dt,{}, {-current[0],-current[1],-current[2]});
        double const sign_gap=std::abs(flipped.omega-trial.omega);
        check(sign_gap>.01,"opposite moment sign was not distinguished");
        auto equation=data;
        f.CalculateFSIRotation(&equation);
        double const eq_error=std::max(std::abs(equation.S_ang_n[2*axis]-trial.angle),
                                       std::abs(equation.S_ang_n[2*axis+1]-trial.omega));
        check(eq_error<tolerance,"angular equation mismatch");
        f.search.mask=0;
        f.CalculateRotation(ti,ti*dt);
        check(f.search.mask==1,"expected one search");
        bool const restarting=f.d_rstart_fsi && ti==start;
        Rotor const reported{true,center,data.S_ang_n[2*axis],data.S_ang_n[2*axis+1],axis};
        double const expected_angle=f.d_prescribed_rotation && !restarting ? fixed.angle : trial.angle;
        double const expected_speed=f.d_prescribed_rotation ? speed : trial.omega;
        double const state_error=std::max({eq_error,std::abs(reported.angle-expected_angle),
                                           std::abs(reported.omega-expected_speed)});
        check(state_error<tolerance,"unexpected stored rotation state");
        detail::Pose const rate({},fixed), prior({},last), state({},reported);
        // Compare the port's production pose and wall field with the original
        // node update, whose geometry uses the input rate in every mode.
        Rotor const configured{true,center,0.,speed,axis};
        Rotor const vwis = vwis_prescribed_rotor(configured,dt,ti,f.d_ti_lastsave);
        detail::Pose const vwis_pose({},vwis);
        double vwis_pose_error=0, vwis_wall_error=0;
        double pose_error=0, sinc_error=0, old_error=0, state_gap=0, velocity_gap=0;
        for (int i=0; i<3; ++i) {
            auto const ref=fixture.initial(i), x=fixture.position(i);
            pose_error=std::max({pose_error,error(x,rate.world(ref)),error(ref,rate.reference(x))});
            auto const vwis_node=vwis_pose.world(ref);
            vwis_pose_error=std::max(vwis_pose_error,error(x,vwis_node));
            vwis_wall_error=std::max(vwis_wall_error,error(vector(fixture.u[i]),wall(vwis,vwis_node)));
            auto corrected=wall(fixed,x);
            auto initial=wall(last,prior.world(ref));
            for (double& w : corrected) w*=difference_factor(speed*dt,1.);
            for (double& w : initial) w*=difference_factor(speed*dt,1.e-6);
            sinc_error=std::max(sinc_error,error(vector(fixture.u[i]),corrected));
            if (ti==start) old_error=std::max(old_error,error(vector(fixture.old[i]),initial));
            auto const driven=state.world(ref);
            state_gap=std::max(state_gap,error(x,driven));
            velocity_gap=std::max(velocity_gap,error(vector(fixture.u[i]),wall(reported,driven)));
        }
        double const normal_error=error(fixture.norm,rate.vector(normal));
        double const centroid_error=error(fixture.centroid,rate.world(mid));
        check(std::max({pose_error,normal_error,centroid_error,std::abs(fixture.area-.5*length),
                        sinc_error,old_error})<tolerance,"unexpected native node or face trajectory");
        check((!f.d_prescribed_rotation || restarting) ? state_gap>.01 : state_gap<tolerance,
              "unexpected agreement between structural and geometric angle");
        check(velocity_gap>1.e-5,"expected analytic and native velocity to differ");
        check(std::max(vwis_pose_error,vwis_wall_error)<tolerance,
              "production VWiS pose or wall velocity disagrees with native nodes");
        csv<<mode<<','<<axis<<','<<ti<<','<<speed<<','<<trial.angle<<','<<trial.omega<<','
           <<reported.angle<<','<<reported.omega<<','<<fixed.angle<<','<<state_error<<','
           <<pose_error<<','<<normal_error<<','<<centroid_error<<','<<sinc_error<<','
           <<old_error<<','<<state_gap<<','<<velocity_gap<<','<<sign_gap<<','<<vwis_pose_error<<','<<vwis_wall_error<<'\n';
        // Shift both sides explicitly to compare the same starting state.
        // The original main loop omits this FSI call.
        f.CopyLastStep();
        auto accepted=trial;
        accepted.angle=reported.angle;
        accepted.omega=reported.omega;
        commit_structure(history,accepted,current);
    }
}

void dispatch()
{
    for (int count=0; count<=3; ++count) {
        for (int mode=0; mode<3; ++mode) {
            native::FSI f;
            f.d_NumberOfBodies=3;
            f.d_NumberOfRotatingBodies=count;
            f.d_rotatefsi=mode!=0;
            f.d_rotatefsi_noIBsearch=mode==2;
            f.CalculateRotation(5,.625);
            int const expected=mode==1 ? (1<<std::max(count,1))-1 : 0;
            check(f.search.mask==expected,"body selection or search guard mismatch");
            check(f.clock.local==(expected ? 0 : 7) && f.clock.global==f.clock.local,
                  "unexpected clearing of native mask");
        }
    }
}
// Each record starts from the preceding accepted flow state and supplies
// the independently measured moment at each end of that step.
void replay_shaft_history(char const* input, char const* output)
{
    std::ifstream in(input);
    std::ofstream out(output);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out<<std::setprecision(std::numeric_limits<double>::max_digits10);
    native::FSI f;
    f.d_rotdir=0;
    check(bool(in>>f.clock.dt) && std::isfinite(f.clock.dt) && f.clock.dt>0,
          "invalid shaft history timestep");
    constexpr double inertia=.2, damping=.02;
    auto& state=f.d_fsi[0];
    state.mu_s=1/inertia;
    state.damp=damping/(2*inertia);

    int step;
    while (in>>std::ws && in.peek()!=std::char_traits<char>::eof()) {
        check(bool(in>>step>>state.S_ang_r[0]>>state.S_ang_r[1]
                     >>state.M_x_real>>state.M_x>>state.Mx_applied),
              "invalid shaft history record");
        f.CalculateFSIRotation(&state);
        out<<step<<' '<<state.S_ang_n[0]<<' '<<state.S_ang_n[1]<<'\n';
    }
}
} // namespace

int main(int argc, char** argv)
{
    if (argc == 3) {
        replay_shaft_history(argv[1],argv[2]);
        return 0;
    }
    check(argc==1,"expected no arguments or shaft input and output paths");
    Rotor const tiny_rate{true,{},0.,.25,0};
    auto const tiny_dt = std::numeric_limits<double>::denorm_min();
    auto const tiny_pose = vwis_prescribed_rotor(tiny_rate,tiny_dt,4,4);
    check(tiny_pose.angle == 2*tiny_dt && tiny_pose.omega == tiny_rate.omega,
          "underflow in a single increment erased a representable angle or rate");
    int const last = std::numeric_limits<int>::max();
    auto const late_pose = vwis_prescribed_rotor(tiny_rate,1.,last,last);
    check(late_pose.angle == .5*last,"step plus offset overflowed");
    std::ofstream csv("rotation.csv");
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    csv<<std::setprecision(17)
       <<"mode,axis,ti,angvel,solved_angle,solved_omega,stored_angle,stored_omega,node_angle,"
         "angle_error,fixed_rate_pose_error,normal_error,center_error,sinc_error,old_sinc_error,"
         "state_to_node_gap,velocity_gap,opposite_moment_omega_gap,vwis_pose_error,vwis_wall_error\n";
    for (int axis=0; axis<3; ++axis) {
        run_case(csv,"positive",axis,1.25);
        run_case(csv,"negative",axis,-1.25);
        run_case(csv,"restart",axis,1.25);
        run_case(csv,"loaded_fixed",axis,0.);
        run_case(csv,"loaded_rate",axis,-1.25);
    }
    dispatch();
    csv.close();
}
