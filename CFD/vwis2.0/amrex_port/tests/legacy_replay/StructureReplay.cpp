// Standalone harness for source fragments extracted by structure_replay.py.
// Only the clock, type aliases and PETSc logging are supplied here.
#include "AVWiSIBStructure.H"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

using PetscInt = int;
using PetscReal = double;
using PetscErrorCode = int;
using PetscBool = int;
constexpr int PETSC_TRUE = 1, PETSC_FALSE = 0, PETSC_COMM_WORLD = 0;
void PetscPrintf(int, char const*, ...) {}

#include "legacy_fsinfo.inc"

struct Clock {
    double getDt() const { return 0.125; }
};

struct FSI {
    Clock clock;
    Clock* d_data = &clock;
    FSInfo record{};
    FSInfo* d_fsi = &record;
    int d_changefsi = 1, d_NumberOfBodies = 1;
    int d_dgf_x = 1, d_dgf_y = 1, d_dgf_z = 1;
    int d_sisteps = 0, d_rotdir = 0;
    FSInfo* getFSInfo() { return d_fsi; }
    PetscErrorCode CopyToOld(PetscInt si);
    PetscErrorCode CopyLastStep();
    PetscErrorCode CalculateFSIPosition(FSInfo*, PetscReal time);
    PetscErrorCode CalculateFSIRotation(FSInfo*);
};

struct StructSolver {
    FSI* d_fsi;
    int d_NumberOfBodies = 1;
    int d_movefsi = 0, d_rotatefsi = 0;
    double d_str_tol = 1./1024., d_str_max = 1.e-10;
    PetscBool CheckConvergence(PetscInt si);
};

#include "legacy_methods.inc"

namespace {

using namespace avwis::ibm;

void check(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

void configure(FSI& solver, StructureOptions const& options)
{
    auto& r = solver.record;
    solver.d_dgf_x = options.dgf[0];
    solver.d_dgf_y = options.dgf[1];
    solver.d_dgf_z = options.dgf[2];
    solver.d_rotdir = options.rotation_axis;
    r.mu_s = options.mu_s;
    r.red_vel = options.red_vel;
    r.damp = options.damp;
    r.Mx_applied = options.applied_moment[0];
    r.My_applied = options.applied_moment[1];
    r.Mz_applied = options.applied_moment[2];
}

StructureState candidate(FSI& solver, int step, Vec const& force, Vec const& moment)
{
    auto& s = solver.record;
    solver.CopyToOld(0);
    s.F_x = force[0]; s.F_y = force[1]; s.F_z = force[2];
    s.M_x = moment[0]; s.M_y = moment[1]; s.M_z = moment[2];
    StructureState result;
    int const axis = solver.d_rotdir;
    if (axis == -1) {
        solver.CalculateFSIPosition(&s,(step-1)*solver.clock.getDt());
        for (int d = 0; d < 3; ++d) {
            result.displacement[d] = s.S_new[2*d];
            result.velocity[d] = s.S_new[2*d+1];
        }
    } else {
        solver.CalculateFSIRotation(&s);
        result.angle = s.S_ang_n[2*axis];
        result.omega = s.S_ang_n[2*axis+1];
    }
    check(result.finite(),"native method returned nonfinite values");
    return result;
}

void trajectory(std::ostream& out, std::string const& name, int axis, std::array<int,3> directions)
{
    StructureOptions opt;
    opt.dgf = directions;
    opt.rotation_axis = axis;
    opt.red_vel = 3.125;
    opt.mu_s = 0.75;
    opt.damp = 0.0625;
    opt.applied_moment = {0.5,-0.125,0.0625};
    FSI committed, uncopied;
    configure(committed,opt);
    configure(uncopied,opt);
    StructureHistory history;
    double const dt = committed.clock.getDt();
    int const d = axis < 0 ? (directions[0] ? 0 : 1) : axis;
    double last_error = 0;
    for (int n = 1; n <= 6; ++n) {
        Vec const force{1.+0.25*n, -0.5*n, 0.125*(n*n-2)};
        Vec const moment{0.75-0.25*n, 0.5*n, -0.125*n*n};
        auto const prior = committed.record;
        auto const expected = candidate(committed,n,force,moment);
        auto const frozen = candidate(uncopied,n,force,moment);
        auto const actual = structure_trial(opt,history,dt,force,moment);
        double const delta = structure_residual(expected,actual);
        last_error = structure_residual(frozen,actual);
        check(delta <= 2.e-13,"port disagrees with original structure candidate");
        check(n > 1 || last_error <= 2.e-13,"uncopied branch disagrees on first step");
        committed.CopyLastStep();
        commit_structure(history,actual,moment);
        auto const& s = committed.record;
        for (int i = 0; i < 6; ++i) {
            check(s.S_old[i] == prior.S_new[i] && s.S_ang_o[i] == prior.S_ang_n[i],
                  "native CopyToOld did not preserve the preceding candidate");
            check(s.S_real[i] == s.S_new[i] && s.S_realm1[i] == prior.S_real[i] &&
                  s.S_ang_r[i] == s.S_ang_n[i] && s.S_ang_rm1[i] == prior.S_ang_r[i],
                  "native CopyLastStep lost a physical level");
        }
        check(Vec{s.M_x_real,s.M_y_real,s.M_z_real} == history.previous_moment &&
              Vec{s.M_x_rm2,s.M_y_rm2,s.M_z_rm2} == Vec{prior.M_x_real,prior.M_y_real,prior.M_z_real} &&
              Vec{s.M_x_rm3,s.M_y_rm3,s.M_z_rm3} == Vec{prior.M_x_rm2,prior.M_y_rm2,prior.M_z_rm2} &&
              Vec{s.F_x_real,s.F_y_real,s.F_z_real} == force,
              "native force or moment history did not shift");
        out << name << ',' << n << ',' << force[d] << ',' << moment[d] << ',' << delta << ',' << last_error;
        for (auto const& state : {expected,actual,frozen}) {
            out << ',' << (axis < 0 ? state.displacement[d] : state.angle)
                << ',' << (axis < 0 ? state.velocity[d] : state.omega);
        }
        out << '\n';
    }
    check(last_error > 1.e-5,"trajectory did not exercise physical history");
}

void threshold(std::ostream& out)
{
    for (std::string mode : {"translation","x_angle","x_omega","z_angle","z_omega"}) {
        for (int si : {0,1,2}) {
            for (double factor : {0.5,1.,2.}) {
                FSI solver;
                StructSolver old{&solver};
                auto& s = solver.record;
                double const tol = old.d_str_tol;
                double const delta = tol*factor;
                StructureState target;
                if (mode == "translation") {
                    old.d_movefsi = 1;
                    s.S_new[3] = target.velocity[1] = delta;
                } else {
                    old.d_rotatefsi = 1;
                    int const offset = mode.front() == 'z' ? 4 : 0;
                    if (mode.find("angle") != std::string::npos) {
                        s.S_ang_n[offset] = target.angle = delta;
                    } else {
                        s.S_ang_n[offset+1] = target.omega = delta;
                    }
                }
                bool const original = old.CheckConvergence(si);
                bool const port = structure_residual({},target) <= tol;
                check(port == (factor <= 1),"incorrect unrelaxed threshold decision");
                out << mode << ',' << si << ',' << delta << ',' << original << ',' << port << ','
                    << tol << ',' << old.d_str_tol << '\n';
            }
        }
    }
}

void relaxation(std::ostream& out)
{
    FSI raw, relaxed;
    relaxed.d_sisteps = 1;
    StructureOptions options;
    options.rotation_axis = 0;
    configure(raw,options);
    configure(relaxed,options);
    Vec const torque{2.,0.,0.};
    auto const a = candidate(raw,1,{},torque);
    auto const b = candidate(relaxed,1,{},torque);
    out << "raw_omega,explicit_str_1_omega,explicit_str_1_atk\n"
        << a.omega << ',' << b.omega << ',' << relaxed.record.atk << '\n';
}

} // namespace

int main()
{
    try {
        std::ofstream steps("trajectory.csv"), decisions("threshold.csv"), relax("relaxation.csv");
        steps << std::setprecision(17)
              << "mode,step,force,moment,committed_error,uncopied_error,native_q,native_v,"
              << "port_q,port_v,uncopied_q,uncopied_v\n";
        decisions << std::setprecision(17) << "mode,si,delta,native,port,before,after\n";
        relax << std::setprecision(17);
        trajectory(steps,"xyz",-1,{1,1,1});
        trajectory(steps,"y",-1,{0,1,0});
        for (int d = 0; d < 3; ++d) trajectory(steps,"rotation_"+std::to_string(d),d,{});
        threshold(decisions);
        relaxation(relax);
        check(steps && decisions && relax,"failed to write replay tables");
    } catch (std::exception const& exc) {
        std::cerr << exc.what() << '\n';
        return 1;
    }
}
