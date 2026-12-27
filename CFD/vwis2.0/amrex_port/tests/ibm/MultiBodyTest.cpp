#include "AVWiSIBAdvance.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace avwis::ibm;
using amrex::MultiFab;
namespace parallel = amrex::ParallelDescriptor;

constexpr double h = 0.25;
constexpr double dt = 0.005;

void check(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

template<class Failure, class Call>
void rejected(Call const& call, char const* message)
{
    int failed = 0;
    try {
        call();
    } catch (Failure const&) {
        failed = 1;
    }
    parallel::ReduceIntMin(failed);
    check(failed != 0,message);
}

SurfaceSearch cube(double z, double a = 0.24)
{
    Surface mesh;
    mesh.points = {{-a,-a,z-a},{a,-a,z-a},{a,a,z-a},{-a,a,z-a},
                   {-a,-a,z+a},{a,-a,z+a},{a,a,z+a},{-a,a,z+a}};
    mesh.faces = {{0,2,1},{0,3,2},{4,5,6},{4,6,7},{0,1,5},{0,5,4},
                  {1,2,6},{1,6,5},{2,3,7},{2,7,6},{3,0,4},{3,4,7}};
    return SurfaceSearch(std::move(mesh));
}

void compare(Loads const& a, Loads const& b, double tolerance = 1.e-9)
{
    check(std::abs(a.area-b.area) <= tolerance && std::abs(a.area-6*0.48*0.48) <= 1.e-12,
          "loaded areas do not match");
    for (int d = 0; d < 3; ++d) {
        check(std::abs(a.pressure_force[d]-b.pressure_force[d]) <= tolerance &&
              std::abs(a.viscous_force[d]-b.viscous_force[d]) <= tolerance &&
              std::abs(a.pressure_moment[d]-b.pressure_moment[d]) <= tolerance &&
              std::abs(a.viscous_moment[d]-b.viscous_moment[d]) <= tolerance,
              "wrong per-body force or moment");
    }
}

void compare(MultiFab const& a, MultiFab const& b, double tolerance)
{
    MultiFab difference(b.boxArray(),b.DistributionMap(),b.nComp(),0);
    difference.ParallelCopy(a,0,0,b.nComp(),0,0);
    MultiFab::Subtract(difference,b,0,0,b.nComp(),0);
    check(difference.is_finite(0,b.nComp(),0),"nonfinite difference");
    for (int n = 0; n < b.nComp(); ++n) {
        check(difference.norm0(n) <= tolerance,"field mismatch");
    }
}

void compare(Advance const& a, Advance const& b, double tolerance = 0)
{
    compare(a.tags(),b.tags(),0);
    compare(a.velocity(),b.velocity(),tolerance);
    compare(a.pressure(),b.pressure(),tolerance);
    for (int d = 0; d < 3; ++d) compare(a.flux()[d],b.flux()[d],tolerance);
}

// The two outer bodies translate in opposite z directions while the
// middle body rotates about x. Inspect both cell values and wall fluxes.
void check_walls(Advance const& flow)
{
    amrex::ReduceOps<amrex::ReduceOpMax> reduce;
    amrex::ReduceData<double> data(reduce);
    using Tuple = decltype(data)::Type;
    for (amrex::MFIter mfi(flow.tags()); mfi.isValid(); ++mfi) {
        auto const tags = flow.tags().const_array(mfi);
        auto const u = flow.velocity().const_array(mfi);
        amrex::GpuArray<amrex::Array4<amrex::Real const>,3> const q{
            flow.flux()[0].const_array(mfi),flow.flux()[1].const_array(mfi),flow.flux()[2].const_array(mfi)};
        reduce.eval(mfi.validbox(),data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
            if (tags(i,j,k) != 3) return {0};
            double const x = (i+0.5)*h-3;
            double const vy = std::abs(x) < 0.5 ? -0.3*((k+0.5)*h-1) : 0;
            double const vz = x < -0.5 ? -0.3 : (x > 0.5 ? 0.2 : 0.3*((j+0.5)*h-1.5));
            double const wall[3]{0,vy,vz};
            double error = 0;
            for (int d = 0; d < 3; ++d) {
                amrex::IntVect lo(i,j,k), hi(i,j,k);
                ++hi[d];
                error = amrex::max(error,std::abs(u(lo,d)-wall[d]));
                error = amrex::max(error,std::abs(q[d](lo)-h*h*wall[d]));
                error = amrex::max(error,std::abs(q[d](hi)-h*h*wall[d]));
            }
            return {error};
        });
    }
    auto error = amrex::get<0>(data.value());
    parallel::ReduceRealMax(error);
    check(error <= 1.e-13,"wrong body selected for cell or wall flux");
}

void check_independent_occlusion(amrex::Geometry const& grid, amrex::BoxArray const& cells,
                                 amrex::DistributionMapping const& mapping)
{
    auto const block = cube(0.25);
    Surface mesh;
    mesh.points = {{0.01,-0.24,0.01},{0.01,0.24,0.01},
                   {0.01,0.24,0.49},{0.01,-0.24,0.49}};
    mesh.faces = {{0,1,2},{0,2,3}};
    SurfaceSearch const sheet(std::move(mesh));
    std::vector<Body> const pair{{"block",&block},{"sheet",&sheet,true}};
    Advance flow(grid,cells,mapping,pair,{});
    auto const report = flow.initialize_bodies(dt,{{{-0.75,0,0}},{}});
    check(report.solid > 0 && report.thin_faces > 0,"occlusion fixture did not resolve both bodies");
    // The block's +x surface is at -0.51. Its farther sample reaches
    // x = 0.115 through the sheet, which has no solid cell centers.
    bool failed = false;
    try {
        flow.body_loads({{0,0,0.25},{0.01,0,0.25}});
    } catch (std::runtime_error const& error) {
        std::string const reason = error.what();
        failed = reason.find("sample path is occluded by another immersed body") != std::string::npos ||
                 reason.find("sampling plan failed on another rank") != std::string::npos;
        if (!failed) throw;
    }
    check(failed,"block load sampled through a distinct registered sheet");
}

void run(std::string const& path)
{
    amrex::Box const domain({0,0,0},{23,11,7});
    amrex::RealBox const physical({-3.,-1.5,0.},{3.,1.5,2.});
    amrex::Geometry const grid(domain,physical,amrex::CoordSys::cartesian,{0,0,1});
    amrex::BoxArray cells(domain), other(domain);
    cells.maxSize(4);
    other.maxSize(6);
    amrex::DistributionMapping const mapping(cells), changed(other);
    auto const block = cube(0.25), blade = cube(1);
    std::vector<Body> const bodies{{"left",&block},{"right",&block},{"rotor",&blade}};
    std::vector<BodyMotion> initial{{{-1.5,0,0}},{{1.5,0,0}},{{},{},{true,{0,0,1},0.06,0.3,0}}};
    std::vector<Vec> const centers{{0,0,0.25},{0,0,0.25},{0,0,1}};
    AdvanceOptions options;
    options.persistent_increment = true;
    Advance flow(grid,cells,mapping,bodies,options);
    rejected<std::invalid_argument>([&] { flow.initialize(dt); },"wrong motion count");
    auto const start = flow.initialize_bodies(dt,initial);
    check(start.solid == 24,"wrong union mask");
    rejected<std::logic_error>([&] { (void)flow.rotor(); },"ambiguous single-body accessor");

    auto reversed = bodies;
    std::swap(reversed[0],reversed[1]);
    Advance reverse(grid,cells,mapping,reversed,options);
    reverse.initialize_bodies(dt,{initial[1],initial[0],initial[2]});
    auto moved = initial;
    moved[0].displacement[2] = -h;
    moved[0].wall_velocity[2] = -0.3;
    moved[1].displacement[2] = h;
    moved[1].wall_velocity[2] = 0.2;
    moved[2].rotor.angle += dt*0.3;
    auto const step = flow.trial_bodies(dt,moved);
    check(step.newly_revealed == 8 && step.newly_covered == 8 &&
          step.projection.wall_flux_error == 0 && step.projection.divergence <= options.projection_tolerance,
          "wrong phase counts or projection");
    check(flow.trial_body_motions()[0].displacement[2] == -h && flow.body_motions()[0].displacement[2] == 0,
          "uncommitted motion escaped");
    auto const loads = flow.trial_body_loads(centers,ShearScheme::Quadratic);
    check(loads.size() == bodies.size(),"wrong number of loads");
    for (std::size_t n = 0; n < bodies.size(); ++n) {
        auto point = centers[n];
        auto const& motion = moved[n];
        for (int d = 0; d < 3; ++d) point[d] += motion.displacement[d];
        compare(loads[n],integrate_loads(grid,*bodies[n].surface,motion.displacement,motion.wall_velocity,
                                       point,flow.trial_tags(),flow.trial_velocity(),flow.trial_pressure(),
                                       options.viscosity,ShearScheme::Quadratic,motion.rotor));
    }
    flow.reject_trial();
    rejected<std::logic_error>([&] { flow.trial_body_loads(centers); },"stale load access");
    compare(flow,reverse);
    flow.trial_bodies(dt,moved);
    flow.accept_trial();
    reverse.advance_bodies(dt,{moved[1],moved[0],moved[2]});
    compare(flow,reverse);
    check_walls(flow);
    auto const reordered = reverse.body_loads(centers,ShearScheme::Quadratic);
    compare(loads[0],reordered[1]);
    compare(loads[1],reordered[0]);
    compare(loads[2],reordered[2]);

    flow.checkpoint(path,"controls","v2 histories");
    Advance wrong(grid,other,changed,reversed,options);
    rejected<std::runtime_error>([&] { wrong.restart(path,"controls"); },"reordered IDs accepted");
    Advance restored(grid,other,changed,bodies,options);
    check(restored.restart(path,"controls") == "v2 histories","structure histories lost");
    check(restored.body_motions()[1].wall_velocity == moved[1].wall_velocity &&
          restored.body_motions()[2].rotor.angle == moved[2].rotor.angle,"body motion lost on restart");
    compare(flow,restored);
    check_walls(restored);
    flow.advance_bodies(dt,initial);
    restored.advance_bodies(dt,initial);
    compare(flow,restored,1.e-8);
    auto const a = flow.body_loads(centers), b = restored.body_loads(centers);
    for (std::size_t n = 0; n < bodies.size(); ++n) compare(a[n],b[n],1.e-8);

    std::vector<Body> const pair{{"a",&block},{"b",&block}};
    Advance near(grid,cells,mapping,pair,{});
    std::vector<BodyMotion> const close{{{-0.5,0,0}},{{0.5,0,0}}};
    rejected<std::invalid_argument>([&] { near.initialize_bodies(dt,{{},{}}); },"overlap accepted");
    near.initialize_bodies(dt,close);
    near.trial_bodies(dt,close);
    rejected<std::runtime_error>([&] { near.trial_body_loads({centers[0],centers[1]}); },
                                 "solid load donor accepted");
    near.reject_trial();
    auto crossing = close;
    crossing[0].displacement[0] += h;
    near.trial_bodies(dt,close);
    rejected<std::invalid_argument>([&] { near.trial_bodies(dt,crossing); },"shared forcing layer");
    check(!near.has_trial() && near.body_motions()[0].displacement == close[0].displacement,
          "geometry rejection corrupted motion");
    near.advance_bodies(dt,close);
    auto const tiny = cube(0.25,0.01);
    Advance unresolved(grid,cells,mapping,std::vector<Body>{{"a",&block},{"b",&tiny}},{});
    rejected<std::invalid_argument>([&] { unresolved.initialize_bodies(dt,close); },"unresolved body");
    check_independent_occlusion(grid,cells,mapping);
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    char directory[] = "avwis-multibody-XXXXXX";
    if (parallel::IOProcessor() && !::mkdtemp(directory)) directory[0] = '\0';
    parallel::Bcast(directory,sizeof(directory),parallel::IOProcessorNumber());
    try {
        check(directory[0] != '\0',"cannot create temporary directory");
        run(std::string(directory)+"/step");
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    parallel::Barrier();
    if (parallel::IOProcessor() && directory[0]) {
        std::error_code error;
        std::filesystem::remove_all(directory,error);
        if (error) status = 1;
    }
    parallel::ReduceIntMax(status);
    amrex::Finalize();
    return status;
}
