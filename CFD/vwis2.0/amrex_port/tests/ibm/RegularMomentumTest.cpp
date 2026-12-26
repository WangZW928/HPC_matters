#include "AVWiSIBAdvance.H"

#include <AMReX.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <cmath>
#include <stdexcept>
#include <string>

namespace {

using namespace amrex;
using namespace avwis::ibm;

void check(bool value, char const* message)
{
    if (!value) throw std::runtime_error(message);
}

void same(MultiFab const& field, MultiFab const& reference)
{
    MultiFab delta(field.boxArray(),field.DistributionMap(),field.nComp(),1);
    MultiFab::Copy(delta,field,0,0,field.nComp(),1);
    MultiFab::Subtract(delta,reference,0,0,field.nComp(),1);
    for (int n = 0; n < field.nComp(); ++n) {
        check(delta.norminf(n,1) == 0,"failed trial changed accepted values or history");
    }
}

// The right-hand plane is at x=.25. Its first forcing point i=10
// samples the regular cell i=11. The initial interpolation gives 1/3,
// the adjacent flux is 2/3 of the inlet flux, and the first recovered
// donor velocity is (2/3+1)/2 = 5/6. Check one complete periodic column.
void boundary_values(MultiFab const& velocity, Real expected_forced, Real expected_solid)
{
    MultiFab error(velocity.boxArray(),velocity.DistributionMap(),1,0);
    for (MFIter mfi(velocity); mfi.isValid(); ++mfi) {
        auto const u = velocity.const_array(mfi);
        auto const e = error.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            Real difference = 0;
            if (j == 7 && i == 10) difference = u(i,j,k,0)-expected_forced;
            if (j == 7 && i == 9) difference = u(i,j,k,0)-expected_solid;
            e(i,j,k) = std::abs(difference);
        });
    }
    check(error.norminf() < 1.e-13,"wrong translated forcing or solid velocity");
}

template<class F>
void invalid(F run, char const* reason)
{
    try { run(); }
    catch (std::invalid_argument const& e) {
        if (std::string(e.what()).find(reason) != std::string::npos) return;
        throw;
    }
    throw std::runtime_error("accepted invalid regular translation");
}

void translation_test(Geometry const& grid, BoxArray const& boxes, DistributionMapping const& mapping,
                      SurfaceSearch const& surface, AdvanceOptions options, Real dt)
{
    bool const replay = options.regular_translation == RegularTranslation::NativeReplay;
    Vec const shift{.0001,0,0};
    Vec const wall{.02,0,0};
    Advance flow(grid,boxes,mapping,surface,options);
    invalid([&] { flow.initialize(dt,shift,{}); },"zero initial");
    invalid([&] { flow.initialize(dt,{},wall); },"zero initial");
    flow.initialize(dt);
    boundary_values(flow.velocity(),1./3.,1.);
    invalid([&] { flow.body_loads({Vec{}}); },"legacy_faces");
    auto force = [&]() {
        auto const load = flow.trial_body_loads({Vec{}},ShearScheme::LinearFit,LoadScheme::LegacyFaces).front();
        return load.pressure_force[0]+load.viscous_force[0];
    };
    flow.trial(dt,shift,{});
    double const stationary = force();
    MultiFab previous(boxes,mapping,3,0);
    MultiFab::Copy(previous,flow.trial_velocity(),0,0,3,0);
    invalid([&] { flow.trial(dt,{.08,0,0},wall); },"fixed cell tags");
    check(!flow.has_trial() && flow.displacement() == Vec{},"changed mask leaked a candidate");
    Rotor rotor;
    rotor.enabled = true;
    invalid([&] { flow.trial(dt,{},{},rotor); },"nonrotating");
    boundary_values(flow.velocity(),1./3.,1.);
    auto const report = flow.trial(dt,shift,wall);
    check(report.regular_projected && report.projection.divergence <= options.projection_tolerance &&
          report.momentum_residual <= options.momentum_tolerance,"invalid translation solve");
    Real const sb = .0625-shift[0];
    Real const expected = replay ? 1./3. : wall[0]+sb/(sb+.125)*(5./6.-wall[0]);
    boundary_values(flow.trial_velocity(),expected,replay ? 1. : wall[0]);
    Real const force_change = std::abs(force()-stationary);
    MultiFab::Subtract(previous,flow.trial_velocity(),0,0,3,0);
    for (MFIter mfi(previous); mfi.isValid(); ++mfi) {
        auto const t = flow.trial_tags().const_array(mfi);
        auto const v = previous.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            if (t(i,j,k) != 0) v(i,j,k,0) = 0;
        });
    }
    Real const response = previous.norminf(0);
    check(replay ? (force_change < 1.e-10 && response < 1.e-11) :
                   (force_change > 1.e-8 && response > 1.e-8),"wrong wall-speed feedback");
    Print() << (replay ? "NativeReplay" : "MovingWall")
            << " force change " << force_change << " regular velocity change " << response << '\n';
    flow.reject_trial();
    check(!flow.has_trial() && flow.wall_velocity() == Vec{},"rejected wall speed persisted");
    flow.advance(dt,shift,wall);
    check(flow.displacement() == shift && flow.wall_velocity() == wall,"wrong accepted translation");
    boundary_values(flow.velocity(),expected,replay ? 1. : wall[0]);
}

void wall_history_test(Geometry const& grid, BoxArray const& boxes, DistributionMapping const& mapping,
                       SurfaceSearch const& surface, AdvanceOptions options, Real dt)
{
    options.regular_les = true;
    options.regular_wall = RegularWallModel::Integral;
    options.viscosity = .0001;
    options.momentum_max_iterations = 40;
    Advance flow(grid,boxes,mapping,surface,options);
    flow.initialize(dt);
    flow.advance(dt,{},{});
    flow.trial(dt,{},{});
    MultiFab expected(boxes,mapping,3,1);
    MultiFab::Copy(expected,flow.trial_velocity(),0,0,3,1);
    flow.reject_trial();
    bool refused = false;
    try {
        flow.trial(1.,{},{});
    } catch (std::runtime_error const& e) {
        auto const message = std::string(e.what());
        refused = message.find("legacy_cn momentum") != std::string::npos;
    }
    check(refused && !flow.has_trial(),"failed regular_wall trial was retained");
    flow.advance(dt,{},{});
    MultiFab::Subtract(expected,flow.velocity(),0,0,3,0);
    check(expected.is_finite(0,3,0),"nonfinite regular_wall retry");
    for (int n=0; n<3; ++n) {
        check(expected.norminf(n,0) <= 2.e-10,"wall history changed after rejected or failed trial");
    }
}

void test()
{
    Real const h = .125;
    Surface body;
    body.points = {{-2*h,-2*h,-1},{2*h,-2*h,-1},{2*h,2*h,-1},{-2*h,2*h,-1},
                   {-2*h,-2*h,1},{2*h,-2*h,1},{2*h,2*h,1},{-2*h,2*h,1}};
    body.faces = {{0,2,1},{0,3,2},{4,5,6},{4,6,7},{0,1,5},{0,5,4},
                  {1,2,6},{1,6,5},{2,3,7},{2,7,6},{3,0,4},{3,4,7}};
    SurfaceSearch const surface(std::move(body));
    Box const domain({0,0,0},{15,15,3});
    Geometry const grid(domain,RealBox({-1.,-1.,0.},{1.,1.,.5}),CoordSys::cartesian,{0,0,1});
    BoxArray boxes(domain);
    boxes.maxSize(8);
    DistributionMapping const mapping(boxes);
    AdvanceOptions options;
    options.legacy_regular = true;
    options.legacy_cn = true;
    options.momentum_max_iterations = 1;
    Advance a(grid,boxes,mapping,surface,options), reference(grid,boxes,mapping,surface,options);
    constexpr Real dt = .005;
    wall_history_test(grid,boxes,mapping,surface,options,dt);
    auto moving = options;
    moving.momentum_max_iterations = 40;
    for (auto mode : {RegularTranslation::MovingWall,RegularTranslation::NativeReplay}) {
        moving.regular_translation = mode;
        translation_test(grid,boxes,mapping,surface,moving,dt);
    }
    moving.legacy_cn = false;
    invalid([&] { Advance bad(grid,boxes,mapping,surface,moving); },"requires legacy_regular");
    a.initialize(dt);
    reference.initialize(dt);
    for (int attempt = 0; attempt < 2; ++attempt) {
        bool failed = false;
        try { a.trial(dt,{},{}); }
        catch (std::runtime_error const& e) {
            failed = std::string(e.what()).find("momentum did not converge") != std::string::npos;
        }
        check(failed && !a.has_trial(), "legacy_cn accepted an unconverged candidate");
        same(a.velocity(),reference.velocity());
        same(a.pressure(),reference.pressure());
        for (int d = 0; d < 3; ++d) same(a.flux()[d],reference.flux()[d]);
    }
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv,false);
    int status = 0;
    try { test(); }
    catch (std::exception const& e) {
        amrex::Print() << e.what() << '\n';
        status = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(status);
    amrex::Finalize();
    return status;
}
