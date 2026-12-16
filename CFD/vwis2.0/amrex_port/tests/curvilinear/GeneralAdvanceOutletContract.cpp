#include "AVWiSGeneralAdvance.H"

#include <AMReX.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_Print.H>
#include <cmath>
#include <stdexcept>

namespace {
using amrex::Real;
void check(bool condition, char const* error)
{
    if (!condition) throw std::runtime_error(error);
}

void run()
{
    constexpr int n = 8;
    constexpr Real h = Real(1)/n;
    constexpr Real u = 0.4;
    constexpr Real acceleration = 0.2;
    amrex::Box const domain({0,0,0},{n-1,n-1,n-1});
    amrex::RealBox const unit({0,0,0},{1,1,1});
    amrex::Array<int,3> const periods{0,1,1};
    amrex::Geometry const geometry(domain,&unit,0,periods.data());
    amrex::BoxArray cells(domain);
    cells.maxSize(4);
    amrex::DistributionMapping const dm(cells);
    amrex::MultiFab volume(cells,dm,1,1), velocity(cells,dm,3,2), pressure(cells,dm,1,0);
    volume.setVal(h*h*h);
    velocity.setVal(7);
    pressure.setVal(8);

    GeneralAdvanceGeometry grid{geometry,volume,{},{}};
    GeneralAdvanceState state{{},velocity,pressure};
    amrex::Array<amrex::MultiFab,3> area, coefficients, flux, load;
    amrex::Array<amrex::MultiFab const*,3> source{};
    for (int d = 0; d < 3; ++d) {
        auto const faces = amrex::convert(cells,amrex::IntVect::TheDimensionVector(d));
        area[d].define(faces,dm,3,2);
        coefficients[d].define(faces,dm,3,0);
        flux[d].define(faces,dm,1,0);
        load[d].define(faces,dm,1,0);
        area[d].setVal(0);
        area[d].setVal(h*h,d,1,2);
        coefficients[d].setVal(0);
        coefficients[d].setVal(h*h,d,1,0);
        flux[d].setVal(d == 0 ? u*h*h : 0);
        load[d].setVal(d == 0 ? acceleration*h*h : 0);
        grid.face_area[d] = &area[d];
        grid.face_coefficients[d] = &coefficients[d];
        state.flux[d] = &flux[d];
        source[d] = &load[d];
    }
    GeneralVelocityBoundaryData velocity_boundary;
    velocity_boundary.type[0] = GeneralVelocityBoundary::Inlet;
    amrex::MultiFab inlet(area[0].boxArray(),dm,3,2);
    inlet.setVal(0);
    inlet.setVal(u,0,1,2);
    velocity_boundary.velocity[0] = &inlet;
    GeneralPressureBoundaryData pressure_boundary;
    pressure_boundary.type[1] = GeneralPressureBoundary::Dirichlet;

    GeneralAdvanceOptions options;
    options.dt = 0.01;
    options.viscosity = 0.01;
    options.energy_constraint = true;
    auto const expect_energy_rejection = [&](GeneralVelocityBoundaryData const& ubc,
                                             GeneralPressureBoundaryData const& pbc,
                                             amrex::Array<amrex::MultiFab const*,3> const& forcing) {
        bool rejected = false;
        try {
            advance_general_flow(state,grid,ubc,pbc,options,forcing);
        } catch (std::invalid_argument const&) {
            rejected = true;
        }
        check(rejected && state.time == 0 && state.step == 0 && velocity.min(0,2) == 7 &&
              pressure.min(0) == 8 && flux[0].min(0) == u*h*h,
              "energy constraint accepted incompatible data or modified the state");
    };
    expect_energy_rejection(velocity_boundary,pressure_boundary,{});
    GeneralVelocityBoundaryData walls;
    walls.type[0] = walls.type[1] = GeneralVelocityBoundary::NoSlipWall;
    expect_energy_rejection(walls,{},source);
    walls.velocity[0] = &inlet;
    expect_energy_rejection(walls,{},{});
    options.energy_constraint = false;

    options.max_iterations = 0;
    auto failed = advance_general_flow(state,grid,velocity_boundary,pressure_boundary,options,source);
    check(!failed.converged && state.time == 0 && state.step == 0 &&
          pressure.min(0) == 8 && pressure.max(0) == 8 &&
          velocity.min(0,2) == 7 && velocity.max(0,2) == 7 &&
          flux[0].min(0) == u*h*h && flux[0].max(0) == u*h*h,
          "iteration failure changed published inlet/outlet state");

    options.max_iterations = 20;
    auto result = advance_general_flow(state,grid,velocity_boundary,pressure_boundary,options,source);
    check(result.converged && state.step == 1 && state.time == options.dt &&
          state.pressure_time == options.dt/2,"coupled inlet/outlet solve failed");
    check(result.max_divergence < 1e-10 && result.max_boundary_flux_error < 1e-13,
          "inlet/outlet step failed divergence or prescribed velocity");
    for (int d = 0; d < 3; ++d) {
        Real const expected_flux = d == 0 ? u*h*h : 0;
        check(std::abs(flux[d].min(0)-expected_flux) < 1e-12 &&
              std::abs(flux[d].max(0)-expected_flux) < 1e-12,"inlet/outlet flow is not constant");
        Real const expected_velocity = d == 0 ? u : 0;
        check(std::abs(velocity.min(d,2)-expected_velocity) < 1e-11 &&
              std::abs(velocity.max(d,2)-expected_velocity) < 1e-11,"inlet/outlet velocity recovery");
    }
    amrex::MultiFab pressure_error(cells,dm,1,0);
    for (amrex::MFIter mfi(pressure_error,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const p = pressure.const_array(mfi);
        auto const error = pressure_error.array(mfi);
        amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            error(i,j,k) = p(i,j,k)-acceleration*((i+0.5)*h-1);
        });
    }
    check(pressure_error.norm0(0) < 1e-10,"pressure midpoint does not balance constant acceleration");

    // The all-zero solution has a degenerate multiplier direction and
    // already satisfies the inviscid energy equation.
    for (auto& f : flux) f.setVal(0);
    inlet.setVal(0);
    options.energy_constraint = true;
    options.viscosity = 0;
    auto const rest = advance_general_flow(state,grid,walls,{},options);
    check(rest.converged && state.step == 2 && rest.energy.kinetic_energy_rate == 0 &&
          rest.energy.multiplier == 0 && rest.energy.viscous_dissipation == 0 &&
          velocity.norm0(0,2) == 0 && velocity.norm0(1,2) == 0 && velocity.norm0(2,2) == 0,
          "energy constraint failed the zero-velocity state");
}
}

int main(int argc,char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        run();
        amrex::Print() << "General coupled inlet/outlet contract passed\n";
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
