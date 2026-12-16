#include "AVWiSGeneralAdvance.H"
#include "AVWiSGeneralMomentum.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <stdexcept>

namespace {
using namespace amrex;
using Faces = Array<MultiFab, 3>;
using ReadFaces = Array<MultiFab const*, 3>;
using WriteFaces = Array<MultiFab*, 3>;

constexpr Real wave = 6.283185307179586476925286766559;
constexpr Real speed = 0.25;
constexpr Real viscosity = 0.02;
constexpr Real end_time = 0.032;
constexpr Real divergence_tolerance = 1e-10;
constexpr int coarse_size = 14;
constexpr int steps = 16;
constexpr Real dt = end_time/steps;
constexpr int z_cells = 4;
#if defined(AMREX_USE_CUDA)
constexpr char backend[] = "CUDA";
#else
constexpr char backend[] = "CPU";
#endif

AMREX_GPU_HOST_DEVICE GpuArray<Real, 2> warp(Real xi, Real eta)
{
    // Unit translations in logical x and y remain unit physical translations.
    return {xi + 0.06*std::sin(wave*eta), eta + 0.025*std::sin(wave*xi)};
}

class TaylorGreenWarp final : public CoordinateMapping {
public:
    std::string id() const override { return "taylor_green_periodic_warp"; }

    void fill_nodes(MultiFab& nodes, LogicalGrid const& logical) const override
    {
        const Real h = logical.spacing[0];
        const Real hz = logical.spacing[2];
        for (MFIter mfi(nodes); mfi.isValid(); ++mfi) {
            const auto xyz = nodes.array(mfi);
            ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const auto xy = warp(i*h, j*h);
                xyz(i, j, k, 0) = xy[0];
                xyz(i, j, k, 1) = xy[1];
                xyz(i, j, k, 2) = k*hz;
            });
        }
    }
};

AMREX_GPU_HOST_DEVICE Real streamfunction(int i, int j, int n, Real h)
{
    // The face layouts include both periodic endpoints. Use a single
    // representative for each node to keep the shared fluxes identical.
    const auto xy = warp((i % n)*h, (j % n)*h);
    return (speed/wave)*std::sin(wave*xy[0])*std::sin(wave*xy[1]);
}

ReadFaces read(Faces const& faces) { return {&faces[0], &faces[1], &faces[2]}; }
WriteFaces write(Faces& faces) { return {&faces[0], &faces[1], &faces[2]}; }

enum Sample { Volume, VelocityError, VelocityNorm, PressureError, PressureMoment,
              ReferencePressureNorm, ReferencePressureMoment, Energy, Divergence, SampleCount };

struct Diagnostics {
    Real relative_velocity_error;
    Real relative_pressure_error;
    Real energy;
    Real max_divergence;
};

Diagnostics measure(GeneralAdvanceState const& state, MetricData const& metric, MultiFab& samples)
{
    auto const& volume = metric.cell_volume_cc();
    auto const& centers = metric.cell_center_coordinates_cc();
    const Real velocity_amplitude = speed*std::exp(-2*viscosity*wave*wave*state.time);
    const Real pressure_amplitude = (speed*speed/4)*std::exp(-4*viscosity*wave*wave*state.pressure_time);

    for (MFIter mfi(samples); mfi.isValid(); ++mfi) {
        const auto sample = samples.array(mfi);
        const auto x = centers.const_array(mfi), v = volume.const_array(mfi);
        const auto u = state.velocity.const_array(mfi), p = state.pressure.const_array(mfi);
        const auto fx = state.flux[0]->const_array(mfi), fy = state.flux[1]->const_array(mfi);
        const auto fz = state.flux[2]->const_array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            const Real phase_x = wave*x(i, j, k, 0);
            const Real phase_y = wave*x(i, j, k, 1);
            const Real exact_u = velocity_amplitude*std::sin(phase_x)*std::cos(phase_y);
            const Real exact_v = -velocity_amplitude*std::cos(phase_x)*std::sin(phase_y);
            const Real exact_p = pressure_amplitude*(std::cos(2*phase_x) + std::cos(2*phase_y));
            const Real ux = u(i, j, k, 0), uy = u(i, j, k, 1), uz = u(i, j, k, 2);
            const Real du = ux - exact_u, dv = uy - exact_v;
            const Real dp = p(i, j, k) - exact_p;
            const Real cell_volume = v(i, j, k);
            const Real net_flux = (fx(i+1, j, k) - fx(i, j, k)) +
                                  (fy(i, j+1, k) - fy(i, j, k)) +
                                  (fz(i, j, k+1) - fz(i, j, k));

            sample(i, j, k, Volume) = cell_volume;
            sample(i, j, k, VelocityError) = cell_volume*(du*du + dv*dv + uz*uz);
            sample(i, j, k, VelocityNorm) = cell_volume*(exact_u*exact_u + exact_v*exact_v);
            sample(i, j, k, PressureError) = cell_volume*dp*dp;
            sample(i, j, k, PressureMoment) = cell_volume*dp;
            sample(i, j, k, ReferencePressureNorm) = cell_volume*exact_p*exact_p;
            sample(i, j, k, ReferencePressureMoment) = cell_volume*exact_p;
            sample(i, j, k, Energy) = 0.5*cell_volume*(ux*ux + uy*uy + uz*uz);
            sample(i, j, k, Divergence) = net_flux/cell_volume;
        });
    }

    const Real total_volume = samples.sum(Volume);
    const Real error_moment = samples.sum(PressureMoment);
    const Real exact_moment = samples.sum(ReferencePressureMoment);
    const Real pressure_error = samples.sum(PressureError) - error_moment*error_moment/total_volume;
    const Real pressure_norm = samples.sum(ReferencePressureNorm) - exact_moment*exact_moment/total_volume;
    return {std::sqrt(samples.sum(VelocityError)/samples.sum(VelocityNorm)),
            std::sqrt(pressure_error/pressure_norm), samples.sum(Energy)/total_volume,
            samples.norm0(Divergence)};
}

struct FlowErrors {
    Real velocity;
    Real pressure;
    Real energy_loss;
};

FlowErrors run_flow(int n, std::string const& preconditioner)
{
    const Box domain({0, 0, 0}, {n-1, n-1, z_cells-1});
    const RealBox unit_box({0, 0, 0}, {1, 1, 1});
    const int periodic[3]{1, 1, 1};
    const Geometry geometry(domain, &unit_box, CoordSys::cartesian, periodic);
    BoxArray boxes(domain);
    boxes.maxSize(n/2);
    const DistributionMapping dm(boxes);

    MetricData metric;
    metric.define(boxes, dm, 2);
    metric.build(TaylorGreenWarp{}, LogicalGrid::from_cartesian_geometry(geometry), geometry);
    const auto h = geometry.CellSizeArray();

    Faces flux, target, rate;
    ReadFaces area{}, coefficients{};
    for (int d = 0; d < 3; ++d) {
        const auto face_boxes = convert(boxes, IntVect::TheDimensionVector(d));
        flux[d].define(face_boxes, dm, 1, 0);
        target[d].define(face_boxes, dm, 1, 0);
        rate[d].define(face_boxes, dm, 1, 0);
        area[d] = &metric.face_area_vector_fc(d);
        coefficients[d] = &metric.face_gradient_metric_fc(d);
        for (MFIter mfi(flux[d]); mfi.isValid(); ++mfi) {
            const auto f = flux[d].array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                // Stokes circulation on each extruded face. Each edge
                // contributes with opposite signs to the cell net flux.
                Real circulation = 0;
                if (d == 0) {
                    circulation = streamfunction(i, j+1, n, h[0]) - streamfunction(i, j, n, h[0]);
                } else if (d == 1) {
                    circulation = streamfunction(i, j, n, h[0]) - streamfunction(i+1, j, n, h[0]);
                }
                f(i, j, k) = h[2]*circulation;
            });
        }
        flux[d].OverrideSync(geometry.periodicity());
    }
    const Real cross_metric = coefficients[0]->norm0(1)/coefficients[0]->norm0(0);
    if (!(cross_metric > 0.2)) {
        throw std::runtime_error("Taylor–Green mesh has insufficient nonorthogonality");
    }

    auto const& volume = metric.cell_volume_cc();
    MultiFab velocity(boxes, dm, 3, 2), pressure(boxes, dm, 1, 2), samples(boxes, dm, SampleCount, 0);
    pressure.setVal(0);
    const GeneralVelocityBoundaryData velocity_boundary{};
    const GeneralPressureBoundaryData pressure_boundary{};
    compute_general_momentum(read(flux), area, coefficients, volume, geometry, velocity_boundary,
                             viscosity, velocity, write(target), write(rate));
    const GeneralAdvanceGeometry grid{geometry, volume, area, coefficients};
    GeneralAdvanceState state{write(flux), velocity, pressure};
    GeneralAdvanceOptions options;
    options.dt = dt;
    options.viscosity = viscosity;
    options.relative_tolerance = 1e-10;
    options.absolute_tolerance = 1e-14;
    options.divergence_tolerance = divergence_tolerance;
    options.pressure = {500, 1e-12, 1e-15};
    if (preconditioner == "normal_ldlt") {
#ifdef AVWIS_HAVE_NORMAL_LDLT
        options.pressure.preconditioner = GeneralPressurePreconditioner::NormalLDLT;
#else
        throw std::runtime_error("Taylor–Green normal_ldlt requires a build with the factorization enabled");
#endif
    } else if (preconditioner == "geometric_mg") {
        options.pressure.preconditioner = GeneralPressurePreconditioner::GeometricMG;
    } else if (preconditioner != "diagonal") {
        throw std::runtime_error("Unknown Taylor–Green pressure preconditioner: " + preconditioner);
    }

    auto diagnostics = measure(state, metric, samples);
    const Real initial_divergence = diagnostics.max_divergence;
    if (!(initial_divergence < 5e-14 && diagnostics.energy > 0)) {
        throw std::runtime_error("Taylor–Green initial flux is not solenoidal or energy is invalid");
    }
    const Real initial_energy = diagnostics.energy;
    Real max_divergence = initial_divergence;
    int pressure_iterations = 0;
    constexpr Real time_tolerance = 64*std::numeric_limits<Real>::epsilon()*end_time;
    for (int step = 1; step <= steps; ++step) {
        const auto result = advance_general_flow(state, grid, velocity_boundary, pressure_boundary, options);
        if (!result.converged || result.pressure.iterations <= 0) {
            Print() << "Taylor–Green advance failure n=" << n << " step=" << step
                    << " status=" << int(result.status) << " pressure_status=" << int(result.pressure.status)
                    << " pressure_iterations=" << result.pressure.iterations
                    << " pressure_residual=" << result.pressure.residual_l2
                    << " divergence=" << result.max_divergence << '\n';
            throw std::runtime_error("Taylor–Green advance or pressure iteration failed");
        }
        if (state.step != step || std::abs(state.time - step*dt) > time_tolerance ||
            std::abs(state.pressure_time - (step - 0.5)*dt) > time_tolerance) {
            throw std::runtime_error("Taylor–Green step times failed to commit");
        }
        pressure_iterations += result.pressure.iterations;
        const Real previous_energy = diagnostics.energy;
        diagnostics = measure(state, metric, samples);
        max_divergence = std::max(max_divergence, diagnostics.max_divergence);
        if (!(diagnostics.max_divergence <= divergence_tolerance &&
              diagnostics.energy > 0 && diagnostics.energy < previous_energy)) {
            throw std::runtime_error("Taylor–Green advanced divergence or energy decay failed");
        }
    }

    // Compare fractional loss from the reconstructed initial velocity,
    // so its spatial amplitude error does not mask the decay error.
    const Real energy_loss = 1 - diagnostics.energy/initial_energy;
    const Real exact_loss = -std::expm1(-4*viscosity*wave*wave*end_time);
    const Real relative_loss_error = std::abs(energy_loss - exact_loss)/exact_loss;
    Print() << std::setprecision(12) << "Taylor–Green n=" << n << " z_cells=" << z_cells
            << " backend=" << backend << " ranks=" << ParallelDescriptor::NProcs()
            << " preconditioner=" << preconditioner << " steps=" << steps << " dt=" << dt
            << " time=" << state.time << " pressure_time=" << state.pressure_time
            << " cross_metric=" << cross_metric << " initial_divergence=" << initial_divergence
            << " max_divergence=" << max_divergence << " pressure_iterations=" << pressure_iterations
            << " relative_velocity_l2=" << diagnostics.relative_velocity_error
            << " relative_pressure_l2=" << diagnostics.relative_pressure_error
            << " energy_loss=" << energy_loss << " analytic_energy_loss=" << exact_loss
            << " relative_energy_loss_error=" << relative_loss_error << '\n';
    return {diagnostics.relative_velocity_error, diagnostics.relative_pressure_error, relative_loss_error};
}
}

int main(int argc, char** argv)
{
    amrex::Initialize(argc, argv);
    int status = 0;
    try {
        std::string preconditioner = "diagonal";
        amrex::ParmParse().query("preconditioner", preconditioner);
        const auto coarse = run_flow(coarse_size, preconditioner);
        const auto fine = run_flow(2*coarse_size, preconditioner);
        const auto rate = [](amrex::Real a, amrex::Real b) { return std::log2(a/b); };
        const auto velocity_rate = rate(coarse.velocity, fine.velocity);
        const auto pressure_rate = rate(coarse.pressure, fine.pressure);
        const auto energy_rate = rate(coarse.energy_loss, fine.energy_loss);
        amrex::Print() << "Taylor–Green refinement velocity_rate=" << velocity_rate
                       << " pressure_rate=" << pressure_rate << " energy_loss_rate=" << energy_rate << '\n';
        if (!(velocity_rate > 1.7 && pressure_rate > 1.7 && energy_rate > 1.7 &&
              fine.velocity < 0.02 && fine.pressure < 0.06 && fine.energy_loss < 0.02)) {
            throw std::runtime_error("Taylor–Green spatial refinement or analytic error gate failed");
        }
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
