#include "AVWiSGeneralAdvance.H"
#include "AVWiSGeneralMomentum.H"
#include "AVWiSLegacyGrid.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>

namespace {
using namespace amrex;
using Faces = Array<MultiFab,3>;
using FaceView = Array<MultiFab const*,3>;
constexpr Real dt = 5.e-5;
constexpr Real viscosity = 1.e-5;

void require(bool condition, char const* message)
{
    if (!condition) throw std::runtime_error(message);
}

FaceView read(Faces const& face) { return {&face[0], &face[1], &face[2]}; }
Array<MultiFab*,3> write(Faces& face) { return {&face[0], &face[1], &face[2]}; }

Real difference(MultiFab const& a, MultiFab const& b)
{
    MultiFab delta(a.boxArray(), a.DistributionMap(), a.nComp(), 0);
    MultiFab::Copy(delta, a, 0, 0, a.nComp(), 0);
    MultiFab::Subtract(delta, b, 0, 0, a.nComp(), 0);
    Real result = 0;
    for (int c = 0; c < a.nComp(); ++c) result = std::max(result, delta.norm0(c));
    return result;
}

struct PressureMode {
    Faces correction;
    MultiFab operator_value;
    Real flux_error = 0, operator_error = 0, correction_norm = 0;

    PressureMode(BoxArray const& boxes, DistributionMapping const& dm)
        : operator_value(boxes, dm, 1, 0)
    {
        for (int d = 0; d < 3; ++d)
            correction[d].define(convert(boxes, IntVect::TheDimensionVector(d)), dm, 1, 0);
    }
};

// Each span plane has constant physical y, and successive planes differ by
// -1/N in y. The alternating span mode has zero transverse centered trace
// derivative. Its only pressure flux is -area_xz * (p_R-p_L)/(1/N), with
// physical area from the x-z polygon rather than the pressure metric.
AMREX_GPU_HOST_DEVICE Real span_correction(Array4<Real const> const& nodes,
                                          int i, int j, int k, Real span_count)
{
    const Real dx02 = nodes(i,j+1,k+1,0)-nodes(i,j,k,0);
    const Real dz02 = nodes(i,j+1,k+1,2)-nodes(i,j,k,2);
    const Real dx13 = nodes(i,j,k+1,0)-nodes(i,j+1,k,0);
    const Real dz13 = nodes(i,j,k+1,2)-nodes(i,j+1,k,2);
    const Real section = 0.5*(dx02*dz13-dz02*dx13);
    return (i%2 == 0 ? -2 : 2)*span_count*section;
}

void check_interior_pressure(PressureMode& result, MetricData const& metric,
                             Geometry const& geometry)
{
    const auto& volume = metric.cell_volume_cc();
    const auto& boxes = volume.boxArray();
    const auto& dm = volume.DistributionMap();
    const int span = geometry.Domain().length(0);
    require(span%2 == 0 && geometry.isPeriodic(0), "NASA alternating pressure mode needs even periodic span");
    MultiFab p(boxes, dm, 1, 2), residual(boxes, dm, 1, 0);
    Faces zero;
    FaceView coefficients{};
    for (int d = 0; d < 3; ++d) {
        zero[d].define(result.correction[d].boxArray(), dm, 1, 0);
        zero[d].setVal(0);
        coefficients[d] = &metric.face_gradient_metric_fc(d);
    }
    for (MFIter mfi(p); mfi.isValid(); ++mfi) {
        const auto values = p.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            values(i,j,k) = i%2 == 0 ? 1 : -1;
        });
    }
    p.FillBoundary(geometry.periodicity());
    const GeneralPressureBoundaryData boundary{};
    apply_general_pressure_boundary_operator(p, coefficients, geometry, boundary, result.operator_value);
    correct_general_pressure_flux(p, coefficients, geometry, boundary, read(zero),
                                  1, write(result.correction));

    MultiFab flux_residual(result.correction[0].boxArray(), dm, 1, 0);
    for (MFIter mfi(flux_residual); mfi.isValid(); ++mfi) {
        const auto out = flux_residual.array(mfi);
        const auto nodes = metric.node_coordinates_nd().const_array(mfi);
        const auto actual = result.correction[0].const_array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            out(i,j,k) = actual(i,j,k) - span_correction(nodes,i,j,k,span);
        });
    }
    result.flux_error = std::max({flux_residual.norm0(), result.correction[1].norm0(),
                                  result.correction[2].norm0()});
    for (MFIter mfi(residual); mfi.isValid(); ++mfi) {
        const auto out = residual.array(mfi);
        const auto nodes = metric.node_coordinates_nd().const_array(mfi);
        const auto action = result.operator_value.const_array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            const Real expected = span_correction(nodes,i+1,j,k,span)
                                - span_correction(nodes,i,j,k,span);
            out(i,j,k) = action(i,j,k) - expected;
        });
    }
    result.operator_error = residual.norm0();
    result.correction_norm = result.correction[0].norm0();
    const Real scale = result.correction_norm;
    require(scale > 1.e-3 && result.flux_error <= 1.e-12*scale &&
            result.operator_error <= 1.e-12*scale,
            "NASA nonzero interior pressure mode failed analytic flux or operator check");
}

constexpr int recovery_iterations = 100;
constexpr Real recovery_relative_tolerance = 1.e-11;
constexpr Real recovery_absolute_tolerance = 1.e-15;

GeneralPressureSolveOptions recovery_options(std::string const& method)
{
    GeneralPressureSolveOptions options{recovery_iterations, recovery_relative_tolerance,
                                        recovery_absolute_tolerance};
    if (method == "diagonal") return options;
    if (method == "geometric-mg") {
        options.preconditioner = GeneralPressurePreconditioner::GeometricMG;
        return options;
    }
    if (method == "normal-ldlt") {
#ifdef AVWIS_HAVE_NORMAL_LDLT
        options.preconditioner = GeneralPressurePreconditioner::NormalLDLT;
        return options;
#else
        throw std::runtime_error("NASA pressure recovery requires the NormalLDLT build");
#endif
    }
    if (method == "boomer-amg") {
#ifdef AVWIS_HAVE_BOOMERAMG
        options.preconditioner = GeneralPressurePreconditioner::BoomerAMG;
        return options;
#else
        throw std::runtime_error("NASA pressure recovery requires the BoomerAMG build");
#endif
    }
    throw std::runtime_error("unknown NASA pressure recovery method");
}

Real max_face_difference(Faces const& a, Faces const& b)
{
    Real error = 0;
    for (int d = 0; d < 3; ++d) error = std::max(error, difference(a[d], b[d]));
    return error;
}

struct PressureRecovery {
    MultiFab pressure;
    Faces flux;
    GeneralPressureSolveResult solve;
    Real rhs_l2 = 0;
    Real tolerance = 0;
    Real gauge = 0;
    Real error = 0;
    Real flux_norm = 0;
    Real flux_error = 0;
    Real flux_incidence_residual_l2 = 0;
    Real true_residual_l2 = 0;
    Real normal_coefficient_ratio = 0;
    int rejection_flags = 0;

    PressureRecovery(BoxArray const& boxes, DistributionMapping const& dm)
        : pressure(boxes, dm, 1, 2)
    {
        for (int d = 0; d < 3; ++d)
            flux[d].define(convert(boxes, IntVect::TheDimensionVector(d)), dm, 1, 0);
    }
};

void recover_pressure(PressureRecovery& result, MetricData const& metric,
                      Geometry const& geometry, GeneralPressureSolveOptions const& options,
                      bool should_converge)
{
    const auto& volume = metric.cell_volume_cc();
    const auto& coordinates = metric.cell_center_coordinates_cc();
    const auto& boxes = volume.boxArray();
    const auto& dm = volume.DistributionMap();
    const GeneralPressureBoundaryData boundary{};
    MultiFab exact(boxes, dm, 1, 2), rhs(boxes, dm, 1, 0);
    FaceView coefficients{};
    Faces zero, expected_flux;
    Real smallest_normal = metric.face_gradient_metric_fc(0).min(0);
    Real largest_normal = 0;
    for (int d = 0; d < 3; ++d) {
        coefficients[d] = &metric.face_gradient_metric_fc(d);
        smallest_normal = std::min(smallest_normal, coefficients[d]->min(d));
        largest_normal = std::max(largest_normal, coefficients[d]->max(d));
        const auto layout = result.flux[d].boxArray();
        zero[d].define(layout, dm, 1, 0);
        expected_flux[d].define(layout, dm, 1, 0);
        zero[d].setVal(0);
    }
    result.normal_coefficient_ratio = largest_normal/smallest_normal;
    require(result.normal_coefficient_ratio > 1.e6, "NASA pressure grid lacks strong metric anisotropy");

    const Real span_angle = 6.2831853071795864769/geometry.Domain().length(0);
    for (MFIter mfi(exact); mfi.isValid(); ++mfi) {
        const auto p = exact.array(mfi);
        const auto xyz = coordinates.const_array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            // Smooth physical wall-normal variation avoids putting O(1)
            // pressure jumps across the thinnest wall cells. The offset
            // includes a span-independent component in the periodic mode.
            const Real span = std::sin(span_angle*(i+0.5));
            const Real x = (xyz(i,j,k,0)-0.7)/3;
            const Real z = xyz(i,j,k,2)/5;
            p(i,j,k) = (0.7+span)*std::exp(-x*x)*z*z*(3-2*z);
        });
    }
    const Real total_volume = volume.sum(0);
    exact.plus(-MultiFab::Dot(exact,0,volume,0,1,0)/total_volume, 0, 1, 0);
    exact.FillBoundary(geometry.periodicity());
    apply_general_pressure_boundary_operator(exact, coefficients, geometry, boundary, rhs);
    result.rhs_l2 = rhs.norm2(0);
    result.tolerance = std::max(options.absolute_tolerance,
                                options.relative_tolerance*result.rhs_l2);
    require(exact.norm0() > 0.1 && result.rhs_l2 > 1.e-3, "NASA pressure recovery load is degenerate");

    constexpr Real sentinel = 2.75;
    result.pressure.setVal(sentinel);
    const auto unchanged = [&]() {
        return result.pressure.min(0,2) == sentinel && result.pressure.max(0,2) == sentinel;
    };
    if (should_converge) {
        MultiFab incompatible(boxes, dm, 1, 0);
        MultiFab::Copy(incompatible, rhs, 0, 0, 1, 0);
        incompatible.plus(1.e-3, 0, 1, 0);
        const auto rejected = solve_general_pressure(incompatible, volume, coefficients, geometry,
                                                     boundary, options, result.pressure);
        require(rejected.status == GeneralPressureSolveResult::Status::Incompatible &&
                rejected.iterations == 0 && unchanged(),
                "NASA incompatible pressure RHS was accepted or altered destination");
        result.rejection_flags |= 1;

        auto limited = options;
        limited.max_iterations = 1;
        const auto exhausted = solve_general_pressure(rhs, volume, coefficients, geometry,
                                                      boundary, limited, result.pressure);
        require(exhausted.status == GeneralPressureSolveResult::Status::IterationLimit &&
                exhausted.iterations == 1 && exhausted.residual_l2 > result.tolerance &&
                unchanged(), "NASA one-iteration pressure solve modified destination or status");
        result.rejection_flags |= 2;
    }

    result.solve = solve_general_pressure(rhs, volume, coefficients, geometry, boundary,
                                          options, result.pressure);
    if (!should_converge) {
        require(result.solve.status == GeneralPressureSolveResult::Status::IterationLimit &&
                result.solve.iterations == options.max_iterations &&
                std::isfinite(result.solve.residual_l2) &&
                result.solve.residual_l2 > result.tolerance && unchanged(),
                "NASA diagonal baseline did not exhaust its budget with unchanged pressure");
        result.rejection_flags |= 4;
        return;
    }
    if (result.solve.status != GeneralPressureSolveResult::Status::Converged) {
        Print() << "NASA pressure recovery failed status=" << int(result.solve.status)
                << " iterations=" << result.solve.iterations << " residual=" << result.solve.residual_l2
                << " tolerance=" << result.tolerance << '\n';
        throw std::runtime_error("NASA pressure recovery failed");
    }
    MultiFab residual(boxes, dm, 1, 0);
    result.pressure.FillBoundary(geometry.periodicity());
    apply_general_pressure_boundary_operator(result.pressure, coefficients, geometry, boundary, residual);
    MultiFab::Subtract(residual, rhs, 0, 0, 1, 0);
    result.true_residual_l2 = residual.norm2(0);
    result.gauge = std::abs(MultiFab::Dot(result.pressure,0,volume,0,1,0)/total_volume);
    result.error = difference(result.pressure, exact);

    correct_general_pressure_flux(exact, coefficients, geometry, boundary, read(zero),
                                  1, write(expected_flux));
    correct_general_pressure_flux(result.pressure, coefficients, geometry, boundary, read(zero),
                                  1, write(result.flux));
    for (auto const& face : expected_flux) result.flux_norm = std::max(result.flux_norm, face.norm0());
    result.flux_error = max_face_difference(result.flux, expected_flux);
    for (MFIter mfi(residual); mfi.isValid(); ++mfi) {
        const auto out = residual.array(mfi);
        const auto fx = result.flux[0].const_array(mfi);
        const auto fy = result.flux[1].const_array(mfi);
        const auto fz = result.flux[2].const_array(mfi);
        const auto load = rhs.const_array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            out(i,j,k) = (fx(i+1,j,k)-fx(i,j,k)) + (fy(i,j+1,k)-fy(i,j,k)) +
                         (fz(i,j,k+1)-fz(i,j,k)) - load(i,j,k);
        });
    }
    result.flux_incidence_residual_l2 = residual.norm2(0);
    Print() << std::setprecision(17) << "NASA pressure recovery diagnostics: residual="
            << result.true_residual_l2 << " tolerance=" << result.tolerance
            << " error=" << result.error << " gauge=" << result.gauge
            << " flux_error=" << result.flux_error << " flux_norm=" << result.flux_norm
            << " incidence_residual=" << result.flux_incidence_residual_l2 << '\n';
    require(result.true_residual_l2 <= result.tolerance &&
            result.solve.residual_l2 <= result.tolerance && result.solve.iterations > 0 &&
            result.gauge < 1.e-13 && result.error < 1.e-7 && result.flux_norm > 1.e-3 &&
            result.flux_error < 1.e-8*result.flux_norm &&
            result.flux_incidence_residual_l2 <= 2*result.tolerance,
            "NASA pressure, gauge, true residual or integrated flux recovery failed");
}

void audit_pressure_recovery(MetricData const& one, MetricData const& three, Geometry const& geometry,
                             std::string const& method, bool compare_diagonal)
{
    const auto& volume = one.cell_volume_cc();
    const auto& boxes = volume.boxArray();
    const auto& dm = volume.DistributionMap();
    const bool should_converge = method != "diagonal";
    PressureRecovery first(boxes, dm), second(boxes, dm);
    const auto options = recovery_options(method);
    recover_pressure(first, one, geometry, options, should_converge);
    recover_pressure(second, three, geometry, options, should_converge);

    Real pressure_difference = 0, flux_difference = 0;
    if (should_converge) {
        pressure_difference = difference(first.pressure, second.pressure);
        flux_difference = max_face_difference(first.flux, second.flux);
        require(pressure_difference < 1.e-12 && flux_difference < 1.e-12,
                "NASA recovered pressure or flux differs across block layouts");
    }
    if (compare_diagonal) {
        require(should_converge, "NASA diagonal baseline comparison requires an accelerated recovery method");
        PressureRecovery diagonal(boxes, dm);
        recover_pressure(diagonal, three, geometry, recovery_options("diagonal"), false);
        Print() << std::setprecision(17) << "NASA_PRESSURE_BASELINE {\"iterations\":"
                << diagonal.solve.iterations << ",\"residual_l2\":" << diagonal.solve.residual_l2
                << ",\"tolerance\":" << diagonal.tolerance << ",\"rejections\":"
                << diagonal.rejection_flags << "}\n";
    }
    Print() << std::setprecision(17) << "NASA_PRESSURE {\"method\":\"" << method
            << "\",\"status\":\"" << (should_converge ? "converged" : "iteration_limit")
            << "\",\"iteration_budget\":" << options.max_iterations
            << ",\"single_iterations\":" << first.solve.iterations
            << ",\"multi_iterations\":" << second.solve.iterations
            << ",\"single_solver_residual_l2\":" << first.solve.residual_l2
            << ",\"multi_solver_residual_l2\":" << second.solve.residual_l2
            << ",\"normal_coefficient_ratio\":" << first.normal_coefficient_ratio
            << ",\"rhs_l2\":" << first.rhs_l2 << ",\"tolerance\":" << first.tolerance
            << ",\"true_residual_l2\":" << std::max(first.true_residual_l2, second.true_residual_l2)
            << ",\"gauge\":" << std::max(first.gauge, second.gauge)
            << ",\"pressure_error_linf\":" << std::max(first.error, second.error)
            << ",\"flux_norm_linf\":" << first.flux_norm
            << ",\"flux_error_linf\":" << std::max(first.flux_error, second.flux_error)
            << ",\"flux_incidence_residual_l2\":"
            << std::max(first.flux_incidence_residual_l2, second.flux_incidence_residual_l2)
            << ",\"pressure_block_difference\":" << pressure_difference
            << ",\"flux_block_difference\":" << flux_difference
            << ",\"rejections\":" << (first.rejection_flags & second.rejection_flags) << "}\n";
}

struct Flow {
    Faces flux, momentum, pressure_force;
    MultiFab velocity, pressure, discrete_rhs, solved;
    Real divergence = 0, max_velocity = 0, pressure_error = 0, pressure_residual = 0;
    Real pressure_boundary_flux = 0;

    Flow(BoxArray const& boxes, DistributionMapping const& distribution)
        : velocity(boxes, distribution, 3, 2), pressure(boxes, distribution, 1, 2),
          discrete_rhs(boxes, distribution, 1, 0), solved(boxes, distribution, 1, 2)
    {
        for (int d = 0; d < 3; ++d) {
            const auto layout = convert(boxes, IntVect::TheDimensionVector(d));
            for (auto* faces : {&flux, &momentum, &pressure_force})
                (*faces)[d].define(layout, distribution, 1, 0);
        }
    }
};

void advance(Flow& data, MetricData const& metric, Geometry const& geometry)
{
    const auto& volume = metric.cell_volume_cc();
    const auto& boxes = volume.boxArray();
    const auto& dm = volume.DistributionMap();
    FaceView area{}, q{};
    Faces target, zero;
    for (int d = 0; d < 3; ++d) {
        area[d] = &metric.face_area_vector_fc(d);
        q[d] = &metric.face_gradient_metric_fc(d);
        const auto layout = convert(boxes, IntVect::TheDimensionVector(d));
        target[d].define(layout, dm, 1, 0);
        zero[d].define(layout, dm, 1, 0);
        zero[d].setVal(0);
        // Constant integrated flux around the spanwise periodic ring. Physical
        // velocity follows from reconstruction, so it can turn with the bump.
        data.flux[d].setVal(d == 0 ? 1.e-8 : 0);
    }
    GeneralVelocityBoundaryData velocity_bc{};
    velocity_bc.type.fill(GeneralVelocityBoundary::SlipWall);
    const GeneralPressureBoundaryData pressure_bc{};

    // Supply equal and opposite outward Neumann face fluxes on the two
    // streamwise boundaries. The integrated load follows directly from the
    // control-volume boundary incidence at zero pressure.
    constexpr Real boundary_flux = 1.e-7;
    MultiFab low(q[1]->boxArray(), dm, 1, 0), high(q[1]->boxArray(), dm, 1, 0);
    low.setVal(-boundary_flux);
    high.setVal(boundary_flux);
    auto affine_pressure = pressure_bc;
    affine_pressure.value[2] = &low;
    affine_pressure.value[3] = &high;
    const int first_j = geometry.Domain().smallEnd(1);
    const int last_j = geometry.Domain().bigEnd(1);
    for (MFIter mfi(data.discrete_rhs); mfi.isValid(); ++mfi) {
        const auto load = data.discrete_rhs.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            load(i,j,k) = j == first_j ? boundary_flux : (j == last_j ? -boundary_flux : 0);
        });
    }
    const GeneralPressureSolveOptions pressure_options{4000,1.e-11,1.e-15};
    data.solved.setVal(1);
    const auto pressure = solve_general_pressure(data.discrete_rhs, volume, q, geometry,
                                                 affine_pressure, pressure_options, data.solved);
    require(pressure.status == GeneralPressureSolveResult::Status::Converged,
            "NASA affine pressure solve failed");
    data.pressure_residual = pressure.residual_l2;
    data.pressure_error = data.solved.norm0();
    require(data.pressure_error < 1.e-12 && data.discrete_rhs.norm0() > 0,
            "NASA nonzero Neumann load did not recover zero pressure");
    data.solved.FillBoundary(geometry.periodicity());
    correct_general_pressure_flux(data.solved, q, geometry, affine_pressure, read(zero),
                                  1, write(data.pressure_force));

    MultiFab incidence(boxes, dm, 1, 0);
    for (MFIter mfi(incidence); mfi.isValid(); ++mfi) {
        const auto out = incidence.array(mfi);
        const auto fx = data.pressure_force[0].const_array(mfi);
        const auto fy = data.pressure_force[1].const_array(mfi);
        const auto fz = data.pressure_force[2].const_array(mfi);
        const auto expected = data.discrete_rhs.const_array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            out(i,j,k) = fx(i+1,j,k)-fx(i,j,k) + fy(i,j+1,k)-fy(i,j,k) +
                        fz(i,j,k+1)-fz(i,j,k) - expected(i,j,k);
        });
    }
    data.pressure_boundary_flux = data.pressure_force[1].norm0();
    require(data.pressure_boundary_flux == boundary_flux && incidence.norm0() < 1.e-14,
            "NASA pressure boundary exchange failed independent incidence check");

    GeneralMomentumWorkspace work;
    compute_general_momentum(read(data.flux), area, q, volume, geometry, velocity_bc,
        viscosity, data.velocity, write(target), write(data.momentum), &work);
    require(data.momentum[0].norm0() > 0, "NASA positive viscosity advected no momentum");
    // Cancel the measured momentum rate to isolate the stationary coupled
    // balance on the stretched grid, while retaining nonzero physical flow.
    Faces balanced_force;
    for (int d = 0; d < 3; ++d) {
        auto const& rate = data.momentum[d];
        balanced_force[d].define(rate.boxArray(), dm, 1, 0);
        MultiFab::Copy(balanced_force[d], rate, 0, 0, 1, 0);
        balanced_force[d].mult(-1,0,1,0);
    }
    data.pressure.setVal(0);

    const GeneralAdvanceGeometry grid{geometry, volume, area, q};
    GeneralAdvanceState state{write(data.flux), data.velocity, data.pressure};
    GeneralAdvanceOptions options;
    options.dt = dt;
    options.viscosity = viscosity;
    options.divergence_tolerance = 1.e-10;
    options.pressure = pressure_options;
    for (int step = 0; step < 2; ++step) {
        const auto report = advance_general_flow(state, grid, velocity_bc, pressure_bc,
                                                 options, read(balanced_force));
        if (!report.converged) {
            Print() << "NASA coupled failure status=" << int(report.status) << " div="
                    << report.max_divergence << " defect=" << report.momentum_defect << '\n';
            throw std::runtime_error("NASA coupled step failed");
        }
        data.divergence = std::max(data.divergence, report.max_divergence);
    }
    require(state.step == 2 && state.time == 2*dt && state.pressure_time == 1.5*dt,
            "NASA coupled time state");
    for (int c = 0; c < 3; ++c) data.max_velocity = std::max(data.max_velocity, data.velocity.norm0(c));
    require(data.max_velocity > 1.e-6 && data.pressure.norm0() < 1.e-10,
            "NASA nontrivial well-balanced flow");
    for (int d = 0; d < 3; ++d) {
        const Real initial = d == 0 ? 1.e-8 : 0;
        require(std::abs(data.flux[d].min(0)-initial) < 1.e-12 &&
                std::abs(data.flux[d].max(0)-initial) < 1.e-12,
                "NASA well-balanced flux changed");
    }
}

AMREX_GPU_HOST_DEVICE Real bump_streamfunction(Array4<Real const> const& nodes, int i, int j, int k)
{
    const Real x = (nodes(i,j,k,0)-0.7)/1.4;
    const Real z = (nodes(i,j,k,2)-1.4)/1.25;
    const Real radius = 1-x*x-z*z;
    if (radius <= 0) return 0;
    const Real square = radius*radius;
    return 0.01*square*square;
}

Real kinetic_energy(MultiFab const& velocity, MultiFab const& volume, MultiFab& scratch)
{
    for (MFIter mfi(scratch); mfi.isValid(); ++mfi) {
        const auto energy = scratch.array(mfi);
        const auto u = velocity.const_array(mfi);
        const auto v = volume.const_array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            const Real ux = u(i,j,k,0), uy = u(i,j,k,1), uz = u(i,j,k,2);
            energy(i,j,k) = 0.5*v(i,j,k)*(ux*ux+uy*uy+uz*uz);
        });
    }
    return scratch.sum(0);
}

struct UnsteadyOptions {
    int steps = 0;
    Real dt = 1.e-4;
    Real viscosity = 1.e-9;
    bool energy_constraint = true;
    bool rebuild_preconditioner = false;
    std::string history_file;
};

void audit_unsteady(MetricData const& metric, Geometry const& geometry, std::string const& method,
                    UnsteadyOptions const& config)
{
    const auto& volume = metric.cell_volume_cc();
    const auto& boxes = volume.boxArray();
    const auto& dm = volume.DistributionMap();
    const auto& nodes = metric.node_coordinates_nd();
    const Real span_scale = 1./geometry.Domain().length(0);
    MultiFab velocity(boxes, dm, 3, 2), pressure(boxes, dm, 1, 2), scratch(boxes, dm, 1, 0);
    MultiFab initial_velocity(boxes, dm, 3, 0);
    Faces flux, old, initial, old_rate, new_rate, target, predictor, corrected;
    Array<MultiFab,6> neumann;
    FaceView area{}, q{};
    for (int d = 0; d < 3; ++d) {
        area[d] = &metric.face_area_vector_fc(d);
        q[d] = &metric.face_gradient_metric_fc(d);
        const auto layout = convert(boxes, IntVect::TheDimensionVector(d));
        for (auto* group : {&flux, &old, &initial, &old_rate, &new_rate, &target, &predictor, &corrected})
            (*group)[d].define(layout, dm, 1, 0);
        if (!geometry.isPeriodic(d)) {
            for (int side = 0; side < 2; ++side) neumann[2*d+side].define(layout, dm, 1, 0);
        }
        if (d == 0) {
            flux[d].setVal(0);
        } else {
            // The discrete curl of a nodal streamfunction has zero incidence.
            // Its support lies inside the physical slip walls.
            for (MFIter mfi(flux[d]); mfi.isValid(); ++mfi) {
                const auto f = flux[d].array(mfi);
                const auto xyz = nodes.const_array(mfi);
                ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    const Real low = bump_streamfunction(xyz,i,j,k);
                    const Real high = bump_streamfunction(xyz,i,j+(d==2),k+(d==1));
                    f(i,j,k) = (d==1 ? span_scale : -span_scale)*(high-low);
                });
            }
        }
        flux[d].OverrideSync(geometry.periodicity());
        MultiFab::Copy(initial[d], flux[d], 0, 0, 1, 0);
    }
    pressure.setVal(0);
    const GeneralAdvanceGeometry grid{geometry, volume, area, q};
    GeneralVelocityBoundaryData velocity_bc{};
    velocity_bc.type.fill(GeneralVelocityBoundary::SlipWall);
    const GeneralPressureBoundaryData pressure_bc{};
    GeneralAdvanceOptions options;
    options.dt = config.dt;
    options.reuse_pressure_preconditioner = !config.rebuild_preconditioner;
    options.viscosity = config.viscosity;
    options.energy_constraint = config.energy_constraint;
    options.audit_energy_budget = true;
    options.divergence_tolerance = 1.e-9;
    options.pressure = recovery_options(method);
    options.pressure.max_iterations = method == "diagonal" ? 4000 : 500;

    GeneralMomentumWorkspace work;
    auto momentum = [&](Faces& rate) {
        compute_general_momentum(read(flux), area, q, volume, geometry, velocity_bc,
                                 options.viscosity, velocity, write(target), write(rate), &work);
    };
    momentum(old_rate);
    MultiFab::Copy(initial_velocity, velocity, 0, 0, 3, 0);
    const Real initial_energy = kinetic_energy(velocity, volume, scratch);
    Real initial_flux = 0;
    for (auto const& f : flux) initial_flux = std::max(initial_flux, f.norm0());
    require(initial_energy > 1.e-7 && initial_flux > 1.e-5, "NASA unsteady initial vortex is degenerate");
    const Real total_volume = volume.sum(0);
    GeneralAdvanceState state{write(flux), velocity, pressure};
    Real max_divergence = 0, max_weighted_gauge = 0, max_pressure = 0, max_pressure_residual = 0;
    Real max_boundary_error = 0, max_momentum_defect = 0, max_independent_residual = 0;
    int max_pressure_iterations = 0, max_coupled_iterations = 0;
    int pressure_builds = 0, pressure_reuses = 0, energy_increases = 0;
    int pressure_solves = 0;
    Real pressure_setup_seconds = 0;
    Real energy = initial_energy, min_energy = initial_energy, max_energy = initial_energy;
    Real max_step_energy_increase = 0;
    Real integrated_viscous_dissipation = 0, max_energy_budget_residual = 0;
    GeneralPressureWorkspace pressure_workspace;
    const bool write_history = !config.history_file.empty();
    std::ofstream history;
    if (write_history && ParallelDescriptor::IOProcessor()) {
        history.open(config.history_file);
        history << std::setprecision(17) << "{\"step\":0,\"time\":0,\"energy\":" << initial_energy
                << "}\n" << std::flush;
    }
    int history_ok = !write_history || !ParallelDescriptor::IOProcessor() || bool(history);
    ParallelDescriptor::ReduceIntMin(history_ok);
    require(history_ok, "cannot write NASA unsteady history");
    const Real time_slop = 1.e-15 + 8*std::numeric_limits<Real>::epsilon() *
                           config.steps*(config.steps*options.dt);
    const auto start = amrex::second();
    for (int step = 0; step < config.steps; ++step) {
        for (int d = 0; d < 3; ++d) MultiFab::Copy(old[d], flux[d], 0, 0, 1, 0);
        const auto advance_report = advance_general_flow(state, grid, velocity_bc, pressure_bc,
                                                          options, {}, &pressure_workspace);
        if (!advance_report.converged) {
            Print() << std::setprecision(17) << "NASA unsteady failed step=" << step+1
                    << " status=" << int(advance_report.status)
                    << " pressure_status=" << int(advance_report.pressure.status)
                    << " pressure_iterations=" << advance_report.pressure.iterations
                    << " pressure_residual=" << advance_report.pressure.residual_l2
                    << " energy_rate=" << advance_report.energy.kinetic_energy_rate
                    << " dissipation=" << advance_report.energy.viscous_dissipation
                    << " multiplier=" << advance_report.energy.multiplier
                    << " div=" << advance_report.max_divergence << '\n';
            throw std::runtime_error("NASA unsteady advance failed");
        }
        require(state.step == step+1 &&
                std::abs(state.time-(step+1)*options.dt) < time_slop &&
                std::abs(state.pressure_time-(step+0.5)*options.dt) < time_slop,
                "NASA unsteady flow time or pressure half time incorrect");
        max_pressure_iterations = std::max(max_pressure_iterations, advance_report.pressure.iterations);
        max_coupled_iterations = std::max(max_coupled_iterations, advance_report.iterations);
        max_boundary_error = std::max(max_boundary_error, advance_report.max_boundary_flux_error);
        const Real pressure_residual = advance_report.pressure.residual_l2;
        const Real pressure_norm = pressure.norm0();
        require(std::isfinite(pressure_residual) && std::isfinite(pressure_norm) &&
                std::isfinite(advance_report.pressure_preconditioner_setup_seconds),
                "NASA unsteady pressure diagnostics are nonfinite");
        max_pressure_residual = std::max(max_pressure_residual, pressure_residual);
        max_pressure = std::max(max_pressure, pressure_norm);
        pressure_builds += advance_report.pressure_preconditioner_builds;
        pressure_reuses += advance_report.pressure_preconditioner_reuses;
        pressure_solves += advance_report.iterations;
        pressure_setup_seconds += advance_report.pressure_preconditioner_setup_seconds;
        max_weighted_gauge = std::max(max_weighted_gauge,
            std::abs(MultiFab::Dot(pressure,0,volume,0,1,0)/total_volume));

        // Independently rebuild the Crank–Nicolson predictor from the two
        // committed flux states and check the published pressure correction.
        momentum(new_rate);
        auto affine = pressure_bc;
        for (int d = 0; d < 3; ++d) {
            MultiFab::Copy(predictor[d], old[d], 0, 0, 1, 0);
            MultiFab::Saxpy(predictor[d], 0.5*options.dt, old_rate[d], 0, 0, 1, 0);
            MultiFab::Saxpy(predictor[d], 0.5*options.dt, new_rate[d], 0, 0, 1, 0);
            if (options.energy_constraint) {
                const Real half_impulse = 0.5*options.dt*advance_report.energy.multiplier;
                MultiFab::Saxpy(predictor[d], half_impulse, old[d], 0, 0, 1, 0);
                MultiFab::Saxpy(predictor[d], half_impulse, flux[d], 0, 0, 1, 0);
            }
            predictor[d].OverrideSync(geometry.periodicity());
            if (geometry.isPeriodic(d)) continue;
            for (int side = 0; side < 2; ++side) {
                const int side_id = 2*d+side;
                set_general_pressure_neumann_flux(predictor[d], target[d], geometry, d, side != 0,
                                                  options.dt, neumann[side_id]);
                affine.value[side_id] = &neumann[side_id];
            }
        }
        pressure.FillBoundary(geometry.periodicity());
        correct_general_pressure_flux(pressure, q, geometry, affine, read(predictor),
                                      options.dt, write(corrected));
        const Real momentum_defect = max_face_difference(corrected, flux);
        require(momentum_defect <= options.absolute_tolerance+options.relative_tolerance*initial_flux,
                "NASA unsteady independent Crank–Nicolson momentum defect is too large");
        max_momentum_defect = std::max(max_momentum_defect, momentum_defect);

        for (MFIter mfi(scratch); mfi.isValid(); ++mfi) {
            const auto out = scratch.array(mfi);
            const auto x = flux[0].const_array(mfi);
            const auto y = flux[1].const_array(mfi);
            const auto z = flux[2].const_array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                out(i,j,k) = (x(i+1,j,k)-x(i,j,k)) + (y(i,j+1,k)-y(i,j,k)) +
                             (z(i,j,k+1)-z(i,j,k));
            });
        }
        const Real integrated_residual = scratch.norm2(0)/options.dt;
        max_independent_residual = std::max(max_independent_residual, integrated_residual);
        MultiFab::Divide(scratch, volume, 0, 0, 1, 0);
        const Real divergence = scratch.norm0();
        require(divergence <= options.divergence_tolerance &&
                advance_report.pressure.status == GeneralPressureSolveResult::Status::Converged &&
                advance_report.pressure.iterations > 0, "NASA unsteady continuity or pressure solve failed");
        max_divergence = std::max(max_divergence, divergence);
        const Real previous_energy = energy;
        energy = kinetic_energy(velocity, volume, scratch);
        require(std::isfinite(energy) && energy > 0 && std::isfinite(integrated_residual),
                "NASA unsteady energy or independent residual is invalid");
        const auto& budget = advance_report.energy;
        const Real energy_slop = 128*std::numeric_limits<Real>::epsilon()*std::max(previous_energy,energy);
        require(std::abs(energy-previous_energy-options.dt*budget.kinetic_energy_rate) <= energy_slop,
                "NASA unsteady energy increment differs from reconstructed midpoint work");
        require(options.viscosity > 0 ? budget.viscous_dissipation > 0 : budget.viscous_dissipation == 0,
                "NASA unsteady viscous dissipation is inconsistent with viscosity");
        if (options.energy_constraint) {
            require(std::abs(energy-previous_energy+options.dt*budget.viscous_dissipation) <= energy_slop,
                    "NASA unsteady kinetic energy violates the prescribed viscous balance");
        }
        integrated_viscous_dissipation += options.dt*budget.viscous_dissipation;
        max_energy_budget_residual = std::max(max_energy_budget_residual,std::abs(budget.budget_residual));
        min_energy = std::min(min_energy, energy);
        max_energy = std::max(max_energy, energy);
        if (energy > previous_energy) ++energy_increases;
        max_step_energy_increase = std::max(max_step_energy_increase, energy-previous_energy);
        if (write_history && ParallelDescriptor::IOProcessor()) {
            history << "{\"step\":" << state.step << ",\"time\":" << state.time
                    << ",\"pressure_time\":" << state.pressure_time << ",\"energy\":" << energy
                    << ",\"relative_energy_drift\":" << (energy-initial_energy)/initial_energy
                    << ",\"kinetic_energy_rate\":" << budget.kinetic_energy_rate
                    << ",\"convective_power\":" << budget.convective_power
                    << ",\"viscous_power\":" << budget.viscous_power
                    << ",\"pressure_power\":" << budget.pressure_power
                    << ",\"constraint_power\":" << budget.constraint_power
                    << ",\"viscous_dissipation\":" << budget.viscous_dissipation
                    << ",\"energy_budget_residual\":" << budget.budget_residual
                    << ",\"energy_multiplier\":" << budget.multiplier
                    << ",\"divergence_linf\":" << divergence
                    << ",\"pressure_linf\":" << pressure_norm
                    << ",\"pressure_residual_l2\":" << pressure_residual
                    << ",\"integrated_flux_residual_l2\":" << integrated_residual
                    << ",\"pressure_iterations\":" << advance_report.pressure.iterations
                    << ",\"coupled_iterations\":" << advance_report.iterations
                    << ",\"pressure_preconditioner_builds\":" << advance_report.pressure_preconditioner_builds
                    << ",\"pressure_preconditioner_reuses\":" << advance_report.pressure_preconditioner_reuses
                    << ",\"pressure_preconditioner_setup_seconds\":"
                    << advance_report.pressure_preconditioner_setup_seconds << "}\n" << std::flush;
        }
        std::swap(old_rate,new_rate);
    }
    const Real seconds = amrex::second()-start;
    if (write_history && ParallelDescriptor::IOProcessor()) history.close();
    history_ok = !write_history || !ParallelDescriptor::IOProcessor() || bool(history);
    ParallelDescriptor::ReduceIntMin(history_ok);
    require(history_ok, "failed to write NASA unsteady history");
    const Real flux_change = max_face_difference(initial, flux);
    const Real velocity_change = difference(initial_velocity, velocity);
    require(max_weighted_gauge < 1.e-13 && flux_change > 1.e-10 && velocity_change > 1.e-10 &&
            max_pressure > 1.e-7 && max_coupled_iterations > 1 &&
            max_boundary_error <= options.absolute_tolerance,
            "NASA unsteady flow lacks evolution or violates the gauge or wall conditions");
    require(config.rebuild_preconditioner ?
                pressure_builds == pressure_solves && pressure_reuses == 0 :
                pressure_builds == 1 && pressure_reuses == pressure_solves-1,
            "NASA pressure preconditioner setup count differs from the expected reuse");
    Print() << std::setprecision(17) << "NASA_UNSTEADY {\"steps\":" << state.step
            << ",\"pressure_method\":\"" << method << '"'
            << ",\"advance_and_audit_seconds\":" << seconds
            << ",\"pressure_solves\":" << pressure_solves
            << ",\"pressure_preconditioner_builds\":" << pressure_builds
            << ",\"pressure_preconditioner_reuses\":" << pressure_reuses
            << ",\"pressure_preconditioner_setup_seconds\":" << pressure_setup_seconds
            << ",\"dt\":" << options.dt << ",\"viscosity\":" << options.viscosity
            << ",\"energy_constraint\":" << (options.energy_constraint ? "true" : "false")
            << ",\"integrated_viscous_dissipation\":" << integrated_viscous_dissipation
            << ",\"max_energy_budget_residual\":" << max_energy_budget_residual
            << ",\"time\":" << state.time << ",\"pressure_time\":" << state.pressure_time
            << ",\"initial_energy\":" << initial_energy << ",\"final_energy\":" << energy
            << ",\"min_energy\":" << min_energy << ",\"max_energy\":" << max_energy
            << ",\"relative_energy_drift\":" << (energy-initial_energy)/initial_energy
            << ",\"max_relative_energy_excursion\":"
            << std::max(max_energy-initial_energy,initial_energy-min_energy)/initial_energy
            << ",\"energy_increase_steps\":" << energy_increases
            << ",\"max_relative_step_energy_increase\":" << max_step_energy_increase/initial_energy
            << ",\"velocity_change_linf\":" << velocity_change
            << ",\"initial_flux_linf\":" << initial_flux << ",\"flux_change_linf\":" << flux_change
            << ",\"max_pressure_linf\":" << max_pressure << ",\"pressure_gauge\":" << max_weighted_gauge
            << ",\"max_pressure_iterations\":" << max_pressure_iterations
            << ",\"max_coupled_iterations\":" << max_coupled_iterations
            << ",\"max_pressure_residual_l2\":" << max_pressure_residual
            << ",\"max_integrated_flux_residual_l2\":" << max_independent_residual
            << ",\"max_momentum_defect\":" << max_momentum_defect
            << ",\"max_boundary_error\":" << max_boundary_error
            << ",\"max_divergence\":" << max_divergence << "}\n";
}

// Each side independently evaluates the oriented integral on its duplicated
// AMReX face representation. Adjacent owners use opposite outward normals.
Real interface_imbalance(MultiFab const& flux, int face, Real expected)
{
    ReduceOps<ReduceOpSum,ReduceOpSum> reduce;
    ReduceData<Real,Real> result(reduce);
    using Tuple = typename decltype(result)::Type;
    for (MFIter mfi(flux); mfi.isValid(); ++mfi) {
        auto box = mfi.validbox();
        const bool first = box.smallEnd(0) == face;
        const bool last = box.bigEnd(0) == face;
        if (!first && !last) continue;
        box.setRange(0,face);
        const auto f = flux.const_array(mfi);
        reduce.eval(box, result, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> Tuple {
            return {last ? f(i,j,k) : 0, first ? f(i,j,k) : 0};
        });
    }
    const auto sums = result.value();
    Real left = get<0>(sums), right = get<1>(sums);
    ParallelDescriptor::ReduceRealSum(left);
    ParallelDescriptor::ReduceRealSum(right);
    require(std::abs(left-expected) < 1.e-12 && std::abs(right-expected) < 1.e-12,
            "NASA interface flux integral differs from prescribed circulation");
    return std::abs(left-right);
}

void audit(std::string const& single, std::string const& multi,
           std::string const& single_topology, std::string const& topology,
           std::string const& pressure_recovery, bool compare_diagonal,
           UnsteadyOptions const& unsteady)
{
    const LegacyGridMapping a(single, LegacyGridFormat::Plot3DText, 1, single_topology);
    const LegacyGridMapping b(multi, LegacyGridFormat::Plot3DText, 1, topology);
    const auto n = a.cell_counts();
    require(n == b.cell_counts() && a.blocks().size() == 1 && b.blocks().size() == 3,
            "NASA single/multiple block dimensions");
    const Box domain(IntVect(0), n-IntVect(1));
    const RealBox unit({0,0,0}, {1,1,1});
    const int periods[3]{1,0,0};
    const Geometry geometry(domain, &unit, CoordSys::cartesian, periods);
    BoxList aligned;
    const int cuts[]{0, n[0]/3, 2*n[0]/3, n[0]};
    for (int part = 0; part < 3; ++part) {
        auto region = domain;
        region.setSmall(0,cuts[part]);
        region.setBig(0,cuts[part+1]-1);
        aligned.push_back(region);
    }
    BoxArray boxes(aligned);
    boxes.maxSize(16);
    const DistributionMapping dm(boxes);
    MetricData one, three;
    for (auto* metric : {&one,&three}) metric->define(boxes,dm,2);
    const auto logical = LogicalGrid::from_cartesian_geometry(geometry);
    one.build(a,logical,geometry);
    three.build(b,logical,geometry);
    const auto metric = one.validate();
    const Real nodes = difference(one.node_coordinates_nd(),three.node_coordinates_nd());
    const Real volumes = difference(one.cell_volume_cc(),three.cell_volume_cc());
    Real face_metrics = 0, shear = 0;
    for (int d = 0; d < 3; ++d) {
        face_metrics = std::max(face_metrics, difference(one.face_area_vector_fc(d),
                                                        three.face_area_vector_fc(d)));
        const auto& q = one.face_gradient_metric_fc(d);
        for (int c = 0; c < 3; ++c) {
            if (d != c) shear = std::max(shear,q.norm0(c));
        }
    }
    require(metric.passed && nodes == 0 && volumes == 0 && face_metrics == 0 && shear > 1.e-4,
            "NASA geometry equivalence and nonorthogonality");
    PressureMode pressure_one(boxes,dm), pressure_three(boxes,dm);
    check_interior_pressure(pressure_one,one,geometry);
    check_interior_pressure(pressure_three,three,geometry);
    const Real pressure_action_difference = difference(pressure_one.operator_value,
                                                       pressure_three.operator_value);
    Real pressure_mode_difference = 0;
    for (int d = 0; d < 3; ++d) {
        pressure_mode_difference = std::max(pressure_mode_difference,
            difference(pressure_one.correction[d],pressure_three.correction[d]));
    }
    require(pressure_action_difference < 1.e-12 && pressure_mode_difference < 1.e-12,
            "NASA single/multiblock interior pressure mode differs");

    if (!pressure_recovery.empty())
        audit_pressure_recovery(one, three, geometry, pressure_recovery, compare_diagonal);

    if (unsteady.steps > 0) audit_unsteady(three, geometry, pressure_recovery, unsteady);

    Flow first(boxes,dm), second(boxes,dm);
    advance(first,one,geometry);
    advance(second,three,geometry);
    const Real u = difference(first.velocity,second.velocity);
    const Real p = difference(first.pressure,second.pressure);
    Real f = 0, momentum = 0, interfaces = 0, pressure_faces = 0;
    for (int d = 0; d < 3; ++d) {
        f = std::max(f,difference(first.flux[d],second.flux[d]));
        momentum = std::max(momentum,difference(first.momentum[d],second.momentum[d]));
        pressure_faces = std::max(pressure_faces,
            difference(first.pressure_force[d],second.pressure_force[d]));
    }
    for (int cut : {cuts[1],cuts[2]})
        interfaces = std::max(interfaces,interface_imbalance(second.flux[0],cut,1.e-8*n[1]*n[2]));
    require(u < 1.e-12 && p < 1.e-12 && f < 1.e-12 && momentum < 1.e-12 &&
            pressure_faces < 1.e-12 && interfaces < 1.e-12,"NASA matched fields and interface flux");
    Print() << std::setprecision(17) << "NASA {\"nodes\":[" << n[0]+1 << ',' << n[1]+1 << ','
            << n[2]+1 << "],\"blocks\":3,\"min_jacobian\":" << metric.minimum_mapping_jacobian
            << ",\"gcl\":" << metric.maximum_gcl_relative_error << ",\"cross_metric_linf\":" << shear
            << ",\"nodes_linf\":" << nodes << ",\"volume_linf\":" << volumes
            << ",\"area_linf\":" << face_metrics << ",\"velocity_linf\":" << u
            << ",\"flux_linf\":" << f << ",\"momentum_linf\":" << momentum
            << ",\"pressure_linf\":" << p << ",\"pressure_force_linf\":" << pressure_faces
            << ",\"interface_flux\":" << 1.e-8*n[1]*n[2]
            << ",\"interface_flux_imbalance\":" << interfaces
            << ",\"pressure_solution_linf\":" << std::max(first.pressure_error,second.pressure_error)
            << ",\"pressure_residual\":" << std::max(first.pressure_residual,second.pressure_residual)
            << ",\"pressure_boundary_flux\":" << first.pressure_boundary_flux
            << ",\"interior_pressure_flux_norm\":" << pressure_one.correction_norm
            << ",\"interior_pressure_flux_error\":" << std::max(pressure_one.flux_error,pressure_three.flux_error)
            << ",\"interior_pressure_operator_error\":" << std::max(pressure_one.operator_error,pressure_three.operator_error)
            << ",\"interior_pressure_flux_block_difference\":" << pressure_mode_difference
            << ",\"interior_pressure_operator_block_difference\":" << pressure_action_difference
            << ",\"max_velocity\":" << std::max(first.max_velocity,second.max_velocity)
            << ",\"max_divergence\":" << std::max(first.divergence,second.divergence) << "}\n";
}
}

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        std::string single, multi, topology, single_topology;
        amrex::ParmParse pp;
        pp.get("single",single);
        pp.get("multi",multi);
        pp.get("single_topology",single_topology);
        pp.get("topology",topology);
        std::string pressure_recovery;
        bool compare_diagonal = false;
        pp.query("pressure_recovery",pressure_recovery);
        pp.query("compare_diagonal",compare_diagonal);
        require(!compare_diagonal || !pressure_recovery.empty(),
                "NASA baseline comparison requires pressure recovery");
        bool legacy_unsteady = false;
        pp.query("unsteady",legacy_unsteady);
        UnsteadyOptions unsteady;
        unsteady.steps = legacy_unsteady ? 3 : 0;
        pp.query("unsteady_steps",unsteady.steps);
        pp.query("unsteady_dt",unsteady.dt);
        pp.query("unsteady_viscosity",unsteady.viscosity);
        pp.query("unsteady_energy_constraint",unsteady.energy_constraint);
        pp.query("unsteady_preconditioner_rebuild",unsteady.rebuild_preconditioner);
        pp.query("unsteady_history",unsteady.history_file);
        require(unsteady.steps >= 0 && std::isfinite(unsteady.dt) && unsteady.dt > 0,
                "NASA unsteady audit requires a nonnegative step count and positive finite dt");
        require(std::isfinite(unsteady.viscosity) && unsteady.viscosity >= 0,
                "NASA unsteady audit requires nonnegative finite viscosity");
        require(unsteady.steps == 0 || !pressure_recovery.empty(),
                "NASA unsteady audit requires a pressure recovery method");
        audit(single,multi,single_topology,topology,pressure_recovery,compare_diagonal,unsteady);
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
