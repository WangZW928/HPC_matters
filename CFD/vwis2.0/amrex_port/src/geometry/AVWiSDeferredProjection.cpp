#include "AVWiSMappedOperators.H"

#include <AMReX_MLABecLaplacian.H>
#include <AMReX_MLMG.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

// Pressure has a free constant. Small CPU regression problems opt into a
// canonical cell order so the roundoff in that constant cannot depend on
// rank ownership, tiling or the BoxArray. Keep the scalar reduction for
// production and GPU runs. Only the regression path replicates the field.
static amrex::Real datum_sum(amrex::MultiFab const& mf)
{
#ifndef AMREX_USE_GPU
    if (amrex::system::regtest_reduction) {
        amrex::FArrayBox values(mf.boxArray().minimalBox(),1);
        mf.copyTo(values);
        long double sum = 0;
        for (amrex::Long i = 0; i < values.size(); ++i) sum += values.dataPtr()[i];
        return static_cast<amrex::Real>(sum);
    }
#endif
    amrex::Real sum = mf.sum(0,true);
    amrex::ParallelDescriptor::ReduceRealSum(sum);
    return sum;
}

void compute_metric_face_gradient_flux(amrex::MultiFab const& scalar, int direction,
    MetricData const& metric, std::uint64_t epoch, MappingOperatorConfig const& config,
    amrex::MultiFab& face_flux, MetricFluxPart part)
{
    validate_mapping_operator_config(config, metric, epoch);
    if (direction < 0 || direction >= AMREX_SPACEDIM) {
        throw std::out_of_range("AVWiS metric face direction");
    }
    auto const& face_metric = metric.face_gradient_metric_fc(direction);
    auto const& volume = metric.cell_volume_cc();
    if (scalar.nComp() != 1 || scalar.nGrow() < 1 || scalar.boxArray() != volume.boxArray() ||
        scalar.DistributionMap() != volume.DistributionMap() || face_flux.nComp() != 1 ||
        face_flux.boxArray() != face_metric.boxArray() || face_flux.DistributionMap() != face_metric.DistributionMap())
        throw std::runtime_error("AVWiS full gradient requires matching scalar/face layouts and corner halos");
    auto const h = metric.logical_grid().spacing;
    amrex::GpuArray<amrex::Real, 3> inverse_spacing{1.0/h[0], 1.0/h[1], 1.0/h[2]};
    // With zero shear, match the orthogonal stencil by ignoring geometric
    // off-diagonal roundoff.
    if (part == MetricFluxPart::Full && config.shear_epsilon == 0.0)
        part = MetricFluxPart::Diagonal;
    for (amrex::MFIter mfi(face_flux, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const p = scalar.const_array(mfi);
        auto const q = face_metric.const_array(mfi);
        auto const beta = metric.projection_beta_fc(direction).const_array(mfi);
        auto const f = face_flux.array(mfi);
        amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            f(i, j, k) = beta(i, j, k) *
                metric_face_gradient_value(p, q, i, j, k, direction, 0, inverse_spacing, part);
        });
    }
    // Device writes must complete before shared-face owners exchange values.
    amrex::Gpu::streamSynchronize();
    amrex::Array<int, 3> periods{};
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        periods[d] = metric.logical_grid().periodic[d]
            ? metric.logical_grid().cell_domain.length(d) : 0;
    }
    face_flux.OverrideSync(amrex::Periodicity(amrex::IntVect(periods)));
}

DeferredProjectionWorkspace::DeferredProjectionWorkspace(MetricData const& metric)
    : metric_owner(&metric), metric_epoch(metric.epoch())
{
    auto const& volume = metric.cell_volume_cc();
    auto const& ba = volume.boxArray();
    auto const& dm = volume.DistributionMap();
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        auto const& faces = metric.face_gradient_metric_fc(d).boxArray();
        b[d].define(faces, dm, 1, 0);
        flux[d].define(faces, dm, 1, 0);
        face_candidate[d].define(faces, dm, 1, 1);
    }
    bc.define(ba, dm, 1, 1);
    work_rhs.define(ba, dm, 1, 0);
    action.define(ba, dm, 1, 0);
    residual.define(ba, dm, 1, 0);
    physical_rhs.define(ba, dm, 1, 0);
    weighted.define(ba, dm, 1, 0);
    cell_gradient.define(ba, dm, 3, 0);
    predictor_rate.define(ba, dm, 3, 1);
    reconstructed_cell.define(ba, dm, 3, 0);
}

DeferredProjectionResult solve_deferred_metric_poisson(
    amrex::MultiFab& phi, amrex::MultiFab const& integrated_rhs,
    MetricData const& metric, std::uint64_t epoch,
    MappingOperatorConfig const& config, amrex::Geometry const& geometry)
{
    DeferredProjectionWorkspace workspace(metric);
    return solve_deferred_metric_poisson(phi, integrated_rhs, metric, epoch, config, geometry, workspace);
}

DeferredProjectionResult solve_deferred_metric_poisson(
    amrex::MultiFab& phi, amrex::MultiFab const& integrated_rhs,
    MetricData const& metric, std::uint64_t epoch,
    MappingOperatorConfig const& config, amrex::Geometry const& geometry,
    DeferredProjectionWorkspace& workspace, DeferredProjectionTrace* trace,
    DeferredProjectionAccuracy accuracy)
{
    if (trace) trace->clear();
    validate_mapping_operator_config(config, metric, epoch);
    if (workspace.metric_owner != &metric || workspace.metric_epoch != epoch ||
        workspace.work_rhs.boxArray() != metric.cell_volume_cc().boxArray() ||
        workspace.work_rhs.DistributionMap() != metric.cell_volume_cc().DistributionMap())
        throw std::runtime_error("AVWiS deferred workspace metric owner/epoch/layout mismatch");
    if (config.projection != ProjectionOperatorMode::DeferredNonorthogonal)
        throw std::runtime_error("AVWiS deferred solve requires deferred_nonorthogonal");
    auto const& volume = metric.cell_volume_cc();
    auto const& ba = volume.boxArray();
    auto const& dm = volume.DistributionMap();
    if (phi.boxArray() != ba || integrated_rhs.boxArray() != ba || phi.DistributionMap() != dm ||
        integrated_rhs.DistributionMap() != dm || phi.nComp() != 1 || integrated_rhs.nComp() != 1 || phi.nGrow() < 1 ||
        geometry.Domain() != metric.logical_grid().cell_domain)
        throw std::runtime_error("AVWiS deferred pressure layouts/domain differ");
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        if (!geometry.isPeriodic(d)) {
            throw std::runtime_error("AVWiS deferred pressure requires periodic geometry");
        }
    }

    amrex::Real rhs_sum = integrated_rhs.sum(0, true);
    amrex::Real rhs_norm = integrated_rhs.norm0(0, 0, true);
    amrex::ParallelDescriptor::ReduceRealSum(rhs_sum);
    amrex::ParallelDescriptor::ReduceRealMax(rhs_norm);
    amrex::Real const cells = static_cast<amrex::Real>(geometry.Domain().numPts());
    if (!std::isfinite(rhs_norm) || !std::isfinite(rhs_sum) ||
        std::abs(rhs_sum) > 1.0e-12 * cells * rhs_norm)
        throw std::runtime_error("AVWiS deferred pressure incompatible integrated RHS; no mean repair");

    // MLMG consumes the diagonal integrated operator. The coefficient has
    // an extra h factor because MLMG applies both logical derivatives.
    auto& diagonal_coefficients = workspace.b;
    auto& gradient_flux = workspace.flux;
    amrex::Array<amrex::MultiFab const*, AMREX_SPACEDIM> coefficient_view{}, flux_view{};
    auto const h = metric.logical_grid().spacing;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        auto const& qfield = metric.face_gradient_metric_fc(d);
        amrex::Real const spacing = h[d];
        for (amrex::MFIter mfi(diagonal_coefficients[d], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const out = diagonal_coefficients[d].array(mfi);
            auto const q = qfield.const_array(mfi);
            auto const beta = metric.projection_beta_fc(d).const_array(mfi);
            amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                out(i, j, k) = beta(i, j, k) * q(i, j, k, d) * spacing;
            });
        }
        diagonal_coefficients[d].OverrideSync(geometry.periodicity());
        coefficient_view[d] = &diagonal_coefficients[d];
        flux_view[d] = &gradient_flux[d];
    }
    auto& boundary_values = workspace.bc;
    auto& diagonal_rhs = workspace.work_rhs;
    auto& cross_action = workspace.action;
    auto& residual = workspace.residual;
    auto& physical_rhs = workspace.physical_rhs;
    auto& volume_weighted_phi = workspace.weighted;
    // Each call rebuilds its coefficients and RHS, and starts with zero Phi.
    // Scratch from a failed call can be reused as storage on the next attempt.
    boundary_values.setVal(0.0);
    phi.setVal(0.0);
    amrex::Array<amrex::LinOpBCType, 3> periodic{amrex::LinOpBCType::Periodic,
        amrex::LinOpBCType::Periodic, amrex::LinOpBCType::Periodic};
    amrex::MLABecLaplacian op({geometry}, {ba}, {dm});
    op.setMaxOrder(2);
    op.setDomainBC(periodic, periodic);
    op.setScalars(0.0, 1.0);
    op.setACoeffs(0, 0.0);
    op.setBCoeffs(0, coefficient_view);
    op.setLevelBC(0, &boundary_values);
    amrex::MLMG mlmg(op);
    // Keep the existing dual-state affine setting. For stretched M2
    // cells bound the widths with the extrema of the map derivative.
    bool const stretched = config.analytic_parameters.stretch != amrex::Array<amrex::Real,3>{0,0,0};
    if (config.mapping_type == "analytic_shear" && config.shear_epsilon != 0 &&
        ((config.state_contract == "experimental_dual_state" && !stretched) ||
         (config.pressure_contract == "incremental_pressure" && stretched))) {
        amrex::Real lo = std::numeric_limits<amrex::Real>::max(), hi = 0;
        for (int d = 0; d < 3; ++d) {
            auto const width = h[d]*config.analytic_parameters.scale[d];
            auto const stretch = std::abs(config.analytic_parameters.stretch[d]);
            lo = std::min(lo, width*(1-stretch));
            hi = std::max(hi, width*(1+stretch));
        }
        if (hi >= 4*lo) {
            mlmg.setPreSmooth(8);
            mlmg.setPostSmooth(8);
        }
    }
    mlmg.setMaxIter(1600);
    mlmg.setMaxFmgIter(0);
    mlmg.setVerbose(0);
    mlmg.setBottomVerbose(0);
    op.setEnforceSingularSolvable(false);
    // Shallow hierarchies such as 64x64x4 need substantial bottom smoothing.
    // This avoids Krylov amplification of the singular mode near roundoff.
    // The iteration budget accommodates slow convergence at the same tolerances.
    mlmg.setBottomSolver(amrex::MLMG::BottomSolver::smoother);
    mlmg.setBottomSmooth(256);
    mlmg.setThrowException(true);
    amrex::MultiFab::Copy(physical_rhs, integrated_rhs, 0, 0, 1, 0);
    amrex::MultiFab::Divide(physical_rhs, volume, 0, 0, 1, 0);
    amrex::Real physical_scale = physical_rhs.norm0(0, 0, true);
    amrex::ParallelDescriptor::ReduceRealMax(physical_scale);
    amrex::Real const volume_sum = datum_sum(volume);
    DeferredProjectionResult result;
    if (physical_scale == 0.0) return result;
    // Startup replay uses the original RHS and tighter tolerances.
    auto const full_tolerance = accuracy == DeferredProjectionAccuracy::Startup ? 5e-13 : 1e-11;
    auto const inner_tolerance = accuracy == DeferredProjectionAccuracy::Startup ? 5e-14 : 1e-12;
    for (int iteration = 1; iteration <= config.deferred_max_iterations; ++iteration) {
        phi.FillBoundary(geometry.periodicity());
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            compute_metric_face_gradient_flux(
                phi, d, metric, epoch, config, gradient_flux[d], MetricFluxPart::Cross);
        }
        // A_diag=-V*L_diag; A_diag phi = integrated_rhs + V*L_cross(phi_old).
        if (config.state_contract == "face_authoritative") {
            compute_metric_net_flux(flux_view, metric, epoch, config, cross_action);
        } else {
            compute_metric_divergence(flux_view, metric, epoch, config, cross_action);
            amrex::MultiFab::Multiply(cross_action, volume, 0, 0, 1, 0);
        }
        amrex::MultiFab::Copy(diagonal_rhs, integrated_rhs, 0, 0, 1, 0);
        amrex::MultiFab::Add(diagonal_rhs, cross_action, 0, 0, 1, 0);
        // Solve the frozen-cross equation one decade tighter than the
        // full-operator gate. The full residual is evaluated after updating Phi.
        try {
            mlmg.solve({&phi}, {&diagonal_rhs}, inner_tolerance, 0.0);
        } catch (std::exception const& error) {
            std::ostringstream failure;
            failure << "AVWiS deferred inner solve failed: mapping=" << metric.mapping_id()
                << " epoch=" << epoch << " epsilon=" << config.shear_epsilon
                << " outer=" << iteration << " inner=" << mlmg.getNumIters()
                << " initial_residual=" << mlmg.getInitResidual()
                << " final_residual=" << mlmg.getFinalResidual()
                << " cause=" << error.what();
            auto const& history = mlmg.getResidualHistory();
            if (history.size() >= 600)
                failure << " residual_400=" << history[399] << " residual_600=" << history[599];
            throw std::runtime_error(failure.str());
        }
        // Fix the periodic datum and refresh corner ghosts before the full
        // stencil reads the new Phi. The residual here is in physical units.
        result.inner_iterations += mlmg.getNumIters();
        amrex::MultiFab::Copy(volume_weighted_phi, phi, 0, 0, 1, 0);
        amrex::MultiFab::Multiply(volume_weighted_phi, volume, 0, 0, 1, 0);
        amrex::Real const weighted_phi_sum = datum_sum(volume_weighted_phi);
        phi.plus(-weighted_phi_sum / volume_sum, 0, 1, 0);
        phi.FillBoundary(geometry.periodicity());
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            compute_metric_face_gradient_flux(phi, d, metric, epoch, config, gradient_flux[d]);
        }
        compute_metric_divergence(flux_view, metric, epoch, config, residual);
        amrex::MultiFab::Add(residual, physical_rhs, 0, 0, 1, 0);
        result.iterations = iteration;
        result.full_max_residual = residual.norm0(0, 0, true);
        amrex::ParallelDescriptor::ReduceRealMax(result.full_max_residual);
        result.full_relative_residual = result.full_max_residual / physical_scale;
        if (trace) {
            trace->push_back({iteration, mlmg.getNumIters(), mlmg.getInitResidual(),
                mlmg.getFinalResidual(), weighted_phi_sum / volume_sum,
                result.full_max_residual, result.full_relative_residual});
        }
        if (std::isfinite(result.full_relative_residual) && result.full_relative_residual <= full_tolerance) {
            return result;
        }
    }
    std::ostringstream failure;
    failure << "AVWiS deferred pressure exhausted max_iterations=" << config.deferred_max_iterations
            << " mapping=" << metric.mapping_id() << " epoch=" << epoch
            << " epsilon=" << config.shear_epsilon
            << " full_relative_residual=" << result.full_relative_residual
            << " full_max_residual=" << result.full_max_residual;
    throw std::runtime_error(failure.str());
}
