#include "numerics/projection/Projection.H"
#include "execution/Collective.H"
#include <AMReX_Reduce.H>
#include <limits>

namespace avwis {

using amrex::IntVect;

namespace {

using FaceFields = std::array<amrex::MultiFab, 3>;

void coefficients(const Hierarchy& mesh, FaceFields& conductance,
                  amrex::Array<amrex::LinOpBCType, 3>& bc, amrex::Array<amrex::MultiFab, 3>& beta)
{
    const auto& geom = mesh.Geom(0);
    for (int d = 0; d < 3; ++d) {
        const bool periodic = geom.isPeriodic(d);
        bc[d] = periodic ? amrex::LinOpBCType::Periodic : amrex::LinOpBCType::Neumann;
        const auto step = IntVect::TheDimensionVector(d);
        const auto n = geom.Domain().length(d);
        const auto layout = amrex::convert(mesh.boxArray(0), step);

        beta[d].define(layout, mesh.DistributionMap(0), 1, 0);
        auto& faces = conductance[d];
        faces.define(layout, mesh.DistributionMap(0), 1, 0);
        const double dx = geom.CellSize(d);
        for (amrex::MFIter it(faces); it.isValid(); ++it) {
            const auto metrics = mesh.metrics(0).view(it);
            const auto weight = faces.array(it);
            const auto coefficient = beta[d].array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect face(i, j, k);
                auto lo = face - step;
                auto hi = face;
                if (face[d] == 0) {
                    lo[d] = periodic ? n - 1 : 0;
                }
                if (face[d] == n) {
                    hi[d] = periodic ? 0 : n - 1;
                }

                const auto area = metrics.area(d, face);
                weight(face) = 2.0 * area[d] / (metrics.width(d, lo) + metrics.width(d, hi));

                // MLMG differentiates in logical coordinates twice. Solve
                // for the integrated flux difference, without a volume factor.
                coefficient(face) = dx * dx * weight(face);
            });
        }
    }
}

void synchronize_fluxes(FaceFields& fluxes, const amrex::Geometry& geom)
{
    for (auto& flux : fluxes) {
        flux.OverrideSync(geom.periodicity());
    }
}

std::pair<double, double> assemble_rhs(const FaceFields& fluxes, amrex::MultiFab& rhs_field,
                                       double dt, const MaxAndSums& reduction)
{
    amrex::ReduceOps<amrex::ReduceOpMax, amrex::ReduceOpSum> ops;
    amrex::ReduceData<double, CompensatedSum> data(ops);
    using Result = decltype(data)::Type;

    // MLMG applies -DG. Use the net outward volume flux, without dividing by cell volume.
    for (amrex::MFIter it(rhs_field); it.isValid(); ++it) {
        const auto qx = fluxes[0].const_array(it);
        const auto qy = fluxes[1].const_array(it);
        const auto qz = fluxes[2].const_array(it);
        const auto rhs = rhs_field.array(it);

        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const double flux_x = qx(i + 1, j, k) - qx(i, j, k);
            const double flux_y = qy(i, j + 1, k) - qy(i, j, k);
            const double flux_z = qz(i, j, k + 1) - qz(i, j, k);

            const double value = -(flux_x + flux_y + flux_z) / dt;
            rhs(i, j, k) = value;
            // Map both NaN and infinity to a maximum that cannot be lost by max().
            const bool valid = amrex::Math::isfinite(value);
            const double norm = valid ? std::abs(value) : std::numeric_limits<double>::infinity();
            // Construct both parts on device. NVCC 11.8 can leave the tuple's
            // correction uninitialized on implicit conversion from double.
            return {norm, CompensatedSum(valid ? value : 0.0)};
        });
    }
    const auto local = data.value(ops);
    const auto result = reduction.reduce(amrex::get<0>(local), amrex::get<1>(local), 0.0);
    return {result[0], result[1]};
}

void check_compatibility(double rhs_norm, double sum, amrex::Long cells)
{
    // Allow roundoff in the global sum on the square-root scale. A coherent
    // imbalance grows linearly with the number of cells and must be rejected.
    constexpr double compatibility_tol = 1.0e-13;
    if (!std::isfinite(rhs_norm) || !std::isfinite(sum)) {
        throw CollectiveError("nonfinite projection RHS");
    }
    if (std::abs(sum) > compatibility_tol * std::sqrt(double(cells)) * rhs_norm) {
        throw CollectiveError("incompatible projection RHS");
    }
}

void remove_mean_pressure(amrex::MultiFab& pressure, amrex::Long cells)
{
    pressure.plus(-pressure.sum(0) / cells, 0, 1, 0);
}

void correct_fluxes(FaceFields& fluxes, const amrex::MultiFab& phi, const FaceFields& conductance,
                    const amrex::Geometry& geom, double dt)
{
    for (int d = 0; d < 3; ++d) {
        const auto step = IntVect::TheDimensionVector(d);
        auto interior = amrex::surroundingNodes(geom.Domain(), d);
        if (!geom.isPeriodic(d)) {
            // Preserve the prescribed normal flux at both physical boundaries.
            interior.grow(d, -1);
        }
        auto& flux = fluxes[d];
        for (amrex::MFIter it(flux); it.isValid(); ++it) {
            const auto pressure = phi.const_array(it);
            const auto weight = conductance[d].const_array(it);
            const auto q = flux.array(it);
            amrex::ParallelFor(
                it.validbox() & interior, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    const IntVect face(i, j, k);
                    q(face) -= dt * weight(face) * (pressure(face) - pressure(face - step));
                });
        }
    }
}

} // namespace

Projection::Projection(const Hierarchy& mesh)
    : mesh_(mesh), op_({mesh.Geom(0)}, {mesh.boxArray(0)}, {mesh.DistributionMap(0)}),
      rhs_(mesh.boxArray(0), mesh.DistributionMap(0), 1, 0)
{
    amrex::Array<amrex::LinOpBCType, 3> bc;
    amrex::Array<amrex::MultiFab, 3> beta;
    coefficients(mesh, conductance_, bc, beta);

    op_.setDomainBC(bc, bc);
    op_.setLevelBC(0, nullptr);
    op_.setScalars(0.0, 1.0);
    op_.setBCoeffs(0, amrex::GetArrOfConstPtrs(beta));

    solver_ = std::make_unique<amrex::MLMG>(op_);
    solver_->setVerbose(0);
    solver_->setBottomVerbose(0);
    solver_->setThrowException(true);
    // The stretched-grid sweep in experiments/channel_projection diverged
    // with two sweeps per side of the V-cycle at aspect ratios above ten.
    // Mesh quality is already reduced across all ranks during construction.
    if (mesh.metrics(0).quality().max_aspect >= 10.0) {
        solver_->setPreSmooth(12);
        solver_->setPostSmooth(12);
    }
}

SolveInfo Projection::apply(LevelFields& predictor, const RunOptions& options)
{
    const double dt = options.dt;
    const auto& geom = mesh_.Geom(0);
    const auto cells = geom.Domain().numPts();
    auto& pressure = predictor.pressure;

    synchronize_fluxes(predictor.flux, geom);
    const auto [rhs_norm, sum] = assemble_rhs(predictor.flux, rhs_, dt, reduction_);

    pressure.setVal(0.0);
    check_compatibility(rhs_norm, sum, cells);
    if (rhs_norm == 0.0) {
        return {};
    }

    const auto result = solve(*solver_, pressure, rhs_, rhs_norm, options);

    remove_mean_pressure(pressure, cells);
    pressure.FillBoundary(geom.periodicity());
    correct_fluxes(predictor.flux, pressure, conductance_, geom, dt);

    return result;
}

} // namespace avwis
