#include "numerics/projection/Projection.H"
#include "execution/Collective.H"

namespace avwis {

using amrex::IntVect;

namespace {

void coefficients(const Hierarchy& mesh, std::array<amrex::MultiFab, 3>& conductance,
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
}

SolveInfo Projection::apply(LevelFields& predictor, const RunOptions& options)
{
    const double dt = options.dt;
    const auto& geom = mesh_.Geom(0);
    for (auto& flux : predictor.flux) {
        flux.OverrideSync(geom.periodicity());
    }

    for (amrex::MFIter it(rhs_); it.isValid(); ++it) {
        const auto qx = predictor.flux[0].const_array(it);
        const auto qy = predictor.flux[1].const_array(it);
        const auto qz = predictor.flux[2].const_array(it);
        const auto rhs = rhs_.array(it);

        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const double flux_x = qx(i + 1, j, k) - qx(i, j, k);
            const double flux_y = qy(i, j + 1, k) - qy(i, j, k);
            const double flux_z = qz(i, j, k + 1) - qz(i, j, k);

            rhs(i, j, k) = -(flux_x + flux_y + flux_z) / dt;
        });
    }

    auto& phi = predictor.pressure;
    phi.setVal(0.0);
    if (rhs_.contains_nan() || rhs_.contains_inf()) {
        throw CollectiveError("nonfinite projection RHS");
    }
    const double scale = rhs_.norm0();
    if (scale == 0.0) {
        return {};
    }
    const auto cells = geom.Domain().numPts();
    if (!std::isfinite(scale) || std::abs(rhs_.sum(0)) > 1.0e-13 * scale * cells) {
        throw CollectiveError("incompatible projection RHS");
    }

    const auto result = solve(*solver_, phi, rhs_, scale, options);

    phi.plus(-phi.sum(0) / cells, 0, 1, 0);
    phi.FillBoundary(geom.periodicity());

    for (int d = 0; d < 3; ++d) {
        const auto step = IntVect::TheDimensionVector(d);
        auto interior = amrex::surroundingNodes(geom.Domain(), d);
        if (!geom.isPeriodic(d)) {
            interior.grow(d, -1);
        }
        auto& flux = predictor.flux[d];
        for (amrex::MFIter it(flux); it.isValid(); ++it) {
            const auto pressure = phi.const_array(it);
            const auto weight = conductance_[d].const_array(it);
            const auto q = flux.array(it);
            amrex::ParallelFor(
                it.validbox() & interior, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    const IntVect face(i, j, k);
                    q(face) -= dt * weight(face) * (pressure(face) - pressure(face - step));
                });
        }
    }
    return result;
}

} // namespace avwis
