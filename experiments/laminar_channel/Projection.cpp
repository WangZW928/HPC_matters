#include "Projection.H"
#include "execution/Collective.H"

namespace avwis::channel {
using namespace amrex;

namespace {
void coefficients(const Hierarchy& mesh, std::array<MultiFab, 3>& conductance,
                  Array<LinOpBCType, 3>& bc, Array<MultiFab, 3>& coeff)
{
    const auto& geom = mesh.Geom(0);
    for (int d = 0; d < 3; ++d) {
        const bool periodic = geom.isPeriodic(d);
        bc[d] = periodic ? LinOpBCType::Periodic : LinOpBCType::Neumann;
        const auto e = IntVect::TheDimensionVector(d);
        const auto n = geom.Domain().length(d);
        const auto layout = convert(mesh.boxArray(0), e);
        coeff[d].define(layout, mesh.DistributionMap(0), 1, 0);
        auto& g = conductance[d];
        g.define(layout, mesh.DistributionMap(0), 1, 0);
        const double dx = geom.CellSize(d);
        for (MFIter it(g); it.isValid(); ++it) {
            const auto m = mesh.metrics(0).view(it);
            const auto c = g.array(it), b = coeff[d].array(it);
            ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect p(i, j, k);
                auto lo = p - e, hi = p;
                if (p[d] == 0)
                    lo[d] = periodic ? n - 1 : 0;
                if (p[d] == n)
                    hi[d] = periodic ? 0 : n - 1;
                const auto area = m.area(d, p);
                c(p) = 2.0 * area[d] / (m.width(d, lo) + m.width(d, hi));
                // MLMG differentiates in logical coordinates twice. Solve
                // for the integrated flux difference, without a volume factor.
                b(p) = dx * dx * c(p);
            });
        }
    }
}
} // namespace

Projection::Projection(const Hierarchy& mesh)
    : mesh_(mesh), op_({mesh.Geom(0)}, {mesh.boxArray(0)}, {mesh.DistributionMap(0)}),
      rhs_(mesh.boxArray(0), mesh.DistributionMap(0), 1, 0)
{
    Array<LinOpBCType, 3> bc;
    Array<MultiFab, 3> coeff;
    coefficients(mesh, conductance_, bc, coeff);
    op_.setDomainBC(bc, bc);
    op_.setLevelBC(0, nullptr);
    op_.setScalars(0.0, 1.0);
    op_.setBCoeffs(0, GetArrOfConstPtrs(coeff));
    solver_ = std::make_unique<MLMG>(op_);
    solver_->setVerbose(0);
    solver_->setBottomVerbose(0);
    solver_->setThrowException(true);
}

int Projection::apply(LevelFields& f, double dt)
{
    const auto& geom = mesh_.Geom(0);
    for (auto& q : f.flux)
        q.OverrideSync(geom.periodicity());
    for (MFIter it(rhs_); it.isValid(); ++it) {
        const auto r = rhs_.array(it);
        const auto x = f.flux[0].const_array(it), y = f.flux[1].const_array(it),
                   z = f.flux[2].const_array(it);
        ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            r(i, j, k) = -((x(i + 1, j, k) - x(i, j, k)) + (y(i, j + 1, k) - y(i, j, k))
                           + (z(i, j, k + 1) - z(i, j, k)))
                         / dt;
        });
    }
    auto& phi = f.pressure;
    relative_residual_ = 0.0;
    phi.setVal(0.0);
    const double scale = rhs_.norm0();
    if (scale == 0.0)
        return 0;
    const auto cells = geom.Domain().numPts();
    if (!std::isfinite(scale) || std::abs(rhs_.sum(0)) > 1.e-13 * scale * cells)
        throw CollectiveError("incompatible projection RHS");
    solver_->solve({&phi}, {&rhs_}, 1.e-12, 0.0);
    relative_residual_ = solver_->getFinalResidual() / scale;
    phi.plus(-phi.sum(0) / cells, 0, 1, 0);
    phi.FillBoundary(geom.periodicity());
    for (int d = 0; d < 3; ++d) {
        const auto e = IntVect::TheDimensionVector(d);
        auto interior = surroundingNodes(geom.Domain(), d);
        if (!geom.isPeriodic(d))
            interior.grow(d, -1);
        auto& flux = f.flux[d];
        for (MFIter it(flux); it.isValid(); ++it) {
            const auto p = phi.const_array(it), g = conductance_[d].const_array(it);
            const auto q = flux.array(it);
            ParallelFor(
                it.validbox() & interior, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    const IntVect face(i, j, k);
                    q(face) -= dt * g(face) * (p(face) - p(face - e));
                });
        }
    }
    return solver_->getNumIters();
}
} // namespace avwis::channel
