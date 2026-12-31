#include "numerics/projection/Projection.H"
#include "execution/Collective.H"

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

void assemble_rhs(const FaceFields& fluxes, amrex::MultiFab& rhs_field, double dt)
{
    // MLMG applies -DG. Use the net outward volume flux, without dividing by cell volume.
    for (amrex::MFIter it(rhs_field); it.isValid(); ++it) {
        const auto qx = fluxes[0].const_array(it);
        const auto qy = fluxes[1].const_array(it);
        const auto qz = fluxes[2].const_array(it);
        const auto rhs = rhs_field.array(it);

        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const double flux_x = qx(i + 1, j, k) - qx(i, j, k);
            const double flux_y = qy(i, j + 1, k) - qy(i, j, k);
            const double flux_z = qz(i, j, k + 1) - qz(i, j, k);

            rhs(i, j, k) = -(flux_x + flux_y + flux_z) / dt;
        });
    }
}

double check_compatibility(const amrex::MultiFab& rhs, amrex::Long cells)
{
    // Periodic and Neumann faces leave a constant nullspace. Bound the global
    // mean imbalance relative to the maximum absolute cell RHS.
    constexpr double compatibility_tol = 1.0e-13;
    if (rhs.contains_nan() || rhs.contains_inf()) {
        throw CollectiveError("nonfinite projection RHS");
    }
    const double rhs_norm = rhs.norm0();
    if (rhs_norm == 0.0) {
        return 0.0;
    }
    if (!std::isfinite(rhs_norm) || std::abs(rhs.sum(0)) > compatibility_tol * rhs_norm * cells) {
        throw CollectiveError("incompatible projection RHS");
    }
    return rhs_norm;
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
}

SolveInfo Projection::apply(LevelFields& predictor, const RunOptions& options)
{
    const double dt = options.dt;
    const auto& geom = mesh_.Geom(0);
    const auto cells = geom.Domain().numPts();
    auto& pressure = predictor.pressure;

    synchronize_fluxes(predictor.flux, geom);
    assemble_rhs(predictor.flux, rhs_, dt);

    pressure.setVal(0.0);
    const double rhs_norm = check_compatibility(rhs_, cells);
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
