#include "numerics/linear/Solve.H"
#include "execution/Collective.H"

namespace avwis {

SolveInfo solve(amrex::MLMG& solver, amrex::MultiFab& phi, const amrex::MultiFab& rhs,
                double rhs_norm, const RunOptions& options)
{
    solver.setMaxIter(options.max_iter);
#ifdef AMREX_USE_GPU
    // Order the V-cycle kernels on one stream. Keep the scopes here so
    // MLMG failure restores both flags before a trial can be retried.
    amrex::Gpu::SingleStreamRegion single_stream;
    amrex::Gpu::NoSyncRegion defer_sync;
#endif
    // A successful BiCGStab fallback changes MLMG's bottom solver. Keep
    // that choice local to this solve, including when rejecting a trial.
    const auto bottom = solver.getBottomSolver();
    try {
        solver.solve({&phi}, {&rhs}, options.rtol, 0.0);
        amrex::Gpu::streamSynchronize();
    } catch (const amrex::MLMG::error& e) {
        amrex::Gpu::streamSynchronize();
        solver.setBottomSolver(bottom);
        // MLMG tests the globally reduced residual on all ranks.
        throw CollectiveError(e.what());
    }
    solver.setBottomSolver(bottom);
    const double residual = solver.getFinalResidual() / rhs_norm;
    if (!(residual >= 0 && residual <= options.rtol)) {
        throw CollectiveError("MLMG residual outside tolerance");
    }
    return {solver.getNumIters(), residual};
}

} // namespace avwis
