#include "numerics/linear/Solve.H"
#include "execution/Collective.H"

namespace avwis {

SolveInfo solve(amrex::MLMG& solver, amrex::MultiFab& phi, const amrex::MultiFab& rhs,
                double rhs_norm, const RunOptions& options)
{
    solver.setMaxIter(options.max_iter);
    try {
        solver.solve({&phi}, {&rhs}, options.rtol, 0.0);
    } catch (const amrex::MLMG::error& e) {
        // MLMG tests the globally reduced residual on all ranks.
        throw CollectiveError(e.what());
    }
    const double residual = solver.getFinalResidual() / rhs_norm;
    if (!(residual >= 0 && residual <= options.rtol)) {
        throw CollectiveError("MLMG residual outside tolerance");
    }
    return {solver.getNumIters(), residual};
}

} // namespace avwis
