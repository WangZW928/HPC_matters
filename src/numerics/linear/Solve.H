#pragma once
#include "config/RunOptions.H"
#include <AMReX_MLMG.H>
namespace avwis {

struct SolveInfo {
    int iterations = 0;
    double relative_residual = 0;
};

// Zero initial guess. The caller checks compatibility before invoking MLMG.
SolveInfo solve(amrex::MLMG&, amrex::MultiFab&, const amrex::MultiFab&, double rhs_norm,
                const RunOptions&);

} // namespace avwis
