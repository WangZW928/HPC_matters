#pragma once
#include "config/RunOptions.H"
#include <AMReX_MLMG.H>
namespace avwis {

struct SolveInfo {
    amrex::Long iterations = 0;
    double relative_residual = 0;
};

// The caller supplies a compatible RHS and an initial guess no worse than zero.
SolveInfo solve(amrex::MLMG&, amrex::MultiFab&, const amrex::MultiFab&, double rhs_norm,
                const RunOptions&);

} // namespace avwis
