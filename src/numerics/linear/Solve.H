#pragma once
#include "config/RunOptions.H"
#include <AMReX_MLMG.H>
#include <algorithm>
namespace avwis {

struct SolveInfo {
    amrex::Long iterations = 0;
    double relative_residual = 0;
    amrex::Long diffusion_iterations = 0;
    double diffusion_residual = 0;
    amrex::Long pressure_reuses = 0;

    void add(const SolveInfo& other)
    {
        iterations += other.iterations;
        pressure_reuses += other.pressure_reuses;
        relative_residual = std::max(relative_residual, other.relative_residual);
        diffusion_iterations += other.diffusion_iterations;
        diffusion_residual = std::max(diffusion_residual, other.diffusion_residual);
    }
};

// The caller supplies a compatible RHS and an initial guess no worse than zero.
SolveInfo solve(amrex::MLMG&, amrex::MultiFab&, const amrex::MultiFab&, double rhs_norm,
                const RunOptions&);

} // namespace avwis
