#pragma once
#include "state/FlowState.H"

namespace avwis {

// Positive inward derivative. Samples at distances a,b are relative to the wall.
AMREX_GPU_HOST_DEVICE inline double wall_gradient(double a, double b, double ua, double ub) noexcept
{
    return (b * ua / a - a * ub / b) / (b - a);
}

// Mapped stencils require one periodic or walled node level and a complete one-cell
// velocity halo (including edges). The predictor uses integrated face fluxes.
void momentum(const Hierarchy&, const FlowState&, amrex::MultiFab&, const RunOptions&);
void momentum(const Hierarchy&, const LevelFields&, const amrex::MultiFab& velocity,
              const Boundary&, double time, amrex::MultiFab& acceleration, const RunOptions&);
// A weight below one blends the Euler update of the trial back toward the accepted flux.
void predict(const Hierarchy&, const amrex::MultiFab&, const LevelFields&, LevelFields&, double dt,
             double weight = 1.0);

} // namespace avwis
