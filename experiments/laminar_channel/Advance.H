#pragma once

#include "state/FlowState.H"

namespace avwis::channel {
constexpr double viscosity = 0.01;
constexpr double dt = 1.0e-4;

// Positive inward derivative, no slip at x=0, center samples at x=a,b.
AMREX_GPU_HOST_DEVICE inline double wall_gradient(double a, double b, double ua, double ub) noexcept
{
    return (b * ua / a - a * ub / b) / (b - a);
}

void momentum(const Hierarchy&, const FlowState&, amrex::MultiFab& acceleration, double forcing);
void predict(const Hierarchy&, const amrex::MultiFab& acceleration, const LevelFields&,
             LevelFields&);
} // namespace avwis::channel
