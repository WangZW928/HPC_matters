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
// A null base gives the homogeneous increment operator with zero transport.
void momentum(const Hierarchy&, const LevelFields*, const amrex::MultiFab& velocity,
              const Boundary&, double time, amrex::MultiFab& acceleration, const RunOptions&);
inline void momentum(const Hierarchy& mesh, const LevelFields& fields,
                     const amrex::MultiFab& velocity, const Boundary& boundary, double time,
                     amrex::MultiFab& acceleration, const RunOptions& run)
{
    momentum(mesh, &fields, velocity, boundary, time, acceleration, run);
}

// Pack the acceleration on each low face in component d of its high cell.
// The optional center term contains transport and forcing only. The supplied
// flux has synchronized duplicates and one layer of same-level/periodic ghosts.
void face_momentum(const Hierarchy&, const LevelFields&, const Boundary&, double viscosity,
                   const amrex::MultiFab* center, amrex::MultiFab& result);

void predict_faces(const Hierarchy&, const amrex::MultiFab&, const LevelFields*, LevelFields&,
                   double dt, double weight = 1.0);

// A weight below one blends the Euler update of the trial back toward the accepted flux.
void predict(const Hierarchy&, const amrex::MultiFab&, const LevelFields*, LevelFields&, double dt,
             double weight = 1.0);

inline void predict(const Hierarchy& mesh, const amrex::MultiFab& acceleration,
                    const LevelFields& current, LevelFields& next, double dt, double weight = 1.0)
{
    predict(mesh, acceleration, &current, next, dt, weight);
}

} // namespace avwis
