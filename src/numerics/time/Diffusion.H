#pragma once

#include "numerics/projection/Projection.H"

namespace avwis {

// Projected implicit midpoint stage. Only the trial is scratch space.
class Diffusion {
public:
    Diffusion(const Hierarchy&, bool on_faces);
    // Assemble F_n here without a halo. The returned acceleration has
    // valid periodic and interior halos from the final residual check.
    // A nonzero iteration count also leaves the projected flux increment
    // and its pressure in trial. A zero RHS does not write trial.
    amrex::MultiFab& rhs() { return rhs_; }
    SolveInfo solve(const FlowState&, amrex::MultiFab& acceleration, LevelFields& trial,
                    Projection&, const RunOptions& half);

private:
    const Hierarchy& mesh_;
    bool on_faces_;
    amrex::MultiFab velocity_;
    amrex::MultiFab rhs_;
    amrex::MultiFab residual_;
    amrex::MultiFab image_;
};

} // namespace avwis
