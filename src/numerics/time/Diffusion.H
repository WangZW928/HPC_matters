#pragma once

#include "numerics/projection/Projection.H"

namespace avwis {

// Projected implicit midpoint stage. Only the trial is scratch space.
class Diffusion {
public:
    explicit Diffusion(const Hierarchy&);
    SolveInfo solve(const FlowState&, amrex::MultiFab& acceleration, LevelFields& trial,
                    Projection&, const RunOptions& half);

private:
    const Hierarchy& mesh_;
    amrex::MultiFab velocity_;
    amrex::MultiFab rhs_;
    amrex::MultiFab residual_;
    amrex::MultiFab image_;
};

} // namespace avwis
