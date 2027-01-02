#pragma once

#include "numerics/projection/Projection.H"

namespace avwis {

// Projected implicit midpoint stage. Only the trial is scratch space.
// The zero-flux field suppresses convection in the linearized momentum operator.
class Diffusion {
public:
    explicit Diffusion(const Hierarchy&);
    SolveInfo solve(amrex::MultiFab& acceleration, LevelFields& trial, Projection&,
                    const RunOptions& half, Boundary boundary);

private:
    const Hierarchy& mesh_;
    LevelFields zero_;
    amrex::MultiFab velocity_;
    amrex::MultiFab rhs_;
    amrex::MultiFab residual_;
    amrex::MultiFab image_;
};

} // namespace avwis
