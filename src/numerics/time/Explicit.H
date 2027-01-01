#pragma once
#include "numerics/operators/Momentum.H"
#include "numerics/projection/Projection.H"

namespace avwis {

// Fixed time step and steady boundary data. The driver refreshes and
// validates each projected stage before reuse. Only the full step commits.
class ExplicitStepper {
public:
    ExplicitStepper(const Hierarchy&, const RunOptions&);
    SolveInfo first_stage(FlowState&);
    SolveInfo finish_midpoint(FlowState&);

private:
    const Hierarchy& mesh_;
    RunOptions first_;
    const RunOptions& run_;
    Projection projection_;
    amrex::MultiFab acceleration_;
};

} // namespace avwis
