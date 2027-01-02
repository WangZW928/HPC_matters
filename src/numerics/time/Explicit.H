#pragma once
#include "numerics/operators/Momentum.H"
#include "numerics/time/Diffusion.H"

namespace avwis {

// Fixed time step and steady boundary data. The driver refreshes and
// validates each projected stage before reuse. Only the full step commits.
class ExplicitStepper {
public:
    ExplicitStepper(const Hierarchy&, const RunOptions&);
    int stages() const;
    SolveInfo project_stage(FlowState&, int stage);

private:
    const Hierarchy& mesh_;
    RunOptions stage_;
    const RunOptions& run_;
    Projection projection_;
    amrex::MultiFab acceleration_;
    std::optional<Diffusion> diffusion_;
};

} // namespace avwis
