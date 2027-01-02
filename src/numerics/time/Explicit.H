#pragma once
#include "numerics/operators/Momentum.H"
#include "numerics/time/Diffusion.H"

namespace avwis {

// Fixed time step and steady boundary data. The driver refreshes and
// validates each projected stage before reuse. Only the full step commits.
class ExplicitStepper {
public:
    ExplicitStepper(const Hierarchy&, const RunOptions&, const Boundary&);
    int stages() const;
    SolveInfo project_stage(FlowState&, int stage);

private:
    void assemble(const LevelFields&, const amrex::MultiFab&, const Boundary&, double,
                  amrex::MultiFab&);
    void predict_stage(const LevelFields&, LevelFields&, const Boundary&, double dt,
                       double weight = 1.0);
    const Hierarchy& mesh_;
    RunOptions stage_;
    const RunOptions& run_;
    Projection projection_;
    amrex::MultiFab acceleration_;
    RunOptions transport_;
    amrex::MultiFab center_;
    std::optional<Diffusion> diffusion_;
};

} // namespace avwis
