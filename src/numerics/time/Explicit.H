#pragma once
#include "numerics/operators/Momentum.H"
#include "numerics/time/Diffusion.H"
#include <functional>

namespace avwis {

// Fixed time step and steady boundary data. The driver refreshes and
// validates each projected stage before reuse. Only the full step commits.
class ExplicitStepper {
public:
    // Add a stage force to the three low-face accelerations before halo exchange.
    // Restricted to explicit orthogonal dual volumes. All ranks supply the same law.
    using FaceForce = std::function<void(const LevelFields&, amrex::MultiFab&)>;
    ExplicitStepper(const Hierarchy&, const RunOptions&, const Boundary&, FaceForce = {});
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
    FaceForce force_;
};

} // namespace avwis
