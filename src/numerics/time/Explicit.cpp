#include "numerics/time/Explicit.H"

namespace avwis {

ExplicitStepper::ExplicitStepper(const Hierarchy& mesh, const RunOptions& run)
    : mesh_(mesh), first_(run), run_(run), projection_(mesh),
      acceleration_(mesh.boxArray(0), mesh.DistributionMap(0), 3, 1)
{
    if (run.integrator == Integrator::midpoint) {
        first_.dt *= 0.5;
    }
}

SolveInfo ExplicitStepper::first_stage(FlowState& state)
{
    const auto& current = state.current();
    const auto& fields = current.level(0);
    momentum(mesh_, state, acceleration_, first_);
    auto& trial = state.edit_trial(0);
    predict(mesh_, acceleration_, fields, trial, first_.dt);
    const auto* guess = current.clock().step > 0 ? &fields.pressure : nullptr;
    return projection_.apply(trial, first_, guess);
}

SolveInfo ExplicitStepper::finish_midpoint(FlowState& state)
{
    const auto& current = state.current();
    const auto& fields = current.level(0);
    const double half = (current.clock().step + 0.5) * run_.dt;
    momentum(mesh_, state.trial(0), state.trial_velocity(0), current.boundary(), half,
             acceleration_, run_);

    // q* = q^n + dt F(q^{n+1/2}, t_{n+1/2}). The half-step flux is
    // dead after the momentum evaluation, so the trial can be overwritten.
    auto& trial = state.edit_trial(0);
    predict(mesh_, acceleration_, fields, trial, run_.dt);
    return projection_.increment(trial, run_, fields.pressure);
}

} // namespace avwis
