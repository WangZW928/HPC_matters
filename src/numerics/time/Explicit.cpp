#include "numerics/time/Explicit.H"
#include "execution/Collective.H"

namespace avwis {
namespace {

const Hierarchy& step_mesh(const Hierarchy& mesh)
{
    if (mesh.metrics(0).skew() && !mesh.metrics(0).has_nodes()) {
        throw CollectiveError("momentum requires an orthogonal grid");
    }
    return mesh;
}

} // namespace

ExplicitStepper::ExplicitStepper(const Hierarchy& mesh, const RunOptions& run)
    : mesh_(step_mesh(mesh)), stage_(run), run_(run), projection_(mesh),
      acceleration_(mesh.boxArray(0), mesh.DistributionMap(0), 3, 1)
{}

int ExplicitStepper::stages() const
{
    if (run_.integrator == Integrator::rk3) {
        return 3;
    }
    return run_.integrator == Integrator::midpoint ? 2 : 1;
}

SolveInfo ExplicitStepper::project_stage(FlowState& state, int stage)
{
    const auto& current = state.current();
    const auto& fields = current.level(0);
    const auto* guess = current.clock().step > 0 ? &fields.pressure : nullptr;
    if (stage == 0) {
        stage_.dt = run_.integrator == Integrator::midpoint ? 0.5 * run_.dt : run_.dt;
        momentum(mesh_, state, acceleration_, run_);
        auto& trial = state.edit_trial(0);
        predict(mesh_, acceleration_, fields, trial, stage_.dt);
        return projection_.apply(trial, stage_, guess);
    }

    // SSPRK(3,3) evaluates F at t, t+dt and t+dt/2. Its second stage is
    // 3/4 q^n + 1/4 (q1 + dt F1), its third 1/3 q^n + 2/3 (q2 + dt F2).
    // Midpoint goes directly from the half stage to q^n + dt F_half.
    const bool end_time = stage == 1 && run_.integrator == Integrator::rk3;
    const double time = (current.clock().step + (end_time ? 1.0 : 0.5)) * run_.dt;
    momentum(mesh_, state.trial(0), state.trial_velocity(0), current.boundary(), time,
             acceleration_, run_);
    auto& trial = state.edit_trial(0);
    const double weight =
        run_.integrator == Integrator::midpoint ? 1.0 : (end_time ? 0.25 : 2.0 / 3.0);
    predict(mesh_, acceleration_, fields, trial, run_.dt, weight);
    // The projected stage entering the blend is solenoidal. Scale the
    // pressure gradient by the same weight as the new acceleration.
    stage_.dt = weight * run_.dt;
    if (end_time) {
        return projection_.apply(trial, stage_, guess);
    }
    return projection_.increment(trial, stage_, fields.pressure);
}

} // namespace avwis
