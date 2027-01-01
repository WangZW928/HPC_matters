#include "numerics/time/Euler.H"

namespace avwis {

Euler::Euler(const Hierarchy& mesh)
    : mesh_(mesh), projection_(mesh), acceleration_(mesh.boxArray(0), mesh.DistributionMap(0), 3, 1)
{}

SolveInfo Euler::advance(const FlowState& state, LevelFields& trial, const RunOptions& run)
{
    momentum(mesh_, state, acceleration_, run);
    predict(mesh_, acceleration_, state.current().level(0), trial, run.dt);
    const auto& current = state.current();
    const auto* guess = current.clock().step > 0 ? &current.level(0).pressure : nullptr;
    return projection_.apply(trial, run, guess);
}

} // namespace avwis
