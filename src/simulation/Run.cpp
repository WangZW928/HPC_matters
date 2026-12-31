#include "simulation/Run.H"
#include "conditions/Initial.H"
#include "diagnostics/Step.H"
#include "numerics/time/Euler.H"
#include "execution/Collective.H"
#include "io/Fields.H"
#include <AMReX_Utility.H>
#include <iomanip>

namespace avwis {
namespace {

bool valid(Balance balance, double limit)
{
    return balance.divergence <= limit && std::abs(balance.net_flux) <= limit
           && std::isfinite(balance.mean_w);
}

void advance(const Hierarchy& mesh, FlowState& state, Euler& integrator, const RunOptions& run,
             Balance& balance, SolveInfo& solve_info)
{
    state.begin_fixed_trial(run.dt);
    try {
        solve_info = integrator.advance(state, state.edit_trial(0), run);
        if (!state.refresh_trial()) {
            throw CollectiveError("invalid projected state");
        }
        balance = measure(mesh, state.trial(0), state.trial_velocity(0));
        if (!valid(balance, run.div_tol)) {
            throw CollectiveError("mass or divergence outside tolerance");
        }
    } catch (const CollectiveError& error) {
        state.finish_trial(false);
        throw CollectiveError("rejected at step=" + std::to_string(state.current().clock().step)
                              + " " + error.what());
    }
    if (!state.finish_trial(true)) {
        throw CollectiveError("collective acceptance failed");
    }
}

} // namespace

void evolve(const Hierarchy& mesh, FlowState& state, const Inputs& in)
{
    const auto& run = in.run;
    const auto initial = measure(mesh, state.current().level(0), state.velocity(0));
    if (!valid(initial, run.div_tol)) {
        throw CollectiveError("invalid initial mass or divergence");
    }
    Euler integrator(mesh);
    while (state.current().clock().step < run.steps) {
        amrex::Gpu::streamSynchronizeAll();
        const auto start = amrex::second();
        Balance balance{};
        SolveInfo solve_info;
        advance(mesh, state, integrator, run, balance, solve_info);
#ifdef AVWIS_HDF5
        const auto step = state.current().clock().step;
        if (step == run.steps || (run.interval && step % run.interval == 0)) {
            if (!run.snapshot.empty()) {
                save_fields(mesh, state, in, run.snapshot, false);
            }
            if (!run.checkpoint.empty()) {
                save_fields(mesh, state, in, run.checkpoint, true);
            }
        }
#endif
        amrex::Gpu::streamSynchronizeAll();
        log_step(state.current(), balance, solve_info, amrex::second() - start);
    }
}

void run_simulation(const Inputs& in, std::ostream& report)
{
    const auto& run = in.run;
#ifndef AVWIS_HDF5
    if (!run.snapshot.empty() || !run.checkpoint.empty() || !run.restart.empty()) {
        throw CollectiveError("rebuild with AVWIS_HDF5 for output or restart");
    }
#endif
    Hierarchy mesh(in);
    const auto seed = [&](const Hierarchy& hierarchy, int, LevelFields& fields, Clock& clock) {
#ifdef AVWIS_HDF5
        if (!run.restart.empty()) {
            load_checkpoint(hierarchy, fields, clock, in);
            return;
        }
#else
        (void)clock;
#endif
        initialize_faces(hierarchy, fields, run);
    };
    FlowState state(mesh, in.velocity, in.pressure, 1, in.boundary, nullptr, seed);
    evolve(mesh, state, in);
    const auto& clock = state.current().clock();
    report << std::setprecision(17) << " steps=" << clock.step << " time=" << clock.time
           << " dt=" << clock.dt << " nu=" << run.viscosity << " rtol=" << run.rtol
           << " max_iter=" << run.max_iter << " div_tol=" << run.div_tol;
}

} // namespace avwis
