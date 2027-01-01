#include "simulation/Run.H"
#include "conditions/Initial.H"
#include "diagnostics/Step.H"
#include "numerics/time/Explicit.H"
#include "execution/Collective.H"
#include "io/Fields.H"
#include <AMReX_Utility.H>
#include <algorithm>
#include <iomanip>

namespace avwis {

// A restart supplies the first accepted clock. From then on only a collective
// finish_trial can change the step, so the fixed schedule needs one agreement.
class FixedSteps {
public:
    FixedSteps(FlowState& state, const RunOptions& run)
        : state_(state), dt_(run.dt), stop_(run.steps)
    {
        const auto& now = state_.current().clock();
        const bool midpoint = run.integrator == Integrator::midpoint;
        double args[]{dt_,
                      double(stop_),
                      double(now.step),
                      double(run.log_interval),
                      double(run.interval),
                      double(midpoint)};
        amrex::ParallelDescriptor::Bcast(args, 6, amrex::ParallelDescriptor::IOProcessorNumber());
        int bad = !(dt_ > 0.0 && std::isfinite(stop_ * dt_) && now.step >= 0 && now.step <= stop_
                    && now.time == now.step * dt_ && (now.step == 0 || now.dt == dt_)
                    && run.log_interval > 0 && args[0] == dt_ && args[1] == stop_
                    && args[2] == now.step && args[3] == run.log_interval && args[4] == run.interval
                    && args[5] == midpoint && (!midpoint || (!state_.profile_ && 0.5 * dt_ > 0.0)));
        amrex::ParallelDescriptor::ReduceIntMax(bad);
        if (bad) {
            throw CollectiveError("invalid or inconsistent fixed schedule");
        }
    }

    bool done() const { return state_.current().clock().step == stop_; }

    void begin_fixed_trial() const
    {
        const auto& now = state_.current().clock();
        const double next = (now.step + 1.0) * dt_;
        const double half = (now.step + 0.5) * dt_;
        if (!(now.time == now.step * dt_ && now.time < half && half < next)) {
            throw CollectiveError("invalid or inconsistent trial times");
        }
        state_.start_trial({now.step + 1, next, dt_, half}, TrialStart::overwrite);
    }

private:
    FlowState& state_;
    const double dt_;
    const int stop_;
};

namespace {

bool valid(Balance balance, double volume, double limit)
{
    return balance.divergence <= limit && std::abs(balance.net_flux) / volume <= limit
           && std::isfinite(balance.mean_w);
}

Balance check_stage(const Hierarchy& mesh, FlowState& state, const RunOptions& run,
                    const MaxAndSums& reduction)
{
    if (!state.refresh_trial()) {
        throw CollectiveError("invalid projected state");
    }
    const auto balance = measure(mesh, state.trial(0), state.trial_velocity(0), reduction);
    if (!valid(balance, mesh.metrics(0).quality().volume, run.div_tol)) {
        throw CollectiveError("mass or divergence outside tolerance");
    }
    return balance;
}

void advance(const Hierarchy& mesh, FlowState& state, ExplicitStepper& integrator,
             const RunOptions& run, const MaxAndSums& reduction, Balance& balance,
             SolveInfo& solve_info)
{
    try {
        solve_info = integrator.first_stage(state);
        balance = check_stage(mesh, state, run, reduction);
        if (run.integrator == Integrator::midpoint) {
            const auto last = integrator.finish_midpoint(state);
            solve_info.iterations += last.iterations;
            solve_info.relative_residual =
                std::max(solve_info.relative_residual, last.relative_residual);
            balance = check_stage(mesh, state, run, reduction);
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
    const FixedSteps steps(state, run);
    const MaxAndSums reduction;
    const auto initial = measure(mesh, state.current().level(0), state.velocity(0), reduction);
    if (!valid(initial, mesh.metrics(0).quality().volume, run.div_tol)) {
        throw CollectiveError("invalid initial mass or divergence");
    }
    ExplicitStepper integrator(mesh, run);
    while (!steps.done()) {
        const auto step = state.current().clock().step + 1;
        const bool report = step == run.steps || step % run.log_interval == 0;
        double start = 0.0;
        if (report) {
            amrex::Gpu::streamSynchronizeAll();
            start = amrex::second();
        }
        Balance balance{};
        SolveInfo solve_info;
        steps.begin_fixed_trial();
        advance(mesh, state, integrator, run, reduction, balance, solve_info);
#ifdef AVWIS_HDF5
        if (step == run.steps || (run.interval && step % run.interval == 0)) {
            if (!run.snapshot.empty()) {
                save_fields(mesh, state, in, run.snapshot, false);
            }
            if (!run.checkpoint.empty()) {
                save_fields(mesh, state, in, run.checkpoint, true);
            }
        }
#endif
        if (report) {
            amrex::Gpu::streamSynchronizeAll();
            log_step(state.current(), balance, solve_info, amrex::second() - start);
        }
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
    // Each stage overwrites the full trial. refresh_trial still validates all fields,
    // reconstructed velocities and halos after synchronizing shared faces.
    state.check_intermediate_values(false);
    evolve(mesh, state, in);
    const auto& clock = state.current().clock();
    report << std::setprecision(17)
           << " integrator=" << (run.integrator == Integrator::midpoint ? "midpoint" : "euler")
           << " steps=" << clock.step << " time=" << clock.time << " dt=" << clock.dt
           << " nu=" << run.viscosity << " rtol=" << run.rtol << " max_iter=" << run.max_iter
           << " div_tol=" << run.div_tol;
}

} // namespace avwis
