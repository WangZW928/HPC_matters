#include "simulation/Run.H"
#include "conditions/Initial.H"
#include "diagnostics/Step.H"
#include "numerics/time/Explicit.H"
#include "execution/Collective.H"
#include <AMReX_Reduce.H>
#include <AMReX_Utility.H>
#include <algorithm>
#include <array>
#include <iomanip>

namespace avwis {

// A restart supplies the first accepted clock. From then on only a collective
// finish_trial can change the step, so the fixed schedule needs one agreement.
class FixedSteps {
public:
    FixedSteps(FlowState& state, const RunOptions& run, bool channel)
        : state_(state), dt_(run.dt), stop_(run.steps)
    {
        const auto& now = state_.current().clock();
        const auto method = run.integrator;
        const double fraction = method == Integrator::rk3 ? 0.25 : 0.5;
        // All ranks must enter the same solves, acceptance checks and
        // collective writes, including direct evolve calls.
        const std::array local{dt_,
                               double(stop_),
                               double(now.step),
                               double(run.log_interval),
                               double(run.interval),
                               double(method),
                               run.max_cfl,
                               run.bulk,
                               run.viscosity,
                               run.force[0],
                               run.force[1],
                               run.force[2],
                               run.rate[0],
                               run.rate[1],
                               run.rate[2],
                               double(run.user_source),
                               double(run.max_iter),
                               run.rtol,
                               run.div_tol,
                               double(!run.snapshot.empty()),
                               double(!run.checkpoint.empty())};
        auto reference = local;
        amrex::ParallelDescriptor::Bcast(reference.data(), static_cast<int>(reference.size()),
                                         amrex::ParallelDescriptor::IOProcessorNumber());
        const bool finite = std::all_of(local.begin(), local.end(), [](double x) {
            return std::isfinite(x);
        });
        int bad =
            !(finite && dt_ > 0.0 && std::isfinite(stop_ * dt_) && now.step >= 0
              && now.step <= stop_ && now.time == now.step * dt_ && (now.step == 0 || now.dt == dt_)
              && run.log_interval > 0 && reference == local && run.max_cfl >= 0.0
              && run.viscosity >= 0.0 && run.max_iter > 0 && run.rtol > 0.0 && run.rtol < 1.0
              && run.div_tol > 0.0 && !(channel && method == Integrator::imex)
              && (!state_.has_boundary_callback() || (!channel && run.checkpoint.empty()))
              && (method == Integrator::euler
                  || (!state_.has_boundary_callback() && fraction * dt_ > 0.0)));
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

// The fixed schedule cannot shrink dt. Reject an excessive advective
// Courant number before publishing a stage or using it as an RHS input.
void check_cfl(const Hierarchy& mesh, const LevelFields& fields, const RunOptions& run, int stage)
{
    if (run.max_cfl == 0.0) {
        return;
    }
    amrex::ReduceOps<amrex::ReduceOpMax> ops;
    amrex::ReduceData<double> data(ops);
    using Result = decltype(data)::Type;
    const double dt = run.dt;
    for (amrex::MFIter it(fields.pressure); it.isValid(); ++it) {
        const auto metrics = mesh.metrics(0).view(it);
        const auto x = fields.flux[0].const_array(it);
        const auto y = fields.flux[1].const_array(it);
        const auto z = fields.flux[2].const_array(it);
        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const amrex::IntVect p(i, j, k);
            const double rate =
                amrex::max(finite_magnitude(x(p)), finite_magnitude(x(i + 1, j, k)))
                + amrex::max(finite_magnitude(y(p)), finite_magnitude(y(i, j + 1, k)))
                + amrex::max(finite_magnitude(z(p)), finite_magnitude(z(i, j, k + 1)));
            return {finite_magnitude(dt * (rate / metrics.volume(p)))};
        });
    }
    double cfl = amrex::get<0>(data.value(ops));
    amrex::ParallelDescriptor::ReduceRealMax(cfl);
    if (!(cfl <= run.max_cfl)) {
        throw CollectiveError("advective CFL exceeds run.max_cfl at stage="
                              + std::to_string(stage));
    }
}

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
        for (int stage = 0; stage < integrator.stages(); ++stage) {
            const auto last = integrator.project_stage(state, stage);
            solve_info.add(last);
            balance = check_stage(mesh, state, run, reduction);
            check_cfl(mesh, state.trial(0), run, stage + 1);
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

void evolve(const Hierarchy& mesh, FlowState& state, const Inputs& in,
            [[maybe_unused]] const FieldIO& io)
{
    const auto& run = in.run;
    const FixedSteps steps(state, run, mesh.metrics(0).has_inlet());
    const MaxAndSums reduction;
    const auto initial = measure(mesh, state.current().level(0), state.velocity(0), reduction);
    if (!valid(initial, mesh.metrics(0).quality().volume, run.div_tol)) {
        throw CollectiveError("invalid initial mass or divergence");
    }
    check_cfl(mesh, state.current().level(0), run, 0);
    ExplicitStepper integrator(mesh, run, state.current().boundary());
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
                io.save_fields(mesh, state, in, run.snapshot, false);
            }
            if (!run.checkpoint.empty()) {
                io.save_fields(mesh, state, in, run.checkpoint, true);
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
    if (run.restart.empty() && mesh.metrics(0).has_nodes() && !mesh.Geom(0).isAllPeriodic()
        && in.velocity != Point{}) {
        auto initial = in.boundary;
        for (auto& side : initial) {
            side.value.velocity = in.velocity;
        }
        if (!valid_walls(mesh, initial)) {
            throw CollectiveError("initial velocity must be tangential to every physical face");
        }
    }
    FieldIO io;
    const auto seed = [&](const Hierarchy& hierarchy, int, LevelFields& fields, Clock& clock) {
#ifdef AVWIS_HDF5
        if (!run.restart.empty()) {
            io.load_checkpoint(hierarchy, fields, clock, in);
            return;
        }
#else
        (void)clock;
#endif
        initialize_faces(hierarchy, fields, run);
    };
    const double pressure =
        in.boundary[5].kind == BoundaryKind::pressure ? in.boundary[5].value.pressure : in.pressure;
    FlowState state(mesh, in.velocity, pressure, 1, in.boundary, nullptr, seed);
    // Each stage overwrites the full trial. refresh_trial still validates all fields,
    // reconstructed velocities and halos after synchronizing shared faces.
    state.check_intermediate_values(false);
    evolve(mesh, state, in, io);
    const auto& clock = state.current().clock();
    report << std::setprecision(17) << " integrator=" << integrator_name(run.integrator)
           << " steps=" << clock.step << " time=" << clock.time << " dt=" << clock.dt
           << " nu=" << run.viscosity << " rtol=" << run.rtol << " max_iter=" << run.max_iter
           << " div_tol=" << run.div_tol;
}

} // namespace avwis
