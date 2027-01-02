#include "execution/Collective.H"
#include "execution/Launch.H"
#include "numerics/projection/Projection.H"
#include "numerics/operators/Momentum.H"
#include "numerics/time/Explicit.H"
#include "diagnostics/Step.H"
#include <AMReX_Reduce.H>
#include <iomanip>

namespace {
using amrex::IntVect;
using avwis::MetricView;
constexpr double tau = 6.28318530717958647693;

AMREX_GPU_DEVICE double phase(amrex::RealVect x) noexcept
{
    return tau * (x[0] + x[1] + x[2]);
}

// Inject the continuous Cartesian gradient, independently of the discrete
// pressure stencil. Physical faces keep their prescribed normal flux.
void inject(const avwis::Hierarchy& mesh, avwis::LevelFields& fields, double scale)
{
    for (int d = 0; d < 3; ++d) {
        auto& flux = fields.flux[d];
        const auto a = IntVect::TheDimensionVector((d + 1) % 3);
        const auto b = IntVect::TheDimensionVector((d + 2) % 3);
        const auto& geom = mesh.Geom(0);
        const int end = geom.isPeriodic(d) ? 0 : geom.Domain().length(d);
        for (amrex::MFIter it(flux); it.isValid(); ++it) {
            const auto m = mesh.metrics(0).view(it);
            const auto q = flux.array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect f(i, j, k);
                const auto x =
                    0.25 * (m.node(f) + m.node(f + a) + m.node(f + b) + m.node(f + a + b));
                const auto area = m.area(d, f);
                q(f) = end && (f[d] == 0 || f[d] == end)
                           ? 0.0
                           : -scale * tau * std::sin(phase(x)) * (area[0] + area[1] + area[2]);
            });
        }
    }
}

double face_error(const avwis::Hierarchy& mesh, const avwis::LevelFields& fields, double scale)
{
    amrex::ReduceOps<amrex::ReduceOpMax> ops;
    amrex::ReduceData<double> data(ops);
    using Result = decltype(data)::Type;
    for (int d = 0; d < 3; ++d) {
        const auto& flux = fields.flux[d];
        const auto& geom = mesh.Geom(0);
        const int end = geom.isPeriodic(d) ? 0 : geom.Domain().length(d);
        amrex::MultiFab synced(flux.boxArray(), flux.DistributionMap(), 1, 0);
        amrex::MultiFab::Copy(synced, flux, 0, 0, 1, 0);
        synced.OverrideSync(geom.periodicity());
        for (amrex::MFIter it(flux); it.isValid(); ++it) {
            const auto m = mesh.metrics(0).view(it);
            const auto q = flux.const_array(it);
            const auto owner = synced.const_array(it);
            ops.eval(
                it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
                    const IntVect f(i, j, k);
                    if (q(f) != owner(f) || (end && (f[d] == 0 || f[d] == end) && q(f) != 0.0)) {
                        return {1.e30};
                    }
                    return {
                        avwis::finite_magnitude(q(f) / (scale * MetricView::norm(m.area(d, f))))};
                });
        }
    }
    double error = amrex::get<0>(data.value(ops));
    amrex::ParallelDescriptor::ReduceRealMax(error);
    return error;
}

// A periodic column with widths 1,1,2,2 has zero integrated forcing.
// After projection its constant through-flow must therefore vanish.
void check_column(const avwis::Hierarchy& mesh, avwis::Projection& projection,
                  avwis::LevelFields& fields, std::ostream& out)
{
    amrex::MultiFab acceleration(mesh.boxArray(0), mesh.DistributionMap(0), 3, 1);
    for (amrex::MFIter it(acceleration); it.isValid(); ++it) {
        const auto a = acceleration.array(it);
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            a(i, j, k, 0) = 0.0;
            a(i, j, k, 1) = 0.0;
            a(i, j, k, 2) = k < 2 ? 1.0 : -0.5;
        });
    }
    acceleration.FillBoundary(mesh.Geom(0).periodicity());
    for (auto& q : fields.flux) {
        q.setVal(0.0);
    }
    avwis::RunOptions run;
    run.dt = 0.00025;
    projection.predict_centers(acceleration, &fields, fields, run.dt);
    projection.apply(fields, run);
    const double residual = face_error(mesh, fields, run.dt);
    if (!(residual <= 5.e-12)) {
        throw avwis::CollectiveError("spurious periodic through-flow");
    }
    out << " column=" << residual;
}

// p=y²/2 on a sheared, stretched channel. At both walls use the analytic
// transverse derivative y. All two-point secants are the arithmetic mean
// of the two sampled heights, including across a jump in grid spacing.
void check_quadratic(const avwis::Hierarchy& mesh, avwis::Projection& projection,
                     avwis::LevelFields& fields, std::ostream& out)
{
    auto& height = fields.pressure;
    for (amrex::MFIter it(height); it.isValid(); ++it) {
        const auto m = mesh.metrics(0).view(it);
        const auto y = height.array(it);
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const auto center = m.center(IntVect(i, j, k));
            y(i, j, k) = center[1];
        });
    }
    height.FillBoundary(mesh.Geom(0).periodicity());
    avwis::RunOptions run;
    run.dt = 0.001;
    const double dt = run.dt;
    const int end = mesh.Geom(0).Domain().length(1);
    for (int d = 0; d < 3; ++d) {
        auto& flux = fields.flux[d];
        for (amrex::MFIter it(flux); it.isValid(); ++it) {
            const auto m = mesh.metrics(0).view(it);
            const auto y = height.const_array(it);
            const auto q = flux.array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect f(i, j, k);
                const auto area = m.area(d, f);
                double slope = 0.0;
                if (d == 0) {
                    slope = j == 0 || j == end - 1 ? y(f) : 0.5 * (y(i, j - 1, k) + y(i, j + 1, k));
                } else if (d == 1 && j != 0 && j != end) {
                    slope = 0.5 * (y(f) + y(i, j - 1, k));
                }
                q(f) = dt * slope * area[1];
            });
        }
    }
    height.setVal(0.0);
    projection.apply(fields, run);
    out << " quadratic=" << std::setprecision(17) << face_error(mesh, fields, dt);
}

void check_half_step(const avwis::Hierarchy& mesh, avwis::Projection& projection)
{
    // Seed a compatible alternating flux below div_tol. Its reconstructed
    // velocity vanishes. Uniform forcing alone has zero projection RHS.
    const auto seed = [](const avwis::Hierarchy&, int, avwis::LevelFields& fields, avwis::Clock&) {
        for (amrex::MFIter it(fields.flux[0]); it.isValid(); ++it) {
            const auto q = fields.flux[0].array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                q(i, j, k) = i % 2 ? 0x1p-36 : -0x1p-36;
            });
        }
    };
    avwis::RunOptions run;
    run.integrator = avwis::Integrator::imex;
    run.dt = 1. / 64;
    run.viscosity = .01;
    run.force[0] = 1.;
    avwis::FlowState state(mesh, {}, 0., 1, {}, nullptr, seed);
    avwis::ExplicitStepper stepper(mesh, run, {});
    const avwis::MaxAndSums reduction;
    const auto initial =
        avwis::measure(mesh, state.current().level(0), state.velocity(0), reduction);
    state.begin_trial(run.dt, .5 * run.dt);
    const auto info = stepper.project_stage(state, 0);
    if (!(initial.divergence > 1.e-11 && initial.divergence < run.div_tol
          && info.diffusion_iterations > 0 && state.refresh_trial())) {
        throw avwis::CollectiveError("invalid half-step test");
    }
    const auto b = avwis::measure(mesh, state.trial(0), state.trial_velocity(0), reduction);
    state.finish_trial(false);
    if (!(b.divergence < 1.e-15)) {
        throw avwis::CollectiveError("unprojected accepted flux at IMEX half step");
    }
    // Half of a converged solution must reduce the residual. Either rank,
    // even one with no boxes, can veto its use on the whole communicator.
    const int ranks = amrex::ParallelDescriptor::NProcs();
    if (ranks > 1) {
        amrex::MultiFab half(mesh.boxArray(0), mesh.DistributionMap(0), 1, 1);
        state.begin_trial(run.dt, .5 * run.dt);
        projection.apply(state.edit_trial(0), run);
        amrex::MultiFab::Copy(half, state.trial(0).pressure, 0, 0, 1, 1);
        half.mult(.5, 0, 1, 1);
        state.finish_trial(false);
        for (int mode = 0; mode < 5; ++mode) {
            state.begin_trial(run.dt, .5 * run.dt);
            auto& trial = state.edit_trial(0);
            amrex::MultiFab::Copy(trial.pressure, half, 0, 0, 1, 1);
            const auto* guess = &trial.pressure;
            auto options = run;
            const int veto = mode == 0 ? -1 : (mode <= 2 ? 0 : ranks - 1);
            if (amrex::ParallelDescriptor::MyProc() == veto) {
                if (mode % 2) {
                    guess = &half;
                } else {
                    options.integrator = avwis::Integrator::midpoint;
                }
            }
            const auto solved = projection.apply(trial, options, guess);
            if (solved.pressure_reuses != (mode == 0) || !solved.iterations
                || !state.refresh_trial()) {
                throw avwis::CollectiveError("inconsistent pressure guess selection");
            }
            state.finish_trial(false);
        }
    }
}

void probe(const avwis::Inputs& in, std::ostream& out)
{
    avwis::Hierarchy mesh(in);
    avwis::Projection projection(mesh);
    avwis::LevelFields fields(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    if (in.cells == avwis::Index{4, 4, 4} && mesh.Geom(0).isAllPeriodic()) {
        check_column(mesh, projection, fields, out);
        if (mesh.metrics(0).has_nodes()) {
            check_half_step(mesh, projection);
        }
        return;
    }
    if (!mesh.metrics(0).has_nodes()) {
        throw avwis::CollectiveError("expected node grid");
    }
    if (in.cells == avwis::Index{4, 4, 4} && in.periodic == avwis::Index{1, 0, 1}) {
        check_quadratic(mesh, projection, fields, out);
        return;
    }
    amrex::MultiFab exact(mesh.boxArray(0), mesh.DistributionMap(0), 1, 0);
    for (amrex::MFIter it(exact); it.isValid(); ++it) {
        const auto m = mesh.metrics(0).view(it);
        const auto p = exact.array(it);
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const IntVect c(i, j, k);
            p(c) = std::cos(phase(m.center(c)));
        });
    }
    exact.plus(-exact.sum(0) / mesh.Geom(0).Domain().numPts(), 0, 1, 0);
    avwis::RunOptions run;
    run.dt = .000125;
    inject(mesh, fields, run.dt);
    auto short_run = run;
    short_run.max_iter = 1;
    int failed = 0;
    try {
        projection.apply(fields, short_run);
    } catch (const avwis::CollectiveError&) {
        failed = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMin(failed);
    if (!failed) {
        throw avwis::CollectiveError("accepted one-cycle projection");
    }
    const auto first = projection.apply(fields, run);
    const auto flux = face_error(mesh, fields, run.dt);
    avwis::LevelFields next(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    inject(mesh, next, -0.5 * run.dt);
    const auto second = projection.increment(next, run, fields.pressure);
    const auto incremental = face_error(mesh, next, -0.5 * run.dt);
    amrex::MultiFab::Subtract(fields.pressure, exact, 0, 0, 1, 0);
    amrex::MultiFab::Saxpy(next.pressure, 0.5, exact, 0, 0, 1, 0);
    if (fields.pressure.contains_nan() || next.pressure.contains_nan()) {
        throw avwis::CollectiveError("nonfinite pressure");
    }
    out << std::setprecision(17) << " nx=" << in.cells[0] << " pressure=" << fields.pressure.norm0()
        << " incremental=" << 2.0 * next.pressure.norm0() << " face=" << std::max(flux, incremental)
        << " iterations=" << std::max(first.iterations, second.iterations)
        << " residual=" << std::max(first.relative_residual, second.relative_residual);
}
} // namespace

int main(int argc, char** argv)
{
    return avwis::launch(argc, argv, "mapped_nodes", probe);
}
