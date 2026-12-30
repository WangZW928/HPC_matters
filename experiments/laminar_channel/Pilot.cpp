#include "Advance.H"
#include "Projection.H"
#include "execution/Launch.H"
#include "execution/Collective.H"
#include <iomanip>

namespace avwis::channel {

namespace {

using amrex::IntVect;

constexpr double tau = 6.28318530717958647693;

void initial(const Hierarchy& mesh, int lev, LevelFields& fields)
{
    const bool periodic = mesh.Geom(lev).isAllPeriodic();
    for (int d = 0; d < 3; ++d) {
        auto& flux = fields.flux[d];
        for (amrex::MFIter it(flux); it.isValid(); ++it) {
            const auto q = flux.array(it);
            const auto metrics = mesh.metrics(lev).view(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect p(i, j, k);
                const auto area = metrics.area(d, p);
                if (periodic) {
                    const double x =
                        metrics.axis[0][i] + 0.5 * (d == 1 ? metrics.width(0, p) : 0.0);
                    q(p) = area[d] * (d == 0 ? 1.0 : (d == 1 ? std::sin(tau * x) : 0.0));
                } else {
                    const double y =
                        metrics.axis[1][j] + 0.5 * (d == 2 ? metrics.width(1, p) : 0.0);
                    q(p) = d == 2 ? 6.0 * y * (1.0 - y) * area[d] : 0.0;
                }
            });
        }
    }
}

void channel_report(const Hierarchy& mesh, const FlowState& state,
                    const amrex::MultiFab& acceleration, std::ostream& out)
{
    const int ny = mesh.Geom(0).Domain().length(1);
    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum,
                     amrex::ReduceOpSum, amrex::ReduceOpMax>
        ops;
    amrex::ReduceData<double, double, double, double, double, double> data(ops);
    using Result = decltype(data)::Type;
    const auto& fields = state.current().level(0);
    for (amrex::MFIter it(acceleration); it.isValid(); ++it) {
        const auto u = state.velocity(0).const_array(it);
        const auto rhs = acceleration.const_array(it);
        const auto metrics = mesh.metrics(0).view(it);
        const auto qx = fields.flux[0].const_array(it);
        const auto qy = fields.flux[1].const_array(it);
        const auto qz = fields.flux[2].const_array(it);

        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const IntVect p(i, j, k);
            const auto center = metrics.center(p);
            const double velocity_error = u(p, 2) - 6.0 * center[1] * (1.0 - center[1]);
            const double volume = metrics.volume(p);
            double wall = 0.0;
            if (j == 0 || j == ny - 1) {
                const IntVect next(i, j == 0 ? 1 : ny - 2, k);
                const double h = metrics.width(1, p);
                const auto area = metrics.area(1, p);
                wall =
                    viscosity * area[1]
                    * wall_gradient(0.5 * h, h + 0.5 * metrics.width(1, next), u(p, 2), u(next, 2));
            }

            const double net_flux =
                (qx(i + 1, j, k) - qx(p)) + (qy(i, j + 1, k) - qy(p)) + (qz(i, j, k + 1) - qz(p));
            return {volume * velocity_error * velocity_error,
                    k == 0 ? qz(p) : 0.0,
                    j == 0 ? wall : 0.0,
                    j == ny - 1 ? -wall : 0.0,
                    volume * rhs(p, 2) * rhs(p, 2),
                    std::abs(net_flux) / volume};
        });
    }

    const auto result = data.value(ops);
    double sums[]{amrex::get<0>(result), amrex::get<1>(result), amrex::get<2>(result),
                  amrex::get<3>(result), amrex::get<4>(result)};
    double divergence = amrex::get<5>(result);
    amrex::ParallelDescriptor::ReduceRealSum(sums, 5);
    amrex::ParallelDescriptor::ReduceRealMax(divergence);
    out << " l2=" << std::sqrt(sums[0]) << " flow=" << sums[1] << " lower=" << sums[2]
        << " upper=" << sums[3] << " residual=" << std::sqrt(sums[4])
        << " divergence=" << divergence;
}

// A translating transverse sine exercises nonzero advection. Superpose a
// known discrete gradient in all directions on the predicted face fluxes.
void periodic_test(const Hierarchy& mesh, FlowState& state, Projection& projection,
                   amrex::MultiFab& acceleration, std::ostream& out)
{
    const int n = mesh.Geom(0).Domain().length(0);
    const double h = 1.0 / n;
    momentum(mesh, state, acceleration, 0.0);
    state.begin_trial(dt, 0.5 * dt, TrialStart::overwrite);
    auto& trial = state.edit_trial(0);
    predict(mesh, acceleration, state.current().level(0), trial);

    for (int d = 0; d < 3; ++d) {
        auto& flux = trial.flux[d];
        for (amrex::MFIter it(flux); it.isValid(); ++it) {
            const auto q = flux.array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect p(i, j, k);
                const double phase = tau * (p[d] % n) * h;
                q(p) += dt * h * 2.0 * std::sin(tau * h * 0.5) * std::cos(phase);
            });
        }
    }

    const int iterations = projection.apply(trial, dt);
    if (!state.finish_trial(true)) {
        throw CollectiveError("projection rejected");
    }
    const auto& fields = state.current().level(0);

    amrex::ReduceOps<amrex::ReduceOpMax, amrex::ReduceOpMax, amrex::ReduceOpMax> ops;
    amrex::ReduceData<double, double, double> data(ops);
    using Result = decltype(data)::Type;
    for (amrex::MFIter it(fields.pressure); it.isValid(); ++it) {
        const auto p = fields.pressure.const_array(it);
        const auto qx = fields.flux[0].const_array(it);
        const auto qy = fields.flux[1].const_array(it);
        const auto qz = fields.flux[2].const_array(it);

        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const IntVect cell(i, j, k);
            const double s = tau * h * (i + 0.5);
            const double pressure =
                std::sin(s) + std::sin(tau * h * (j + 0.5)) + std::sin(tau * h * (k + 0.5));
            const double expected =
                std::sin(s)
                - dt
                      * (std::sin(tau * h) * std::cos(s) / h
                         + viscosity * 2.0 * (1.0 - std::cos(tau * h)) * std::sin(s) / (h * h));
            const double err = amrex::max(
                std::abs(qx(cell) / (h * h) - 1.0),
                amrex::max(std::abs(qy(cell) / (h * h) - expected), std::abs(qz(cell)) / (h * h)));
            const double net_flux = (qx(i + 1, j, k) - qx(cell)) + (qy(i, j + 1, k) - qy(cell))
                                    + (qz(i, j, k + 1) - qz(cell));
            return {std::abs(p(cell) - pressure), err, std::abs(net_flux) / (h * h * h)};
        });
    }

    const auto result = data.value(ops);
    double error[]{amrex::get<0>(result), amrex::get<1>(result), amrex::get<2>(result)};
    amrex::ParallelDescriptor::ReduceRealMax(error, 3);
    out << " iterations=" << iterations << " pressure=" << error[0] << " velocity=" << error[1]
        << " divergence=" << error[2];
}

// Antisymmetry about y=1/2 gives zero pressure mean on the stretched mesh.
// Inject a discrete gradient after the channel run and discard this trial.
void wall_projection(const Hierarchy& mesh, FlowState& state, Projection& projection,
                     std::ostream& out)
{
    const int n = mesh.Geom(0).Domain().length(1);
    state.begin_trial(dt, state.current().clock().time + 0.5 * dt);
    auto& trial = state.edit_trial(0);
    auto& normal = trial.flux[1];
    for (amrex::MFIter it(normal); it.isValid(); ++it) {
        const auto q = normal.array(it);
        const auto y = mesh.metrics(0).view(it).axis[1];
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            if (j > 0 && j < n) {
                const double lo = 0.5 * (y[j - 1] + y[j]);
                const double hi = 0.5 * (y[j] + y[j + 1]);
                q(i, j, k) +=
                    dt / 64.0 * (std::cos(0.5 * tau * hi) - std::cos(0.5 * tau * lo)) / (hi - lo);
            }
        });
    }

    const int iterations = projection.apply(trial, dt);

    amrex::ReduceOps<amrex::ReduceOpMax, amrex::ReduceOpMax, amrex::ReduceOpMax> ops;
    amrex::ReduceData<double, double, double> data(ops);
    using Result = decltype(data)::Type;
    for (amrex::MFIter it(trial.pressure); it.isValid(); ++it) {
        const auto p = trial.pressure.const_array(it);
        const auto qx = trial.flux[0].const_array(it);
        const auto qy = normal.const_array(it);
        const auto qz = trial.flux[2].const_array(it);
        const auto axis = mesh.metrics(0).view(it).axis[1];

        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const IntVect cell(i, j, k);
            const double expected = std::cos(0.25 * tau * (axis[j] + axis[j + 1]));
            const double net_flux = (qx(i + 1, j, k) - qx(cell)) + (qy(i, j + 1, k) - qy(cell))
                                    + (qz(i, j, k + 1) - qz(cell));
            const double wall = j == 0 ? qy(cell) : (j == n - 1 ? qy(i, n, k) : 0.0);
            return {std::abs(p(cell) - expected), std::abs(wall),
                    64.0 * std::abs(net_flux) / (axis[j + 1] - axis[j])};
        });
    }

    const auto result = data.value(ops);
    double error[]{amrex::get<0>(result), amrex::get<1>(result), amrex::get<2>(result)};
    amrex::ParallelDescriptor::ReduceRealMax(error, 3);
    out << " iterations=" << iterations << " pressure=" << error[0] << " wall_flux=" << error[1]
        << " projected_divergence=" << error[2];
    state.finish_trial(false);
}

double initial_residual(const Hierarchy& mesh, const amrex::MultiFab& acceleration)
{
    amrex::ReduceOps<amrex::ReduceOpSum> ops;
    amrex::ReduceData<double> data(ops);
    for (amrex::MFIter it(acceleration); it.isValid(); ++it) {
        const auto metrics = mesh.metrics(0).view(it);
        const auto rhs = acceleration.const_array(it);

        ops.eval(it.validbox(), data,
                 [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> amrex::GpuTuple<double> {
                     const double value = rhs(i, j, k, 2);
                     return {metrics.volume(IntVect(i, j, k)) * value * value};
                 });
    }
    double sum = amrex::get<0>(data.value(ops));
    amrex::ParallelDescriptor::ReduceRealSum(sum);
    return std::sqrt(sum);
}

bool supported_fixture(const Inputs& in, bool periodic)
{
    if (in.refined() || in.grid_format != "analytic" || in.shear != 0.0
        || in.length != Point{1.0, 1.0, 1.0} || in.origin != Point{} || in.pressure != 0.0
        || in.velocity != Point{}) {
        return false;
    }

    const int nx = in.cells[0];
    if (periodic) {
        return in.cells == Index{nx, nx, nx} && (nx == 32 || nx == 64) && in.stretch == Point{};
    }

    const int ny = in.cells[1];
    return in.periodic == Index{1, 0, 1} && in.stretch == Point{0.0, 0.35, 0.0} && nx == 8
           && in.cells[2] == 8 && (ny == 16 || ny == 32 || ny == 64)
           && in.boundary[2].kind == BoundaryKind::wall && in.boundary[3].kind == BoundaryKind::wall
           && in.boundary[2].value.velocity == Point{} && in.boundary[3].value.velocity == Point{};
}

void run(const Inputs& in, std::ostream& out)
{
    const bool periodic = in.periodic == Index{1, 1, 1};
    if (!supported_fixture(in, periodic)) {
        throw CollectiveError("unsupported research fixture");
    }

    Hierarchy mesh(in);
    FlowState state(mesh, Point{}, 0.0, 1, in.boundary, nullptr, initial);
    state.check_intermediate_values(false);
    Projection projection(mesh);
    amrex::MultiFab acceleration(mesh.boxArray(0), mesh.DistributionMap(0), 3, 1);

    out << std::setprecision(17);
    if (periodic) {
        periodic_test(mesh, state, projection, acceleration, out);
    } else {
        for (int step = 0; step < 100; ++step) {
            momentum(mesh, state, acceleration, 0.12);
            if (step == 0) {
                out << " initial_residual=" << initial_residual(mesh, acceleration);
            }

            state.begin_trial(dt, (step + 0.5) * dt, TrialStart::overwrite);
            auto& trial = state.edit_trial(0);
            predict(mesh, acceleration, state.current().level(0), trial);
            projection.apply(trial, dt);
            if (!state.finish_trial(true)) {
                throw CollectiveError("channel step rejected");
            }
        }
        momentum(mesh, state, acceleration, 0.12);
        channel_report(mesh, state, acceleration, out);
        wall_projection(mesh, state, projection, out);
    }
    out << " relative_residual=" << projection.relative_residual();
    out << " steps=" << state.current().clock().step;
}

} // namespace
} // namespace avwis::channel

int main(int argc, char** argv)
{
    return avwis::launch(argc, argv, "test_channel", avwis::channel::run);
}
