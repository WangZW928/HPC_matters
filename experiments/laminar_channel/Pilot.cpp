#include "Advance.H"
#include "Projection.H"
#include "execution/Launch.H"
#include "execution/Collective.H"
#include <iomanip>

namespace avwis::channel {
using namespace amrex;
namespace {
constexpr double tau = 6.28318530717958647693;

void initial(const Hierarchy& mesh, int lev, LevelFields& fields)
{
    const bool periodic = mesh.Geom(lev).isAllPeriodic();
    for (int d = 0; d < 3; ++d) {
        auto& f = fields.flux[d];
        for (MFIter it(f); it.isValid(); ++it) {
            const auto q = f.array(it);
            const auto m = mesh.metrics(lev).view(it);
            ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect p(i, j, k);
                const auto area = m.area(d, p);
                if (periodic) {
                    const double x = m.axis[0][i] + 0.5 * (d == 1 ? m.width(0, p) : 0.0);
                    q(p) = area[d] * (d == 0 ? 1.0 : (d == 1 ? std::sin(tau * x) : 0.0));
                } else {
                    const double y = m.axis[1][j] + 0.5 * (d == 2 ? m.width(1, p) : 0.0);
                    q(p) = d == 2 ? 6.0 * y * (1.0 - y) * area[d] : 0.0;
                }
            });
        }
    }
}

void channel_report(const Hierarchy& mesh, const FlowState& state, const MultiFab& a,
                    std::ostream& out)
{
    const int ny = mesh.Geom(0).Domain().length(1);
    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpMax> ops;
    ReduceData<double, double, double, double, double, double> data(ops);
    using Result = decltype(data)::Type;
    const auto& fields = state.current().level(0);
    for (MFIter it(a); it.isValid(); ++it) {
        const auto u = state.velocity(0).const_array(it), rhs = a.const_array(it);
        const auto m = mesh.metrics(0).view(it);
        const auto x = fields.flux[0].const_array(it), y = fields.flux[1].const_array(it),
                   z = fields.flux[2].const_array(it);
        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const IntVect p(i, j, k);
            const auto center = m.center(p);
            const double err = u(p, 2) - 6.0 * center[1] * (1.0 - center[1]);
            const double v = m.volume(p);
            double wall = 0.0;
            if (j == 0 || j == ny - 1) {
                const IntVect next(i, j == 0 ? 1 : ny - 2, k);
                const double h = m.width(1, p);
                const auto area = m.area(1, p);
                wall = viscosity * area[1]
                       * wall_gradient(0.5 * h, h + 0.5 * m.width(1, next), u(p, 2), u(next, 2));
            }
            const double div =
                (x(i + 1, j, k) - x(p)) + (y(i, j + 1, k) - y(p)) + (z(i, j, k + 1) - z(p));
            return {v * err * err,
                    k == 0 ? z(p) : 0.0,
                    j == 0 ? wall : 0.0,
                    j == ny - 1 ? -wall : 0.0,
                    v * rhs(p, 2) * rhs(p, 2),
                    std::abs(div) / v};
        });
    }
    const auto r = data.value(ops);
    double sums[]{get<0>(r), get<1>(r), get<2>(r), get<3>(r), get<4>(r)}, div = get<5>(r);
    ParallelDescriptor::ReduceRealSum(sums, 5);
    ParallelDescriptor::ReduceRealMax(div);
    out << " l2=" << std::sqrt(sums[0]) << " flow=" << sums[1] << " lower=" << sums[2]
        << " upper=" << sums[3] << " residual=" << std::sqrt(sums[4]) << " divergence=" << div;
}

// A translating transverse sine exercises nonzero advection. Superpose a
// known discrete gradient in all directions on the predicted face fluxes.
void periodic_test(const Hierarchy& mesh, FlowState& state, Projection& proj, MultiFab& a,
                   std::ostream& out)
{
    const int n = mesh.Geom(0).Domain().length(0);
    const double h = 1.0 / n;
    momentum(mesh, state, a, 0.0);
    state.begin_trial(dt, 0.5 * dt, TrialStart::overwrite);
    auto& trial = state.edit_trial(0);
    predict(mesh, a, state.current().level(0), trial);
    for (int d = 0; d < 3; ++d) {
        auto& f = trial.flux[d];
        for (MFIter it(f); it.isValid(); ++it) {
            const auto q = f.array(it);
            ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect p(i, j, k);
                const double phase = tau * (p[d] % n) * h;
                q(p) += dt * h * 2.0 * std::sin(tau * h * 0.5) * std::cos(phase);
            });
        }
    }
    int iterations = proj.apply(trial, dt);
    if (!state.finish_trial(true))
        throw CollectiveError("projection rejected");
    const auto& f = state.current().level(0);
    ReduceOps<ReduceOpMax, ReduceOpMax, ReduceOpMax> ops;
    ReduceData<double, double, double> data(ops);
    using Result = decltype(data)::Type;
    for (MFIter it(f.pressure); it.isValid(); ++it) {
        const auto p = f.pressure.const_array(it);
        const auto x = f.flux[0].const_array(it), y = f.flux[1].const_array(it),
                   z = f.flux[2].const_array(it);
        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const IntVect r(i, j, k);
            const double s = tau * h * (i + 0.5);
            const double pressure =
                std::sin(s) + std::sin(tau * h * (j + 0.5)) + std::sin(tau * h * (k + 0.5));
            const double expected =
                std::sin(s)
                - dt
                      * (std::sin(tau * h) * std::cos(s) / h
                         + viscosity * 2.0 * (1.0 - std::cos(tau * h)) * std::sin(s) / (h * h));
            const double err = amrex::max(
                std::abs(x(r) / (h * h) - 1.0),
                amrex::max(std::abs(y(r) / (h * h) - expected), std::abs(z(r)) / (h * h)));
            const double div =
                (x(i + 1, j, k) - x(r)) + (y(i, j + 1, k) - y(r)) + (z(i, j, k + 1) - z(r));
            return {std::abs(p(r) - pressure), err, std::abs(div) / (h * h * h)};
        });
    }
    const auto r = data.value(ops);
    double error[]{get<0>(r), get<1>(r), get<2>(r)};
    ParallelDescriptor::ReduceRealMax(error, 3);
    out << " iterations=" << iterations << " pressure=" << error[0] << " velocity=" << error[1]
        << " divergence=" << error[2];
}

// Antisymmetry about y=1/2 gives zero pressure mean on the stretched mesh.
// Inject a discrete gradient after the channel run and discard this trial.
void wall_projection(const Hierarchy& mesh, FlowState& state, Projection& proj, std::ostream& out)
{
    const int n = mesh.Geom(0).Domain().length(1);
    state.begin_trial(dt, state.current().clock().time + 0.5 * dt);
    auto& f = state.edit_trial(0);
    auto& normal = f.flux[1];
    for (MFIter it(normal); it.isValid(); ++it) {
        const auto q = normal.array(it);
        const auto y = mesh.metrics(0).view(it).axis[1];
        ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            if (j > 0 && j < n) {
                const double lo = 0.5 * (y[j - 1] + y[j]), hi = 0.5 * (y[j] + y[j + 1]);
                q(i, j, k) +=
                    dt / 64.0 * (std::cos(0.5 * tau * hi) - std::cos(0.5 * tau * lo)) / (hi - lo);
            }
        });
    }
    const int iterations = proj.apply(f, dt);
    ReduceOps<ReduceOpMax, ReduceOpMax, ReduceOpMax> ops;
    ReduceData<double, double, double> data(ops);
    using Result = decltype(data)::Type;
    for (MFIter it(f.pressure); it.isValid(); ++it) {
        const auto p = f.pressure.const_array(it);
        const auto x = f.flux[0].const_array(it), y = normal.const_array(it),
                   z = f.flux[2].const_array(it);
        const auto axis = mesh.metrics(0).view(it).axis[1];
        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const IntVect r(i, j, k);
            const double expected = std::cos(0.25 * tau * (axis[j] + axis[j + 1]));
            const double net =
                (x(i + 1, j, k) - x(r)) + (y(i, j + 1, k) - y(r)) + (z(i, j, k + 1) - z(r));
            const double wall = j == 0 ? y(r) : (j == n - 1 ? y(i, n, k) : 0.0);
            return {std::abs(p(r) - expected), std::abs(wall),
                    64.0 * std::abs(net) / (axis[j + 1] - axis[j])};
        });
    }
    const auto r = data.value(ops);
    double error[]{get<0>(r), get<1>(r), get<2>(r)};
    ParallelDescriptor::ReduceRealMax(error, 3);
    out << " iterations=" << iterations << " pressure=" << error[0] << " wall_flux=" << error[1]
        << " projected_divergence=" << error[2];
    state.finish_trial(false);
}

void run(const Inputs& in, std::ostream& out)
{
    const bool periodic = in.periodic == Index{1, 1, 1};
    const int n = in.cells[0];
    if (in.refined() || in.grid_format != "analytic" || in.shear != 0 || in.length != Point{1, 1, 1}
        || in.origin != Point{} || in.pressure != 0.0 || in.velocity != Point{}
        || (periodic ? (in.cells != Index{n, n, n} || (n != 32 && n != 64) || in.stretch != Point{})
                     : (in.periodic != Index{1, 0, 1} || in.stretch != Point{0, 0.35, 0} || n != 8
                        || in.cells[2] != 8
                        || (in.cells[1] != 16 && in.cells[1] != 32 && in.cells[1] != 64)
                        || in.boundary[2].kind != BoundaryKind::wall
                        || in.boundary[3].kind != BoundaryKind::wall
                        || in.boundary[2].value.velocity != Point{}
                        || in.boundary[3].value.velocity != Point{})))
        throw CollectiveError("unsupported research fixture");
    Hierarchy mesh(in);
    FlowState state(mesh, Point{}, 0.0, 1, in.boundary, nullptr, initial);
    state.check_intermediate_values(false);
    Projection proj(mesh);
    MultiFab a(mesh.boxArray(0), mesh.DistributionMap(0), 3, 1);
    out << std::setprecision(17);
    if (periodic) {
        periodic_test(mesh, state, proj, a, out);
    } else {
        for (int step = 0; step < 100; ++step) {
            momentum(mesh, state, a, 0.12);
            if (step == 0) {
                ReduceOps<ReduceOpSum> ops;
                ReduceData<double> data(ops);
                for (MFIter it(a); it.isValid(); ++it) {
                    const auto m = mesh.metrics(0).view(it);
                    const auto r = a.const_array(it);
                    ops.eval(it.validbox(), data,
                             [=]
                             AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> GpuTuple<double> {
                                 const double v = r(i, j, k, 2);
                                 return {m.volume(IntVect(i, j, k)) * v * v};
                             });
                }
                double initial = get<0>(data.value(ops));
                ParallelDescriptor::ReduceRealSum(initial);
                out << " initial_residual=" << std::sqrt(initial);
            }
            state.begin_trial(dt, (step + 0.5) * dt, TrialStart::overwrite);
            auto& trial = state.edit_trial(0);
            predict(mesh, a, state.current().level(0), trial);
            proj.apply(trial, dt);
            if (!state.finish_trial(true))
                throw CollectiveError("channel step rejected");
        }
        momentum(mesh, state, a, 0.12);
        channel_report(mesh, state, a, out);
        wall_projection(mesh, state, proj, out);
    }
    out << " relative_residual=" << proj.relative_residual();
    out << " steps=" << state.current().clock().step;
}
} // namespace
} // namespace avwis::channel

int main(int argc, char** argv)
{
    return avwis::launch(argc, argv, "test_channel", avwis::channel::run);
}
