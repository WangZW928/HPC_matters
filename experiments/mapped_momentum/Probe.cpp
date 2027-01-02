#include "execution/Collective.H"
#include "execution/Launch.H"
#include "execution/MaxAndSums.H"
#include "numerics/operators/Halo.H"
#include "numerics/operators/Momentum.H"
#include "numerics/projection/Projection.H"
#include "numerics/time/Explicit.H"
#include "simulation/Run.H"
#include <AMReX_Reduce.H>
#include <algorithm>
#include <iomanip>
#include <string_view>

namespace {
using amrex::IntVect;
using amrex::RealVect;
using avwis::MetricView;
using Faces = amrex::GpuArray<MetricView::Field, 3>;

constexpr double dt = 0.015625;
constexpr double nu = 0.01;
constexpr double tau = 6.28318530717958647693;

// u = drift + amplitude * sin(k.x), with k.amplitude = 0. Integrate
// curl(potential * cos(k.x)) around the four straight edges of each face.
struct Wave {
    RealVect drift;
    RealVect amplitude;
    RealVect k;
    RealVect potential;

    AMREX_GPU_DEVICE double edge(RealVect a, RealVect b) const noexcept
    {
        const auto delta = b - a;
        const double h = 0.5 * k.dotProduct(delta);
        const double sinc = h == 0.0 ? 1.0 : std::sin(h) / h;
        return potential.dotProduct(delta) * std::cos(0.5 * k.dotProduct(a + b)) * sinc;
    }

    AMREX_GPU_DEVICE RealVect advection(RealVect x) const noexcept
    {
        return (-k.dotProduct(drift) * std::cos(k.dotProduct(x))) * amplitude;
    }

    AMREX_GPU_DEVICE RealVect diffusion(RealVect x) const noexcept
    {
        return (-nu * k.dotProduct(k) * std::sin(k.dotProduct(x))) * amplitude;
    }
};

void seed_wave(const avwis::Hierarchy& mesh, avwis::LevelFields& fields, Wave w)
{
    for (int d = 0; d < 3; ++d) {
        const auto a = IntVect::TheDimensionVector((d + 1) % 3);
        const auto b = IntVect::TheDimensionVector((d + 2) % 3);
        for (amrex::MFIter it(fields.flux[d]); it.isValid(); ++it) {
            const auto m = mesh.metrics(0).view(it);
            const auto q = fields.flux[d].array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect f(i, j, k);
                const auto x = m.node(f);
                const auto y = m.node(f + a);
                const auto z = m.node(f + a + b);
                const auto v = m.node(f + b);
                q(f) = w.drift.dotProduct(m.area(d, f)) + w.edge(x, y) + w.edge(y, z) + w.edge(z, v)
                       + w.edge(v, x);
            });
        }
    }
}

Faces faces(const avwis::LevelFields& fields, const amrex::MFIter& it)
{
    return {fields.flux[0].const_array(it), fields.flux[1].const_array(it),
            fields.flux[2].const_array(it)};
}

AMREX_GPU_DEVICE double face_error(const MetricView& m, int d, IntVect f, double change, Wave wave,
                                   RealVect force) noexcept
{
    const auto a = IntVect::TheDimensionVector((d + 1) % 3);
    const auto b = IntVect::TheDimensionVector((d + 2) % 3);
    const auto x = 0.25 * (m.node(f) + m.node(f + a) + m.node(f + a + b) + m.node(f + b));
    const auto area = m.area(d, f);
    const auto exact = wave.advection(x) + wave.diffusion(x) + force;
    return avwis::finite_magnitude((change / dt - exact.dotProduct(area)) / MetricView::norm(area));
}

void measure(const avwis::Hierarchy& mesh, const avwis::FlowState& state, Wave wave, RealVect force,
             const amrex::MultiFab& inviscid, const amrex::MultiFab& total,
             const avwis::LevelFields& predicted, std::ostream& out, bool uniform)
{
    using Max = amrex::ReduceOpMax;
    using Sum = amrex::ReduceOpSum;
    amrex::ReduceOps<Max, Max, Max, Max, Sum, Sum, Sum> ops;
    amrex::ReduceData<double, double, double, double, double, double, double> data(ops);
    using Result = decltype(data)::Type;
    for (amrex::MFIter it(total); it.isValid(); ++it) {
        const auto m = mesh.metrics(0).view(it);
        const auto q = faces(state.current().level(0), it);
        const auto next = faces(predicted, it);
        const auto adv = inviscid.const_array(it);
        const auto acc = total.const_array(it);
        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const IntVect c(i, j, k);
            const auto x = m.center(c);
            const auto a = MetricView::vector(adv, c);
            const auto b = MetricView::vector(acc, c);
            const auto net = m.volume(c) * (b - force);
            double error = 0.;
            double div = 0.;
            for (int d = 0; d < 3; ++d) {
                div += q[d](c + IntVect::TheDimensionVector(d)) - q[d](c);
                for (int side = 0; side < 2; ++side) {
                    const auto f = c + side * IntVect::TheDimensionVector(d);
                    error =
                        amrex::max(error, face_error(m, d, f, next[d](f) - q[d](f), wave, force));
                }
            }
            return {avwis::finite_magnitude((a - wave.advection(x)).vectorLength()),
                    avwis::finite_magnitude((b - a - force - wave.diffusion(x)).vectorLength()),
                    error,
                    avwis::finite_magnitude(div / m.volume(c)),
                    net[0],
                    net[1],
                    net[2]};
        });
    }
    const auto result = data.value(ops);
    double errors[]{
        amrex::get<0>(result), amrex::get<1>(result), amrex::get<2>(result), amrex::get<3>(result)};
    double balance[]{amrex::get<4>(result), amrex::get<5>(result), amrex::get<6>(result)};
    amrex::ParallelDescriptor::ReduceRealMax(errors, 4);
    amrex::ParallelDescriptor::ReduceRealSum(balance, 3);
    for (double value : balance) {
        if (!(std::abs(value) < 1.e-11)) {
            throw avwis::CollectiveError("net momentum transfer");
        }
    }
    if (!(errors[3] < 1.e-10)) {
        throw avwis::CollectiveError("non-solenoidal input flux");
    }
    if (uniform) {
        const double worst = std::max({errors[0], errors[1], errors[2]});
        if (!(worst < 1.e-10)) {
            throw avwis::CollectiveError("changed free stream or incorrect area projection");
        }
        out << " free=" << worst;
    } else {
        out << " advection=" << errors[0] << " diffusion=" << errors[1] << " face=" << errors[2]
            << " divergence=" << errors[3] << " net="
            << std::max({std::abs(balance[0]), std::abs(balance[1]), std::abs(balance[2])});
    }
}

// Compare each predicted copy with its owner's original value before any
// refresh can hide a disagreement. This scratch field is probe-only.
void check_copies(const avwis::LevelFields& predicted, const amrex::Periodicity& period)
{
    for (const auto& q : predicted.flux) {
        amrex::MultiFab owner(q.boxArray(), q.DistributionMap(), 1, 0);
        amrex::MultiFab::Copy(owner, q, 0, 0, 1, 0);
        owner.OverrideSync(period);
        amrex::MultiFab::Subtract(owner, q, 0, 0, 1, 0);
        if (!owner.is_finite(0, 1, 0) || owner.norm0() != 0.) {
            throw avwis::CollectiveError("inconsistent predicted face copies");
        }
    }
}

template <class F> void require_rejection(F attempt, std::string_view reason)
{
    int rejected = 0;
    try {
        attempt();
    } catch (const avwis::CollectiveError& error) {
        rejected = error.what() == reason;
    }
    amrex::ParallelDescriptor::ReduceIntMin(rejected);
    if (!rejected) {
        throw avwis::CollectiveError("accepted an unsupported mapped channel");
    }
}

// One outlet strip carries an extra roundoff-sized flux. Only the root
// regards it as roundoff, but every rank must reject it before any write.
void check_roundoff(const avwis::Hierarchy& mesh, const avwis::Inputs& in)
{
    avwis::Projection projection(mesh, in.boundary);
    avwis::LevelFields fields(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    fields.pressure.setVal(0.);
    fields.flux[0].setVal(0.);
    fields.flux[1].setVal(0.);
    auto& flux = fields.flux[2];
    flux.setVal(1. / (in.cells[0] * in.cells[1]));
    const IntVect pivot(0, 0, in.cells[2]);
    for (amrex::MFIter it(flux); it.isValid(); ++it) {
        if (it.validbox().contains(pivot)) {
            const auto q = flux.array(it);
            amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int) noexcept {
                q(pivot) += 0x1p-50;
            });
        }
    }
    auto run = in.run;
    run.dt = 1.;
    run.bulk = amrex::ParallelDescriptor::IOProcessor() ? 1. : 0.001;
    require_rejection(
        [&] {
            projection.apply(fields, run);
        },
        "incompatible outlet flux");
}

void check_channel_interfaces(const avwis::Hierarchy& mesh, const avwis::Inputs& in)
{
    constexpr auto invalid = "invalid or inconsistent mapped pressure boundary";
    auto check = in;
    check.run.steps = 0;
    const avwis::Hierarchy startup(check);
    require_rejection(
        [&] {
            avwis::Projection missing(startup, check.boundary);
        },
        invalid);
    require_rejection(
        [&] {
            avwis::Projection omitted(mesh);
        },
        invalid);
    if (amrex::ParallelDescriptor::NProcs() > 1) {
        auto bc = in.boundary;
        const bool pressure = bc[5].kind == avwis::BoundaryKind::pressure;
        bc[5].value.pressure = 0.;
        if (!amrex::ParallelDescriptor::IOProcessor()) {
            bc[5].kind = avwis::BoundaryKind::pressure;
            bc[5].value.pressure = pressure ? 2. : 0.;
        }
        require_rejection(
            [&] {
                avwis::Projection different(mesh, bc);
            },
            invalid);
        if (!pressure) {
            check_roundoff(mesh, in);
        }
    }
    avwis::FlowState state(mesh, in);
    auto implicit = in;
    implicit.run.integrator = avwis::Integrator::imex;
    require_rejection(
        [&] {
            avwis::evolve(mesh, state, implicit);
        },
        "invalid or inconsistent fixed schedule");
    require_rejection(
        [&] {
            avwis::ExplicitStepper step(mesh, implicit.run, in.boundary);
        },
        "mapped inlet requires explicit time integration");
    if (state.current().clock().step || state.previous()) {
        throw avwis::CollectiveError("rejected channel changed accepted state");
    }
}

// The y faces are oblique. Check the reflection at each y node, including
// the intersections with the two walls, using the actual state halos.
double inlet_halo(const avwis::Hierarchy& mesh, const avwis::Inputs& in)
{
    const avwis::BoundaryFunction sample = [](int side, const avwis::BoundarySide& bc, double,
                                              double time) noexcept {
        auto value = bc.value;
        if (side == 5 && bc.kind == avwis::BoundaryKind::pressure) {
            value.pressure = time;
        }
        return value;
    };
    avwis::FlowState state(mesh, in, sample);
    const auto& flux = state.current().level(0).flux[1];
    const double h = 1. / in.cells[1];
    amrex::ReduceOps<amrex::ReduceOpMax> ops;
    amrex::ReduceData<double> data(ops);
    using Result = decltype(data)::Type;
    for (amrex::MFIter it(flux); it.isValid(); ++it) {
        auto box = it.validbox();
        if (box.smallEnd(2) != 0) {
            continue;
        }
        const auto m = mesh.metrics(0).view(it);
        const auto q = flux.const_array(it);
        ops.eval(
            box.setRange(2, 0), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
                const double y = j * h;
                const auto area = m.area(1, IntVect(i, j, k));
                const double target = 6. * y * (1. - y) * area[2];
                return {avwis::finite_magnitude(0.5 * (q(i, j, -1) + q(i, j, 0)) - target)};
            });
    }
    double error = amrex::get<0>(data.value(ops));
    amrex::ParallelDescriptor::ReduceRealMax(error);
    require_rejection(
        [&] {
            avwis::evolve(mesh, state, in);
        },
        "invalid or inconsistent fixed schedule");
    if (state.current().clock().step || state.previous()) {
        throw avwis::CollectiveError("accepted mapped outlet callback");
    }
    return error;
}

// Prescribe the quadratic strip averages only on valid cells. The real
// halo fill and the two end stencils must preserve the viscous derivative.
void inlet_viscosity(const avwis::Inputs& in, std::ostream& out)
{
    avwis::Hierarchy mesh(in);
    check_channel_interfaces(mesh, in);
    const double h = 1. / in.cells[1];
    amrex::MultiFab velocity(mesh.boxArray(0), mesh.DistributionMap(0), 3, 1);
    amrex::MultiFab result(mesh.boxArray(0), mesh.DistributionMap(0), 3, 0);
    for (amrex::MFIter it(velocity); it.isValid(); ++it) {
        const auto u = velocity.array(it);
        const auto m = mesh.metrics(0).view(it);
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const auto center = m.center(IntVect(i, j, k));
            const double y = center[1];
            u(i, j, k, 0) = 0.;
            u(i, j, k, 1) = 0.;
            u(i, j, k, 2) = 6. * y * (1. - y) - 0.5 * h * h;
        });
    }
    avwis::fill_velocity(mesh, 0, velocity, in.boundary);
    avwis::RunOptions run;
    run.viscosity = nu;
    avwis::momentum(mesh, nullptr, velocity, in.boundary, 0., result, run);
    amrex::ReduceOps<amrex::ReduceOpMax> ops;
    amrex::ReduceData<double> data(ops);
    using Result = decltype(data)::Type;
    auto strip = mesh.Geom(0).Domain();
    strip.grow(1, -1);
    for (amrex::MFIter it(result); it.isValid(); ++it) {
        const auto a = result.const_array(it);
        const auto box = it.validbox() & strip;
        if (box.ok()) {
            ops.eval(box, data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
                return {avwis::finite_magnitude(a(i, j, k, 2) + 12. * nu)};
            });
        }
    }
    double error = amrex::get<0>(data.value(ops));
    amrex::ParallelDescriptor::ReduceRealMax(error);
    const auto halo = inlet_halo(mesh, in);
    out << " channel_diffusion=" << error << " inlet_halo=" << halo;
}

void probe(const avwis::Inputs& in, std::ostream& out)
{
    if (in.periodic == avwis::Index{1, 0, 0}
        && in.boundary[4].profile == avwis::VelocityProfile::parabolic_y
        && in.grid_format == "binary" && in.run.steps > 0) {
        return inlet_viscosity(in, out);
    }
    // The seed uses level-zero geometry, including for high-side face nodes.
    if (in.refined() || in.periodic != avwis::Index{1, 1, 1}
        || *std::min_element(in.cells.begin(), in.cells.end()) < 4) {
        throw avwis::CollectiveError(
            "mapped momentum requires one periodic level with at least four cells per axis");
    }
    if (in.grid_format != "binary" && in.grid_format != "grid"
        && !(in.grid_format == "analytic" && in.shear != 0. && in.stretch == avwis::Point{}
             && in.length == avwis::Point{1., 1., 1.})) {
        throw avwis::CollectiveError("expected mapped nodes or unit affine shear");
    }
    avwis::Hierarchy mesh(in);
    avwis::Projection projection(mesh);
    const RealVect k = tau * RealVect(1., 1. - in.shear, 1.);
    const RealVect drift(.25, -.125, .375);
    const RealVect force(.125, -.25, .0625);
    amrex::MultiFab inviscid(mesh.boxArray(0), mesh.DistributionMap(0), 3, 1);
    amrex::MultiFab total(mesh.boxArray(0), mesh.DistributionMap(0), 3, 1);
    avwis::LevelFields predicted(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    out << std::setprecision(17) << " nx=" << in.cells[0] << " grid=" << in.grid_format
        << " shear=" << in.shear;
    for (bool uniform : {true, false}) {
        const auto amplitude = uniform ? RealVect(0.) : .125 * RealVect(1., 1., in.shear - 2.);
        const Wave wave{drift, amplitude, k, k.crossProduct(amplitude) / k.dotProduct(k)};
        const auto seed = [&](const avwis::Hierarchy& h, int, avwis::LevelFields& fields,
                              avwis::Clock&) {
            seed_wave(h, fields, wave);
        };
        avwis::FlowState state(mesh, {}, 0., 1, in.boundary, nullptr, seed);
        avwis::RunOptions run;
        avwis::momentum(mesh, state, inviscid, run);
        run.viscosity = nu;
        run.force = {force[0], force[1], force[2]};
        avwis::momentum(mesh, state, total, run);
        projection.predict_centers(total, &state.current().level(0), predicted, dt);
        check_copies(predicted, mesh.Geom(0).periodicity());
        measure(mesh, state, wave, force, inviscid, total, predicted, out, uniform);
    }
}
} // namespace

int main(int argc, char** argv)
{
    return avwis::launch(argc, argv, "mapped_momentum", probe);
}
