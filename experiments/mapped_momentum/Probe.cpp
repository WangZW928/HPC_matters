#include "execution/Collective.H"
#include "execution/Launch.H"
#include "execution/MaxAndSums.H"
#include "numerics/operators/Momentum.H"
#include "numerics/projection/Projection.H"
#include <AMReX_Reduce.H>
#include <algorithm>
#include <iomanip>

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

void probe(const avwis::Inputs& in, std::ostream& out)
{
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
