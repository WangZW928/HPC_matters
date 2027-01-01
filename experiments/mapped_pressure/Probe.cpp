#include "execution/Collective.H"
#include "execution/Launch.H"
#include "numerics/projection/Projection.H"
#include <AMReX_Reduce.H>
#include <iomanip>

namespace {
using amrex::IntVect;
using Vec = amrex::GpuArray<double, 3>;
constexpr double tau = 6.28318530717958647693;

// Mode cos(2 pi (X/Lx + Y/Ly)). The Fourier symbols give the injected
// gradient independently of the pressure stencil and its ghost cells.
struct Wave {
    double tx;
    double ty;
    Vec area;
    Vec drift;
    Vec symbol;

    AMREX_GPU_HOST_DEVICE double phase(IntVect c) const noexcept
    {
        return tx * (c[0] + .5) + ty * (c[1] + .5);
    }
};

Wave wave(const avwis::Inputs& in, bool discrete)
{
    const double s = in.shear;
    const double tx = tau / in.cells[0];
    const double ty = tau / in.cells[1];
    const double hx = in.length[0] / in.cells[0];
    const double hy = in.length[1] / in.cells[1];
    const double hz = in.length[2] / in.cells[2];
    const double x = discrete ? 2 * std::sin(tx / 2) / hx : tx / hx;
    const double y = discrete ? 2 * std::sin(ty / 2) / hy : ty / hy;
    const double average = discrete ? std::cos(tx / 2) * std::cos(ty / 2) : 1.;
    return {tx,
            ty,
            {hy * hz, hx * hz, hx * hy},
            {.25 + .125 * s, -.125, .0625},
            {(1 + s * s) * x - s * average * y, y - s * average * x, 0.}};
}

void inject(avwis::LevelFields& fields, Wave w, double amplitude, double dt)
{
    for (int d = 0; d < 3; ++d) {
        const double shift = d == 0 ? .5 * w.tx : (d == 1 ? .5 * w.ty : 0.);
        for (amrex::MFIter it(fields.flux[d]); it.isValid(); ++it) {
            const auto q = fields.flux[d].array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect f(i, j, k);
                q(f) = w.area[d]
                       * (w.drift[d] - dt * amplitude * w.symbol[d] * std::sin(w.phase(f) - shift));
            });
        }
    }
}

Vec errors(const avwis::LevelFields& fields, Wave w, double amplitude, double dt)
{
    amrex::ReduceOps<amrex::ReduceOpMax, amrex::ReduceOpMax, amrex::ReduceOpMax> ops;
    amrex::ReduceData<double, double, double> data(ops);
    using Result = decltype(data)::Type;
    for (amrex::MFIter it(fields.pressure); it.isValid(); ++it) {
        const auto p = fields.pressure.const_array(it);
        const amrex::GpuArray<avwis::MetricView::Field, 3> q{fields.flux[0].const_array(it),
                                                             fields.flux[1].const_array(it),
                                                             fields.flux[2].const_array(it)};
        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const IntVect c(i, j, k);
            double net = 0.;
            double err = 0.;
            for (int d = 0; d < 3; ++d) {
                const double lo = q[d](c);
                const double hi = q[d](c + IntVect::TheDimensionVector(d));
                net += hi - lo;
                err = amrex::max(err, avwis::finite_magnitude((lo / w.area[d] - w.drift[d]) / dt));
                err = amrex::max(err, avwis::finite_magnitude((hi / w.area[d] - w.drift[d]) / dt));
            }
            const double volume = std::sqrt(w.area[0] * w.area[1] * w.area[2]);
            return {avwis::finite_magnitude(p(c) - amplitude * std::cos(w.phase(c))), err,
                    avwis::finite_magnitude(net / volume)};
        });
    }
    const auto values = data.value(ops);
    Vec result{amrex::get<0>(values), amrex::get<1>(values), amrex::get<2>(values)};
    amrex::ParallelDescriptor::ReduceRealMax(result.data(), 3);
    return result;
}

void probe(const avwis::Inputs& in, std::ostream& out)
{
    if (in.refined() || in.periodic != avwis::Index{1, 1, 1} || in.grid_format != "analytic"
        || in.stretch != avwis::Point{}
        || *std::min_element(in.cells.begin(), in.cells.end()) < 4) {
        throw avwis::CollectiveError("expected uniform periodic axes");
    }
    avwis::Hierarchy mesh(in);
    avwis::Projection projection(mesh);
    avwis::LevelFields fields(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    avwis::RunOptions run;
    run.dt = .000125;
    const auto w = wave(in, true);
    inject(fields, w, 0., run.dt);
    const auto free_stream = projection.apply(fields, run);
    const auto free_error = errors(fields, w, 0., run.dt);
    if (free_stream.iterations != 0 || free_error[0] != 0 || free_error[1] > 1.e-11
        || free_error[2] != 0) {
        throw avwis::CollectiveError("free stream changed");
    }
    inject(fields, w, 1., run.dt);
    auto limited = run;
    limited.max_iter = 1;
    int failed = 0;
    try {
        projection.apply(fields, limited);
    } catch (const avwis::CollectiveError&) {
        failed = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMin(failed);
    if (!failed) {
        throw avwis::CollectiveError("missing iteration budget rejection");
    }
    inject(fields, w, 1., run.dt);
    const auto cold = projection.apply(fields, run);
    const auto first = errors(fields, w, 1., run.dt);
    amrex::MultiFab base(mesh.boxArray(0), mesh.DistributionMap(0), 1, 1);
    amrex::MultiFab::Copy(base, fields.pressure, 0, 0, 1, 1);
    inject(fields, w, -.5, run.dt);
    const auto next = projection.increment(fields, run, base);
    const auto second = errors(fields, w, -.5, run.dt);
    for (const auto& e : {first, second}) {
        if (!(e[0] < 5.e-11 && e[1] < 5.e-10 && e[2] < 5.e-11)) {
            throw avwis::CollectiveError("discrete pressure or face correction mismatch");
        }
    }
    inject(fields, wave(in, false), 1., run.dt);
    const auto continuous = projection.apply(fields, run);
    const auto error = errors(fields, w, 1., run.dt);
    if (!(error[0] > 0 && std::isfinite(error[0]) && std::isfinite(error[1])
          && error[2] < 5.e-11)) {
        throw avwis::CollectiveError("invalid continuous pressure wave");
    }
    out << std::setprecision(17) << " nx=" << in.cells[0] << " shear=" << in.shear
        << " free=" << free_error[1] << " pressure=" << first[0] << " incremental=" << second[0]
        << " gradient=" << std::max(first[1], second[1])
        << " divergence=" << std::max(first[2], second[2]) << " iterations=" << cold.iterations
        << " residual="
        << std::max({cold.relative_residual, next.relative_residual, continuous.relative_residual})
        << " wave_pressure=" << error[0] << " wave_gradient=" << error[1];
}
} // namespace

int main(int argc, char** argv)
{
    return avwis::launch(argc, argv, "mapped_pressure", probe);
}
