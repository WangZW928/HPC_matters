#include "execution/Collective.H"
#include "execution/Launch.H"
#include "numerics/projection/Projection.H"
#include <AMReX_Reduce.H>
#include <AMReX_Utility.H>
#include <iomanip>

namespace {

using amrex::IntVect;
using avwis::MetricView;

// The three modes satisfy periodic x,z and a zero normal derivative on both
// y walls. Symmetric y coordinates give zero arithmetic mean on the cells.
AMREX_GPU_HOST_DEVICE double pressure(const MetricView& metrics, IntVect cell) noexcept
{
    const auto c = metrics.center(cell);
    return std::cos(0.25 * c[0]) * std::cos(1.5707963267948966 * c[1]) * std::cos(2.0 * c[2] / 3.0);
}

void probe(const avwis::Inputs& in, std::ostream& out)
{
    if (in.periodic != avwis::Index{1, 0, 1} || in.grid_format != "xyz" || in.refined()
        || in.boundary[2].kind != avwis::BoundaryKind::wall
        || in.boundary[3].kind != avwis::BoundaryKind::wall) {
        throw avwis::CollectiveError("expected a single orthogonal channel");
    }
    avwis::Hierarchy mesh(in);
    avwis::LevelFields fields(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    avwis::RunOptions options;
    constexpr double dt = 0.0003125;
    options.dt = dt;
    for (int d = 0; d < 3; ++d) {
        const auto step = IntVect::TheDimensionVector(d);
        const int n = in.cells[d];
        auto& flux = fields.flux[d];
        for (amrex::MFIter it(flux); it.isValid(); ++it) {
            const auto q = flux.array(it);
            const auto m = mesh.metrics(0).view(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect face(i, j, k);
                if (d == 1 && (j == 0 || j == n)) {
                    q(face) = 0.0;
                    return;
                }
                auto lo = face - step;
                auto hi = face;
                lo[d] = (lo[d] + n) % n;
                hi[d] %= n;
                const double gap = 0.5 * (m.width(d, lo) + m.width(d, hi));
                const auto area = m.area(d, face);
                q(face) = dt * area[d] * (pressure(m, hi) - pressure(m, lo)) / gap;
            });
        }
    }
    avwis::Projection projection(mesh);
    amrex::Gpu::streamSynchronizeAll();
    const double start = amrex::second();
    const auto result = projection.apply(fields, options);
    amrex::Gpu::streamSynchronizeAll();
    double elapsed = amrex::second() - start;
    amrex::ParallelDescriptor::ReduceRealMax(elapsed);

    amrex::ReduceOps<amrex::ReduceOpMax, amrex::ReduceOpMax, amrex::ReduceOpMax> ops;
    amrex::ReduceData<double, double, double> data(ops);
    using Result = decltype(data)::Type;
    for (amrex::MFIter it(fields.pressure); it.isValid(); ++it) {
        const auto p = fields.pressure.const_array(it);
        const auto x = fields.flux[0].const_array(it);
        const auto y = fields.flux[1].const_array(it);
        const auto z = fields.flux[2].const_array(it);
        const amrex::GpuArray<MetricView::Field, 3> flux{x, y, z};
        const auto m = mesh.metrics(0).view(it);
        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const IntVect c(i, j, k);
            const double net =
                (x(i + 1, j, k) - x(c)) + (y(i, j + 1, k) - y(c)) + (z(i, j, k + 1) - z(c));
            const double div = std::abs(net) / m.volume(c);
            const double error = std::abs(p(c) - pressure(m, c));
            // Check both copies at box interfaces, including the periodic seam.
            double speed = 0.0;
            for (int d = 0; d < 3; ++d) {
                const auto hi = c + IntVect::TheDimensionVector(d);
                const auto area = m.area(d, c);
                const double lower = std::abs(flux[d](c)) / area[d];
                const double upper = std::abs(flux[d](hi)) / area[d];
                speed = std::isfinite(lower) && std::isfinite(upper)
                            ? amrex::max(speed, amrex::max(lower, upper))
                            : 1.e300;
            }
            return {
                std::isfinite(error) ? error : 1.e300, std::isfinite(div) ? div : 1.e300, speed};
        });
    }
    const auto values = data.value(ops);
    double errors[]{amrex::get<0>(values), amrex::get<1>(values), amrex::get<2>(values)};
    amrex::ParallelDescriptor::ReduceRealMax(errors, 3);
    if (!(errors[0] <= 5.e-12 && errors[1] <= 5.e-12 && errors[2] <= 5.e-12
          && result.iterations > 0)) {
        throw avwis::CollectiveError("channel gradient recovery failed");
    }
    out << std::setprecision(17) << " nx=" << in.cells[0] << " ny=" << in.cells[1]
        << " nz=" << in.cells[2] << " max_aspect=" << mesh.metrics(0).quality().max_aspect
        << " iterations=" << result.iterations << " relative_residual=" << result.relative_residual
        << " pressure_error=" << errors[0] << " divergence=" << errors[1]
        << " face_speed=" << errors[2] << " cold_seconds=" << elapsed;
}

} // namespace

int main(int argc, char** argv)
{
    return avwis::launch(argc, argv, "channel_projection", probe);
}
