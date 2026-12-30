#include "Advance.H"

namespace avwis::channel {
using namespace amrex;

void momentum(const Hierarchy& mesh, const FlowState& state, MultiFab& acceleration, double forcing)
{
    const auto n = mesh.Geom(0).Domain().length();
    const bool walls = !mesh.Geom(0).isPeriodic(1);
    const auto& f = state.current().level(0);
    for (MFIter it(acceleration); it.isValid(); ++it) {
        const auto u = state.velocity(0).const_array(it);
        const auto m = mesh.metrics(0).view(it);
        const auto a = acceleration.array(it);
        GpuArray<MetricView::Field, 3> flux;
        for (int d = 0; d < 3; ++d)
            flux[d] = f.flux[d].const_array(it);
        ParallelFor(
            it.validbox(), 3, [=] AMREX_GPU_DEVICE(int i, int j, int k, int component) noexcept {
                const IntVect p(i, j, k);
                const double value = u(p, component);
                double rhs = 0.0;
                for (int d = 0; d < 3; ++d) {
                    const auto e = IntVect::TheDimensionVector(d);
                    const double h = m.width(d, p);
                    const auto area = m.area(d, p);
                    for (int sign = -1; sign <= 1; sign += 2) {
                        const auto r = p + sign * e;
                        const auto face = sign > 0 ? p + e : p;
                        if (walls && d == 1 && (r[d] < 0 || r[d] >= n[d])) {
                            const auto next = p - sign * e;
                            const double b = h + 0.5 * m.width(d, next);
                            rhs -= viscosity * area[d]
                                   * wall_gradient(0.5 * h, b, value, u(next, component));
                        } else {
                            auto wrapped = r;
                            wrapped[d] = (r[d] + n[d]) % n[d];
                            const double hw = m.width(d, wrapped);
                            const double other = u(r, component);
                            const double transported = (hw * value + h * other) / (h + hw);
                            rhs += viscosity * area[d] * 2.0 * (other - value) / (h + hw)
                                   - sign * flux[d](face) * transported;
                        }
                    }
                }
                a(p, component) = rhs / m.volume(p) + (component == 2 ? forcing : 0.0);
            });
    }
    acceleration.FillBoundary(mesh.Geom(0).periodicity());
}

void predict(const Hierarchy& mesh, const MultiFab& acceleration, const LevelFields& current,
             LevelFields& next)
{
    for (int d = 0; d < 3; ++d) {
        const auto e = IntVect::TheDimensionVector(d);
        const bool periodic = mesh.Geom(0).isPeriodic(d);
        const int n = mesh.Geom(0).Domain().length(d);
        for (MFIter it(next.flux[d]); it.isValid(); ++it) {
            const auto m = mesh.metrics(0).view(it);
            const auto a = acceleration.const_array(it);
            const auto old = current.flux[d].const_array(it);
            const auto q = next.flux[d].array(it);
            ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect p(i, j, k);
                if (!periodic && (p[d] == 0 || p[d] == n)) {
                    q(p) = 0.0;
                    return;
                }
                auto lo = p - e, hi = p;
                if (p[d] == 0)
                    lo[d] = n - 1;
                if (p[d] == n)
                    hi[d] = 0;
                const double hl = m.width(d, lo), hr = m.width(d, hi);
                const auto area = m.area(d, p);
                q(p) = old(p) + dt * area[d] * (hr * a(p - e, d) + hl * a(p, d)) / (hl + hr);
            });
        }
    }
}
} // namespace avwis::channel
