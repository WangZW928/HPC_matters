#include "numerics/operators/Momentum.H"
#include AVWIS_USER_FUNCTIONS

namespace avwis {

using amrex::IntVect;

void momentum(const Hierarchy& mesh, const FlowState& state, amrex::MultiFab& acceleration,
              const RunOptions& run)
{
    const double viscosity = run.viscosity;
    const bool user_source = run.user_source;
    const double time = state.current().clock().time;
    const amrex::RealVect force(run.force[0], run.force[1], run.force[2]);
    const amrex::RealVect rate(run.rate[0], run.rate[1], run.rate[2]);
    const auto extent = mesh.Geom(0).Domain().length();
    const auto periodic = mesh.Geom(0).isPeriodicArray();
    const auto& fields = state.current().level(0);

    for (amrex::MFIter it(acceleration); it.isValid(); ++it) {
        const auto u = state.velocity(0).const_array(it);
        const auto metrics = mesh.metrics(0).view(it);
        const auto result = acceleration.array(it);
        amrex::GpuArray<MetricView::Field, 3> flux;
        for (int d = 0; d < 3; ++d) {
            flux[d] = fields.flux[d].const_array(it);
        }

        amrex::ParallelFor(
            it.validbox(), 3, [=] AMREX_GPU_DEVICE(int i, int j, int k, int component) noexcept {
                const IntVect cell(i, j, k);
                const double value = u(cell, component);
                double rhs = 0.0;

                for (int d = 0; d < 3; ++d) {
                    const auto step = IntVect::TheDimensionVector(d);
                    const double h = metrics.width(d, cell);
                    const auto area = metrics.area(d, cell);
                    for (int sign = -1; sign <= 1; sign += 2) {
                        const auto neighbor = cell + sign * step;
                        const auto face = sign > 0 ? cell + step : cell;
                        const bool outside = neighbor[d] < 0 || neighbor[d] >= extent[d];
                        if (!periodic[d] && d == 1 && outside) {
                            const auto next = cell - sign * step;
                            const double next_distance = h + 0.5 * metrics.width(d, next);
                            rhs -=
                                viscosity * area[d]
                                * wall_gradient(0.5 * h, next_distance, value, u(next, component));
                        } else {
                            // Only the metric index changes. The velocity uses the filled halo.
                            auto donor = neighbor;
                            if (outside) {
                                donor[d] = periodic[d] ? (sign < 0 ? extent[d] - 1 : 0) : cell[d];
                            }
                            const double neighbor_width = metrics.width(d, donor);
                            const double other = u(neighbor, component);
                            const double transported =
                                (neighbor_width * value + h * other) / (h + neighbor_width);
                            rhs +=
                                viscosity * area[d] * 2.0 * (other - value) / (h + neighbor_width)
                                - sign * flux[d](face) * transported;
                        }
                    }
                }

                const double source = user_source
                                          ? user::source(component, metrics.center(cell), time,
                                                         force[component], rate[component])
                                          : force[component] + time * rate[component];
                result(cell, component) = rhs / metrics.volume(cell) + source;
            });
    }
    acceleration.FillBoundary(mesh.Geom(0).periodicity());
}

void predict(const Hierarchy& mesh, const amrex::MultiFab& acceleration, const LevelFields& current,
             LevelFields& next, double dt)
{
    for (int d = 0; d < 3; ++d) {
        const auto step = IntVect::TheDimensionVector(d);
        const bool periodic = mesh.Geom(0).isPeriodic(d);
        const int n = mesh.Geom(0).Domain().length(d);
        for (amrex::MFIter it(next.flux[d]); it.isValid(); ++it) {
            const auto metrics = mesh.metrics(0).view(it);
            const auto rhs = acceleration.const_array(it);
            const auto current_flux = current.flux[d].const_array(it);
            const auto predicted_flux = next.flux[d].array(it);

            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect face(i, j, k);
                if (!periodic && (face[d] == 0 || face[d] == n)) {
                    predicted_flux(face) = current_flux(face);
                    return;
                }

                auto lo = face - step;
                auto hi = face;
                if (face[d] == 0) {
                    lo[d] = n - 1;
                }
                if (face[d] == n) {
                    hi[d] = 0;
                }
                const double left_width = metrics.width(d, lo);
                const double right_width = metrics.width(d, hi);
                const auto area = metrics.area(d, face);
                predicted_flux(face) =
                    current_flux(face)
                    + dt * area[d] * (right_width * rhs(face - step, d) + left_width * rhs(face, d))
                          / (left_width + right_width);
            });
        }
    }
}

} // namespace avwis
