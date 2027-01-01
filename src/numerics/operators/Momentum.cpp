#include "numerics/operators/Momentum.H"
#include "RunProfile.H"
#include AVWIS_USER_FUNCTIONS

namespace avwis {

using amrex::IntVect;

void momentum(const Hierarchy& mesh, const FlowState& state, amrex::MultiFab& acceleration,
              const RunOptions& run)
{
    const auto& current = state.current();
    momentum(mesh, current.level(0), state.velocity(0), current.boundary(), current.clock().time,
             acceleration, run);
}

void momentum(const Hierarchy& mesh, const LevelFields& fields, const amrex::MultiFab& velocity,
              const Boundary& boundary, double time, amrex::MultiFab& acceleration,
              const RunOptions& run)
{
    const double viscosity = run.viscosity;
    const bool user_source = run.user_source;
    const amrex::RealVect force(run.force[0], run.force[1], run.force[2]);
    const amrex::RealVect rate(run.rate[0], run.rate[1], run.rate[2]);
    const auto extent = mesh.Geom(0).Domain().length();
    const auto periodic = mesh.Geom(0).isPeriodicArray();
    amrex::GpuArray<bool, 6> wall;
    amrex::GpuArray<amrex::RealVect, 6> wall_velocity;
    for (int side = 0; side < 6; ++side) {
        const auto& bc = boundary[side];
        wall[side] = bc.kind == BoundaryKind::wall;
        const auto& u = bc.value.velocity;
        wall_velocity[side] = amrex::RealVect(u[0], u[1], u[2]);
    }

    for (amrex::MFIter it(acceleration); it.isValid(); ++it) {
        const auto u = velocity.const_array(it);
        const auto metrics = mesh.metrics(0).view(it);
        const auto result = acceleration.array(it);
        amrex::GpuArray<MetricView::Field, 3> flux;
        for (int d = 0; d < 3; ++d) {
            flux[d] = fields.flux[d].const_array(it);
        }

        // All components use the same face geometry, donor and normal flux.
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const IntVect cell(i, j, k);
            const amrex::RealVect value(u(cell, 0), u(cell, 1), u(cell, 2));
            amrex::RealVect rhs(0.0);

            for (int d = 0; d < 3; ++d) {
                const auto step = IntVect::TheDimensionVector(d);
                const double h = metrics.width(d, cell);
                const auto area = metrics.area(d, cell);
                for (int sign = -1; sign <= 1; sign += 2) {
                    const auto neighbor = cell + sign * step;
                    const auto face = sign > 0 ? cell + step : cell;
                    const bool outside = neighbor[d] < 0 || neighbor[d] >= extent[d];
                    const int side = 2 * d + (sign > 0);
                    if (outside && !periodic[d] && wall[side]) {
                        const auto next = cell - sign * step;
                        const double next_distance = h + 0.5 * metrics.width(d, next);
                        for (int c = 0; c < 3; ++c) {
                            const double speed = wall_velocity[side][c];
                            rhs[c] -= viscosity * area[d]
                                      * wall_gradient(0.5 * h, next_distance, value[c] - speed,
                                                      u(next, c) - speed);
                        }
                    } else {
                        // Only the metric index changes. The velocity uses the filled halo.
                        auto donor = neighbor;
                        if (outside) {
                            donor[d] = periodic[d] ? (sign < 0 ? extent[d] - 1 : 0) : cell[d];
                        }
                        const double neighbor_width = metrics.width(d, donor);
                        const double outward = sign * flux[d](face);
                        for (int c = 0; c < 3; ++c) {
                            const double other = u(neighbor, c);
                            const double transported =
                                (neighbor_width * value[c] + h * other) / (h + neighbor_width);
                            rhs[c] += viscosity * area[d] * 2.0 * (other - value[c])
                                          / (h + neighbor_width)
                                      - outward * transported;
                        }
                    }
                }
            }

            const double volume = metrics.volume(cell);
            for (int c = 0; c < 3; ++c) {
                const double source =
                    user_source ? user::source(c, metrics.center(cell), time, force[c], rate[c])
                                : force[c] + time * rate[c];
                result(cell, c) = rhs[c] / volume + source;
            }
        });
    }
    acceleration.FillBoundary(mesh.Geom(0).periodicity());
}

void predict(const Hierarchy& mesh, const amrex::MultiFab& acceleration, const LevelFields& current,
             LevelFields& next, double dt, double weight)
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
                const double change =
                    dt * area[d] * (right_width * rhs(face - step, d) + left_width * rhs(face, d))
                    / (left_width + right_width);
                const double base = current_flux(face);
                // The RHS is complete. Each thread reads only the face it overwrites.
                predicted_flux(face) =
                    weight == 1.0 ? base + change
                                  : base + weight * ((predicted_flux(face) - base) + change);
            });
        }
    }
}

} // namespace avwis
