#include "numerics/operators/Momentum.H"
#include "conditions/Profiles.H"
#include "execution/Collective.H"
#include "RunProfile.H"
#include AVWIS_USER_FUNCTIONS

namespace avwis {

using amrex::IntVect;

namespace {
using amrex::RealVect;
using Field = MetricView::Field;

bool mapped_grid(const Hierarchy& mesh)
{
    if (!mesh.metrics(0).skew()) {
        return false;
    }
    const auto& geom = mesh.Geom(0);
    const auto& metrics = mesh.metrics(0);
    if (mesh.finestLevel() != 0 || geom.Domain().shortside() < 4
        || (!metrics.has_nodes() && !geom.isAllPeriodic()) || !metrics.valid_wall_stencil()) {
        throw CollectiveError("mapped momentum requires one level, n >= 4 and valid wall samples");
    }
    return true;
}

// On a skew inlet the two velocity samples project to different points on
// the prescribed profile. Subtract the trace at each projected location.
AMREX_GPU_DEVICE double inlet_trace(const MetricView& m, IntVect face, IntVect c) noexcept
{
    const auto* y = m.inlet[1];
    const int j = face[1];
    const double top = y[m.extent[1]];
    const double h = top - y[0];
    const auto delta = MetricView::center_offset(m.nodes, c, m.node(face));
    const double offset = delta[1];
    const double mid = amrex::min((y[j] - y[0]) + offset, (top - y[j]) - offset) / h;
    return profiles::strip_average(mid, (y[j + 1] - y[j]) / h);
}

AMREX_GPU_DEVICE RealVect
viscous_transfer(const MetricView& m, Field u, int d, IntVect face, int inward, RealVect speed,
                 double viscosity, VelocityProfile profile = VelocityProfile::uniform) noexcept
{
    if (viscosity == 0.0) {
        return RealVect(0.0);
    }
    const auto e = IntVect::TheDimensionVector(d);
    const auto first = inward > 0 ? face : face - e;
    const auto second = first + inward * e;
    const bool varying = profile == VelocityProfile::parabolic_y;
    const auto a =
        MetricView::vector(u, first) - (varying ? inlet_trace(m, face, first) * speed : speed);
    const auto b =
        MetricView::vector(u, second) - (varying ? inlet_trace(m, face, second) * speed : speed);
    const auto r = m.wall_distances(face, d, inward);
    RealVect slope;
    for (int c = 0; c < 3; ++c) {
        slope[c] = wall_gradient(r[0], r[1], a[c], b[c]);
    }
    return (-viscosity * MetricView::norm(m.area(d, face))) * slope;
}

// A zero physical normal derivative does not imply a zero logical
// derivative along an oblique grid line. At either end of an open
// channel differentiate the interior samples, including the skew part.
AMREX_GPU_DEVICE RealVect span(const MetricView& m, Field u, IntVect c, int t) noexcept
{
    const auto e = IntVect::TheDimensionVector(t);
    if (t == 2 && m.inlet[1] && (c[t] == 0 || c[t] == m.extent[t] - 1)) {
        const int sign = c[t] == 0 ? 1 : -1;
        const auto next = sign * e;
        const auto a = MetricView::vector(u, c);
        const auto b = MetricView::vector(u, c + next);
        const auto last = MetricView::vector(u, c + 2 * next);
        return double(sign) * (3. * (b - a) - (last - b));
    }
    return MetricView::vector(u, c + e) - MetricView::vector(u, c - e);
}

// Integrated positive-face transfer into the low cell. Both neighbors use the
// same ordering, including at a periodic seam. Only analytic axis indices wrap.
AMREX_GPU_DEVICE RealVect mapped_transfer(const MetricView& m, Field u, double flux, int d,
                                          IntVect face, double viscosity) noexcept
{
    const auto lo = face - IntVect::TheDimensionVector(d);
    const auto hi = face;
    const auto left = MetricView::vector(u, lo);
    const auto right = MetricView::vector(u, hi);
    RealVect transfer = (-0.5 * flux) * (left + right);
    if (viscosity == 0.0) {
        return transfer;
    }

    auto l = lo;
    auto r = hi;
    if (!m.nodes) {
        if (lo[d] < 0) {
            l[d] = m.extent[d] - 1;
        }
        if (hi[d] == m.extent[d]) {
            r[d] = 0;
        }
    }
    const auto area = m.area(d, face);
    const double vl = m.volume(l);
    const double vr = m.volume(r);
    // The rows of the inverse Jacobian convert logical differences to a
    // Cartesian gradient. Keep all transverse contributions to S dot grad(u).
    for (int t = 0; t < 3; ++t) {
        // The normal difference spans two half cells. On Cartesian nodes
        // use the reciprocal of the center distance, even across a width jump.
        const auto gradient = (t == d && m.nodes) ? (2.0 / (vl + vr)) * area
                                                  : 0.5 * (m.row(t, l) / vl + m.row(t, r) / vr);
        const auto delta = t == d ? right - left : 0.25 * (span(m, u, hi, t) + span(m, u, lo, t));
        transfer += (viscosity * area.dotProduct(gradient)) * delta;
    }
    return transfer;
}
} // namespace

void momentum(const Hierarchy& mesh, const FlowState& state, amrex::MultiFab& acceleration,
              const RunOptions& run)
{
    const auto& current = state.current();
    momentum(mesh, current.level(0), state.velocity(0), current.boundary(), current.clock().time,
             acceleration, run);
}

void momentum(const Hierarchy& mesh, const LevelFields* fields, const amrex::MultiFab& velocity,
              const Boundary& boundary, double time, amrex::MultiFab& acceleration,
              const RunOptions& run)
{
    const bool mapped = mapped_grid(mesh);
    const double viscosity = run.viscosity;
    const bool user_source = run.user_source;
    const amrex::RealVect force(run.force[0], run.force[1], run.force[2]);
    const amrex::RealVect rate(run.rate[0], run.rate[1], run.rate[2]);
    const auto extent = mesh.Geom(0).Domain().length();
    const auto periodic = mesh.Geom(0).isPeriodicArray();
    const bool channel = mesh.metrics(0).has_inlet();
    const auto inlet = boundary[4].profile;
    amrex::GpuArray<bool, 6> wall;
    amrex::GpuArray<amrex::RealVect, 6> wall_velocity;
    for (int side = 0; side < 6; ++side) {
        const auto& bc = boundary[side];
        wall[side] = bc.kind == BoundaryKind::wall;
        if (mapped && !periodic[side / 2] && !wall[side] && !(channel && side >= 4)) {
            throw CollectiveError("mapped momentum requires no-slip walls");
        }
        const auto& u = bc.value.velocity;
        wall_velocity[side] = amrex::RealVect(u[0], u[1], u[2]);
    }

    for (amrex::MFIter it(acceleration); it.isValid(); ++it) {
        const auto u = velocity.const_array(it);
        const auto metrics = mesh.metrics(0).view(it);
        const auto result = acceleration.array(it);
        amrex::GpuArray<MetricView::Field, 3> flux{};
        const bool transport = fields != nullptr;
        if (transport) {
            for (int d = 0; d < 3; ++d) {
                flux[d] = fields->flux[d].const_array(it);
            }
        }

        // All components use the same face geometry, donor and normal flux.
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const IntVect cell(i, j, k);
            const amrex::RealVect value(u(cell, 0), u(cell, 1), u(cell, 2));
            amrex::RealVect rhs(0.0);

            for (int d = 0; d < 3; ++d) {
                const auto step = IntVect::TheDimensionVector(d);
                if (mapped) {
                    const auto hi = cell + step;
                    const double out = transport ? flux[d](hi) : 0.;
                    const double in = transport ? flux[d](cell) : 0.;
                    RealVect pair;
                    if (periodic[d] || hi[d] < extent[d]) {
                        pair = mapped_transfer(metrics, u, out, d, hi, viscosity);
                    } else if (channel && d == 2) {
                        // Zero normal viscous transfer at the exit.
                        pair = (-out) * value;
                    } else {
                        pair = viscous_transfer(
                            metrics, u, d, hi, -1, wall_velocity[2 * d + 1], viscosity);
                    }
                    if (periodic[d] || cell[d] > 0) {
                        pair -= mapped_transfer(metrics, u, in, d, cell, viscosity);
                    } else {
                        const auto speed = wall_velocity[2 * d];
                        const bool entry = channel && d == 2;
                        if (entry) {
                            pair += (in * profiles::scale(inlet, metrics, cell, d)) * speed;
                        }
                        pair += viscous_transfer(metrics, u, d, cell, 1, speed, viscosity,
                                                 entry ? inlet : VelocityProfile::uniform);
                    }
                    rhs += pair;
                    continue;
                }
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
                        const double outward = transport ? sign * flux[d](face) : 0.0;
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
    // A predictor needs neighboring accelerations. The implicit matrix
    // image is consumed on valid cells only and has no ghosts.
    if (acceleration.nGrow() > 0) {
        acceleration.FillBoundary(mesh.Geom(0).periodicity());
    }
}

namespace {
AMREX_GPU_DEVICE double face_area(const MetricView& m, int d, IntVect f) noexcept
{
    const auto area = m.area(d, f);
    return area[d];
}
} // namespace

// On the dual volume about a d-face the normal stencil spans the two
// neighboring cells. Transverse samples lie at cell centers, so each
// integrated flux must first be divided by its own area.
void face_momentum(const Hierarchy& mesh, const LevelFields& fields, const Boundary& boundary,
                   double viscosity, const amrex::MultiFab* center, amrex::MultiFab& result)
{
    const auto periodic = mesh.Geom(0).isPeriodicArray();
    const auto extent = mesh.Geom(0).Domain().length();
    for (int d = 0; d < 3; ++d) {
        const auto normal = IntVect::TheDimensionVector(d);
        amrex::GpuArray<double, 6> wall{};
        for (int side = 0; side < 6; ++side) {
            wall[side] = boundary[side].value.velocity[d];
        }
        for (amrex::MFIter it(result); it.isValid(); ++it) {
            const auto m = mesh.metrics(0).view(it);
            const auto q = fields.flux[d].const_array(it);
            const auto a = center ? center->const_array(it) : Field{};
            const auto out = result.array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect f(i, j, k);
                if (!periodic[d] && f[d] == 0) {
                    out(f, d) = 0.0;
                    return;
                }
                auto lo = f - normal;
                if (lo[d] < 0) {
                    lo[d] = extent[d] - 1;
                }
                const double l = m.width(d, lo);
                const double r = m.width(d, f);
                const double area = face_area(m, d, f);
                const double value = q(f) / area;
                double lap = 2.0 * ((q(f + normal) - q(f)) / r - (q(f) - q(f - normal)) / l)
                             / (area * (l + r));
                for (int t = 0; t < 3; ++t) {
                    if (t == d) {
                        continue;
                    }
                    const auto e = IntVect::TheDimensionVector(t);
                    const double h = m.width(t, f);
                    for (int sign = -1; sign <= 1; sign += 2) {
                        const auto neighbor = f + sign * e;
                        auto donor = neighbor;
                        if (neighbor[t] < 0 || neighbor[t] >= extent[t]) {
                            if (!periodic[t]) {
                                const auto next = f - sign * e;
                                const double speed = wall[2 * t + (sign > 0)];
                                const double second = q(next) / face_area(m, d, next);
                                lap -= wall_gradient(0.5 * h, h + 0.5 * m.width(t, next),
                                                     value - speed, second - speed)
                                       / h;
                                continue;
                            }
                            donor[t] = sign < 0 ? extent[t] - 1 : 0;
                        }
                        const double other = q(neighbor) / face_area(m, d, donor);
                        lap += 2.0 * (other - value) / ((h + m.width(t, donor)) * h);
                    }
                }
                const double transport = a ? (l * a(f - normal, d) + r * a(f, d)) / (l + r) : 0.0;
                out(f, d) = transport + viscosity * lap;
            });
        }
    }
}

namespace {
// An acceleration packed on low faces already includes the impulse mapping.
// Its high duplicate reads the adjacent cell's low-face acceleration.
template <bool on_faces>
void predict_impl(const Hierarchy& mesh, const amrex::MultiFab& acceleration,
                  const LevelFields* current, LevelFields& next, double dt, double weight)
{
    const bool mapped = mapped_grid(mesh);
    for (int d = 0; d < 3; ++d) {
        const auto step = IntVect::TheDimensionVector(d);
        const bool periodic = mesh.Geom(0).isPeriodic(d);
        const int n = mesh.Geom(0).Domain().length(d);
        for (amrex::MFIter it(next.flux[d]); it.isValid(); ++it) {
            const auto metrics = mesh.metrics(0).view(it);
            const auto rhs = acceleration.const_array(it);
            const bool increment = current == nullptr;
            const auto current_flux =
                increment ? MetricView::Field{} : current->flux[d].const_array(it);
            const auto predicted_flux = next.flux[d].array(it);

            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect face(i, j, k);
                const double base = increment ? 0.0 : current_flux(face);
                if (!periodic && (face[d] == 0 || face[d] == n)) {
                    predicted_flux(face) = base;
                    return;
                }

                const auto area = metrics.area(d, face);
                double change;
                if (on_faces) {
                    change = dt * area[d] * rhs(face, d);
                } else if (mapped) {
                    const auto left = MetricView::vector(rhs, face - step);
                    const auto right = MetricView::vector(rhs, face);
                    // Each node cell contributes half its impulse to each adjacent
                    // dual volume. Uniform affine grids have equal volumes.
                    auto mean = 0.5 * (left + right);
                    if (metrics.nodes) {
                        const double vl = metrics.volume(face - step);
                        const double vr = metrics.volume(face);
                        mean = left + (vr / (vl + vr)) * (right - left);
                    }
                    change = dt * area.dotProduct(mean);
                } else {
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
                    // Half of each cell's impulse belongs to this dual volume.
                    change = dt * area[d]
                             * (left_width * rhs(face - step, d) + right_width * rhs(face, d))
                             / (left_width + right_width);
                }
                // The RHS is complete. Each thread reads only the face it overwrites.
                predicted_flux(face) =
                    weight == 1.0 ? base + change
                                  : base + weight * ((predicted_flux(face) - base) + change);
            });
        }
    }
}

} // namespace

void predict_faces(const Hierarchy& mesh, const amrex::MultiFab& acceleration,
                   const LevelFields* current, LevelFields& next, double dt, double weight)
{
    predict_impl<true>(mesh, acceleration, current, next, dt, weight);
}

void predict(const Hierarchy& mesh, const amrex::MultiFab& acceleration, const LevelFields* current,
             LevelFields& next, double dt, double weight)
{
    predict_impl<false>(mesh, acceleration, current, next, dt, weight);
}
} // namespace avwis
