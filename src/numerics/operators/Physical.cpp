#include "conditions/Profiles.H"
#include "numerics/operators/Halo.H"

namespace avwis {
namespace {

using amrex::IntVect;
using amrex::RealVect;

// Do not clamp periodic indices. Their donors were exchanged by FillBoundary.
// Compact axes need wrapped coordinates for areas. Mapped areas have one halo.
struct Domain {
    IntVect extent;
    IntVect periodic;
    amrex::GpuArray<BoundaryKind, 6> kind;
    amrex::GpuArray<RealVect, 6> velocity;
    amrex::GpuArray<double, 6> pressure;
    amrex::GpuArray<bool, 6> parabolic;

    Domain(const amrex::Geometry& geom, const Boundary& bc) : extent(geom.Domain().length())
    {
        for (int d = 0; d < 3; ++d) {
            periodic[d] = geom.isPeriodic(d);
        }
        for (int side = 0; side < 6; ++side) {
            const auto& u = bc[side].value.velocity;
            kind[side] = bc[side].kind;
            parabolic[side] = bc[side].parabolic;
            velocity[side] = RealVect(u[0], u[1], u[2]);
            pressure[side] = bc[side].value.pressure;
        }
    }

    AMREX_GPU_HOST_DEVICE IntVect donor(IntVect index, int face = -1) const noexcept
    {
        for (int d = 0; d < 3; ++d) {
            if (!periodic[d]) {
                index[d] = amrex::max(0, amrex::min(index[d], extent[d] - 1 + (d == face)));
            }
        }
        return index;
    }

    AMREX_GPU_HOST_DEVICE RealVect area(const MetricView& metrics, int d,
                                        IntVect index) const noexcept
    {
        if (!metrics.nodes) {
            for (int axis = 0; axis < 3; ++axis) {
                if (periodic[axis]) {
                    if (index[axis] < 0) {
                        index[axis] += extent[axis];
                    }
                    if (index[axis] >= extent[axis]) {
                        index[axis] -= extent[axis];
                    }
                }
            }
        }
        return metrics.area(d, index);
    }

    AMREX_GPU_HOST_DEVICE RealVect reflect(const MetricView& metrics, IntVect source, int side,
                                           RealVect u) const noexcept
    {
        if (kind[side] == BoundaryKind::wall || kind[side] == BoundaryKind::inlet) {
            const double factor =
                parabolic[side]
                    ? profiles::inlet(metrics.axis[1][source[1]] + 0.5 * metrics.width(1, source))
                    : 1.0;
            return (2.0 * factor) * velocity[side] - u;
        }
        if (kind[side] != BoundaryKind::slip) {
            return u;
        }
        const int d = side / 2;
        source[d] = side % 2 ? extent[d] : 0;
        const auto face_area = area(metrics, d, source);
        const RealVect normal = face_area / MetricView::norm(face_area);
        return u - 2.0 * u.dotProduct(normal) * normal;
    }

    // Average all distinct compositions. No coordinate axis wins a corner.
    AMREX_GPU_HOST_DEVICE RealVect mirror(const MetricView& metrics, IntVect cell, IntVect source,
                                          RealVect u) const noexcept
    {
        int sides[3];
        int count = 0;
        for (int d = 0; d < 3; ++d) {
            if (cell[d] != source[d]) {
                sides[count++] = 2 * d + (cell[d] >= extent[d]);
            }
        }
        if (count == 1) {
            return reflect(metrics, source, sides[0], u);
        }
        RealVect result(0.0);
        for (int a = 0; a < count; ++a) {
            auto first = reflect(metrics, source, sides[a], u);
            for (int b = 0; b < count; ++b) {
                if (a == b) {
                    continue;
                }
                auto reflected = reflect(metrics, source, sides[b], first);
                if (count == 3) {
                    reflected = reflect(metrics, source, sides[3 - a - b], reflected);
                }
                result += reflected / (count == 3 ? 6.0 : 2.0);
            }
        }
        return result;
    }
};

amrex::Box interior(const amrex::Geometry& geom)
{
    auto box = geom.Domain();
    for (int d = 0; d < 3; ++d) {
        if (geom.isPeriodic(d)) {
            box.grow(d, 1);
        }
    }
    return box;
}

// Interpolate the Cartesian ghost velocities adjacent to a slip face.
// At a patch edge only one of the two cell centers may be available.
AMREX_GPU_HOST_DEVICE RealVect slip_velocity(MetricView::Field velocity,
                                             const amrex::Box& available, IntVect index, int d,
                                             int donor_index) noexcept
{
    RealVect reflected(0.0);
    int samples = 0;
    for (int offset = 0; offset <= 1; ++offset) {
        auto cell = index;
        cell[d] = donor_index - offset;
        if (available.contains(cell)) {
            reflected += MetricView::vector(velocity, cell);
            ++samples;
        }
    }
    return reflected / samples;
}

void fill_pressure(amrex::MultiFab& field, const Domain& domain, const amrex::Box& inside)
{
    for (amrex::MFIter it(field); it.isValid(); ++it) {
        if (inside.contains(it.fabbox())) {
            continue;
        }
        const auto pressure = field.array(it);
        amrex::ParallelFor(it.fabbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const IntVect index(i, j, k);
            const IntVect source = domain.donor(index);
            if (index == source) {
                return;
            }
            double sum = 0.0;
            int count = 0;
            for (int d = 0; d < 3; ++d) {
                if (index[d] == source[d]) {
                    continue;
                }
                const int side = 2 * d + (index[d] >= domain.extent[d]);
                if (domain.kind[side] == BoundaryKind::pressure) {
                    sum += domain.pressure[side];
                    ++count;
                }
            }
            pressure(index) = count % 2 ? 2.0 * (sum / count) - pressure(source) : pressure(source);
        });
    }
}

} // namespace

// For a skew slip plane the outermost ghost face may need a velocity
// two cells beyond its Box. Exchange just the boundary strips, once per fill.
void SlipData::prepare(const Hierarchy& mesh, int level, const Boundary& bc,
                       const amrex::MultiFab& u)
{
    if (!initialized) {
        const auto& boxes = mesh.boxArray(level);
        const auto& owners = mesh.DistributionMap(level);
        const auto& geom = mesh.Geom(level);
        amrex::BoxList strips;
        amrex::Vector<int> ranks;
        index.resize(boxes.size(), -1);
        for (int i = 0; i < boxes.size(); ++i) {
            const auto box = boxes[i];
            amrex::Box strip;
            for (int s = 0; s < 6; ++s) {
                if (bc[s].kind != BoundaryKind::slip || !mesh.metrics(level).skew()) {
                    continue;
                }
                const int d = s / 2;
                const int j = s % 2 ? geom.Domain().bigEnd(d) : 0;
                if (box.smallEnd(d) <= j && box.bigEnd(d) >= j) {
                    strip = strip.ok() ? box : amrex::Box(box).setRange(d, j);
                }
            }
            if (strip.ok()) {
                index[i] = ranks.size();
                ranks.push_back(owners[i]);
                strips.push_back(strip);
            }
        }
        if (!ranks.empty()) {
            values.define(
                amrex::BoxArray(std::move(strips)), amrex::DistributionMapping(ranks), 3, 2);
        }
        initialized = true;
    }
    if (values.isDefined()) {
        values.ParallelCopy(u, 0, 0, 3, 1, 2, mesh.Geom(level).periodicity());
    }
}

void fill_physical(const Hierarchy& mesh, int level, LevelFields& fields, const Boundary& bc,
                   const amrex::MultiFab& velocity, SlipData& slip)
{
    const auto& geom = mesh.Geom(level);
    if (geom.isAllPeriodic()) {
        return;
    }

    const Domain domain(geom, bc);
    const auto inside = interior(geom);

    slip.prepare(mesh, level, bc, velocity);
    auto available = mesh.boxArray(level).minimalBox();
    for (int d = 0; d < 3; ++d) {
        available.grow(
            d, geom.isPeriodic(d) && available.length(d) == geom.Domain().length(d) ? 2 : 1);
    }

    fill_pressure(fields.pressure, domain, inside);

    for (int d = 0; d < 3; ++d) {
        auto& field = fields.flux[d];
        const auto valid = amrex::surroundingNodes(inside, d);

        for (amrex::MFIter it(field); it.isValid(); ++it) {
            if (valid.contains(it.fabbox())) {
                continue;
            }
            const auto q = field.array(it);
            const int strip = slip.index[it.index()];
            const auto u = strip < 0 ? MetricView::Field{} : slip.values.const_array(strip);
            const auto metrics = mesh.metrics(level).view(it);
            amrex::ParallelFor(it.fabbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect index(i, j, k);
                const IntVect source = domain.donor(index, d);
                if (index == source) {
                    return;
                }

                // Scalar reflections about a prescribed face value. Averaging
                // their permutations cancels all offsets for an even count.
                double value = q(source);
                double sum = 0.0;
                int count = 0;
                bool skew_slip = false;
                const auto area = domain.area(metrics, d, source);
                for (int a = 0; a < 3; ++a) {
                    if (index[a] == source[a]) {
                        continue;
                    }
                    const int side = 2 * a + (index[a] > source[a]);
                    const auto kind = domain.kind[side];
                    if (a == d && kind != BoundaryKind::extrapolate
                        && kind != BoundaryKind::pressure) {
                        value = q(source + IntVect::TheDimensionVector(d) * (source[d] - index[d]));
                        sum += q(source);
                        ++count;
                    } else if (kind == BoundaryKind::wall || kind == BoundaryKind::inlet) {
                        double factor = 1.0;
                        if (domain.parabolic[side] && d != 1) {
                            factor = profiles::inlet(metrics.axis[1][source[1]]
                                                     + 0.5 * metrics.width(1, source));
                        }
                        sum += factor * domain.velocity[side].dotProduct(area);
                        ++count;
                    } else if (kind == BoundaryKind::slip && u) {
                        skew_slip = true;
                    }
                }

                if (skew_slip) {
                    // Project the same Cartesian reflection used by the cell
                    // stencil. Interpolate adjacent ghost centers to the face.
                    const bool outside = index[d] != source[d];
                    const int normal_side = 2 * d + (source[d] == domain.extent[d]);
                    const auto normal = domain.kind[normal_side];
                    const bool closed =
                        !domain.periodic[d] && (source[d] == 0 || source[d] == domain.extent[d])
                        && (normal == BoundaryKind::wall || normal == BoundaryKind::slip);
                    const bool reflect_normal = outside && normal != BoundaryKind::extrapolate
                                                && normal != BoundaryKind::pressure;

                    // At a second solid side use its zero normal flux. For the
                    // exterior face mirror the first interior staggered face.
                    const int donor_index = source[d] + (reflect_normal ? source[d] - index[d] : 0);
                    const auto reflected = slip_velocity(u, available, index, d, donor_index);
                    auto donor_face = source;
                    donor_face[d] = donor_index;
                    value = domain.area(metrics, d, donor_face).dotProduct(reflected);
                    if (closed && !outside) {
                        value = 0.0;
                    }
                    if (reflect_normal) {
                        value = 2.0 * q(source) - value;
                    }
                } else if (count % 2) {
                    value = 2.0 * (sum / count) - value;
                }
                q(index) = value;
            });
        }
    }
}

void fill_velocity(const Hierarchy& mesh, int level, amrex::MultiFab& velocity, const Boundary& bc)
{
    const auto& geom = mesh.Geom(level);
    velocity.FillBoundary(geom.periodicity());
    if (geom.isAllPeriodic()) {
        return;
    }

    const Domain domain(geom, bc);
    const auto inside = interior(geom);

    for (amrex::MFIter it(velocity); it.isValid(); ++it) {
        if (inside.contains(it.fabbox())) {
            continue;
        }
        const auto metrics = mesh.metrics(level).view(it);
        const auto components = velocity.array(it);
        amrex::ParallelFor(it.fabbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const IntVect cell(i, j, k);
            const IntVect source = domain.donor(cell);
            if (cell == source) {
                return;
            }

            const RealVect ghost_velocity =
                domain.mirror(metrics, cell, source, MetricView::vector(components, source));
            for (int component = 0; component < 3; ++component) {
                components(cell, component) = ghost_velocity[component];
            }
        });
    }
}

} // namespace avwis
