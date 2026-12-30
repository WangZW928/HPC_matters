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

    Domain(const amrex::Geometry& geom, const Boundary& bc) : extent(geom.Domain().length())
    {
        for (int d = 0; d < 3; ++d) {
            periodic[d] = geom.isPeriodic(d);
        }
        for (int side = 0; side < 6; ++side) {
            const auto& u = bc[side].value.velocity;
            kind[side] = bc[side].kind;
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

    // Process each corner independently from an interior or exchanged donor.
    AMREX_GPU_HOST_DEVICE RealVect mirror(const MetricView& metrics, IntVect cell, IntVect source,
                                          RealVect ghost_velocity) const noexcept
    {
        for (int dir = 0; dir < 3; ++dir) {
            if (cell[dir] == source[dir]) {
                continue;
            }
            const int side = 2 * dir + (cell[dir] >= extent[dir]);

            if (kind[side] == BoundaryKind::wall || kind[side] == BoundaryKind::inlet) {
                ghost_velocity = 2.0 * velocity[side] - ghost_velocity;
            } else if (kind[side] == BoundaryKind::slip) {
                IntVect face = source;
                face[dir] = side % 2 ? extent[dir] : 0;

                const RealVect area_vector = area(metrics, dir, face);
                const RealVect normal = area_vector / area_vector.vectorLength();
                ghost_velocity -= 2.0 * ghost_velocity.dotProduct(normal) * normal;
            }
        }
        return ghost_velocity;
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

} // namespace

void fill_physical(const Hierarchy& mesh, LevelFields& fields, const Boundary& bc)
{
    const auto& geom = mesh.Geom(0);
    if (geom.isAllPeriodic()) {
        return;
    }

    const Domain domain(geom, bc);
    const auto inside = interior(geom);

    for (amrex::MFIter it(fields.pressure); it.isValid(); ++it) {
        if (inside.contains(it.fabbox())) {
            continue;
        }
        const auto pressure = fields.pressure.array(it);
        amrex::ParallelFor(it.fabbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const IntVect index(i, j, k);
            const IntVect source = domain.donor(index);
            if (index == source) {
                return;
            }
            double value = pressure(source);
            for (int d = 0; d < 3; ++d) {
                if (index[d] == source[d]) {
                    continue;
                }
                const int side = 2 * d + (index[d] >= domain.extent[d]);
                if (domain.kind[side] == BoundaryKind::pressure) {
                    value = 2.0 * domain.pressure[side] - value;
                }
            }
            pressure(index) = value;
        });
    }

    for (int d = 0; d < 3; ++d) {
        auto& field = fields.flux[d];
        const auto valid = amrex::surroundingNodes(inside, d);

        for (amrex::MFIter it(field); it.isValid(); ++it) {
            if (valid.contains(it.fabbox())) {
                continue;
            }
            const auto q = field.array(it);
            const auto metrics = mesh.metrics(0).view(it);
            amrex::ParallelFor(it.fabbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect index(i, j, k);
                const IntVect source = domain.donor(index, d);
                if (index == source) {
                    return;
                }
                double value = q(source);
                if (index[d] != source[d]) {
                    const int side = 2 * d + (index[d] > source[d]);
                    if (domain.kind[side] != BoundaryKind::extrapolate
                        && domain.kind[side] != BoundaryKind::pressure) {
                        value =
                            2.0 * value
                            - q(source + IntVect::TheDimensionVector(d) * (source[d] - index[d]));
                    }
                }
                // Tangential logical fluxes are even at slip/open boundaries.
                // Cartesian momentum uses the separate physical vector reflection.
                for (int axis = 0; axis < 3; ++axis) {
                    if (axis == d || index[axis] == source[axis]) {
                        continue;
                    }
                    const int side = 2 * axis + (index[axis] >= domain.extent[axis]);
                    if (domain.kind[side] == BoundaryKind::wall
                        || domain.kind[side] == BoundaryKind::inlet) {
                        value =
                            2.0 * domain.velocity[side].dotProduct(domain.area(metrics, d, source))
                            - value;
                    }
                }
                q(index) = value;
            });
        }
    }
}

void fill_velocity(const Hierarchy& mesh, amrex::MultiFab& velocity, const Boundary& bc)
{
    const auto& geom = mesh.Geom(0);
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
        const auto metrics = mesh.metrics(0).view(it);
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
