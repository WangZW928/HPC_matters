#include "numerics/operators/Halo.H"

namespace avwis {
namespace {

using I = amrex::IntVect;
using V = amrex::RealVect;

// Do not clamp periodic indices. Their donors were exchanged by FillBoundary.
// Compact axes need wrapped coordinates for areas. Mapped areas have one halo.
struct Domain {
    I n;
    I periodic;
    amrex::GpuArray<BoundaryKind,6> kind;
    amrex::GpuArray<V,6> velocity;
    amrex::GpuArray<double,6> pressure;

    Domain(const amrex::Geometry& geom, const Boundary& bc) : n(geom.Domain().length())
    {
        for (int d = 0; d < 3; ++d) { periodic[d] = geom.isPeriodic(d); }
        for (int b = 0; b < 6; ++b) {
            const auto& u = bc[b].value.velocity;
            kind[b] = bc[b].kind;
            velocity[b] = V(u[0],u[1],u[2]);
            pressure[b] = bc[b].value.pressure;
        }
    }

    AMREX_GPU_HOST_DEVICE I donor(I p, int face = -1) const noexcept
    {
        for (int d = 0; d < 3; ++d) {
            if (!periodic[d]) { p[d] = amrex::max(0,amrex::min(p[d],n[d]-1+(d == face))); }
        }
        return p;
    }

    AMREX_GPU_HOST_DEVICE V area(const MetricView& m, int d, I p) const noexcept
    {
        if (!m.nodes) {
            for (int a = 0; a < 3; ++a) {
                if (periodic[a]) {
                    if (p[a] < 0) { p[a] += n[a]; }
                    if (p[a] >= n[a]) { p[a] -= n[a]; }
                }
            }
        }
        return m.area(d,p);
    }

    // Process each corner independently from an interior or exchanged donor.
    AMREX_GPU_HOST_DEVICE V mirror(const MetricView& m, I p, I src, V u) const noexcept
    {
        for (int a = 0; a < 3; ++a) {
            if (p[a] == src[a]) { continue; }
            const int b = 2*a + (p[a] >= n[a]);
            if (kind[b] == BoundaryKind::wall || kind[b] == BoundaryKind::inlet) {
                u = 2.*velocity[b]-u;
            } else if (kind[b] == BoundaryKind::slip) {
                I face = src;
                face[a] = b%2 ? n[a] : 0;
                const V s = area(m,a,face);
                const V normal = s/s.vectorLength();
                u -= 2.*u.dotProduct(normal)*normal;
            }
        }
        return u;
    }
};

amrex::Box interior(const amrex::Geometry& geom)
{
    auto box = geom.Domain();
    for (int d = 0; d < 3; ++d) {
        if (geom.isPeriodic(d)) { box.grow(d,1); }
    }
    return box;
}

} // namespace

void fill_physical(const Hierarchy& mesh, LevelFields& fields, const Boundary& bc)
{
    const auto& geom = mesh.Geom(0);
    if (geom.isAllPeriodic()) { return; }
    const Domain domain(geom,bc);
    const auto inside = interior(geom);
    for (amrex::MFIter it(fields.pressure); it.isValid(); ++it) {
        if (inside.contains(it.fabbox())) { continue; }
        const auto pressure = fields.pressure.array(it);
        amrex::ParallelFor(it.fabbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            const I p(i,j,k);
            const I src = domain.donor(p);
            if (p == src) { return; }
            double value = pressure(src);
            for (int d = 0; d < 3; ++d) {
                if (p[d] == src[d]) { continue; }
                const int b = 2*d + (p[d] >= domain.n[d]);
                if (domain.kind[b] == BoundaryKind::pressure) { value = 2.*domain.pressure[b]-value; }
            }
            pressure(p) = value;
        });
    }
    for (int d = 0; d < 3; ++d) {
        auto& field = fields.flux[d];
        const auto valid = amrex::surroundingNodes(inside,d);
        for (amrex::MFIter it(field); it.isValid(); ++it) {
            if (valid.contains(it.fabbox())) { continue; }
            const auto q = field.array(it);
            const auto m = mesh.metrics(0).view(it);
            amrex::ParallelFor(it.fabbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                const I p(i,j,k);
                const I src = domain.donor(p,d);
                if (p == src) { return; }
                double value = q(src);
                if (p[d] != src[d]) {
                    const int b = 2*d + (p[d] > src[d]);
                    if (domain.kind[b] != BoundaryKind::extrapolate && domain.kind[b] != BoundaryKind::pressure) {
                        value = 2.*value-q(src+I::TheDimensionVector(d)*(src[d]-p[d]));
                    }
                }
                // Tangential logical fluxes are even at slip/open boundaries.
                // Cartesian momentum uses the separate physical vector reflection.
                for (int a = 0; a < 3; ++a) {
                    if (a == d || p[a] == src[a]) { continue; }
                    const int b = 2*a + (p[a] >= domain.n[a]);
                    if (domain.kind[b] == BoundaryKind::wall || domain.kind[b] == BoundaryKind::inlet) {
                        value = 2.*domain.velocity[b].dotProduct(domain.area(m,d,src))-value;
                    }
                }
                q(p) = value;
            });
        }
    }
}

void fill_velocity(const Hierarchy& mesh, amrex::MultiFab& velocity, const Boundary& bc)
{
    const auto& geom = mesh.Geom(0);
    velocity.FillBoundary(geom.periodicity());
    if (geom.isAllPeriodic()) { return; }
    const Domain domain(geom,bc);
    const auto inside = interior(geom);
    for (amrex::MFIter it(velocity); it.isValid(); ++it) {
        if (inside.contains(it.fabbox())) { continue; }
        const auto m = mesh.metrics(0).view(it);
        const auto u = velocity.array(it);
        amrex::ParallelFor(it.fabbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            const I p(i,j,k);
            const I src = domain.donor(p);
            if (p == src) { return; }
            const V value = domain.mirror(m,p,src,MetricView::vector(u,src));
            for (int d = 0; d < 3; ++d) { u(p,d) = value[d]; }
        });
    }
}

} // namespace avwis
