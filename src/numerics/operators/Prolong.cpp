#include "numerics/operators/Halo.H"

namespace avwis {
namespace {
using I = amrex::IntVect;

// One interior 2:1 patch. Coarse nodes are the even fine nodes, but
// the intermediate point need not bisect the physical interval.
AMREX_GPU_HOST_DEVICE
double interpolate(MetricView m, MetricView::Field pressure, I p, I cells) noexcept
{
    I lo;
    amrex::RealVect t;
    for (int d = 0; d < 3; ++d) {
        const double* x = m.axis[d];
        const int j = p[d];
        const int a = amrex::max(0,amrex::min((j-1)/2,cells[d]-2));
        lo[d] = a;
        // Distances from a local origin avoid cancellation on translated grids.
        t[d] = ((x[j]-x[2*a])+(x[j+1]-x[2*a+2]))/(x[2*a+4]-x[2*a]);
    }
    double value = 0.;
    for (int b = 0; b < 8; ++b) {
        const I offset(b&1,(b>>1)&1,(b>>2)&1);
        double weight = 1.;
        for (int d = 0; d < 3; ++d) { weight *= offset[d] ? t[d] : 1.-t[d]; }
        value += weight*pressure(lo+offset);
    }
    return value;
}

AMREX_GPU_HOST_DEVICE
double split(MetricView m, MetricView::Field flux, I p, int d) noexcept
{
    const I parent(p[0]/2,p[1]/2,p[2]/2);
    double q = flux(parent);
    if (p[d]%2) {
        const double* x = m.axis[d];
        const int a = p[d]-1;
        const double t = (x[a+1]-x[a])/(x[a+2]-x[a]);
        q = (1.-t)*q + t*flux(parent+I::TheDimensionVector(d));
    }
    for (int a = 0; a < 3; ++a) {
        if (a == d) { continue; }
        const double* x = m.axis[a];
        const int j = 2*parent[a];
        q *= m.width(a,p)/(x[j+2]-x[j]);
    }
    return q;
}
} // namespace

void prolong_ghosts(const Hierarchy& mesh, const LevelFields& coarse, LevelFields& buffer,
                    LevelFields& fine)
{
    // Gather on the fine owners, including the coarse cells behind the first
    // ring. Never overwrite a fine donor, particularly a shared interface face.
    const auto patch = amrex::refine(mesh.covered(),2);
    const auto cells = mesh.Geom(0).Domain().length();
    buffer.pressure.ParallelCopy(coarse.pressure,0,0,1,0,2);
    for (amrex::MFIter it(fine.pressure); it.isValid(); ++it) {
        if (patch.contains(it.fabbox())) { continue; }
        const auto src = buffer.pressure.const_array(it);
        const auto dst = fine.pressure.array(it);
        const auto m = mesh.metrics(1).view(it);
        amrex::ParallelFor(it.fabbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            const I p(i,j,k);
            if (!patch.contains(p)) { dst(p) = interpolate(m,src,p,cells); }
        });
    }
    for (int d = 0; d < 3; ++d) {
        const auto region = amrex::surroundingNodes(patch,d);
        buffer.flux[d].ParallelCopy(coarse.flux[d],0,0,1,0,1);
        for (amrex::MFIter it(fine.flux[d]); it.isValid(); ++it) {
            if (region.contains(it.fabbox())) { continue; }
            const auto src = buffer.flux[d].const_array(it);
            const auto dst = fine.flux[d].array(it);
            const auto m = mesh.metrics(1).view(it);
            amrex::ParallelFor(it.fabbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                const I p(i,j,k);
                if (!region.contains(p)) { dst(p) = split(m,src,p,d); }
            });
        }
    }
}

} // namespace avwis
