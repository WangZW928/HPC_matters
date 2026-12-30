#include "numerics/operators/Halo.H"

namespace avwis {
namespace {
using amrex::IntVect;

// One interior 2:1 patch. Coarse nodes are the even fine nodes, but
// the intermediate point need not bisect the physical interval.
AMREX_GPU_HOST_DEVICE double interpolate(MetricView metrics, MetricView::Field pressure,
                                         IntVect fine_index, IntVect cells) noexcept
{
    IntVect lower;
    amrex::RealVect fraction;
    for (int d = 0; d < 3; ++d) {
        const double* x = metrics.axis[d];
        const int j = fine_index[d];
        const int a = amrex::max(0, amrex::min((j - 1) / 2, cells[d] - 2));
        lower[d] = a;
        // Distances from a local origin avoid cancellation on translated grids.
        fraction[d] = ((x[j] - x[2 * a]) + (x[j + 1] - x[2 * a + 2])) / (x[2 * a + 4] - x[2 * a]);
    }

    double value = 0.0;
    for (int b = 0; b < 8; ++b) {
        const IntVect offset(b & 1, (b >> 1) & 1, (b >> 2) & 1);
        double weight = 1.0;
        for (int d = 0; d < 3; ++d) {
            weight *= offset[d] ? fraction[d] : 1.0 - fraction[d];
        }
        value += weight * pressure(lower + offset);
    }
    return value;
}

AMREX_GPU_HOST_DEVICE double split(MetricView metrics, MetricView::Field flux, IntVect fine_index,
                                   int d) noexcept
{
    const IntVect parent(fine_index[0] / 2, fine_index[1] / 2, fine_index[2] / 2);
    double q = flux(parent);
    if (fine_index[d] % 2) {
        const double* x = metrics.axis[d];
        const int a = fine_index[d] - 1;
        const double fraction = (x[a + 1] - x[a]) / (x[a + 2] - x[a]);
        q = (1.0 - fraction) * q + fraction * flux(parent + IntVect::TheDimensionVector(d));
    }
    for (int a = 0; a < 3; ++a) {
        if (a == d) {
            continue;
        }
        const double* x = metrics.axis[a];
        const int j = 2 * parent[a];
        q *= metrics.width(a, fine_index) / (x[j + 2] - x[j]);
    }
    return q;
}
} // namespace

void prolong_ghosts(const Hierarchy& mesh, const LevelFields& coarse, LevelFields& buffer,
                    LevelFields& fine)
{
    // Gather on the fine owners, including the coarse cells behind the first
    // ring. Never overwrite a fine donor, particularly a shared interface face.
    const auto patch = amrex::refine(mesh.covered(), 2);
    const auto cells = mesh.Geom(0).Domain().length();

    buffer.pressure.ParallelCopy(coarse.pressure, 0, 0, 1, 0, 2);
    for (amrex::MFIter it(fine.pressure); it.isValid(); ++it) {
        if (patch.contains(it.fabbox())) {
            continue;
        }
        const auto coarse_values = buffer.pressure.const_array(it);
        const auto fine_values = fine.pressure.array(it);
        const auto metrics = mesh.metrics(1).view(it);
        amrex::ParallelFor(it.fabbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const IntVect fine_index(i, j, k);
            if (!patch.contains(fine_index)) {
                fine_values(fine_index) = interpolate(metrics, coarse_values, fine_index, cells);
            }
        });
    }

    for (int d = 0; d < 3; ++d) {
        const auto region = amrex::surroundingNodes(patch, d);
        buffer.flux[d].ParallelCopy(coarse.flux[d], 0, 0, 1, 0, 1);
        for (amrex::MFIter it(fine.flux[d]); it.isValid(); ++it) {
            if (region.contains(it.fabbox())) {
                continue;
            }
            const auto coarse_values = buffer.flux[d].const_array(it);
            const auto fine_values = fine.flux[d].array(it);
            const auto metrics = mesh.metrics(1).view(it);
            amrex::ParallelFor(it.fabbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect fine_index(i, j, k);
                if (!region.contains(fine_index)) {
                    fine_values(fine_index) = split(metrics, coarse_values, fine_index, d);
                }
            });
        }
    }
}

} // namespace avwis
