#include "numerics/operators/Halo.H"

namespace avwis {
namespace {
using amrex::IntVect;
using Field = MetricView::Field;

// Indices stay in the local periodic image used by ParallelCopy. Only
// physical widths wrap, so coordinate translations do not enter slopes.
struct Axes {
    MetricView m;
    IntVect cells, periodic;

    AMREX_GPU_HOST_DEVICE double width(int d, int j) const noexcept
    {
        const int n = 2 * cells[d];
        const int k = (j % n + n) % n;
        return m.axis[d][k + 1] - m.axis[d][k];
    }

    AMREX_GPU_HOST_DEVICE double coarse(int d, int j) const noexcept
    {
        return width(d, 2 * j) + width(d, 2 * j + 1);
    }

    // Twice the displacement of the child center from its parent's center.
    AMREX_GPU_HOST_DEVICE double offset(int d, int j) const noexcept
    {
        return j % 2 ? width(d, j - 1) : -width(d, j + 1);
    }

    AMREX_GPU_HOST_DEVICE double pressure(Field p, IntVect child) const noexcept
    {
        IntVect lo = amrex::coarsen(child, 2), hi = lo;
        amrex::RealVect fraction(0.0);
        for (int d = 0; d < 3; ++d) {
            if (cells[d] == 1) {
                continue;
            }
            const int parent = lo[d];
            const int a = parent - (child[d] % 2 == 0);
            lo[d] = periodic[d] ? a : amrex::max(0, amrex::min(a, cells[d] - 2));
            hi[d] = lo[d] + 1;
            fraction[d] =
                (parent - lo[d]) + offset(d, child[d]) / (coarse(d, lo[d]) + coarse(d, hi[d]));
        }
        const double base = p(lo);
        bool constant = true;
        double value = 0.0;
        for (int b = 0; b < 8; ++b) {
            IntVect q = lo;
            double w = 1.0;
            for (int d = 0; d < 3; ++d) {
                if ((b >> d) & 1) {
                    q[d] = hi[d];
                    w *= fraction[d];
                } else {
                    w *= 1.0 - fraction[d];
                }
            }
            const double sample = p(q);
            constant = constant && sample == base;
            value += w * sample;
        }
        return constant ? base : value;
    }

    // Reconstruct flux per transverse coordinate area. Child offsets
    // have zero area-weighted mean, including on a stretched axis.
    AMREX_GPU_HOST_DEVICE double subface(Field q, IntVect p, IntVect child, int d) const noexcept
    {
        double value = q(p), fraction = 1.0;
        for (int a = 0; a < 3; ++a) {
            if (a == d)
                continue;
            const double center = coarse(a, p[a]);
            fraction *= width(a, child[a]) / center;
            if (cells[a] == 1)
                continue;
            auto lo = p, hi = p;
            if (periodic[a] || p[a] > 0)
                --lo[a];
            if (periodic[a] || p[a] + 1 < cells[a])
                ++hi[a];
            const double left = coarse(a, lo[a]), right = coarse(a, hi[a]);
            const double distance = left + right + (hi[a] - lo[a] == 2 ? 2.0 * center : 0.0);
            const double fraction_offset = offset(a, child[a]) / distance;
            value += (q(hi) * (center / right) - q(lo) * (center / left)) * fraction_offset;
        }
        return value * fraction;
    }

    AMREX_GPU_HOST_DEVICE double split(Field q, IntVect child, int d) const noexcept
    {
        auto p = amrex::coarsen(child, 2);
        const double left = subface(q, p, child, d);
        if (child[d] % 2 == 0)
            return left;
        const double t = width(d, child[d] - 1) / coarse(d, p[d]);
        ++p[d];
        return (1.0 - t) * left + t * subface(q, p, child, d);
    }
};
} // namespace

void prolong_ghosts(const Hierarchy& mesh, const LevelFields& coarse, LevelFields& buffer,
                    LevelFields& fine)
{
    auto patch = amrex::refine(mesh.covered(), 2);
    const auto cells = mesh.Geom(0).Domain().length();
    const auto period = mesh.Geom(0).periodicity();
    auto domain = mesh.Geom(1).Domain();
    IntVect periodic(0);
    for (int d = 0; d < 3; ++d) {
        periodic[d] = mesh.Geom(1).isPeriodic(d);
        if (periodic[d] && patch.smallEnd(d) == 0) {
            domain.grow(d, 1);
            patch.grow(d, 1);
        }
    }

    for (int d = -1; d < 3; ++d) {
        const auto& src = d < 0 ? coarse.pressure : coarse.flux[d];
        auto& temp = d < 0 ? buffer.pressure : buffer.flux[d];
        auto& dst = d < 0 ? fine.pressure : fine.flux[d];
        const auto region = d < 0 ? patch : amrex::surroundingNodes(patch, d);
        const auto valid = d < 0 ? domain : amrex::surroundingNodes(domain, d);
        temp.ParallelCopy(src, 0, 0, 1, 0, temp.nGrow(), period);
        for (amrex::MFIter it(dst); it.isValid(); ++it) {
            const auto box = it.fabbox() & valid;
            if (region.contains(box))
                continue;
            const auto input = temp.const_array(it);
            const auto output = dst.array(it);
            const Axes axes{mesh.metrics(1).view(it), cells, periodic};
            amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect p(i, j, k);
                if (!region.contains(p)) {
                    output(p) = d < 0 ? axes.pressure(input, p) : axes.split(input, p, d);
                }
            });
        }
    }
}
} // namespace avwis
