#include "mesh/Metrics.H"
#include "execution/Collective.H"

#include <AMReX_Reduce.H>
#include <limits>
#include <sstream>

namespace avwis {
namespace {
using amrex::IntVect;
using amrex::RealVect;

struct Quad {
    RealVect a, b, c, d;

    // Same diagonal and winding on both sides of every shared face.
    AMREX_GPU_HOST_DEVICE RealVect area() const noexcept
    {
        return 0.5 * (c - a).crossProduct(d - b);
    }

    AMREX_GPU_HOST_DEVICE double pyramid(RealVect origin) const noexcept
    {
        const RealVect ac = c - a;
        return (a - origin).dotProduct((b - a).crossProduct(ac) + ac.crossProduct(d - a)) / 6.0;
    }
};

AMREX_GPU_HOST_DEVICE Quad face(MetricView::Field nodes, int d, IntVect p) noexcept
{
    const auto u = IntVect::TheDimensionVector((d + 1) % 3);
    const auto v = IntVect::TheDimensionVector((d + 2) % 3);
    return {MetricView::vector(nodes, p), MetricView::vector(nodes, p + u),
            MetricView::vector(nodes, p + u + v), MetricView::vector(nodes, p + v)};
}

AMREX_GPU_HOST_DEVICE bool positive_basis(RealVect a, RealVect b, RealVect c) noexcept
{
    for (auto* v : {&a, &b, &c}) {
        const double length = MetricView::norm(*v);
        if (!(length > 0.0 && amrex::Math::isfinite(length))) {
            return false;
        }
        *v /= length;
    }
    const double det = a.dotProduct(b.crossProduct(c));
    return amrex::Math::isfinite(det) && det > 128.0 * std::numeric_limits<double>::epsilon();
}

AMREX_GPU_HOST_DEVICE bool valid_corners(MetricView m, IntVect p) noexcept
{
    for (int bits = 0; bits < 8; ++bits) {
        const IntVect offset(bits & 1, (bits >> 1) & 1, (bits >> 2) & 1);
        RealVect edges[3];
        for (int d = 0; d < 3; ++d) {
            const auto e = IntVect::TheDimensionVector(d);
            const auto low = p + offset - e * offset[d];
            edges[d] = m.node(low + e) - m.node(low);
        }
        if (!positive_basis(edges[0], edges[1], edges[2])) {
            return false;
        }
    }
    return true;
}

void build_mapped(const amrex::MultiFab& mesh_nodes, amrex::MultiFab& mesh_cells,
                  amrex::MultiFab* face_areas, const amrex::Geometry& geom)
{
    for (int d = 0; d < 3; ++d) {
        auto& field = face_areas[d];
        field.define(amrex::convert(mesh_cells.boxArray(), IntVect::TheDimensionVector(d)),
                     mesh_cells.DistributionMap(), 3, 1);
        for (amrex::MFIter it(field); it.isValid(); ++it) {
            const auto nodes = mesh_nodes.const_array(it);
            const auto out = field.array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const RealVect s = face(nodes, d, IntVect(i, j, k)).area();
                for (int c = 0; c < 3; ++c) {
                    out(i, j, k, c) = s[c];
                }
            });
        }
        field.OverrideSync(geom.periodicity());
        field.FillBoundary(geom.periodicity());
    }
    for (amrex::MFIter it(mesh_cells); it.isValid(); ++it) {
        const auto nodes = mesh_nodes.const_array(it);
        const auto cell = mesh_cells.array(it);
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const IntVect p(i, j, k);
            const RealVect origin = MetricView::vector(nodes, p);
            RealVect center(0.0);
            for (int corner = 0; corner < 8; ++corner) {
                IntVect r(corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);
                center += (MetricView::vector(nodes, p + r) - origin) * 0.125;
            }
            center += origin;
            for (int c = 0; c < 3; ++c) {
                cell(p, c) = center[c];
            }
            // A local origin avoids cancellation for translated grids.
            double volume = 0.0;
            for (int d = 0; d < 3; ++d) {
                volume += face(nodes, d, p + IntVect::TheDimensionVector(d)).pyramid(origin)
                          - face(nodes, d, p).pyramid(origin);
            }
            cell(p, 3) = volume;
        });
    }
}

MeshQuality assess(const Metrics& metrics, const amrex::BoxArray& boxes,
                   const amrex::DistributionMapping& owners, const amrex::Box& covered, int level)
{
    using namespace amrex;
    ReduceOps<ReduceOpSum, ReduceOpMin, ReduceOpMax, ReduceOpMax, ReduceOpMax, ReduceOpMin> ops;
    ReduceData<double, double, double, double, double, Long> data(ops);
    using Result = decltype(data)::Type;
    const Box extent = boxes.minimalBox();
    constexpr Long no_error = std::numeric_limits<Long>::max();
    for (MFIter it(boxes, owners); it.isValid(); ++it) {
        const auto m = metrics.view(it);
        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const IntVect p(i, j, k);
            const double v = m.volume(p);
            RealVect balance(0.0);
            double scale = 0.0, longest = 0.0, shortest = std::numeric_limits<double>::max();
            double skew = 0.0;
            bool good = Math::isfinite(v) && v > 0.0
                        && positive_basis(m.row(0, p), m.row(1, p), m.row(2, p));
            // A large shear can round two distinct axis coordinates to the
            // same physical node, despite positive analytical widths.
            if (m.nodes || m.shear != 0.0) {
                good = good && valid_corners(m, p);
            }
            for (int d = 0; d < 3; ++d) {
                const auto e = IntVect::TheDimensionVector(d);
                const RealVect low = m.area(d, p), high = m.area(d, p + e);
                balance += high - low;
                scale += MetricView::norm(low) + MetricView::norm(high);
                RealVect edge = m.node(p + e) - m.node(p);
                if (m.nodes) {
                    const auto a = face(m.nodes, d, p), b = face(m.nodes, d, p + e);
                    edge = 0.25 * ((b.a - a.a) + (b.b - a.b) + (b.c - a.c) + (b.d - a.d));
                }
                const double length = MetricView::norm(edge);
                longest = amrex::max(length, longest);
                shortest = amrex::min(length, shortest);
                const RealVect s = 0.5 * (low + high);
                const double cosine = (edge / length).dotProduct(s / MetricView::norm(s));
                good = good && Math::isfinite(cosine) && cosine > 0.0;
                skew = amrex::max(skew, std::sqrt(amrex::max(0.0, 1.0 - cosine * cosine)));
            }
            const double closure = MetricView::norm(balance) / scale;
            const double aspect = longest / shortest;
            good = good && closure < 1.0e-10 && Math::isfinite(aspect);
            const bool hidden = covered.contains(p);
            return {hidden ? 0.0 : v,
                    hidden ? std::numeric_limits<double>::max() : v,
                    closure,
                    aspect,
                    skew,
                    good ? no_error : extent.index(p)};
        });
    }
    const auto result = data.value(ops);
    auto bad = amrex::get<5>(result);
    ParallelDescriptor::ReduceLongMin(bad);
    if (bad != no_error) {
        std::ostringstream msg;
        msg << "invalid metric on level " << level << " at cell " << extent.atOffset(bad);
        throw CollectiveError(msg.str());
    }
    double sum = amrex::get<0>(result), minimum = amrex::get<1>(result);
    double maxima[]{amrex::get<2>(result), amrex::get<3>(result), amrex::get<4>(result)};
    ParallelDescriptor::ReduceRealSum(sum);
    ParallelDescriptor::ReduceRealMin(minimum);
    ParallelDescriptor::ReduceRealMax(maxima, 3);
    if (!std::isfinite(sum)) {
        throw CollectiveError("nonfinite mesh volume");
    }
    return {sum, minimum, maxima[0], maxima[1], maxima[2]};
}

} // namespace

void Metrics::initialize(const amrex::BoxArray& boxes, const amrex::DistributionMapping& owners,
                         const amrex::Geometry& geom, const amrex::Box& covered, int level)
{
    if (nodes_.isDefined()) {
        build_mapped(nodes_, cells_, areas_, geom);
    }
    quality_ = assess(*this, boxes, owners, covered, level);
}

} // namespace avwis
