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
    RealVect a;
    RealVect b;
    RealVect c;
    RealVect d;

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
            const auto center = MetricView::center_offset(nodes, p, origin) + origin;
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
    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpMin, amrex::ReduceOpMax, amrex::ReduceOpMax,
                     amrex::ReduceOpMax, amrex::ReduceOpMin>
        ops;
    amrex::ReduceData<double, double, double, double, double, amrex::Long> data(ops);
    using Result = decltype(data)::Type;
    const amrex::Box extent = boxes.minimalBox();
    constexpr amrex::Long no_error = std::numeric_limits<amrex::Long>::max();
    for (amrex::MFIter it(boxes, owners); it.isValid(); ++it) {
        const auto view = metrics.view(it);
        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const IntVect cell(i, j, k);
            const double volume = view.volume(cell);
            RealVect balance(0.0);
            double scale = 0.0;
            double longest = 0.0;
            double shortest = std::numeric_limits<double>::max();
            double skew = 0.0;
            bool good = amrex::Math::isfinite(volume) && volume > 0.0
                        && positive_basis(view.row(0, cell), view.row(1, cell), view.row(2, cell));

            // A large shear can round two distinct axis coordinates to the
            // same physical node, despite positive analytical widths.
            if (view.nodes || view.shear != 0.0) {
                good = good && valid_corners(view, cell);
            }
            for (int d = 0; d < 3; ++d) {
                const auto e = IntVect::TheDimensionVector(d);
                const RealVect low = view.area(d, cell);
                const RealVect high = view.area(d, cell + e);
                balance += high - low;
                scale += MetricView::norm(low) + MetricView::norm(high);

                RealVect edge = view.node(cell + e) - view.node(cell);
                if (view.nodes) {
                    const auto low_face = face(view.nodes, d, cell);
                    const auto high_face = face(view.nodes, d, cell + e);
                    edge = 0.25
                           * ((high_face.a - low_face.a) + (high_face.b - low_face.b)
                              + (high_face.c - low_face.c) + (high_face.d - low_face.d));
                }
                const double length = MetricView::norm(edge);
                longest = amrex::max(length, longest);
                shortest = amrex::min(length, shortest);
                const RealVect mean_area = 0.5 * (low + high);
                const double cosine =
                    (edge / length).dotProduct(mean_area / MetricView::norm(mean_area));
                good = good && amrex::Math::isfinite(cosine) && cosine > 0.0;
                skew = amrex::max(skew, std::sqrt(amrex::max(0.0, 1.0 - cosine * cosine)));
            }

            const double closure = MetricView::norm(balance) / scale;
            const double aspect = longest / shortest;
            good = good && closure < 1.0e-10 && amrex::Math::isfinite(aspect);
            const bool hidden = covered.contains(cell);
            return {hidden ? 0.0 : volume,
                    hidden ? std::numeric_limits<double>::max() : volume,
                    closure,
                    aspect,
                    skew,
                    good ? no_error : extent.index(cell)};
        });
    }

    const auto result = data.value(ops);
    auto bad = amrex::get<5>(result);
    amrex::ParallelDescriptor::ReduceLongMin(bad);
    if (bad != no_error) {
        std::ostringstream msg;
        msg << "invalid metric on level " << level << " at cell " << extent.atOffset(bad);
        throw CollectiveError(msg.str());
    }

    double sum = amrex::get<0>(result);
    double minimum = amrex::get<1>(result);
    double maxima[]{amrex::get<2>(result), amrex::get<3>(result), amrex::get<4>(result)};
    amrex::ParallelDescriptor::ReduceRealSum(sum);
    amrex::ParallelDescriptor::ReduceRealMin(minimum);
    amrex::ParallelDescriptor::ReduceRealMax(maxima, 3);
    if (!std::isfinite(sum)) {
        throw CollectiveError("nonfinite mesh volume");
    }
    return {sum, minimum, maxima[0], maxima[1], maxima[2]};
}

// Startup inspection still accepts thin Boxes. A wall solve requires both
// interior centers locally, and distinct positive projected distances.
bool wall_stencil(const Metrics& metrics, const amrex::MultiFab& cells, const amrex::Geometry& geom)
{
    amrex::ReduceOps<amrex::ReduceOpMin> ops;
    amrex::ReduceData<int> data(ops);
    using Result = decltype(data)::Type;
    for (amrex::MFIter it(cells); it.isValid(); ++it) {
        const auto m = metrics.view(it);
        for (int d = 0; d < 3; ++d) {
            if (geom.isPeriodic(d)) {
                continue;
            }
            for (int inward : {1, -1}) {
                auto box = amrex::surroundingNodes(it.validbox(), d);
                const int index = inward > 0 ? 0 : geom.Domain().length(d);
                if (index < box.smallEnd(d) || index > box.bigEnd(d)) {
                    continue;
                }
                const bool deep = it.validbox().length(d) >= 2;
                box.setRange(d, index);
                ops.eval(box, data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
                    if (!deep) {
                        return {0};
                    }
                    const auto r = m.wall_distances({i, j, k}, d, inward);
                    return {int(r[0] > 0 && r[1] > r[0] && amrex::Math::isfinite(r[1]))};
                });
            }
        }
    }
    int good = amrex::get<0>(data.value(ops));
    amrex::ParallelDescriptor::ReduceIntMin(good);
    return good != 0;
}
} // namespace

void Metrics::initialize(const amrex::BoxArray& boxes, const amrex::DistributionMapping& owners,
                         const amrex::Geometry& geom, const amrex::Box& covered, int level)
{
    if (nodes_.isDefined()) {
        build_mapped(nodes_, cells_, areas_, geom);
        // Exchange volumes across Box faces, never physical center coordinates.
        cells_.FillBoundary(3, 1, geom.periodicity());
    }
    quality_ = assess(*this, boxes, owners, covered, level);
    if (nodes_.isDefined() && !geom.isAllPeriodic()) {
        wall_stencil_ = wall_stencil(*this, cells_, geom);
    }
}

} // namespace avwis
