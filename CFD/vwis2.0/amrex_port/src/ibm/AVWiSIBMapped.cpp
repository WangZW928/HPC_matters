#include "AVWiSIBMapped.H"

#include "AVWiSIBConnectivity.H"

#include <AMReX_Math.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace avwis::ibm {
using amrex::IntVect;
using amrex::Real;
using amrex::ParallelDescriptor::ReduceIntMax;

void detail::require_mapped_epoch(MetricData const& metric, std::uint64_t epoch)
{
    if (epoch == 0 || metric.epoch() != epoch) {
        throw std::invalid_argument("IBM projection requires the current built metric epoch");
    }
    // Accessors also reject a failed rebuild, which does not advance epoch.
    (void)metric.logical_grid();
}

namespace {

void validate_grid(amrex::Geometry const& grid, MetricData const& metric)
{
    auto const& logical = metric.logical_grid();
    auto const& cells = metric.cell_volume_cc().boxArray();
    auto const domain = grid.Domain();
    if (grid.Coord() != amrex::CoordSys::cartesian || grid.isPeriodic(0) ||
        grid.isPeriodic(1) || !grid.isPeriodic(2) || domain.length(2) < 2 ||
        logical.cell_domain != domain || !cells.isDisjoint() || cells.minimalBox() != domain ||
        cells.numPts() != domain.numPts()) {
        throw std::invalid_argument("Mapped IBM requires a single full level periodic only in z");
    }
    for (int d = 0; d < 3; ++d) {
        if (logical.lower[d] != grid.ProbLo(d) || logical.spacing[d] != grid.CellSize(d) ||
            logical.periodic[d] != grid.isPeriodic(d)) {
            throw std::invalid_argument("Mapped IBM logical and metric grids differ");
        }
    }
    if (metric.mapping_id() != "identity" && metric.mapping_id() != "analytic_orthogonal") {
        throw std::invalid_argument("Mapped IBM requires an orthogonal identity or y-stretched map");
    }

    // Check the actual node positions and the projected pressure metric, not
    // only the provider name. The outlet uses a physical half cell in x.
    auto const lo = domain.smallEnd();
    auto const hi = domain.bigEnd();
    auto const origin = grid.ProbLoArray();
    auto const h = grid.CellSizeArray();
    constexpr Real eps = 256*std::numeric_limits<Real>::epsilon();
    amrex::ReduceOps<amrex::ReduceOpMax> reduce;
    amrex::ReduceData<int> data(reduce);
    using Tuple = decltype(data)::Type;
    auto const& nodes = metric.node_coordinates_nd();
    for (amrex::MFIter mfi(nodes); mfi.isValid(); ++mfi) {
        auto const xyz = nodes.const_array(mfi);
        reduce.eval(mfi.validbox(),data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
            int const index[]{i,j,k};
            for (int d = 0; d < 3; ++d) {
                Real const value = xyz(i,j,k,d);
                if (!amrex::Math::isfinite(value)) return {1};
                if (d == 1 && j != lo[1] && j != hi[1]+1) continue;
                Real const expected = origin[d]+(index[d]-lo[d])*h[d];
                if (std::abs(value-expected) > eps*h[d]*(hi[d]-lo[d]+1)) return {1};
            }
            return {0};
        });
    }
    for (int d = 0; d < 3; ++d) {
        auto const& metric_field = metric.face_gradient_metric_fc(d);
        for (amrex::MFIter mfi(metric_field); mfi.isValid(); ++mfi) {
            auto const q = metric_field.const_array(mfi);
            reduce.eval(mfi.validbox(),data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
                Real const diagonal = q(i,j,k,d);
                if (!amrex::Math::isfinite(diagonal) || diagonal <= 0) return {1};
                for (int m = 0; m < 3; ++m) {
                    if (m != d && !(std::abs(q(i,j,k,m)) <= eps*diagonal)) return {1};
                }
                return {0};
            });
        }
    }
    int invalid = amrex::get<0>(data.value());
    ReduceIntMax(invalid);
    if (invalid > 0) {
        throw std::invalid_argument("Mapped IBM supports only unscaled orthogonal y stretching");
    }
}

struct BodyBounds {
    Vec low, high;
    double zmid, period, dz;

    BodyBounds(amrex::Geometry const& grid, SurfaceSearch const& surface)
        : period(grid.ProbLength(2)), dz(grid.CellSize(2))
    {
        if (!surface.closed() || surface.surface().points.empty()) {
            throw std::invalid_argument("Mapped IBM requires a stationary closed body");
        }
        low = high = surface.surface().points.front();
        for (auto const& point : surface.surface().points) {
            for (int d = 0; d < 3; ++d) {
                low[d] = std::min(low[d],point[d]);
                high[d] = std::max(high[d],point[d]);
            }
        }
        zmid = 0.5*low[2]+0.5*high[2];
        if (low[0] <= grid.ProbLo(0) || low[1] <= grid.ProbLo(1) ||
            high[0] >= grid.ProbHi(0) || high[1] >= grid.ProbHi(1) ||
            high[2]-low[2] >= period-dz) {
            throw std::invalid_argument("Mapped IBM requires an interior body shorter than a z period minus one cell");
        }
    }

    Vec point(amrex::Array4<Real const> const& xyz, IntVect const& cell) const
    {
        return {xyz(cell,0),xyz(cell,1),zmid+std::remainder(xyz(cell,2)-zmid,period)};
    }

    bool overlaps(Vec const& a, Vec const& b) const
    {
        for (int d = 0; d < 3; ++d) {
            if (b[d] < low[d] || a[d] > high[d]) return false;
        }
        return true;
    }
};

void classify(amrex::Geometry const& grid, MetricData const& metric,
              SurfaceSearch const& surface, amrex::MultiFab& tags, int nghost)
{
    BodyBounds const bounds(grid,surface);
    auto const& centers = metric.cell_center_coordinates_cc();
    tags.define(centers.boxArray(),centers.DistributionMap(),1,nghost);
    auto const domain = grid.Domain();
    auto const physical = amrex::grow(domain,2,1);
    int flags[3]{}; // at least one solid, solid at physical edge, unresolved face
    std::vector<amrex::BaseFab<int>> masks(tags.local_size());
    amrex::FArrayBox host, packed;
    for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
        // The surface tree is host-resident. Stage one box at a time, once
        // per fixed geometry; only integer masks survive until connectivity.
        host.resize(centers[mfi].box(),3,amrex::The_Pinned_Arena());
        amrex::Gpu::dtoh_memcpy(host.dataPtr(),centers[mfi].dataPtr(),
                                std::size_t(host.size())*sizeof(Real));
        auto const xyz = host.const_array();
        auto& mask = masks[mfi.LocalIndex()];
        mask.resize(mfi.fabbox(),1,amrex::The_Cpu_Arena());
        auto const tag = mask.array();
        packed.resize(mfi.fabbox(),1,amrex::The_Pinned_Arena());
        auto const result = packed.array();
        for (amrex::BoxIterator bit(mfi.fabbox()); bit.ok(); ++bit) {
            auto const p = bit();
            result(p) = regular_cell;
            tag(p) = regular_cell;
            if (!physical.contains(p)) continue;
            auto const point = bounds.point(xyz,p);
            if (bounds.overlaps(point,point) && surface.inside(point)) tag(p) = solid_cell;
        }
        for (amrex::BoxIterator bit(mfi.validbox()); bit.ok(); ++bit) {
            auto const p = bit();
            if (tag(p) == solid_cell) {
                flags[0] = 1;
                if (p[0] == domain.smallEnd(0) || p[0] == domain.bigEnd(0) ||
                    p[1] == domain.smallEnd(1) || p[1] == domain.bigEnd(1)) flags[1] = 1;
            } else {
                amrex::Box const stencil = amrex::grow(amrex::Box(p,p),1);
                for (amrex::BoxIterator neighbor(stencil); neighbor.ok(); ++neighbor) {
                    if (tag(neighbor()) == solid_cell) {
                        tag(p) = forced_cell;
                        break;
                    }
                }
                for (int d = 0; d < 3; ++d) {
                    auto right = p;
                    ++right[d];
                    if (!physical.contains(right) || tag(right) == solid_cell) continue;
                    auto a = bounds.point(xyz,p);
                    auto b = bounds.point(xyz,right);
                    // Metric coordinate halos are periodic copies. Rebuild
                    // the short segment about its midpoint across the seam.
                    if (d == 2) {
                        double const mid = bounds.zmid +
                            std::remainder(a[2]+0.5*bounds.dz-bounds.zmid,bounds.period);
                        a[2] = mid-0.5*bounds.dz;
                        b[2] = mid+0.5*bounds.dz;
                    }
                    if (bounds.overlaps(a,b) && surface.crosses(a,b)) flags[2] = 1;
                }
            }
            result(p) = tag(p);
        }
        amrex::Gpu::htod_memcpy(tags[mfi].dataPtr(),packed.dataPtr(),
                                std::size_t(packed.size())*sizeof(Real));
    }
    ReduceIntMax(flags,3);
    if (!flags[0] || flags[1] || flags[2]) {
        throw std::invalid_argument("Mapped IBM requires a resolved interior body without thin face crossings");
    }
    tags.FillBoundary(grid.periodicity());
    detail::require_outlet(grid,tags,nullptr,[&](int local) { return masks[local].const_array(); });
}

} // namespace

amrex::MultiFab detail::mapped_tags(amrex::Geometry const& grid, MetricData const& metric,
                                    std::uint64_t epoch, SurfaceSearch const& surface, int nghost)
{
    require_mapped_epoch(metric,epoch);
    validate_grid(grid,metric);
    if (nghost < 1 || metric.cell_center_coordinates_cc().nGrowVect().min() < nghost) {
        throw std::invalid_argument("Mapped IBM needs physical centers over the full stencil");
    }
    amrex::MultiFab tags;
    classify(grid,metric,surface,tags,nghost);
    return tags;
}

MappedProjection::MappedProjection(amrex::Geometry const& grid, MetricData const& metric,
                                   std::uint64_t expected_epoch, SurfaceSearch const& surface)
    : m_grid(grid), m_metric(metric), m_epoch(expected_epoch),
      m_tags(detail::mapped_tags(grid,metric,m_epoch,surface,1))
{}

amrex::MultiFab const& MappedProjection::tags() const
{
    detail::require_mapped_epoch(m_metric,m_epoch);
    return m_tags;
}

ProjectionReport MappedProjection::project(amrex::Array<amrex::MultiFab,3>& flux,
                                           amrex::MultiFab& pressure, double dt,
                                           double tolerance, int max_iterations) const
{
    detail::WallTable const walls({detail::wall_field(m_grid,{},{})});
    return detail::project_bodies(m_grid,tags(),flux,pressure,walls,dt,tolerance,
                                  max_iterations,nullptr,nullptr,&m_metric);
}

} // namespace avwis::ibm
