#include "AVWiSLESWallDistance.H"
#include "AVWiSMetricData.H"

#include <AMReX_GpuContainers.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_Math.H>
#include <AMReX_ParallelDescriptor.H>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace amrex;
constexpr int plane_components = 6;

void include_wall(MultiFab& distance, MetricData const& metric, Box const& domain,
                  int normal, bool high_side)
{
    int const t0 = (normal + 1) % 3;
    int const t1 = (normal + 2) % 3;
    auto const origin = domain.smallEnd();
    int const width = domain.length(t0);
    auto const faces = static_cast<Long>(width) * domain.length(t1);
    if (faces > std::numeric_limits<int>::max() / plane_components) {
        throw std::invalid_argument("LES wall plane storage exceeds MPI capacity");
    }

    // Store one face center and unit normal per tangential index. Exterior
    // faces have a unique owner because they are nodal only in the normal
    // direction. Each rank contributes zero outside its part of the wall.
    Gpu::DeviceVector<Real> planes(plane_components * faces, Real(0));
    auto* const plane = planes.data();
    auto const& area = metric.face_area_vector_fc(normal);
    auto const& nodes = metric.node_coordinates_nd();
    int const wall_index = high_side ? domain.bigEnd(normal) + 1 : origin[normal];
    Real const inward_orientation = high_side ? Real(-1) : Real(1);
    for (MFIter mfi(area); mfi.isValid(); ++mfi) {
        Box surface = mfi.validbox();
        if (wall_index < surface.smallEnd(normal) || wall_index > surface.bigEnd(normal)) continue;
        surface.setSmall(normal, wall_index);
        surface.setBig(normal, wall_index);
        auto const xyz = nodes.const_array(mfi);
        auto const s = area.const_array(mfi);
        ParallelFor(surface, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            IntVect const at(i,j,k);
            auto const along0 = IntVect::TheDimensionVector(t0);
            auto const along1 = IntVect::TheDimensionVector(t1);
            int const index = (at[t0] - origin[t0]) + width * (at[t1] - origin[t1]);
            auto* const p = plane + plane_components * index;
            Real const sx = s(at,0), sy = s(at,1), sz = s(at,2);
            Real const inv_area = Real(1) / std::sqrt(sx*sx + sy*sy + sz*sz);
            for (int d = 0; d < 3; ++d) {
                p[d] = Real(.25) * (xyz(at,d) + xyz(at+along0,d) +
                                      xyz(at+along1,d) + xyz(at+along0+along1,d));
                p[3+d] = inward_orientation * s(at,d) * inv_area;
            }
        });
    }

    if (ParallelDescriptor::NProcs() > 1) {
        std::vector<Real> host(planes.size());
        Gpu::copy(Gpu::deviceToHost, planes.begin(), planes.end(), host.begin());
        ParallelDescriptor::ReduceRealSum(host.data(), static_cast<int>(host.size()));
        Gpu::copy(Gpu::hostToDevice, host.begin(), host.end(), planes.begin());
    }

    auto const& centers = metric.cell_center_coordinates_cc();
    for (MFIter mfi(distance); mfi.isValid(); ++mfi) {
        auto const xyz = centers.const_array(mfi);
        auto const out = distance.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            IntVect const at(i,j,k);
            int const index = (at[t0] - origin[t0]) + width * (at[t1] - origin[t1]);
            auto const* p = plane + plane_components * index;
            Real projection = 0;
            for (int d = 0; d < 3; ++d) {
                projection += (xyz(at,d) - p[d]) * p[3+d];
            }
            // An incompatible wall plane invalidates the cell even if
            // another wall has a usable projection.
            out(at) = projection > 0 && Math::isfinite(projection)
                ? amrex::min(projection, out(at)) : Real(-1);
        });
    }
}
} // namespace

amrex::MultiFab build_les_wall_distance(MetricData const& metric,
                                        amrex::Geometry const& geometry,
                                        GeneralVelocityBoundaryData const& boundary)
{
    using namespace amrex;
    auto const& cells = metric.cell_volume_cc();
    MultiFab distance;
    for (int normal = 0; normal < 3; ++normal) {
        if (geometry.isPeriodic(normal)) continue;
        for (int side = 0; side < 2; ++side) {
            if (boundary.type[2*normal+side] != GeneralVelocityBoundary::NoSlipWall) continue;
            if (!distance.isDefined()) {
                distance.define(cells.boxArray(), cells.DistributionMap(), 1, 0);
                distance.setVal(std::numeric_limits<Real>::infinity());
            }
            include_wall(distance, metric, geometry.Domain(), normal, side == 1);
        }
    }
    if (!distance.isDefined()) {
        throw std::invalid_argument("les_wall=mixing_length requires a physical no-slip wall");
    }
    if (!(distance.min(0) > 0)) {
        throw std::runtime_error(
            "les_wall=mixing_length requires finite positive inward wall-plane projections");
    }
    return distance;
}
