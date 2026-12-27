#include "AVWiSActuatorVortex.H"

#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>

#include <cmath>
#include <stdexcept>

namespace avwis::actuator {
namespace {

using amrex::IntVect;
using amrex::Real;
using Derivatives = amrex::GpuArray<Real,3>;

template <int axis>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Derivatives derivative(amrex::Array4<Real const> const& u, IntVect const& cell,
                       IntVect const& lo, IntVect const& hi, bool periodic,
                       Real inverse_two_h) noexcept
{
    IntVect offset(0);
    offset[axis] = 1;
    Derivatives result;
    if (!periodic && (cell[axis] == lo[axis] || cell[axis] == hi[axis])) {
        int const inward = cell[axis] == lo[axis] ? 1 : -1;
        offset[axis] = inward;
        auto const near = cell+offset;
        auto const far = near+offset;
        for (int n = 0; n < 3; ++n) {
            result[n] = inward*inverse_two_h*(3*(u(near,n)-u(cell,n))-(u(far,n)-u(near,n)));
        }
    } else {
        auto const plus = cell+offset;
        auto const minus = cell-offset;
        for (int n = 0; n < 3; ++n) {
            result[n] = (u(plus,n)-u(minus,n))*inverse_two_h;
        }
    }
    return result;
}

} // namespace

void vortex_fields(amrex::Geometry const& geometry, amrex::MultiFab const& velocity,
                   amrex::MultiFab& plot, int first)
{
    static_assert(AMREX_SPACEDIM == 3, "Actuator vortex fields require a three-dimensional grid");
    auto const& domain = geometry.Domain();
    auto const& cells = velocity.boxArray();
    auto const& mapping = velocity.DistributionMap();
    auto const ghosts = velocity.nGrowVect();
    if (geometry.Coord() != amrex::CoordSys::cartesian || !domain.ok() ||
        !velocity.isDefined() || velocity.nComp() != 3 || ghosts.min() < 1 ||
        cells.empty() || !cells.ixType().cellCentered() || cells.minimalBox() != domain ||
        cells.numPts() != domain.numPts() || !cells.isDisjoint() ||
        !plot.isDefined() || plot.boxArray() != cells || plot.DistributionMap() != mapping ||
        first < 0 || first > plot.nComp()-4) {
        throw std::invalid_argument("Vortex fields require a complete Cartesian velocity layout with halos and four matching plot components");
    }

    auto const lo = domain.smallEnd();
    auto const hi = domain.bigEnd();
    auto const h = geometry.CellSizeArray();
    amrex::GpuArray<bool,3> periodic{};
    Derivatives inverse_two_h{};
    IntVect required_ghosts(1);
    for (int d = 0; d < 3; ++d) {
        periodic[d] = geometry.isPeriodic(d);
        if (!std::isfinite(h[d]) || h[d] <= 0 || (!periodic[d] && domain.length(d) < 3)) {
            throw std::invalid_argument("Vortex fields require positive finite spacing and three cells in each nonperiodic direction");
        }
        inverse_two_h[d] = Real(0.5)/h[d];
        if (!std::isfinite(inverse_two_h[d])) {
            throw std::invalid_argument("Vortex fields require finite reciprocal grid spacing");
        }
        if (periodic[d]) continue;
        if (ghosts[d] >= 2) {
            required_ghosts[d] = 2;
            continue;
        }
        for (int b = 0; b < cells.size(); ++b) {
            auto const box = cells[b];
            if (box.length(d) == 1 && (box.smallEnd(d) == lo[d] || box.bigEnd(d) == hi[d])) {
                required_ghosts[d] = 2;
                break;
            }
        }
    }

    // A one-sided stencil needs the second inward neighbour. It lies beyond
    // a single halo only when the box is one cell thick at a physical face.
    amrex::MultiFab scratch;
    auto const* source = &velocity;
    if (!ghosts.allGE(required_ghosts)) {
        scratch.define(cells,mapping,3,required_ghosts);
        amrex::MultiFab::Copy(scratch,velocity,0,0,3,0);
        scratch.FillBoundary(geometry.periodicity());
        source = &scratch;
    }

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(plot,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const u = source->const_array(mfi);
        auto const out = plot.array(mfi);
        amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            IntVect const cell(i,j,k);
            auto const dx = derivative<0>(u,cell,lo,hi,periodic[0],inverse_two_h[0]);
            auto const dy = derivative<1>(u,cell,lo,hi,periodic[1],inverse_two_h[1]);
            auto const dz = derivative<2>(u,cell,lo,hi,periodic[2],inverse_two_h[2]);

            out(cell,first) = dy[2]-dz[1];
            out(cell,first+1) = dz[0]-dx[2];
            out(cell,first+2) = dx[1]-dy[0];
            // For A = grad(u), the strain/rotation norm difference is -tr(A*A).
            out(cell,first+3) = -Real(0.5)*(dx[0]*dx[0]+dy[1]*dy[1]+dz[2]*dz[2])
                - (dy[0]*dx[1]+dz[0]*dx[2]+dz[1]*dy[2]);
        });
    }
}

} // namespace avwis::actuator
