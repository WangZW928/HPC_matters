#ifndef AVWIS_IB_CONNECTIVITY_H_
#define AVWIS_IB_CONNECTIVITY_H_

#include "AVWiSIBInterpolation.H"
#include "AVWiSIBWall.H"

#include <AMReX_Arena.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuMemory.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace avwis::ibm::detail {

// Label connected fluid components once per local box and propagate
// outlet reachability across box faces. Communication rounds then scale
// with boxes, not cells. Host masks may be empty on all-fluid tiles.
template<class HostMask>
void require_outlet(amrex::Geometry const& grid, amrex::MultiFab const& cells,
                    amrex::iMultiFab const* cuts, HostMask const& host_mask,
                    bool only_regular = false)
{
    using amrex::IntVect;
    struct Link { IntVect cell, neighbor; int component; };
    auto const& domain = grid.Domain();
    amrex::Gpu::synchronize();
    amrex::Gpu::LaunchSafeGuard host(false);
    amrex::iMultiFab markers(cells.boxArray(),cells.DistributionMap(),1,1,
                             amrex::MFInfo().SetArena(amrex::The_Pinned_Arena()));
    std::vector<std::vector<Link>> links(markers.local_size());
    std::vector<int> reached{1}; // Component zero is reserved for solid cells.
    std::vector<IntVect> queue;
    amrex::BaseFab<int> local_cuts;
    for (amrex::MFIter mfi(markers); mfi.isValid(); ++mfi) {
        auto const valid = mfi.validbox();
        auto const label = markers.array(mfi);
        auto& boundary = links[mfi.LocalIndex()];
        auto const mask = host_mask(mfi.LocalIndex());
        amrex::Array4<int const> cut;
        if (mask && cuts) {
            local_cuts.resize(mfi.fabbox(),1,amrex::The_Pinned_Arena());
            amrex::Gpu::dtoh_memcpy(local_cuts.dataPtr(),(*cuts)[mfi].dataPtr(),
                                    std::size_t(mfi.fabbox().numPts())*sizeof(int));
            cut = local_cuts.const_array();
        }
        for (amrex::BoxIterator bit(valid); bit.ok(); ++bit) {
            bool const blocked = mask && (only_regular ? mask(bit()) != regular_cell
                                                      : mask(bit()) == solid_cell);
            label(bit()) = blocked ? 0 : -1;
        }
        for (amrex::BoxIterator bit(valid); bit.ok(); ++bit) {
            if (label(bit()) != -1) continue;
            int const component = int(reached.size());
            reached.push_back(0);
            queue.clear();
            queue.push_back(bit());
            label(bit()) = component;
            for (std::size_t n = 0; n < queue.size(); ++n) {
                auto const p = queue[n];
                if (p[0] == domain.bigEnd(0)) reached[component] = 1;
                for (int d = 0; d < 3; ++d) {
                    for (int side : {-1,1}) {
                        auto other = p;
                        other[d] += side;
                        if (d != 2 && !domain.contains(other)) continue;
                        if (detail::cut_face(cut,side < 0 ? p : other,d)) continue;
                        if (!valid.contains(other)) {
                            boundary.push_back({p,other,component});
                        } else if (label(other) == -1) {
                            label(other) = component;
                            queue.push_back(other);
                        }
                    }
                }
            }
        }
    }

#ifdef AMREX_USE_GPU
    bool const device_exchange = amrex::ParallelContext::NProcsSub() > 1 &&
                                 !amrex::The_Comms_Arena()->isHostAccessible();
#endif
    while (true) {
        for (amrex::MFIter mfi(markers); mfi.isValid(); ++mfi) {
            auto const flag = markers.array(mfi);
            for (auto const& edge : links[mfi.LocalIndex()]) {
                flag(edge.cell) = reached[edge.component];
            }
        }
#ifdef AMREX_USE_GPU
        if (device_exchange) {
            // GPU-aware MPI can pack and unpack through device-only
            // buffers. Pinned markers remain accessible to both kernels
            // and the host traversal after the exchange completes.
            amrex::Gpu::LaunchSafeGuard exchange(true);
            markers.FillBoundary(grid.periodicity(),true);
            amrex::Gpu::streamSynchronize();
        } else
#endif
        {
            markers.FillBoundary(grid.periodicity(),true);
        }
        int progress[2]{};
        for (amrex::MFIter mfi(markers); mfi.isValid(); ++mfi) {
            auto const flag = markers.const_array(mfi);
            for (auto const& edge : links[mfi.LocalIndex()]) {
                if (!reached[edge.component] && flag(edge.neighbor) == 1) {
                    reached[edge.component] = 1;
                    progress[0] = 1;
                }
            }
        }
        progress[1] = std::find(reached.begin(),reached.end(),0) != reached.end();
        amrex::ParallelDescriptor::ReduceIntMax(progress,2);
        if (!progress[1]) return;
        if (!progress[0]) {
            throw std::invalid_argument("IBM geometry isolates a fluid region from the pressure outlet");
        }
    }
}

} // namespace avwis::ibm::detail
#endif
