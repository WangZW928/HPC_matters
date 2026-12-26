#ifndef AVWIS_IB_SURFACE_OBSERVER_H_
#define AVWIS_IB_SURFACE_OBSERVER_H_

#include "AVWiSIBInterpolation.H"
#include "AVWiSIBSurfaceStats.H"

#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>

namespace avwis::ibm::detail {

struct DonorIndices {
    int local_box;
    amrex::GpuArray<amrex::IntVect,3> cells;
    amrex::IntVect point; // Global key, independent of the owning rank and local box.
};

// The geometry plan already resolved the nearest triangle and image stencil.
// Retain only those sparse indices needed to observe the same forcing points.
struct SurfaceObserver {
    SurfaceObserver(Surface const& mesh, SurfaceStatsOptions options,
                    std::vector<SurfaceSite> const& sites, std::vector<DonorIndices> const& donors);

    void capture(amrex::MultiFab const& predicted);
    void accept(amrex::MultiFab const& velocity, amrex::MultiFab const& pressure, bool initialization);

    // Collective. Only the I/O rank receives the encoded checkpoint.
    std::string checkpoint() const;
    void restore(std::string const& payload);
    bool written(amrex::Long step, double time) const noexcept;

    SurfaceStatistics statistics;
    amrex::Gpu::DeviceVector<DonorIndices> indices;
    amrex::Gpu::DeviceVector<SurfaceDonors> current, reconstructed;
};

} // namespace avwis::ibm::detail
#endif
