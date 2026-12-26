#include "AVWiSIBSurfaceObserver.H"

#include <AMReX_GpuLaunch.H>

namespace avwis::ibm::detail {

SurfaceObserver::SurfaceObserver(Surface const& mesh, SurfaceStatsOptions options,
                                 std::vector<SurfaceSite> const& sites,
                                 std::vector<DonorIndices> const& donors)
    : statistics(mesh,sites,options), indices(donors.size()), current(sites.size()),
      reconstructed(sites.size())
{
    AMREX_ALWAYS_ASSERT(sites.size() == donors.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice,donors.begin(),donors.end(),indices.begin());
}

void SurfaceObserver::capture(amrex::MultiFab const& predicted)
{
    // Read exactly the velocities consumed by apply_interpolation. This
    // storage is reused later for the optional predictor increment.
    auto const* locations = indices.data();
    auto* values = current.data();
    auto const u = predicted.const_arrays();
    amrex::ParallelFor(amrex::Long(indices.size()),[=] AMREX_GPU_DEVICE(amrex::Long i) noexcept {
        auto const& site = locations[i];
        for (int j = 0; j < 3; ++j) {
            for (int d = 0; d < 3; ++d) {
                values[i][j].velocity[d] = u[site.local_box](site.cells[j],d);
            }
        }
    });
    amrex::Gpu::streamSynchronize();
}

void SurfaceObserver::accept(amrex::MultiFab const& velocity, amrex::MultiFab const& pressure,
                             bool initialization)
{
    // The final pressure is the field used by body_loads. Only velocities
    // reconstructed from the accepted flux enter the next step's moments.
    auto const* locations = indices.data();
    auto* values = current.data();
    auto* history = reconstructed.data();
    auto const u = velocity.const_arrays();
    auto const p = pressure.const_arrays();
    amrex::ParallelFor(amrex::Long(indices.size()),[=] AMREX_GPU_DEVICE(amrex::Long i) noexcept {
        auto const& site = locations[i];
        for (int j = 0; j < 3; ++j) {
            auto const cell = site.cells[j];
            values[i][j].pressure = p[site.local_box](cell);
            for (int d = 0; d < 3; ++d) {
                history[i][j].velocity[d] = u[site.local_box](cell,d);
            }
        }
    });
    statistics.trial_device(values,history,initialization,false);
    statistics.accept_trial();
}

} // namespace avwis::ibm::detail
