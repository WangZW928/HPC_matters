#ifndef AVWIS_IB_OPEN_SWEEP_H_
#define AVWIS_IB_OPEN_SWEEP_H_

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

namespace avwis::ibm::detail {

// Smooth activation of a newly exposed fluid center over the larger
// of the wall travel and the viscous diffusion length. This factor
// controls the advector and wall-relative image trace only.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sweep_factor(amrex::Real gap, amrex::Real width) noexcept
{
    if (gap >= width) return 1;
    amrex::Real const t = gap/width;
    return amrex::max(amrex::Real(1.e-12),t*t*(3-2*t));
}

// Pressure uses the existing positive implicit mirror inverse, even
// when the trace is nearly coincident with the wall.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sweep_rate(amrex::Real rate, amrex::Real wall, amrex::Real beta) noexcept
{
    return beta < 1 ? wall + beta*(rate-wall) : rate;
}

// Positive-axis momentum flux density. Both cells use the same
// advector and upwind state. The caller supplies the outward sign.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sweep_advection(amrex::Real speed, amrex::Real wall, amrex::Real beta,
                            int side, amrex::Real center, amrex::Real neighbor) noexcept
{
    amrex::Real const advector = sweep_rate(speed,wall,beta);
    return advector*(side*advector >= 0 ? center : neighbor);
}

void prepare_sweep_weights(amrex::Geometry const& grid, amrex::MultiFab const& tags,
                            amrex::MultiFab const& distance, double width,
                            amrex::Array<amrex::MultiFab,3>& mobility);

// All arguments use a common, uniform cell layout. Both tags have one
// filled halo. start contains the new solid and recovered velocities.
// scratch is the unconsumed three-component momentum predictor, with
// at least one ghost. The accepted fields are read-only. Each
// changing cell uses the wall velocity from its fluid endpoint.
void transfer_sweep_momentum(amrex::Geometry const& grid, amrex::MultiFab const& old_tags,
                             amrex::MultiFab const& tags, amrex::MultiFab const& velocity,
                             amrex::MultiFab& start, amrex::MultiFab& scratch,
                             amrex::GpuArray<amrex::Real,3> old_wall,
                             amrex::GpuArray<amrex::Real,3> new_wall);

} // namespace avwis::ibm::detail
#endif
