#ifndef AVWIS_IB_MOMENTUM_BUDGET_H_
#define AVWIS_IB_MOMENTUM_BUDGET_H_

#include "AVWiSIBAdvance.H"

#include <AMReX_Array4.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_IntVect.H>

namespace avwis::ibm::detail {

enum MomentumFluxComponent {
    carried_flux,
    contracted_flux,
    momentum_flux_components
};

// The two faces of cell p along direction d have indices p and p+e_d.
// Average the integrated volume fluxes, then divide by the face area.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real cartesian_cell_velocity(amrex::Array4<amrex::Real const> const& flux,
                                     amrex::IntVect const& p, int d, amrex::Real area,
                                     int component = 0) noexcept
{
    auto upper = p;
    ++upper[d];
    return amrex::Real(0.5)*(flux(p,component) + flux(upper,component))/area;
}

// All fields share the cell layout or its directional face conversions.
// Call collectively after the provisional faces are synchronized and
// before projection replaces the implicit flux.
void record_preprojection_momentum(amrex::MultiFab const& tags, amrex::MultiFab const& start,
                                    amrex::MultiFab const& predicted,
                                    amrex::Array<amrex::MultiFab,3> const& staged_flux,
                                    amrex::Array<amrex::MultiFab,3> const& implicit_flux,
                                    amrex::GpuArray<amrex::Real,3> const& area, Vec const& spacing,
                                    MomentumBudget& budget);

// Collective sum over the same fluid mask after reconstructing cell velocity.
Vec projected_momentum(amrex::MultiFab const& tags, amrex::MultiFab const& reconstructed,
                       Vec const& spacing);

} // namespace avwis::ibm::detail
#endif
