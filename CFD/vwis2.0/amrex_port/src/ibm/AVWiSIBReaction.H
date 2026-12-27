#ifndef AVWIS_IB_REACTION_H_
#define AVWIS_IB_REACTION_H_

#include "AVWiSIBAdvance.H"

namespace avwis::ibm::detail {

struct ReactionState {
    amrex::MultiFab const& tags;
    amrex::Array<amrex::MultiFab,3> const& flux;
    Vec const& wall_velocity;
};

// Collective after projection, with current pressure and predictor halos.
// The face fields share the directional conversions of the cell layout.
InterfaceReaction record_interface_reaction(
    amrex::Geometry const& geometry, ReactionState const& old_state, ReactionState const& new_state,
    amrex::MultiFab const& start, amrex::MultiFab const& predicted, amrex::MultiFab const& pressure,
    amrex::MultiFab const& distance, amrex::Array<amrex::MultiFab,3> const& mobility,
    amrex::GpuArray<amrex::Real,3> const& face_area, Vec const& spacing,
    amrex::GpuArray<amrex::Real,3> const& inverse_spacing, amrex::Real viscosity, amrex::Real dt,
    bool wall_extrapolation);

} // namespace avwis::ibm::detail

#endif
