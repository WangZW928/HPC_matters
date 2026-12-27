#ifndef AVWIS_IB_ROTOR_REACTION_H_
#define AVWIS_IB_ROTOR_REACTION_H_

#include "AVWiSIBAdvance.H"
#include "AVWiSIBWall.H"

namespace avwis::ibm::detail {

struct RotorReactionState {
    amrex::MultiFab const& tags;
    amrex::Array<amrex::MultiFab,3> const& flux;
    WallField wall;
};

// Collective after projection and halo fills, before accepting the candidate.
// Start and predicted are the unmirrored explicit predictor endpoints.
// Both need one internal and periodic halo cell. Start also needs physical halos.
RotorReaction record_rotor_reaction(
    amrex::Geometry const& geometry, RotorReactionState const& old_state,
    RotorReactionState const& new_state, amrex::MultiFab const& start,
    amrex::MultiFab const& predicted, amrex::MultiFab const& pressure,
    Vec const& shaft, amrex::GpuArray<amrex::Real,3> const& face_area,
    amrex::GpuArray<amrex::Real,3> const& inverse_spacing, amrex::Real viscosity, amrex::Real dt);

} // namespace avwis::ibm::detail

#endif
