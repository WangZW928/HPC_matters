#ifndef AVWIS_IB_REGULAR_MOMENTUM_H_
#define AVWIS_IB_REGULAR_MOMENTUM_H_

#include "AVWiSIBAdvance.H"

namespace avwis::ibm::detail {

class RegularWall;

// Original -second_order 1, -imm 1 on a uniform Cartesian grid. The
// pressure gradient and old RHS are held fixed throughout Picard iteration.
// Inputs and accepted history are immutable. The caller stages the trial
// velocity and flux, including any updated wall samples. Only regular-cell
// values change during the iteration. Both RHS fields are scratch.
// The static-wall experiment optionally centers the transverse gradient
// when both one-sided stencils touch nonregular cells. Off for native CN.
void predict_regular_cn(amrex::Geometry const& geometry, amrex::MultiFab const& tags,
                        amrex::Array<amrex::MultiFab,3> const& old_flux,
                        amrex::MultiFab const& old_velocity, amrex::MultiFab const& old_pressure,
                        bool from_seed, AdvanceOptions const& options, amrex::Real dt,
                        amrex::MultiFab& old_rhs, amrex::MultiFab& trial_rhs,
                        amrex::Array<amrex::MultiFab,3>& trial_flux,
                        amrex::MultiFab& trial_velocity, AdvanceReport& report,
                        RegularWall const* wall = nullptr);

// The old inlet ghost belongs to the previous step. The trial inlet ghost is
// reflected from the current accepted velocity once, before the nonlinear solve.
// At startup, previous is the original restart with its exterior padding.
// The symmetric corner uses the valid outlet trace on both slip walls,
// independently of the inlet history and first-step outlet treatment.
void regular_cn_halos(amrex::Geometry const& geometry, amrex::MultiFab& velocity,
                      amrex::MultiFab const& previous, amrex::Real inlet,
                      bool seed, bool restore = false, bool symmetric_corner = false);

} // namespace avwis::ibm::detail

#endif
