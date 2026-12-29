#ifndef AVWIS_GENERAL_MOMENTUM_H_
#define AVWIS_GENERAL_MOMENTUM_H_

#include "AVWiSLES.H"

struct VWiSFaceMetrics;

struct GeneralMomentumWorkspace {
    amrex::MultiFab acceleration;
    amrex::Array<amrex::MultiFab,3> momentum_flux;
};

// Linear map from synchronized integrated face flux to valid Cartesian cells.
// Accepts the face and cell layouts of compute_general_momentum. Only the
// three valid velocity components are written, with no boundary fill.
void reconstruct_general_cell_velocity(
    amrex::Array<amrex::MultiFab const*,3> const& flux,
    amrex::Array<amrex::MultiFab const*,3> const& face_area,
    amrex::MultiFab& velocity);

// 2 nu sum(V S:S) for the Green--Gauss symmetric velocity gradient.
// The midpoint velocity must have a fresh layer of boundary and box halos.
amrex::Real general_viscous_dissipation(
    amrex::MultiFab const& midpoint, amrex::MultiFab const& volume,
    amrex::Array<amrex::MultiFab const*,3> const& face_area, amrex::Real viscosity);

// Single-level conservative momentum rate on a logically Cartesian mesh.
// F is integrated volume flux; face_coefficients[d] contains the unweighted
// S^d dot grad(xi^m). Geometry spacing is logical. Face area and boundary
// input halos must satisfy fill_general_velocity_boundary. Valid input faces
// must agree on duplicate and periodic copies; metric and input storage is
// immutable for the evaluation and must not alias the outputs. Cell volumes
// need one fresh same-level and periodic halo.
// Outputs are reconstructed Cartesian velocity (two or more cell halos),
// prescribed target flux only on constrained exterior faces, and integrated
// face accelerations. Prescribed faces have zero rate. Outflow uses the
// adjacent interior acceleration. Caller-supplied scratch can be reused.
// VWiS metrics select the original two-point traction and the transfer of
// integrated cell forces with the face dual-volume Jacobian. Optional native
// boundary data hold the inlet Cartesian ghost value across the predictor.
// An enabled LES workspace is initialized by the old-state call with
// evaluate_les_at_old_state=true. Trials recompute the face gradients and
// use either frozen old-state or freshly evaluated eddy viscosity.
void compute_general_momentum(
    amrex::Array<amrex::MultiFab const*,3> const& flux,
    amrex::Array<amrex::MultiFab const*,3> const& face_area,
    amrex::Array<amrex::MultiFab const*,3> const& face_coefficients,
    amrex::MultiFab const& cell_volume, amrex::Geometry const& geometry,
    GeneralVelocityBoundaryData const& boundary, amrex::Real viscosity,
    amrex::MultiFab& velocity, amrex::Array<amrex::MultiFab*,3> const& target_flux,
    amrex::Array<amrex::MultiFab*,3> const& rate,
    GeneralMomentumWorkspace* workspace = nullptr,
    VWiSFaceMetrics const* vwis_face_metrics = nullptr,
    VWiSMomentumBoundaryData const* vwis_boundary = nullptr,
    LESWorkspace* les = nullptr, bool evaluate_les_at_old_state = false);

#endif
