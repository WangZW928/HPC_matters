#ifndef AVWIS_GENERAL_VELOCITY_BOUNDARY_H_
#define AVWIS_GENERAL_VELOCITY_BOUNDARY_H_

#include <AMReX_Array.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

enum class GeneralVelocityBoundary { Outflow, NoSlipWall, SlipWall, Inlet };

struct GeneralVelocityBoundaryData {
    // x-low, x-high, y-low, y-high, z-low, z-high. Periodic axes ignore both
    // entries. Outflow uses constant normal extrapolation.
    amrex::Array<GeneralVelocityBoundary,6> type{};
    // Cartesian wall or inlet velocity at the face. Null is a stationary wall
    // and is valid for outflow. An inlet requires an explicit field.
    amrex::Array<amrex::MultiFab const*,6> velocity{};
};

// Native momentum uses zero inlet corners and can freeze the inlet
// reflection about a supplied cell velocity throughout one evaluation.
// The reference needs as many same-level and periodic halos as the velocity
// field. In a zero-padded restart, the old RHS also uses zero inlet and
// physical corner ghost values.
struct VWiSMomentumBoundaryData {
    amrex::MultiFab const* inlet_reference_velocity = nullptr;
    bool zero_padded_restart = false;
    // A native seed with a physical inlet can still have zero high-K
    // outflow corners. This flag applies to the old RHS evaluation only.
    bool zero_padded_outlet_corners = false;
};

/** Fill physical velocity halos and prescribed boundary face volume fluxes.
 *
 * Inputs use a complete single-level cell layout. Cell velocity has three
 * Cartesian components. Face vectors have three components and represent
 * physical integrated area pointing in the positive logical direction.
 * Supplied side velocities and area vectors need fresh same-level and
 * periodic halos as deep as the cell velocity halos. Physical input face
 * ghosts are never used. Inputs on periodic axes are ignored.
 *
 * Same-level and periodic cell ghosts are filled before physical ghosts.
 * A corner starts at the interior donor obtained by reflecting wall/inlet
 * coordinates and clamping outflow coordinates. Apply wall/inlet transforms
 * in x, y, z order. Boundary data at corners use nearest valid tangential
 * indices on other physical axes and the filled halo across periodic seams.
 *
 * Target fields are scalar face MultiFabs in the corresponding converted
 * cell layout. Only exterior constrained faces are written, with S dot U_b
 * in the positive logical direction. These faces each have one owning cell
 * box. Interior, periodic seam, and outflow faces are left to the caller;
 * never use outflow targets to prescribe pressure Neumann data.
 */
void fill_general_velocity_boundary(
    amrex::MultiFab& velocity,
    amrex::Array<amrex::MultiFab const*,3> const& face_area,
    amrex::Geometry const& geometry, GeneralVelocityBoundaryData const& boundary,
    amrex::Array<amrex::MultiFab*,3> const& target_flux,
    VWiSMomentumBoundaryData const* vwis_boundary = nullptr);

#endif
