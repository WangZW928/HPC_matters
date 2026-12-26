#ifndef AVWIS_IB_REGULAR_INTERPOLATION_H_
#define AVWIS_IB_REGULAR_INTERPOLATION_H_

#include "AVWiSIBInterpolation.H"

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

namespace avwis::ibm::detail {

struct RegularInterpolationReport {
    amrex::Long triangles{};
    amrex::Long rejected{}; // The first triangle contains a nonregular donor.
};

// Original InterceptionPoint / ICP, rotated from (I,J,K)=(-z,y,x).
// With a one-cell tag halo, reject triangles containing any nonregular
// donor (even with zero weight). Omit tags only for -fsi 1, where the
// original initializer reads every donor from a separate velocity snapshot.
ImageStencil regular_stencil(amrex::IntVect const& cell, Vec const& spacing,
                             Vec const& wall_to_cell,
                             amrex::Array4<amrex::Real const> const& tags = {});

// Native -imm 1/2/3 initialization, one fixed closed body, zero wall velocity.
// Velocity and integrated face flux are the pre-IBM restart fields, including
// their solid values. Supply synchronized faces and one valid tag halo (z is
// periodic). The velocity halo is filled internally before sampling. Output
// velocity halos must be refreshed by the caller after recovery.
RegularInterpolationReport initialize_regular(amrex::Geometry const& geometry,
                                              amrex::MultiFab const& tags,
                                              amrex::Array<amrex::MultiFab,3>& flux,
                                              amrex::MultiFab& velocity,
                                              SurfaceSearch const& surface,
                                              bool zero_forced_flux = false,
                                              bool retain_valid_seed = false);

// Average the normal velocity at each face touching a forcing point.
// In -imm 3 set that face to zero instead, including both internal sides.
// Preserve every other face. Update inter-box and periodic copies.
void refresh_regular_faces(amrex::Geometry const& geometry, amrex::MultiFab const& tags,
                           amrex::Array<amrex::MultiFab,3>& flux, amrex::MultiFab& velocity,
                           bool zero_forced_flux = false);

// Contra2Cart: recover tag 0, retain tag 1 and either retain or zero tag 3.
// The mask is fixed, with the same disjoint layouts as initialize_regular.
void recover_regular(amrex::Geometry const& geometry, amrex::MultiFab const& tags,
                     amrex::Array<amrex::MultiFab,3> const& flux, amrex::MultiFab& velocity,
                     bool retain_solid = false);

} // namespace avwis::ibm::detail

#endif
