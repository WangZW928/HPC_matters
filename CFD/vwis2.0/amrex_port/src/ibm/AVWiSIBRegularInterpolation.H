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
// One-cell halo, centered Cartesian coordinates. All three tags are tested,
// including vertices with zero weight. No second triangle on rejection.
ImageStencil regular_stencil(amrex::IntVect const& cell, Vec const& spacing,
                             Vec const& wall_to_cell, amrex::Array4<amrex::Real const> const& tags);

// Diagnostic -imm 1 initialization, one fixed closed body, zero wall velocity.
// Velocity and integrated face flux are the pre-IBM restart fields, including
// their solid values. Supply synchronized faces and one valid tag halo (z is
// periodic). The velocity halo is filled internally before sampling. Output
// velocity halos must be refreshed by the caller after recovery.
RegularInterpolationReport initialize_regular(amrex::Geometry const& geometry,
                                              amrex::MultiFab const& tags,
                                              amrex::Array<amrex::MultiFab,3>& flux,
                                              amrex::MultiFab& velocity,
                                              SurfaceSearch const& surface);

// Contra2Cart: recover tag 0, retain the incoming tag 1 velocity, zero tag 3.
// The mask is fixed, with the same disjoint layouts as initialize_regular.
void recover_regular(amrex::Geometry const& geometry, amrex::MultiFab const& tags,
                     amrex::Array<amrex::MultiFab,3> const& flux, amrex::MultiFab& velocity);

} // namespace avwis::ibm::detail

#endif
