#ifndef AVWIS_ACTUATOR_VORTEX_H_
#define AVWIS_ACTUATOR_VORTEX_H_

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

namespace avwis::actuator {

// Write (curl_x, curl_y, curl_z, Q) to valid cells starting at first. Q is
// half the difference of the squared rotation and strain Frobenius norms.
// The three-component velocity and plot share a disjoint cell layout that
// covers one Cartesian domain. Output storage must not alias the velocity.
// Fill velocity's block and periodic halos through its allocated depth before
// calling. Physical ghost values are unused. A one-cell-wide boundary box
// with only one ghost in its normal direction triggers a two-layer scratch
// fill. All ranks participate. Nonperiodic axes require at least three cells.
void vortex_fields(amrex::Geometry const& geometry, amrex::MultiFab const& velocity,
                   amrex::MultiFab& plot, int first);

} // namespace avwis::actuator

#endif
