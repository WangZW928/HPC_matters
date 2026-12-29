#ifndef AVWIS_GENERAL_PRESSURE_OPERATOR_H_
#define AVWIS_GENERAL_PRESSURE_OPERATOR_H_

#include <AMReX_Array.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

/** Apply the single-level periodic three-dimensional pressure matrix -N G.
 *
 * The result is an integrated cell residual. Divide by physical cell volume
 * for the negative Laplacian per unit volume. Geometry is in logical
 * coordinates. Face field d stores the three coefficients
 * beta * S^d dot grad(xi^k), including integrated area but no grid-spacing
 * derivative factors. Coefficients on duplicate and periodic faces must agree.
 *
 * The scalar pressure and output cover the same full-domain BoxArray and
 * DistributionMapping and must not alias. Pressure needs one fresh corner halo
 * (FillBoundary with the supplied geometry and cross=false). Face layouts are
 * the respective nodal conversions of the cell layout. Only valid output cells
 * are overwritten. GPU execution follows the AMReX stream ordering.
 * Apply checks the complete layout and collectively checks aliasing. Repeated
 * hot-loop use would benefit from binding and validating the immutable layout
 * and the input/output storage once.
 */
void apply_general_pressure_operator(
    amrex::MultiFab const& pressure,
    amrex::Array<amrex::MultiFab const*, 3> const& face_coefficients,
    amrex::Geometry const& logical_geometry, amrex::MultiFab& integrated_result);

#endif
