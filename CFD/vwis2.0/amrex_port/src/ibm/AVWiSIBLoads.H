#ifndef AVWIS_IB_LOADS_H_
#define AVWIS_IB_LOADS_H_

#include "AVWiSIBRotor.H"

namespace amrex {
class Geometry;
class MultiFab;
}

namespace avwis::ibm {

enum class LoadScheme { Triangles, LegacyFaces };
enum class ShearScheme { LinearFit, Quadratic };

struct Loads {
    Vec pressure_force{};
    Vec viscous_force{};
    Vec pressure_moment{};
    Vec viscous_moment{};
    double area = 0.0;
};

/**
 * Integrate pressure and wall-normal shear on a moving closed surface.
 * With two_sided=true, require a single-plane open sheet. Integrate
 * both faces with opposite normals and return the sum of their areas.
 * Remove rigid rotation at each sample so co-rotation has zero shear.
 * The moment center and surface quadrature remain in world coordinates.
 * A body whose Z extent is at least one period spans the Z slab and is clipped
 * at its ends. For a shorter body, only the sample coordinates wrap in Z.
 * LinearFit fits the two wall-relative samples through the wall value.
 * Quadratic interpolates the wall value and both samples, then evaluates
 * the derivative at the wall. Its accuracy also depends on the sample interpolation.
 * Unit density is assumed. The Cartesian grid is periodic in Z only.
 *
 * All ranks call with the same body and geometry. The cell-centered fields share
 * a valid-box layout, with correctly filled inter-box and periodic halos one cell
 * deep. The tag values 0 and 1 denote fluid, and 3 denotes solid. A sampling
 * stencil that uses a solid, invalid, or out-of-domain XY cell fails the call.
 */
Loads integrate_loads(amrex::Geometry const& geometry, SurfaceSearch const& search,
                      Vec const& displacement, Vec const& wall_velocity,
                      Vec const& moment_center, amrex::MultiFab const& tags,
                      amrex::MultiFab const& velocity, amrex::MultiFab const& pressure,
                      double viscosity, ShearScheme shear_scheme = ShearScheme::LinearFit,
                      Rotor const& rotor = {}, bool two_sided = false);

} // namespace avwis::ibm

#endif
