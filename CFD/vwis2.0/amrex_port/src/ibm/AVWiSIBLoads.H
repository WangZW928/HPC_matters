#ifndef AVWIS_IB_LOADS_H_
#define AVWIS_IB_LOADS_H_

#include "AVWiSIBRotor.H"

#include <cstddef>
#include <vector>

namespace amrex {
class Geometry;
class MultiFab;
}

namespace avwis::ibm {

enum class LoadScheme { Triangles, LegacyFaces };
enum class ShearScheme { LinearFit, Quadratic };

inline constexpr double default_load_offset = 1.5;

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
 * load_offset is the first outward sample distance in projected cell widths.
 * The second sample is one projected width farther out. Values in [1, 2]
 * are supported for closed surfaces. Two-sided sheets require the default.
 * LinearFit fits the two wall-relative samples through the wall value.
 * Quadratic interpolates the wall value and both samples, then evaluates
 * the derivative at the wall. Its accuracy also depends on the sample interpolation.
 * Unit density is assumed. The Cartesian grid is periodic in Z only.
 *
 * All ranks call with the same body and geometry. The cell-centered fields share
 * a valid-box layout, with correctly filled inter-box and periodic halos one cell
 * deep. The tag values 0 and 1 denote fluid, and 3 denotes solid. A sampling
 * stencil that uses a solid, invalid, or out-of-domain XY cell fails the call.
 * For a closed surface on the uniform grid, paths from the quadrature point
 * to the sample and its nonzero donors must be clear of the periodic surface.
 * Planning fails collectively if Z coordinates exceed the subcell projection
 * range or if any path overlaps more than 4096 images of one surface.
 */
Loads integrate_loads(amrex::Geometry const& geometry, SurfaceSearch const& search,
                      Vec const& displacement, Vec const& wall_velocity,
                      Vec const& moment_center, amrex::MultiFab const& tags,
                      amrex::MultiFab const& velocity, amrex::MultiFab const& pressure,
                      double viscosity, ShearScheme shear_scheme = ShearScheme::LinearFit,
                      Rotor const& rotor = {}, bool two_sided = false,
                      double load_offset = default_load_offset);

namespace detail {

struct PlacedLoadSurface {
    SurfaceSearch const& search;
    Vec lower, upper; // Conservative world-space bounds before periodic wrapping.
    Vec displacement;
    Rotor rotor;
    bool spans_period;
};

// All ranks supply the same placements in registration order. Only other
// instances can occlude the current body, including instances sharing a search.
Loads integrate_loads(amrex::Geometry const& geometry,
                      std::vector<PlacedLoadSurface> const& surfaces, std::size_t body,
                      Vec const& wall_velocity, Vec const& moment_center, amrex::MultiFab const& tags,
                      amrex::MultiFab const& velocity, amrex::MultiFab const& pressure,
                      double viscosity, ShearScheme shear_scheme, double load_offset = default_load_offset);

} // namespace detail
} // namespace avwis::ibm

#endif
