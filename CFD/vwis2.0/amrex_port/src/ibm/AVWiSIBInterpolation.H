#ifndef AVWIS_IB_INTERPOLATION_H_
#define AVWIS_IB_INTERPOLATION_H_

#include "AVWiSIBSurface.H"

#include <AMReX_Array.H>
#include <AMReX_Array4.H>
#include <AMReX_IntVect.H>
#include <AMReX_REAL.H>

namespace avwis::ibm {

constexpr int regular_cell = 0;
constexpr int forced_cell = 1;
constexpr int solid_cell = 3;
constexpr int image_radius = 2;

enum class ImageMethod { triangle, nearest_fluid, wall_value };

struct ImageStencil {
    amrex::GpuArray<amrex::IntVect,3> donors{};
    amrex::GpuArray<amrex::Real,3> weights{};
    amrex::Real wall_ratio = 0;
    ImageMethod method = ImageMethod::wall_value;
    amrex::Real sb = 0, sc = 0;

    // Only a stencil with a donor can be sampled.
    AMREX_GPU_HOST_DEVICE
    amrex::Real sample(amrex::Array4<amrex::Real const> const& source,
                       int component) const noexcept
    {
        amrex::Real value = 0;
        for (int n = 0; n < 3; ++n) {
            value += weights[n] * source(donors[n],component);
        }
        return value;
    }

    AMREX_GPU_HOST_DEVICE
    amrex::Real velocity(amrex::Array4<amrex::Real const> const& source, int component,
                         amrex::Real wall) const noexcept
    {
        if (method == ImageMethod::wall_value) {
            return wall;
        }
        return wall + wall_ratio * (sample(source,component) - wall);
    }
};

// Host-only search for the ray from the closest surface point through cell.
// A zero tag admits a donor. The tag array must cover cell +/- image_radius.
// Coordinates and distances are physical, even for unequal grid spacings.
// The result uses the nearest valid grid-plane triangle, an outward single
// donor with a projected distance, or the wall value when no donor exists.
ImageStencil make_image_stencil(amrex::IntVect const& cell, Vec const& spacing,
                                Vec const& wall_to_cell, Vec const& normal,
                                amrex::Array4<int const> const& donor_tags);

// Signed center offsets along separable coordinate lines. Entry
// image_radius+n gives x(i+n)-x(i), y(j+n)-y(j), z(k+n)-z(k).
// A periodic axis uses continuous physical distances over the seam.
using ImageOffsets = std::array<Vec,2*image_radius+1>;
ImageStencil make_orthogonal_stencil(amrex::IntVect const& cell, ImageOffsets const& offsets,
                                     Vec const& wall_to_cell, Vec const& normal,
                                     amrex::Array4<int const> const& donor_tags);

} // namespace avwis::ibm

#endif
