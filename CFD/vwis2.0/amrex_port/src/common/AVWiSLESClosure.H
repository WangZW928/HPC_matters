#ifndef AVWIS_LES_CLOSURE_H_
#define AVWIS_LES_CLOSURE_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <cmath>

// Inputs are a squared Smagorinsky coefficient, the volume defining the
// grid filter width, strain magnitude and physical distance to a no-slip wall.
AMREX_GPU_HOST_DEVICE inline
amrex::Real wall_limited_eddy_viscosity(amrex::Real cs2, amrex::Real volume,
                                       amrex::Real strain, amrex::Real wall_distance) noexcept
{
    const amrex::Real delta = std::cbrt(volume);
    const amrex::Real wall_length = amrex::Real(0.41)*wall_distance;
    const amrex::Real grid_length_squared = cs2*delta*delta;
    const amrex::Real wall_length_squared = wall_length*wall_length;
    return (wall_length_squared < grid_length_squared ? wall_length_squared : grid_length_squared)*strain;
}

#endif
