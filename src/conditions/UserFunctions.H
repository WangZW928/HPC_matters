#pragma once

#include <AMReX_RealVect.H>

// Example C++ callbacks for a periodic shear. Compile another header with
// AVWIS_USER_FUNCTIONS. Both callbacks must be pure and device-callable.
namespace avwis::user {

AMREX_GPU_HOST_DEVICE inline double initial(int component, const amrex::RealVect& face) noexcept
{
    return component == 2 ? std::sin(6.28318530717958647693 * face[1]) : 0.0;
}

AMREX_GPU_HOST_DEVICE inline double source(int component, const amrex::RealVect& center,
                                           double time, double base, double rate) noexcept
{
    const double factor = component == 2 ? 1.0 + std::cos(6.28318530717958647693 * center[1]) : 1.0;
    return base + time * rate * factor;
}

} // namespace avwis::user
