#pragma once

#include "mesh/Metrics.H"
#include <AMReX_RealVect.H>

namespace avwis::profiles {

// Pure functions on the execution device. Bump when changing a continuation law.
constexpr int version = 1;
constexpr double tau = 6.28318530717958647693;

AMREX_GPU_HOST_DEVICE inline double inlet(double y) noexcept
{
    return 6.0 * y * (1.0 - y);
}

// The channel prescribes only axial velocity. A y face is staggered in
// the profile direction and its normal component is identically zero.
AMREX_GPU_HOST_DEVICE inline double scale(VelocityProfile profile, const MetricView& metrics,
                                          amrex::IntVect point, int face = -1) noexcept
{
    if (profile == VelocityProfile::uniform || face == 1) {
        return 1.0;
    }
    return inlet(metrics.axis[1][point[1]] + 0.5 * metrics.width(1, point));
}

// Face samples. The component coordinate is a node, transverse coordinates are centers.
AMREX_GPU_HOST_DEVICE inline double initial(Initial kind, int d, double x, double y,
                                            double bulk) noexcept
{
    if (kind == Initial::poiseuille) {
        return d == 2 ? bulk * inlet(y) : 0.0;
    }
    if (kind == Initial::shear) {
        return d == 0 ? 1.0 : (d == 1 ? std::sin(tau * x) : 0.0);
    }
    if (d == 0) {
        return std::sin(tau * x) * std::cos(tau * y);
    }
    return d == 1 ? -std::cos(tau * x) * std::sin(tau * y) : 0.0;
}

} // namespace avwis::profiles
