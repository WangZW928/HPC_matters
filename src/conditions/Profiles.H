#pragma once

#include "mesh/Metrics.H"
#include <AMReX_RealVect.H>

namespace avwis::profiles {

// Pure functions on the execution device. Bump when changing a continuation law.
constexpr int version = 1;
constexpr double tau = 6.28318530717958647693;

AMREX_GPU_HOST_DEVICE inline double parabolic(const MetricView& metrics, int axis,
                                              int cell) noexcept
{
    const auto* x = metrics.axis[axis];
    // Measure from the nearer wall before adding the half width. Even when
    // both nodes are exact, the absolute cell center can round to a wall.
    const double top = x[metrics.extent[axis]];
    const double near_wall = amrex::min(x[cell] - x[0], top - x[cell + 1]);
    const double eta = (near_wall + 0.5 * (x[cell + 1] - x[cell])) / (top - x[0]);
    return 6.0 * eta * (1.0 - eta);
}

// The channel prescribes only axial velocity. A y face is staggered in
// the profile direction and its normal component is identically zero.
AMREX_GPU_HOST_DEVICE inline double scale(VelocityProfile profile, const MetricView& metrics,
                                          amrex::IntVect point, int face = -1) noexcept
{
    if (profile == VelocityProfile::uniform || face == 1) {
        return 1.0;
    }
    return parabolic(metrics, 1, point[1]);
}

// Face samples. The component coordinate is a node, transverse coordinates are centers.
AMREX_GPU_HOST_DEVICE inline double initial(Initial kind, int d, double x, double y) noexcept
{
    if (kind == Initial::shear) {
        return d == 0 ? 1.0 : (d == 1 ? std::sin(tau * x) : 0.0);
    }
    if (d == 0) {
        return std::sin(tau * x) * std::cos(tau * y);
    }
    return d == 1 ? -std::cos(tau * x) * std::sin(tau * y) : 0.0;
}

} // namespace avwis::profiles
