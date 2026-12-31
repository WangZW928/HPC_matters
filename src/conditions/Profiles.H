#pragma once

#include "config/RunOptions.H"
#include <AMReX_RealVect.H>

namespace avwis::profiles {

// Pure functions on the execution device. Bump when changing a continuation law.
constexpr int version = 1;
constexpr double tau = 6.28318530717958647693;

AMREX_GPU_HOST_DEVICE inline double inlet(double y) noexcept
{
    return 6.0 * y * (1.0 - y);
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
