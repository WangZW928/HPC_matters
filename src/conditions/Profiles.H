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

// Exact average of 6 eta (1-eta) over a strip of normalized width dy.
// Either wall can be used as the origin for the midpoint.
AMREX_GPU_HOST_DEVICE inline double strip_average(double mid, double dy) noexcept
{
    return 6. * mid * (1. - mid) - 0.5 * dy * dy;
}

// A mapped y face can have a nonzero projection onto the inlet velocity.
// Sample at the y node there and integrate over strips elsewhere.
AMREX_GPU_HOST_DEVICE inline double scale(VelocityProfile profile, const MetricView& metrics,
                                          amrex::IntVect point, int face = -1) noexcept
{
    if (profile == VelocityProfile::uniform || (face == 1 && !metrics.inlet[1])) {
        return 1.0;
    }
    if (metrics.inlet[1]) {
        // Exact strip average of 6 eta (1-eta) on the inlet section.
        const auto* y = metrics.inlet[1];
        const int j = point[1];
        const double top = y[metrics.extent[1]];
        const double h = top - y[0];
        if (face == 1) {
            return strip_average(amrex::min(y[j] - y[0], top - y[j]) / h, 0.);
        }
        const double width = (y[j + 1] - y[j]) / h;
        const double mid = amrex::min(y[j] - y[0], top - y[j + 1]) / h + 0.5 * width;
        return strip_average(mid, width);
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
