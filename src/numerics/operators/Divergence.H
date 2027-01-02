#pragma once

#include "mesh/Metrics.H"
#include <AMReX_Math.H>

namespace avwis {

// Grow a six-term expansion from low to high. TwoSum retains each
// addition's rounding error, including cancellation in the low parts.
AMREX_GPU_DEVICE inline double sum_fluxes(amrex::GpuArray<double, 6> terms) noexcept
{
    for (int n = 1; n < 6; ++n) {
        double carry = terms[n];
        for (int m = 0; m < n; ++m) {
            const double next = carry + terms[m];
            const double high = next - carry;
            terms[m] = (carry - (next - high)) + (terms[m] - high);
            carry = next;
        }
        terms[n] = carry;
    }
    double net = terms[0];
    for (int n = 1; n < 6; ++n) {
        net += terms[n];
    }
    return net;
}

AMREX_GPU_DEVICE inline double net_outflow(MetricView::Field x, MetricView::Field y,
                                           MetricView::Field z, int i, int j, int k) noexcept
{
    amrex::GpuArray<double, 6> terms{
        x(i + 1, j, k), -x(i, j, k), y(i, j + 1, k), -y(i, j, k), z(i, j, k + 1), -z(i, j, k)};
    const double net = sum_fluxes(terms);
    if (amrex::Math::isfinite(net)) {
        return net;
    }
    // Six finite inputs can overflow before cancelling. Reserve three bits
    // of headroom and retain any subnormal bits lost during scaling.
    double low = 0.;
    for (int n = 0; n < 6; ++n) {
        const double value = terms[n];
        terms[n] = 0.125 * value;
        low += value - 8. * terms[n];
    }
    return 8. * sum_fluxes(terms) + low;
}

} // namespace avwis
