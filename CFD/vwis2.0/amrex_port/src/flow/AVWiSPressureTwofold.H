#ifndef AVWIS_PRESSURE_TWOFOLD_H_
#define AVWIS_PRESSURE_TWOFOLD_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <cmath>
#include <limits>

namespace vwis_pressure {
struct Twofold {
    amrex::Real high;
    amrex::Real low;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real rounded_add(amrex::Real a, amrex::Real b) noexcept
{
#if defined(__CUDA_ARCH__)
    // Keep each TwoSum operation separate even in CUDA fast-math builds.
    if constexpr (sizeof(amrex::Real) == sizeof(float)) return __fadd_rn(a,b);
    else return __dadd_rn(a,b);
#else
    return a+b;
#endif
}

// Error-free TwoSum for finite, non-overflowing sums in round-to-nearest.
// These operations require normal floating-point association and rounding.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Twofold two_sum(amrex::Real a, amrex::Real b) noexcept
{
    const auto high = rounded_add(a,b);
    const auto b_part = rounded_add(high,-a);
    return {high,rounded_add(rounded_add(a,-rounded_add(high,-b_part)),rounded_add(b,-b_part))};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real rounded_sum(amrex::Real a, amrex::Real b, amrex::Real c) noexcept
{
    const auto ab = two_sum(a,b);
    const auto tail = two_sum(ab.low,c);
    const auto core = two_sum(ab.high,tail.high);
    const auto low = two_sum(core.low,tail.low);
    const auto candidate = two_sum(core.high,low.high);
    // If the two larger components land exactly halfway, the remaining
    // component decides whether to keep the rounded value or its neighbour.
    if (low.low != 0 && candidate.low != 0 &&
        std::signbit(candidate.low) == std::signbit(low.low)) {
        const auto neighbor = std::nextafter(candidate.high,
            std::copysign(std::numeric_limits<amrex::Real>::infinity(),candidate.low));
        if (std::abs(candidate.low) == 0.5*std::abs(neighbor-candidate.high)) return neighbor;
    }
    return candidate.high;
}
}

#endif
