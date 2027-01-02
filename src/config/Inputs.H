#pragma once

// Imported targets and toolchains can add options after CMake configuration.
#if defined(__FAST_MATH__) || defined(__ASSOCIATIVE_MATH__) || defined(_M_FP_FAST)                 \
    || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
#error "AVWiS requires precise math for finite-value checks and compensated summation"
#endif

#include "config/RunOptions.H"
#include <array>
#include <string>

namespace avwis {

using Index = std::array<int, 3>;

struct Inputs {
    Index cells{};
    Index periodic{};
    int max_grid_size = 0;
    Point origin{};
    Point length{1.0, 1.0, 1.0};
    Point stretch{};
    double shear = 0.0;
    std::string grid_format = "analytic";
    std::string grid_file;
    double reference_length = 1.0;
    // Half-open coarse cell range.
    Index refine_lo{};
    Index refine_hi{};
    bool refined() const { return refine_hi != Index{}; }
    Point velocity{};
    double pressure = 0.0;
    Boundary boundary{};
    RunOptions run;
};

Inputs read_inputs(bool running = false);

} // namespace avwis
