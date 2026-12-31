#pragma once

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
