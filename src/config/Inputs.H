#pragma once

#include <array>
#include <string>

namespace avwis {

using Index = std::array<int, 3>;
using Point = std::array<double, 3>;

struct Inputs {
    Index cells{};
    Index periodic{};
    int max_grid_size = 0;
    Point origin{};
    Point length{1., 1., 1.};
    Point stretch{};
    double shear = 0.;
    std::string grid_format = "analytic";
    std::string grid_file;
    double reference_length = 1.;
    Index refine_lo{}, refine_hi{}; // Half-open coarse cell range.
    bool refined() const { return refine_hi != Index{}; }
    Point velocity{};
    double pressure = 0.;
};

Inputs read_inputs();

} // namespace avwis
