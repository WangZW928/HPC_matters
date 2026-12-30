#pragma once

#include <array>

namespace avwis {

struct Inputs {
    std::array<int, 3> cells;
    std::array<int, 3> periodic;
    int max_grid_size;
};

Inputs read_inputs();

} // namespace avwis
