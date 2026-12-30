#pragma once

#include <iosfwd>

namespace avwis {
struct Inputs;
void check_simulation(const Inputs& inputs, std::ostream& report);
} // namespace avwis
