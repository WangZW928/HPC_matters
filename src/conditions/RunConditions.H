#pragma once

#include "config/Inputs.H"
#include <optional>
#include <string_view>

namespace avwis {

// Supported combinations for the single-level Euler experiments.
void configure_conditions(Inputs& in, std::string_view mode, std::optional<double> bulk,
                          std::string_view inlet);

} // namespace avwis
