#pragma once

#include "conditions/ProfileKind.H"
#include <array>

namespace avwis {

using Point = std::array<double, 3>;
enum class BoundaryKind { extrapolate, wall, slip, inlet, balance, pressure };

struct BoundaryValue {
    Point velocity{};
    double pressure = 0.0;
};

struct BoundarySide {
    BoundaryKind kind = BoundaryKind::extrapolate;
    BoundaryValue value{};
    VelocityProfile profile = VelocityProfile::uniform;
};

using Boundary = std::array<BoundarySide, 6>; // xlo, xhi, ylo, yhi, zlo, zhi

// All ranks enable or disable sampling together. Only the IO rank calls the
// pure, spatially uniform callback for prescribed sides.
// The side kind and periodic topology are immutable across trials.
using BoundaryFunction = BoundaryValue (*)(int side, const BoundarySide& base, double time,
                                           double pressure_time) noexcept;

struct FluxBudget {
    double inflow = 0.0;
    double outflow = 0.0;
    double correction = 0.0;
};

struct LevelFields;
class Hierarchy;

// All ranks participate. A null diagnostic denotes a compatible boundary.
bool valid_walls(const Hierarchy&, const Boundary&);
void impose_fine_walls(const Hierarchy&, LevelFields&, const Boundary&);
const char* predict_exit(const Hierarchy&, LevelFields&, const Boundary&);
const char* impose(const Hierarchy&, LevelFields&, const Boundary&, FluxBudget&,
                   bool preserve_outlet = false);

} // namespace avwis
