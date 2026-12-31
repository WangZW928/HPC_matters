#pragma once

namespace avwis {

// Preserve the identifiers stored in avwis-euler-v2.
enum class Initial { uniform = 0, poiseuille = 1, shear = 2, vortex = 3, user = 4 };
enum class VelocityProfile { uniform, parabolic_y };

} // namespace avwis
