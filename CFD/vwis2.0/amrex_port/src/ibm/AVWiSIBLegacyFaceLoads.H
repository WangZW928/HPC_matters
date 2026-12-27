#ifndef AVWIS_IB_LEGACY_FACE_LOADS_H_
#define AVWIS_IB_LEGACY_FACE_LOADS_H_

#include "AVWiSIBLoads.H"

#include <optional>

namespace amrex { class iMultiFab; }

namespace avwis::ibm {

struct LegacyFaceLoads {
    // Integrated Cartesian force and r cross dF about the requested center.
    Loads cartesian{};
    // Original FSI.C reports the opposite sign. Neither moment is scaled.
    Vec native_pressure_moment{};
    Vec native_viscous_moment{};
    Vec projected_area{};
};

// Replay CalculateForces1 on a Cartesian grid. Count faces from a forced
// cell to a regular cell and evaluate shear at the forced cell. Gradients
// use physical-domain neighbors only, including at the periodic seam, as in
// the original solver. All ranks supply matching cell boxes with one filled
// inter-box and periodic ghost layer. Nonperiodic walls must be separated
// from the forced layer. With ownership, filter only the current forced cell.
// Always use the shared tags for neighbors. Body indices start at zero.
// For a compact body spanning the seam, supply its unwrapped world-frame Z
// bounds midpoint to choose each face's periodic image for the moment arm.
// Without a midpoint, use physical-domain face coordinates as in FSI.C.
LegacyFaceLoads legacy_face_loads(amrex::Geometry const& geometry, Vec const& moment_center,
                                  amrex::MultiFab const& tags, amrex::MultiFab const& velocity,
                                  amrex::MultiFab const& pressure, double viscosity,
                                  amrex::iMultiFab const* owners = nullptr, int body = 0,
                                  std::optional<double> periodic_z_midpoint = std::nullopt);

} // namespace avwis::ibm
#endif
