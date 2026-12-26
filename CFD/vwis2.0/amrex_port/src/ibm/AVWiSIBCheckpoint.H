#ifndef AVWIS_IB_CHECKPOINT_H_
#define AVWIS_IB_CHECKPOINT_H_

#include "AVWiSIBAdvance.H"

namespace avwis::ibm::detail {

struct CheckpointMotion {
    Vec displacement;
    Vec wall;
    Rotor rotor;
    std::string extra;
};

void write_checkpoint(std::string const& path, std::string const& signature,
                      CheckpointMotion const& motion, amrex::Geometry const& geometry,
                      Surface const& surface, AdvanceOptions const& options,
                      amrex::MultiFab const& velocity, amrex::MultiFab const& pressure,
                      amrex::Array<amrex::MultiFab,3> const& flux);

// Restore only valid cells and faces into scratch fields on the caller's layout.
// Advance rebuilds the geometric search plans and boundary data before commit.
CheckpointMotion read_checkpoint(std::string const& path, std::string const& signature,
                                 amrex::Geometry const& geometry, Surface const& surface,
                                 AdvanceOptions const& options, amrex::MultiFab& velocity,
                                 amrex::MultiFab& pressure, amrex::Array<amrex::MultiFab,3>& flux);

} // namespace avwis::ibm::detail
#endif
