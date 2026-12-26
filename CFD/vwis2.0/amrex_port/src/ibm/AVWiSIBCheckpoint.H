#ifndef AVWIS_IB_CHECKPOINT_H_
#define AVWIS_IB_CHECKPOINT_H_

#include "AVWiSIBAdvance.H"

namespace avwis::ibm::detail {

struct CheckpointMotion {
    std::vector<BodyMotion> motions;
    std::string extra;
    bool cn_seed = false;
};

void write_checkpoint(std::string const& path, std::string const& signature,
                      CheckpointMotion const& motion, amrex::Geometry const& geometry,
                      std::vector<Body> const& bodies, AdvanceOptions const& options,
                      amrex::MultiFab const& velocity, amrex::MultiFab const& pressure,
                      amrex::Array<amrex::MultiFab,3> const& flux,
                      amrex::MultiFab const* friction = nullptr, std::string const* surface = nullptr);

// Restore only valid cells and faces into scratch fields on the caller's layout.
// Advance rebuilds the geometric search plans and boundary data before commit.
CheckpointMotion read_checkpoint(std::string const& path, std::string const& signature,
                                 amrex::Geometry const& geometry, std::vector<Body> const& bodies,
                                 AdvanceOptions const& options, amrex::MultiFab& velocity,
                                 amrex::MultiFab& pressure, amrex::Array<amrex::MultiFab,3>& flux,
                                 amrex::MultiFab* friction = nullptr, std::string* surface = nullptr);

} // namespace avwis::ibm::detail
#endif
