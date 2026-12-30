#pragma once

#include "state/FlowState.H"

namespace avwis {

// Same-level and periodic donors must already be available.
void fill_physical(const Hierarchy&, LevelFields&, const Boundary&);
void fill_velocity(const Hierarchy&, amrex::MultiFab&, const Boundary&);
void prolong_ghosts(const Hierarchy&, const LevelFields& coarse, LevelFields& buffer,
                    LevelFields& fine);

} // namespace avwis
