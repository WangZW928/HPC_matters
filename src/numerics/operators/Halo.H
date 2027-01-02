#pragma once

#include "state/FlowState.H"

namespace avwis {

// At level zero the synchronized valid faces suffice. Fill velocity halos separately.
void reconstruct(const Hierarchy&, int, const LevelFields&, amrex::MultiFab&);

// Same-level and periodic donors must already be available.
void fill_physical(const Hierarchy&, int, LevelFields&, const Boundary&, const amrex::MultiFab&,
                   SlipData&);
void fill_velocity(const Hierarchy&, int, amrex::MultiFab&, const Boundary&);
void prolong_ghosts(const Hierarchy&, const LevelFields& coarse, LevelFields& buffer,
                    LevelFields& fine);

} // namespace avwis
