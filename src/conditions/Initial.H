#pragma once

#include "state/FlowState.H"

namespace avwis {

// Seed valid faces of a single orthogonal level before boundary synchronization.
void initialize_faces(const Hierarchy&, LevelFields&, const RunOptions&);

} // namespace avwis
