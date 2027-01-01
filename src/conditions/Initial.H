#pragma once

#include "state/FlowState.H"

namespace avwis {

// Leave uniform fluxes intact. Nonuniform profiles require orthogonal axes.
void initialize_faces(const Hierarchy&, LevelFields&, const RunOptions&);

} // namespace avwis
