#pragma once
#include "state/FlowState.H"

namespace avwis {

void save_fields(const Hierarchy&, const FlowState&, const Inputs&, const std::string& prefix,
                 bool checkpoint);
void load_checkpoint(const Hierarchy&, LevelFields&, Clock&, const Inputs&);

} // namespace avwis
