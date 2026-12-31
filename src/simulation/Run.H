#pragma once
#include "state/FlowState.H"

namespace avwis {

void evolve(const Hierarchy&, FlowState&, const Inputs&);
void run_simulation(const Inputs&, std::ostream&);

} // namespace avwis
