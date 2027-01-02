#pragma once
#include "io/Fields.H"

namespace avwis {

void evolve(const Hierarchy&, FlowState&, const Inputs&, const FieldIO& = {});
void run_simulation(const Inputs&, std::ostream&);

} // namespace avwis
