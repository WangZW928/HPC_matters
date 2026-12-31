#pragma once

#include "state/FlowState.H"
#include "numerics/linear/Solve.H"

namespace avwis {

struct Balance {
    double divergence;
    double net_flux;
    double mean_w;
};

Balance measure(const Hierarchy&, const LevelFields&, const amrex::MultiFab& velocity);
void log_step(const Snapshot&, Balance, SolveInfo, double elapsed);

} // namespace avwis
