#pragma once

#include "state/FlowState.H"
#include "numerics/linear/Solve.H"
#include "execution/MaxAndSums.H"

namespace avwis {

struct Balance {
    double divergence;
    double net_flux;
    double mean_w;
};

Balance measure(const Hierarchy&, const LevelFields&, const amrex::MultiFab& velocity,
                const MaxAndSums&);
void log_step(const Snapshot&, Balance, SolveInfo, double elapsed);

} // namespace avwis
