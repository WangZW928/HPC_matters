#pragma once

#include <AMReX_MultiFab.H>
#include <array>

namespace avwis {

// One level of primary unknowns. No history or ghosts until an operator needs them.
struct FlowState {
    FlowState(const amrex::BoxArray& cells, const amrex::DistributionMapping& owners);

    amrex::MultiFab pressure;
    std::array<amrex::MultiFab, 3> flux;
};

} // namespace avwis
