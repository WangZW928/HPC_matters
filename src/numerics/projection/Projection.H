#pragma once

#include "state/FlowState.H"
#include <AMReX_MLABecLaplacian.H>
#include "numerics/linear/Solve.H"
#include "execution/MaxAndSums.H"

namespace avwis {

// Single orthogonal level. Non-periodic normal fluxes must already be prescribed.
class Projection {
public:
    explicit Projection(const Hierarchy& mesh);

    // Collective, in place. Euler stores the non-incremental kinematic pressure
    // at half time with zero arithmetic mean. Refresh the trial before using halos.
    // Optional previous pressure has the same layout and synchronized interior/periodic halos.
    SolveInfo apply(LevelFields& predictor, const RunOptions& options,
                    const amrex::MultiFab* previous = nullptr);

private:
    const Hierarchy& mesh_;
    std::unique_ptr<amrex::MLABecLaplacian> op_;
    std::array<amrex::MultiFab, 3> conductance_;
    amrex::MultiFab rhs_;
    MaxAndSums reduction_{MaxAndSums::Last::maximum};
    std::unique_ptr<amrex::MLMG> solver_;
};
} // namespace avwis
