#pragma once

#include "state/FlowState.H"
#include <AMReX_MLABecLaplacian.H>
#include "numerics/linear/Solve.H"
#include "execution/MaxAndSums.H"
#include <optional>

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

    // Use the accepted pressure gradient in the predictor, solve for its
    // increment and leave the full, mean-free pressure in the trial.
    SolveInfo increment(LevelFields& predictor, const RunOptions&, const amrex::MultiFab& base);

private:
    // An identically zero RHS needs no solve, halo exchange or flux correction.
    std::optional<SolveInfo> solve_pressure(LevelFields&, const RunOptions&,
                                            const amrex::MultiFab* guess);
    const Hierarchy& mesh_;
    std::unique_ptr<amrex::MLABecLaplacian> op_;
    std::array<amrex::MultiFab, 3> conductance_;
    amrex::MultiFab rhs_;
    MaxAndSums reduction_{MaxAndSums::Last::maximum};
    std::unique_ptr<amrex::MLMG> solver_;
};
} // namespace avwis
