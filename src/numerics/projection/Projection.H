#pragma once

#include "state/FlowState.H"
#include <AMReX_MLABecLaplacian.H>
#include "numerics/linear/Solve.H"

namespace avwis {

// Single orthogonal level. Non-periodic normal fluxes must already be prescribed.
class Projection {
public:
    explicit Projection(const Hierarchy& mesh);
    SolveInfo apply(LevelFields& predictor, const RunOptions& options);

private:
    const Hierarchy& mesh_;
    amrex::MLABecLaplacian op_;
    std::array<amrex::MultiFab, 3> conductance_;
    amrex::MultiFab rhs_;
    std::unique_ptr<amrex::MLMG> solver_;
};
} // namespace avwis
