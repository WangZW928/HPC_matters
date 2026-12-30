#pragma once

#include "state/FlowState.H"
#include <AMReX_MLABecLaplacian.H>
#include <AMReX_MLMG.H>

namespace avwis::channel {

// Only the two unit-domain fixtures: orthogonal, periodic or stationary walls.
class Projection {
public:
    explicit Projection(const Hierarchy& mesh);
    int apply(LevelFields& predictor, double dt);
    double relative_residual() const { return relative_residual_; }

private:
    double relative_residual_ = 0.0;
    const Hierarchy& mesh_;
    amrex::MLABecLaplacian op_;
    std::array<amrex::MultiFab, 3> conductance_;
    amrex::MultiFab rhs_;
    std::unique_ptr<amrex::MLMG> solver_;
};
} // namespace avwis::channel
