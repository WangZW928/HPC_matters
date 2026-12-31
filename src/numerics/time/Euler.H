#pragma once
#include "numerics/operators/Momentum.H"
#include "numerics/projection/Projection.H"

namespace avwis {

// All steps reuse the operator hierarchy and acceleration field. The caller
// owns trial acceptance and validates refreshed face fluxes before publishing.
class Euler {
public:
    explicit Euler(const Hierarchy& mesh);
    SolveInfo advance(const FlowState&, LevelFields&, const RunOptions&);

private:
    const Hierarchy& mesh_;
    Projection projection_;
    amrex::MultiFab acceleration_;
};

} // namespace avwis
