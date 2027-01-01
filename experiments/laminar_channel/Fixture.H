#pragma once

#include "config/RunOptions.H"

namespace avwis::channel {

// Independent guard for the two fixed verification problems. These values
// never supply the coefficients or stopping criteria to the integrator.
inline bool matches_reference(const RunOptions& run, bool periodic)
{
    return run.integrator == Integrator::euler && run.viscosity == 0.01 && run.dt == 1.e-4
           && run.steps == (periodic ? 1 : 100) && run.max_cfl == 0.0
           && run.force == (periodic ? Point{} : Point{0.0, 0.0, 0.12}) && run.rate == Point{}
           && run.initial == (periodic ? Initial::shear : Initial::poiseuille) && run.bulk == 1.0
           && !run.user_source && run.rtol == 1.e-12 && run.max_iter == 200 && run.div_tol == 5.e-11
           && run.restart.empty() && run.checkpoint.empty() && run.snapshot.empty();
}

} // namespace avwis::channel
