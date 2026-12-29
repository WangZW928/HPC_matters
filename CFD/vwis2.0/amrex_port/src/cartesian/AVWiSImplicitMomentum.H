#ifndef AVWIS_IMPLICIT_MOMENTUM_H_
#define AVWIS_IMPLICIT_MOMENTUM_H_

#include <AMReX_Array.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

namespace avwis {
using MomentumFaces = amrex::Array<amrex::MultiFab, 3>;

struct ImplicitMomentumOptions {
    amrex::Real absolute_tolerance = 1.e-12;
    amrex::Real relative_tolerance = 1.e-10;
    int max_iterations = 100;
};

struct ImplicitMomentumReport {
    bool converged;
    int iterations;
    amrex::Real initial_residual;
    amrex::Real residual;
};

// Periodic uniform Cartesian trapezoidal momentum predictor. Faces store
// integrated volume flux, pressure is old cell pressure divided by density.
// old_faces and predictor use the pressure layout converted to face boxes.
// Predictor storage must be independent of old_faces. Only on convergence
// are the predictor's valid faces published. Projection
// and accepted time histories belong to the caller. Uses the coeff=1
// VWiS residual with the centered second-order Cartesian spatial branch.
// Picard iteration has a restricted convergence range compared with SNES
// Newton trust-region. The complete VWiS boundary/physics workflow and
// inactive historical BDF2 branch are outside this entry point.
ImplicitMomentumReport solve_implicit_momentum(
    amrex::Geometry const& geometry, MomentumFaces const& old_faces,
    amrex::MultiFab const& old_pressure, amrex::Real dt, amrex::Real viscosity,
    MomentumFaces& predictor, ImplicitMomentumOptions options = {});
}
#endif
