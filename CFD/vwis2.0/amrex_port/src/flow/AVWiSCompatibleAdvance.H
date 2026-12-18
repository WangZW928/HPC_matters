#ifndef AVWIS_COMPATIBLE_ADVANCE_H_
#define AVWIS_COMPATIBLE_ADVANCE_H_

#include "AVWiSGeneralAdvance.H"

#include <memory>

struct CompatibleAdvanceDiagnostics {
    // Maximum absolute cell balance residuals divided by physical cell volume.
    amrex::Real max_momentum_residual = 0;
    amrex::Real max_kinetic_residual = 0;
    amrex::Real max_flux_mismatch = 0; // Input endpoint integrated face-flux cache.
    // Integrated rates and outward stationary-wall force on the fluid.
    amrex::Real kinetic_energy_rate = 0;
    amrex::Real viscous_dissipation = 0;
    amrex::Array<amrex::Real,3> wall_force{};
    amrex::Array<amrex::Real,3> momentum_rate{};
};

/** Reusable scratch and pressure setup for one single-level grid. A workspace
 * binds the layout, periodicity and metric fields on first use. Keep their
 * values fixed over its lifetime and use a fresh workspace for a new grid.
 * Use one workspace per concurrent sequence of calls.
 */
class CompatibleAdvanceWorkspace {
public:
    CompatibleAdvanceWorkspace();
    ~CompatibleAdvanceWorkspace();
    CompatibleAdvanceWorkspace(CompatibleAdvanceWorkspace const&) = delete;
    CompatibleAdvanceWorkspace& operator=(CompatibleAdvanceWorkspace const&) = delete;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    friend GeneralAdvanceResult project_compatible_flow(
        GeneralAdvanceState&, GeneralAdvanceGeometry const&, GeneralVelocityBoundaryData const&,
        GeneralAdvanceOptions const&, CompatibleAdvanceWorkspace&);
    friend GeneralAdvanceResult advance_compatible_flow(
        GeneralAdvanceState&, GeneralAdvanceGeometry const&, GeneralVelocityBoundaryData const&,
        GeneralAdvanceOptions const&, CompatibleAdvanceWorkspace&, CompatibleAdvanceDiagnostics*);
    friend GeneralAdvanceResult check_compatible_flow(
        GeneralAdvanceState const&, GeneralAdvanceGeometry const&, GeneralVelocityBoundaryData const&,
        GeneralAdvanceOptions const&, CompatibleAdvanceWorkspace&);
};

/** Project the supplied physical cell velocity onto the nullspace of the
 * integrated compatible divergence and publish its corresponding face flux.
 * Pressure, time, step and pressure timestamp are preserved. Initial flux
 * contents are ignored. Pressure limits and divergence tolerance govern the
 * projection. The system is closed and unforced.
 */
GeneralAdvanceResult project_compatible_flow(
    GeneralAdvanceState& state, GeneralAdvanceGeometry const& grid,
    GeneralVelocityBoundaryData const& boundary, GeneralAdvanceOptions const& options,
    CompatibleAdvanceWorkspace& workspace);

/** Validate an accepted state against the compatible endpoint flux and
 * divergence, without mutating it. Suitable for checkpoint restart.
 */
GeneralAdvanceResult check_compatible_flow(
    GeneralAdvanceState const& state, GeneralAdvanceGeometry const& grid,
    GeneralVelocityBoundaryData const& boundary, GeneralAdvanceOptions const& options,
    CompatibleAdvanceWorkspace& workspace);

/** Advance Cartesian cell velocity by implicit midpoint. All nonperiodic sides
 * require stationary slip or no-slip walls (null boundary velocity). The
 * face-flux cache is the compatible trace of accepted velocity, pressure is the
 * full midpoint multiplier with zero volume-weighted mean, and time and step
 * advance together. These fields, diagnostics and timestamps are published only
 * after convergence. Valid velocity and flux and available velocity halos are
 * filled. Output pressure and flux ghosts are untouched.
 *
 * Face areas are positive-logical integrated Cartesian vectors, and cell
 * volumes are physical volumes. Supply a complete, matching single-level
 * layout, at least three cells in each direction, and a closed metric.
 * Legacy face coefficients are unused. Leave vwis_face_metrics null. If output
 * velocity has halos, supply face metric halos as for the general wall fill.
 * Pressure PCG supports diagonal and geometric multigrid on all backends.
 * GeometricMG combines a symmetric seven-point approximation with compatible
 * Schur line corrections on strongly coupled nonperiodic axes. NormalLDLT
 * supplies a compatible Schur factor on an Eigen CPU build (one rank and at
 * most 100,000 cells). The workspace can retain
 * either setup across solves. BoomerAMG and the scalar energy constraint
 * are unsupported. The result counts pressure iterations across the whole
 * step and retains the final pressure solve's true integrated residual norm.
 */
GeneralAdvanceResult advance_compatible_flow(
    GeneralAdvanceState& state, GeneralAdvanceGeometry const& grid,
    GeneralVelocityBoundaryData const& boundary, GeneralAdvanceOptions const& options,
    CompatibleAdvanceWorkspace& workspace, CompatibleAdvanceDiagnostics* diagnostics = nullptr);

#endif
