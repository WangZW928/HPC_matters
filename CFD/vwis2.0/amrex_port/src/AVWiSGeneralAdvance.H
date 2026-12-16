#ifndef VWIS_GENERAL_ADVANCE_H_
#define VWIS_GENERAL_ADVANCE_H_

#include "AVWiSGeneralPressureSolve.H"
#include "AVWiSGeneralVelocityBoundary.H"

struct VWiSFaceMetrics;

struct GeneralAdvanceState {
    amrex::Array<amrex::MultiFab*,3> flux;
    amrex::MultiFab& velocity;
    amrex::MultiFab& pressure;
    amrex::Real time = 0;
    int step = 0;
    amrex::Real pressure_time = 0;
};

struct GeneralAdvanceGeometry {
    amrex::Geometry const& geometry;
    amrex::MultiFab const& cell_volume;
    amrex::Array<amrex::MultiFab const*,3> face_area;
    amrex::Array<amrex::MultiFab const*,3> face_coefficients;
    // An explicit VWiS discretization uses these pressure coefficients and
    // traction on the same mesh as the integrated area and cell volume.
    VWiSFaceMetrics const* vwis_face_metrics = nullptr;
};

struct GeneralAdvanceOptions {
    amrex::Real dt = 0;
    amrex::Real viscosity = 0;
    int max_iterations = 40;
    amrex::Real relative_tolerance = 1e-9;
    amrex::Real absolute_tolerance = 1e-13;
    amrex::Real divergence_tolerance = 1e-9;
    GeneralPressureSolveOptions pressure{500,1e-11,1e-14};
    bool reuse_pressure_preconditioner = true;
    bool energy_constraint = false;
    bool audit_energy_budget = false;
};

// All powers are signed rates of reconstructed kinetic energy per unit density.
// Viscous dissipation is a nonnegative magnitude.
struct GeneralEnergyBudget {
    amrex::Real convective_power = 0;
    amrex::Real viscous_power = 0;
    amrex::Real pressure_power = 0;
    amrex::Real constraint_power = 0;
    amrex::Real viscous_dissipation = 0;
    amrex::Real kinetic_energy_rate = 0;
    amrex::Real budget_residual = 0;
    amrex::Real multiplier = 0;
};

struct GeneralAdvanceResult {
    enum class Status { Converged, InvalidInitialState, PressureFailure, IterationLimit };
    Status status = Status::IterationLimit;
    bool converged = false;
    int iterations = 0;
    amrex::Real fixed_point_error = 0;
    amrex::Real momentum_defect = 0;
    amrex::Real max_divergence = 0;
    amrex::Real max_boundary_flux_error = 0;
    amrex::Real pressure_time = 0;
    GeneralPressureSolveResult pressure;
    GeneralEnergyBudget energy;
    int pressure_preconditioner_builds = 0;
    int pressure_preconditioner_reuses = 0;
    amrex::Real pressure_preconditioner_setup_seconds = 0;
};

/** Advance an authoritative integrated face flux by coupled Crank–Nicolson.
 * Cell velocity needs exactly two halos. The geometry volume needs one fresh
 * halo and face areas need two fresh halos for the momentum and boundary kernels. The pressure is the full multiplier
 * at the half time; only its valid cells are published. The flow state
 * boundary data and optional integrated face acceleration are fixed over the
 * step. Each prescribed velocity side generates a pressure Neumann flux.
 * Velocity outflow requires an explicitly selected pressure Dirichlet datum.
 * The input flux must be finite, synchronized and feasible. All destination
 * fields and metadata are committed only after the step passes its gates.
 * The optional energy constraint adds lambda (F^old + F^new)/2 to the momentum rate
 * and prescribes the reconstructed midpoint kinetic-energy rate as minus
 * the integrated viscous dissipation. The constraint and the power audit
 * require unforced flow with periodic or homogeneous stationary walls.
 * The scalar correction can change total linear momentum on periodic grids.
 * A supplied pressure workspace also retains setup across time steps.
 */
GeneralAdvanceResult advance_general_flow(
    GeneralAdvanceState& state, GeneralAdvanceGeometry const& grid,
    GeneralVelocityBoundaryData const& velocity_boundary,
    GeneralPressureBoundaryData const& pressure_boundary,
    GeneralAdvanceOptions const& options,
    amrex::Array<amrex::MultiFab const*,3> const& source = {},
    GeneralPressureWorkspace* pressure_workspace = nullptr);

#endif
