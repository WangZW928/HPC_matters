#ifndef AVWIS_GENERAL_ADVANCE_H_
#define AVWIS_GENERAL_ADVANCE_H_

#include "AVWiSLES.H"
#include "AVWiSGeneralPressureSolve.H"
#include "AVWiSGeneralVelocityBoundary.H"

#include <optional>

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
    // Minimum positive inward projection distance from each valid cell center
    // to the no-slip wall-face tangent planes in its logical columns.
    amrex::MultiFab const* wall_distance = nullptr;
};

enum class VWiSTimeScheme { CrankNicolson, BDF2 };
enum class GeneralNonlinearSolver { Picard, NewtonGMRES, Anderson };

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
    VWiSTimeScheme vwis_time_scheme = VWiSTimeScheme::CrankNicolson;
    GeneralNonlinearSolver nonlinear_solver = GeneralNonlinearSolver::Picard;
    int krylov_restart = 20;
    int max_linear_iterations = 200;
    LESOptions les;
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

// Statistics of the single LES evaluation at the incoming velocity endpoint.
struct GeneralLESStep {
    amrex::Real time;
    LESStatistics statistics;
};

struct GeneralAdvanceResult {
    enum class Status {
        Converged, InvalidInitialState, PressureFailure, IterationLimit,
        LinearFailure, LineSearchFailure
    };
    Status status = Status::IterationLimit;
    bool converged = false;
    int iterations = 0;
    amrex::Real fixed_point_error = 0;
    amrex::Real momentum_defect = 0;
    amrex::Real max_divergence = 0;
    amrex::Real max_boundary_flux_error = 0;
    amrex::Real pressure_time = 0;
    GeneralPressureSolveResult pressure;
    int pressure_solves = 0;
    GeneralEnergyBudget energy;
    int pressure_preconditioner_builds = 0;
    int pressure_preconditioner_reuses = 0;
    amrex::Real pressure_preconditioner_setup_seconds = 0;
    amrex::Real time_coefficient = 1;
    int linear_iterations = 0;
    int nonlinear_evaluations = 0;
    int rejected_steps = 0;  // Rejected internal nonlinear trial steps.
    // Unweighted norm over unique valid faces, with one copy of a periodic
    // seam. Coupled CN reports its projected fixed-point residual; native
    // time integration reports the unprojected predictor equation defect.
    amrex::Real initial_residual_l2 = 0;
    amrex::Real final_residual_l2 = 0;
    amrex::Real cfl_dt = 0;
    amrex::Real min_spacing = 0;
    std::optional<GeneralLESStep> les;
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
 * Crank–Nicolson with implicit LES evaluates the closure at both velocity
 * endpoints. Frozen LES uses the incoming eddy viscosity for all evaluations.
 * An optional LES snapshot receives valid old-endpoint fields only on success.
 * A supplied pressure workspace also retains setup across time steps.
 */
GeneralAdvanceResult advance_general_flow(
    GeneralAdvanceState& state, GeneralAdvanceGeometry const& grid,
    GeneralVelocityBoundaryData const& velocity_boundary,
    GeneralPressureBoundaryData const& pressure_boundary,
    GeneralAdvanceOptions const& options,
    amrex::Array<amrex::MultiFab const*,3> const& source = {},
    GeneralPressureWorkspace* pressure_workspace = nullptr,
    LESDiagnostics* les_diagnostics = nullptr);

struct VWiSIncrementalAdvanceResult : GeneralAdvanceResult {
    amrex::Real inlet_flux = 0;
    amrex::Real outlet_area = 0;
    amrex::Real outlet_velocity_correction = 0;
};

// The native inlet uses the previous velocity endpoint when forming the old
// momentum RHS, then freezes a new ghost value from the incoming endpoint
// throughout the predictor. Persist only the valid previous_velocity cells
// in a checkpoint. It is empty before step zero and for runs without inlets.
struct VWiSIncrementalHistory {
    amrex::MultiFab previous_velocity;
    bool zero_padded_restart = false;
    // BDF2 retains the previous accepted endpoint on valid faces, without halos.
    amrex::Array<amrex::MultiFab,3> previous_flux;
    int previous_step = -1;
    amrex::Real previous_time = 0;
    amrex::Real previous_dt = 0;
    // Used on the first old RHS only, for a seed with physical inlet
    // values and zero high-K outflow corners.
    bool zero_padded_outlet_corners = false;
};

// Optional snapshots of an accepted step. Fluxes use the positive logical
// direction. The outlet arrays are defined only when the high-K outlet is
// present and only their exterior plane contains data.
struct VWiSIncrementalDiagnostics {
    amrex::MultiFab phi;
    // Valid cells hold the normalized low component on a compensated step.
    // phi holds the high component on that step and the complete increment otherwise.
    amrex::MultiFab phi_low;
    // Positive face gradient of the compensated increment used in projection.
    // Only retained for consumers of accepted in-memory stage diagnostics.
    amrex::Array<amrex::MultiFab,3> compensated_pressure_gradient;
    amrex::Array<amrex::MultiFab,3> predictor_flux;
    amrex::Array<amrex::MultiFab,3> old_momentum_rate;
    amrex::Array<amrex::MultiFab,3> old_pressure_gradient;
    amrex::MultiFab outlet_flux_raw;
    amrex::MultiFab outlet_flux_clipped;
};

/** Advance body-fitted flow with the native incremental pressure sequence.
 * The supplied VWiS face metrics are required. Fixed velocity boundaries
 * may be used on all physical sides, and high K may instead be a type-4
 * outlet. Boundary values and integrated accelerations are held over the
 * step. Time and the step counter describe the incoming velocity endpoint.
 * Step zero holds the incoming outlet flux before area-weighted mass repair,
 * as the native ti=0 branch does. On later steps the outlet extrapolates
 * the predictor velocity, clips backflow, then repairs the net flux.
 *
 * The predictor uses CN, or BDF2 after a CN startup. Both hold old pressure
 * fixed, then project with dt / time_coefficient. One homogeneous-Neumann
 * solve produces a volume-zero-mean phi. The velocity endpoint uses the
 * corrected flux and pressure advances by P += phi. The pressure timestamp
 * is time + dt/2 for CN and time + dt for BDF2. Only valid pressure cells
 * are updated. A zero-padded native restart can request zero
 * inlet and corner ghosts for its first old RHS. A native seed with a
 * physical inlet can instead request zero high-K outlet corners in that
 * evaluation. A continuation
 * with inlets requires a separate copy of the previous velocity endpoint in
 * history. State, history, and diagnostics remain intact on failure. A
 * pressure workspace can retain setup across steps and retries independently
 * of checkpoint data. Implicit LES uses the old and predictor closures
 * in CN and only the predictor closure in BDF2. Old LES diagnostics use
 * the incoming momentum boundary data with either time treatment.
 */
VWiSIncrementalAdvanceResult advance_vwis_incremental_flow(
    GeneralAdvanceState& state, GeneralAdvanceGeometry const& grid,
    GeneralVelocityBoundaryData const& velocity_boundary,
    GeneralAdvanceOptions const& options, VWiSIncrementalHistory& history,
    amrex::Array<amrex::MultiFab const*,3> const& source = {},
    GeneralPressureWorkspace* pressure_workspace = nullptr,
    VWiSIncrementalDiagnostics* diagnostics = nullptr,
    LESDiagnostics* les_diagnostics = nullptr);

#endif
