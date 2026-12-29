#ifndef AVWIS_SOLVER_H_
#define AVWIS_SOLVER_H_

#include "CartesianBoundaryConfig.H"
#include "AVWiSImplicitMomentum.H"
#include "AVWiSMetricData.H"
#include "AVWiSMappedOperators.H"

#include <AMReX_Array.H>
#include <AMReX_BCRec.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>

#include <string>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

/** Physical staggering of a registered field; fields are never implicitly converted. */
enum class FieldLocation { Cell, XFace, YFace, ZFace };

struct BoundaryDiagnostics {
    std::uint64_t valid_epoch = 0;
    std::uint64_t halo_epoch = 0;
    std::uint64_t physical_epoch = 0;
    amrex::Real outward_boundary_flux = 0.0;
    amrex::Real integrated_divergence = 0.0;
    amrex::Real max_abs_divergence = 0.0;
};

struct ProjectionDiagnostics {
    amrex::Real max_divergence_before = 0.0;
    amrex::Real max_divergence_after = 0.0;
    amrex::Real rhs_mean = 0.0;
    amrex::Real final_residual = 0.0;
    amrex::Real full_relative_residual = 0.0;
    int outer_iterations = 0;
    int inner_iterations = 0;
    bool singular = false;
    int momentum_iterations = 0;
    amrex::Real momentum_residual = 0.0;
};

struct TimeStepDiagnostics {
    amrex::Real advective_cfl = 0.0;
    amrex::Real diffusive_number = 0.0;
    amrex::Real projection_time_coefficient = 1.0;
};

/** P8-003 cell-containing point sample on the uniform Cartesian level. */
struct UniformPointSample {
    amrex::Array<int, AMREX_SPACEDIM> cell{};
    amrex::Array<amrex::Real, AMREX_SPACEDIM> cell_center{};
    amrex::Array<amrex::Real, AMREX_SPACEDIM> velocity{};
    amrex::Real pressure = 0.0;
    amrex::Real divergence = 0.0;
};

/** P8-003 area-weighted cell section summary plus collocated normal flow. */
struct UniformPlaneStatistics {
    int direction = 0;
    int cell_index = 0;
    amrex::Real coordinate = 0.0;
    amrex::Long cell_count = 0;
    amrex::Array<amrex::Real, AMREX_SPACEDIM> mean_velocity{};
    amrex::Real mean_pressure = 0.0;
    amrex::Real normal_flow = 0.0;
};

/** Globally reduced instantaneous integral/statistical diagnostics. */
struct UniformFlowDiagnostics {
    amrex::Real integrated_divergence = 0.0;
    amrex::Real max_abs_divergence = 0.0;
    amrex::Real net_mass_flux = 0.0;
    amrex::Real outlet_flow = 0.0;
    amrex::Array<amrex::Real, AMREX_SPACEDIM> momentum{};
    amrex::Real kinetic_energy = 0.0;
    amrex::Real pressure_mean = 0.0;
    amrex::Real pressure_min = 0.0;
    amrex::Real pressure_max = 0.0;
};

/**
 * P0--P2 field contract. `ghost_cells` is allocated same-level halo width;
 * ghost reads require fill_ghost_cells() after a valid-region write.  The
 * `time_layer` is descriptive metadata, not evidence of an integrator.
 */
struct FieldSpec {
    std::string name;
    FieldLocation location;
    int components;
    int ghost_cells;
    std::string units;
    std::string time_layer;
    std::string component_names;
    std::string ownership;
};

/** Cartesian metric names and values; no curvilinear metric is implied. */
struct MetricSpec {
    std::string name;
    std::string location;
    std::string value;
    std::string meaning;
};

/**
 * Owns the flow fields, metric and workspaces of one AMReX level. The
 * configured coordinate and pressure operators share the level's cell layout
 * and DistributionMapping. Face fields store integrated volume flux with
 * duplicate faces synchronized by AMReX before stencil consumers read them.
 */
class AVWiSSolver {
public:
    /**
     * Define the simulation level and split n_cell by max_grid_size. The
     * geometry box defines the grid extents before applying the selected
     * mapping. is_periodic controls wrapping and nghost sets state halo width.
     */
    AVWiSSolver(amrex::Vector<int> const& n_cell, int max_grid_size,
                    int nghost, amrex::RealBox const& physical_domain,
                    amrex::Vector<int> const& is_periodic,
                    CartesianBoundaryConfig const& boundary = {},
                    MappingOperatorConfig const& mapping_operator = {});

    /** Initialize valid state to zero and, when configured, execute the P3 boundary pipeline. */
    void initialize();
    /** Sync shared face owners, then exchange same-level/MPI/periodic ghosts only. */
    void fill_ghost_cells();
    /** Fill non-periodic physical ghosts and impose boundary-normal Ucont faces. */
    void fill_physical_ghost_cells();
    /** Internal variant used after projection; public for CUDA extended-lambda compilation. */
    void fill_physical_ghost_cells_impl(bool impose_boundary_flux);
    /** Required order: same-level/MPI/periodic halo, then physical ghosts/faces. */
    void apply_boundary_pipeline(char const* stage, bool emit_diagnostics = false);
    /** Explicit Euler predictor plus coordinate-matched projection. Opt-in
     * face_authoritative evolves Ucont + dt*I(RHS), then reconstructs Ucat.
     * spatial_body_force is an optional cell-centered acceleration at time n,
     * added to the uniform body_force. Its layout must match this solver; only
     * valid values are read, so no forcing ghosts are required. The caller owns
     * the field and updates it before each step; it is not checkpointed.
     * The incremental-pressure path validates candidates before publication;
     * instantaneous pressure with failure_contract=rollback also stages the
     * whole step until numerical checks pass. Publication faults remain fatal.
     */
    void advance_one_step(
        amrex::Real dt, amrex::Real viscosity = 0.1,
        amrex::Array<amrex::Real, AMREX_SPACEDIM> const& body_force = {},
        amrex::MultiFab const* spatial_body_force = nullptr);
    // Select the optional nonlinear predictor for subsequent steps.
    void configure_implicit_momentum(avwis::ImplicitMomentumOptions options = {});
    void initialize_periodic_vortex();
    /** Projection diagnostics from the last successfully completed advance.
     * Failed attempts do not publish a new report or advance time/step counters.
     */
    ProjectionDiagnostics const& last_step_projection() const noexcept {
        return m_last_step_projection;
    }
    /** Conservative explicit-step diagnostics; limits are guards, not a nonlinear stability proof. */
    TimeStepDiagnostics time_step_diagnostics(amrex::Real dt, amrex::Real viscosity) const;
    /** Reconstruct Cartesian cell velocity from integrated face fluxes with
     * the active metric, then refresh velocity and state halos. */
    void sync_ucat_from_ucont();
    /** Interpolate Cartesian cell velocity into integrated normal face fluxes
     * with the active metric, then synchronize duplicate face owners. */
    void sync_ucont_from_ucat();
    /** Solve the P4 Cartesian pressure correction and project integrated face fluxes. */
    ProjectionDiagnostics project_cartesian(amrex::Real dt, amrex::Real time_coefficient = 1.0);
    /** Project mapped face fluxes with the configured orthogonal or deferred
     * nonorthogonal operator. The deferred path requires periodic geometry. */
    ProjectionDiagnostics project_mapped(amrex::Real dt, amrex::Real time_coefficient = 1.0);
    ProjectionDiagnostics project_orthogonal(amrex::Real dt, amrex::Real time_coefficient = 1.0);
    /** Conservative Cartesian -div(Ucont[d] * face_average(Ucat)) / cell volume. */
    void compute_cartesian_advection_rhs(amrex::MultiFab& rhs);
    /** Uniform Cartesian constant-coefficient nu*Laplacian(Ucat), component-wise. */
    void compute_cartesian_viscous_rhs(amrex::MultiFab& rhs, amrex::Real viscosity);
    /** Coordinate-dispatched conservative momentum advection RHS. */
    void compute_advection_rhs(amrex::MultiFab& rhs);
    /** Coordinate-dispatched constant-coefficient physical Laplacian RHS. */
    void compute_viscous_rhs(amrex::MultiFab& rhs, amrex::Real viscosity);
    /** Globally reduced P3 boundary/divergence/freshness report; diagnostic only, never a RHS. */
    BoundaryDiagnostics boundary_diagnostics(char const* stage, bool require_fresh = true) const;
    /** Collective layout and global pressure diagnostics after initialization
     * or a completed step. All MPI ranks participate; the IO rank prints. */
    void diagnostics() const;
    /** Write schema-only metadata; this never writes a plotfile/restart payload. */
    void write_metadata_manifest(std::string const& path) const;
    /** Write an AMReX VisMF checkpoint plus a strict, versioned Header manifest. */
    void write_checkpoint(std::string const& path) const;
    /** Restore persistent fields/time layers with strict Cartesian or mapped provenance. */
    void read_checkpoint(std::string const& path);
    /** Sample the containing cell; the current P8-003 implementation is CPU/single-rank. */
    UniformPointSample sample_uniform_point(
        amrex::Array<amrex::Real, AMREX_SPACEDIM> const& position) const;
    /** Reduce a cell plane and its collocated integrated normal face flux. */
    UniformPlaneStatistics uniform_plane_statistics(int direction, int cell_index) const;
    /** Write every cell on one section as deterministic CSV (not an AMReX plotfile). */
    void write_uniform_plane_csv(std::string const& path, int direction, int cell_index) const;
    /** Compute conservation, energy, momentum, and pressure statistics. */
    UniformFlowDiagnostics uniform_flow_diagnostics() const;
    /** Read-only active metric owned for the complete solver lifetime. */
    MetricData const& metric_data() const noexcept { return m_metric_data; }
    /** Epoch frozen when the active metric was successfully built. */
    std::uint64_t metric_epoch() const noexcept { return m_metric_epoch; }
    MappingOperatorConfig const& mapping_operator_config() const noexcept {
        return m_mapping_operator;
    }

private:
    ProjectionDiagnostics project_mapped_with_accuracy(
        amrex::Real dt, amrex::Real time_coefficient, DeferredProjectionAccuracy accuracy,
        bool staged_advance = false);
    // Only the incremental-pressure opt-in allocates these candidates.
    // Phi is pressure-scaled (alpha=1), P is the committed cumulative multiplier.
    enum class PressureIncrementPhase { Ready, Predictor, CorrectionReady };
    struct PressureIncrementWorkspace {
        amrex::MultiFab phi, pressure;
        PressureIncrementPhase phase = PressureIncrementPhase::Ready;
    };
    std::unique_ptr<PressureIncrementWorkspace> m_pressure_increment;
    void advance_incremental_pressure(
        amrex::Real dt, amrex::Real viscosity,
        amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& force,
        amrex::MultiFab const* spatial_body_force);
    ProjectionDiagnostics build_implicit_predictor(amrex::Real dt, amrex::Real viscosity);
    void rotate_velocity_history();
    void record_completed_step(amrex::Real dt, amrex::Real start,
                               ProjectionDiagnostics const& report);
    // Stage the pressure-free face candidate and measure the old-pressure predictor.
    ProjectionDiagnostics build_incremental_predictor(
        amrex::Real dt, amrex::Real viscosity,
        amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& force,
        amrex::MultiFab const* spatial_body_force);
    // Correct the staged candidate and audit the actual rounded pressure and fluxes.
    void project_incremental_candidate(amrex::Real dt, ProjectionDiagnostics& report);
    /** Coordinate-dispatched periodic pressure solve; publishes only candidates. */
    DeferredProjectionResult solve_incremental_pressure(
        amrex::MultiFab& pressure, amrex::MultiFab const& integrated_rhs);
    // Case setup/export must coordinate solver-owned fields. One internal
    // bridge avoids exposing raw MultiFabs or case-specific declarations here.
    friend class AVWiSCaseRunnerAccess;
    friend class AVWiSContractTestAccess;

    void register_fields();
    void register_metric_metadata();
    void define_boundary_metadata();
    void validate_boundary_config() const;
    static void validate_projection_time_scale(
        amrex::Real dt, amrex::Real time_coefficient, char const* projection);
    void validate_projection_boundary_policy() const;
    void mark_valid_modified();
    void require_ghosts_fresh(char const* consumer) const;
    amrex::Real boundary_flux(int dir, bool high) const;
    amrex::Real inlet_profile_integral(int dir, bool high) const;
    void sync_ucat_from_ucont_impl(bool reapply_boundary_flux);
    void compute_cartesian_divergence(amrex::MultiFab& divergence) const;
    amrex::Real validate_singular_rhs_compatibility(amrex::MultiFab const& rhs) const;

    amrex::Geometry m_geom;
    amrex::BoxArray m_ba;
    amrex::DistributionMapping m_dm;
    MetricData m_metric_data;
    std::uint64_t m_metric_epoch = 0;
    MappingOperatorConfig m_mapping_operator;

    // Cell IndexType. Nvert remains a legacy classifier, never an EB volume fraction.
    amrex::MultiFab m_p;
    amrex::MultiFab m_phi;
    amrex::MultiFab m_nvert;
    amrex::MultiFab m_ucat;
    amrex::MultiFab m_ucat_old;
    amrex::MultiFab m_ucat_older;
    amrex::MultiFab m_projection_rhs;
    amrex::MultiFab m_projection_bc;
    // Reused Cartesian momentum workspaces; these are derived scratch fields,
    // not checkpoint state or additional time layers.
    amrex::MultiFab m_advection_rhs;
    amrex::MultiFab m_viscous_rhs;
    // Nonzero periodic shear and incremental diagonal solves allocate scratch. Immutable metric
    // ownership/epoch prevents accidental cache reuse after geometry changes.
    std::unique_ptr<DeferredProjectionWorkspace> m_deferred_workspace;
    ProjectionDiagnostics m_last_step_projection;

    // MAC face IndexType: each field has one normal volume-flux component.
    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> m_ucont;
    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> m_ucont_old;
    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> m_ucont_older;
    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> m_phi_operator_flux;
    std::vector<FieldSpec> m_fields;
    std::vector<MetricSpec> m_metrics;
    std::vector<amrex::BCRec> m_cell_bcs;
    CartesianBoundaryConfig m_boundary;
    amrex::Array<amrex::Real, AMREX_SPACEDIM> m_dx{};
    amrex::Array<amrex::Real, AMREX_SPACEDIM> m_face_area{};
    amrex::Real m_cell_volume = 0.0;
    int m_nghost;
    amrex::Real m_initialize_seconds = 0.0;
    amrex::Real m_last_advance_seconds = 0.0;
    bool m_implicit_momentum = false;
    avwis::ImplicitMomentumOptions m_implicit_momentum_options;
    amrex::Real m_time = 0.0;
    std::uint64_t m_step = 0;
    int m_history_depth = 1;
    std::uint64_t m_valid_epoch = 0;
    std::uint64_t m_halo_epoch = 0;
    std::uint64_t m_physical_epoch = 0;
};

#endif
