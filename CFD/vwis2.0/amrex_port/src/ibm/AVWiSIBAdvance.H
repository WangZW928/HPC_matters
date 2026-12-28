#ifndef AVWIS_IB_ADVANCE_H_
#define AVWIS_IB_ADVANCE_H_

#include "AVWiSIBLoads.H"
#include "AVWiSIBProjection.H"
#include "AVWiSIBSurface.H"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class MetricData;

namespace avwis::ibm {

struct SurfaceFrame;
enum class SurfaceFormat;

namespace detail {
struct AdvanceImpl;
}

// Bodies may share one immutable search. A unique ID and stable order
// identify each instance across steps, load vectors and checkpoints.
struct Body {
    std::string id;
    SurfaceSearch const* surface = nullptr;
    bool thin = false; // Enable VWiS four-segment supplemental forcing.
};

struct BodyMotion {
    Vec displacement{};
    Vec wall_velocity{};
    Rotor rotor{};
};

// Both translation options require a single closed body and fixed cell tags.
// NativeReplay reproduces -fsi 1 startup only, without moving-wall feedback.
// MovingWall resamples from the accepted field on every trial before CN.
enum class RegularTranslation { Disabled, MovingWall, NativeReplay };
enum class RegularWallModel { Disabled, Integral, Power };

struct AdvanceOptions {
    // Homogeneous x-low velocity is supported by the standard Cartesian
    // projection. Applications normalizing forces by inflow still need U>0.
    double inlet_velocity = 1;
    double viscosity = 0.01;
    double projection_tolerance = 1.e-10;
    int projection_max_iterations = 1000;
    // Experimental fixed-wall mode: apply mirror interpolation to increments.
    bool stationary_increment = false;
    // Experimental: carry flux only across faces that remain fluid on both sides.
    // Newly opened faces still use the current predictor trace.
    bool persistent_increment = false;
    // Apply the VWiS wall profile after no-slip initialization.
    bool wallfunction = false;
    double roughness_size = 0; // Physical length, with zero for a smooth wall.
    // Experimental single-body scheme. Carry relative face flux through
    // a contracting layer and project with the implicit mirror diagonal.
    bool mirror_remap = false;
    // Fixed-mask VWiS projection on tag 0. The default regular
    // startup preserves the uniform seed after the first IBM interpolation.
    bool legacy_regular = false;
    bool projected_regular_start = false;
    // Optional fixed-mask Crank-Nicolson momentum, absolute flux/time tolerance.
    bool legacy_cn = false;
    double momentum_tolerance = 1.e-12;
    int momentum_max_iterations = 40;
    RegularTranslation regular_translation = RegularTranslation::Disabled;
    bool surface_statistics = false; // Fixed single-body, uniform fluid projection only.
    // Experimental static -fsi 0 control: resample the accepted velocity
    // and refresh forced faces once per CN trial, with a fixed stencil.
    bool regular_refresh = false;
    // Native -imm value. Modes 2 and 3 require a fixed body and legacy_cn.
    int legacy_imm = 1;
    // Static -imm 1 experiment. Reflect both outlet corners consistently and
    // center a transverse CN derivative if both sides are obstructed.
    bool regular_symmetry = false;
    // Static -les 1, with optional -IB_wm 1. The wall profile uses
    // the accepted fields and the residual sees immutable wall stresses.
    bool regular_les = false;
    RegularWallModel regular_wall = RegularWallModel::Disabled;
    // Experimental translating body only. Requires mirror_remap. Smooth
    // image changes and transfer relative momentum when centers switch.
    bool open_sweep = false;
    // Record solver-stage fluid momenta on positive-time mirror_remap steps.
    bool momentum_budget = false;
    bool interface_reaction = false; // Record the discrete reaction on positive-time mirror_remap steps.
    bool rotor_reaction = false; // Record the x-axis reaction on positive-time rotor steps.
    bool rotor_shear_stages = false; // Integrate shaft torque on the four standard Cartesian stages.
    ShearScheme rotor_shear_scheme = ShearScheme::LinearFit;
    bool wall_extrapolation = false; // Experimental solid-neighbor trace for explicit diffusion.
    // First triangle load sample in projected cell widths, in [1, 2].
    double load_offset = default_load_offset;
    // Monotonized central face reconstruction for the all-fluid Cartesian advance.
    bool limited_advection = false;
    // Direct diagonalization for one CUDA rank, one box and no immersed walls.
    bool tensor_pressure = false;
};

struct MomentumBudget {
    // Unit density, current fluid mask (including forced cells), globally
    // summed. The first two values use cell velocities. The next three use
    // the reconstruction on each face field at the indicated stage.
    bool recorded = false;
    Vec start{};
    Vec predicted{};
    Vec carried{};    // Predictor increments carried to faces.
    Vec contracted{}; // Old wall-relative face flux contracted.
    Vec implicit{};   // Mirror trace weighted, before pressure projection.
    Vec projected{};  // Projected faces, reconstructed to cell centers.
};

struct InterfaceReaction {
    bool recorded = false;
    Vec force{};       // Fluid force on the body, at unit density.
    Vec transport{};   // Explicit advection and diffusion at the immersed wall.
    Vec pressure{};    // Stair-step wall pressure and mobility correction.
    Vec constraint{};  // Face carry, contraction and mirror constraints.
    Vec geometry{};    // Mask-change impulse relative to wall velocity.
    Vec boundary{};    // Outer boundary reconstruction impulse.
};

struct RotorReaction {
    bool recorded = false;
    double torque = 0; // Body torque at unit density, positive about +x.
    double angular_before = 0;
    double angular_after = 0;
    // Fluid angular impulses on the current step.
    double capacity = 0;
    double geometry = 0;
    double advection = 0;
    double diffusion = 0;
    double pressure = 0;
    double constraint = 0;
    double outer = 0;
    double interior = 0;
    double seam = 0;
    double boundary = 0;
    double constraint_wall = 0;       // Normal component at a current immersed wall face.
    double constraint_opened = 0;     // Current fluid pair with an old solid on either side.
    double constraint_persistent = 0; // Current fluid pair with fluid on both sides before the step.
};

struct RotorShearStages {
    bool recorded = false;
    double predicted = 0;
    double mirrored = 0;
    double provisional = 0;
    double projected = 0;
};

struct AdvanceReport {
    ProjectionReport projection{};
    amrex::Long fluid = 0;  // Regular fluid cells.
    amrex::Long forced = 0;
    amrex::Long solid = 0;
    amrex::Long newly_revealed = 0;
    amrex::Long newly_covered = 0;
    amrex::Long fallback_stencils = 0;
    // Global over all bodies. A cut is a flux face between two fluid
    // centers whose connecting segment crosses a thin solid.
    amrex::Long thin_faces = 0;
    amrex::Long thin_forced = 0; // Additional forced cells beyond solid neighbors.
    // Populated only for the fixed-mask regular projection.
    bool regular_projected = false;
    amrex::Long regular_rejected_stencils = 0;
    double regular_raw_flux = 0;
    double regular_selected_area = 0;
    double regular_corrected_flux = 0;
    double regular_outlet_change = 0;
    double regular_net = 0;
    int momentum_iterations = 0;
    double momentum_residual = 0;
    MomentumBudget momentum_budget{};
    InterfaceReaction reaction{};
    RotorReaction rotor_reaction{};
    RotorShearStages rotor_shear{};
};

// Single-level Cartesian incompressible flow with independent,
// non-contacting no-slip bodies. An open, planar sheet is accepted
// only in thin mode, with a distinct fluid side at each grid center.
// Resolve each body with solid centers or thin cut faces. Keep the
// forcing layers disjoint and all fluid connected to the outlet.
// The surface search must outlive this object. It is queried in reference
// coordinates. Displacement is absolute and changes by at most one cell
// spacing per axis per step. Maintain at least one cell spacing to the x/y
// boundaries. A surface spanning the periodic z interval must match across
// the seam and keep its end caps outside the interval throughout motion.
// A rotor has a fixed shaft, zero translation, and a swept disk interior
// to the transverse domain. Limit tip travel to one transverse grid spacing per step.
class Advance {
public:
    // All-fluid Cartesian level with the standard projection and outer
    // boundary conditions. Initialize with initialize_bodies(dt, {}).
    Advance(amrex::Geometry const& geometry, amrex::BoxArray const& cells,
            amrex::DistributionMapping const& mapping, AdvanceOptions const& options);
    Advance(amrex::Geometry const& geometry, amrex::BoxArray const& cells,
            amrex::DistributionMapping const& mapping, SurfaceSearch const& surface,
            AdvanceOptions const& options);
    Advance(amrex::Geometry const& geometry, amrex::BoxArray const& cells,
            amrex::DistributionMapping const& mapping, std::vector<Body> const& bodies,
            AdvanceOptions const& options);
    // Fixed orthogonal y stretch, one stationary closed body and no
    // wall profile. The metric must outlive the flow. Rebuild the flow
    // after a metric change. Requires fluid projection and triangle loads.
    // Mapped projected areas and checkpoints are unavailable.
    Advance(amrex::Geometry const& geometry, MetricData const& metric,
            std::uint64_t expected_epoch, SurfaceSearch const& surface,
            AdvanceOptions const& options);
    ~Advance();

    Advance(Advance const&) = delete;
    Advance& operator=(Advance const&) = delete;

    // Initialize uniform inflow. Regular translation starts with zero
    // displacement and wall speed and defers the first projection.
    AdvanceReport initialize(double dt, Vec const& displacement = {0,0,0},
                             Vec const& wall_velocity = {0,0,0}, Rotor const& rotor = {});
    // A failed projection leaves all public state at the last accepted step.
    AdvanceReport advance(double dt, Vec const& displacement, Vec const& wall_velocity,
                          Rotor const& rotor = {});

    // Every trial starts from the same accepted physical step. A new trial
    // invalidates the previous one even on failure. Candidate views expire
    // on the next trial, accept or reject. All ranks make the same decision.
    AdvanceReport trial(double dt, Vec const& displacement, Vec const& wall_velocity,
                        Rotor const& rotor = {});
    // A single transaction and one pressure solve cover the entire level.
    // All ranks supply the same body definitions, motions and control data.
    AdvanceReport initialize_bodies(double dt, std::vector<BodyMotion> const& motions);
    AdvanceReport advance_bodies(double dt, std::vector<BodyMotion> const& motions);
    // Collective advance of an initialized all-fluid level by dt with
    // explicit body force at unit density. Acceleration has three finite
    // valid-cell components on the level layout, in length/time^2.
    // Ghost values are ignored.
    // The accepted state is replaced only after successful projection.
    AdvanceReport advance_forced(double dt, amrex::MultiFab const& acceleration);
    // Same forcing contract as advance_forced. Each attempt invalidates any
    // pending trial and starts from the last accepted state.
    AdvanceReport trial_forced(double dt, amrex::MultiFab const& acceleration);
    AdvanceReport trial_bodies(double dt, std::vector<BodyMotion> const& motions);
    bool has_trial() const noexcept;
    bool interface_reaction_enabled() const noexcept;
    amrex::MultiFab const& trial_tags() const;
    amrex::MultiFab const& trial_velocity() const;
    amrex::MultiFab const& trial_pressure() const;
    void accept_trial();
    void reject_trial() noexcept;

    // Optional stationary surface observations. Step zero is a snapshot
    // and does not contribute to the positive-time velocity history.
    SurfaceFrame const& surface_frame() const;
    bool surface_written(amrex::Long step, double time) const;
    void write_surface(std::string const& path, amrex::Long step, double time, SurfaceFormat format);

    // Collective on a shared filesystem. Checkpoint requires a new directory
    // and no pending trial. Restart replaces initialize on a fresh object.
    // The caller includes dt and structure controls in signature, and encodes
    // the accepted step, time and structure histories in versioned extra data.
    void checkpoint(std::string const& path, std::string const& signature,
                    std::string const& extra) const;
    std::string restart(std::string const& path, std::string const& signature);

    // Accessors require an accepted initialization and return borrowed state.
    // A successful step can invalidate references. Velocity is reconstructed from
    // projected integrated volume fluxes, except solid cells use wall velocity.
    // Physical halos use prescribed inflow, extrapolated outflow velocity and
    // slip at y. The default pressure halo is odd about the zero-pressure
    // outlet. With legacy_regular, the outlet pressure has zero normal
    // gradient. Unless MovingWall or regular_refresh is selected, retain the
    // initial IBM interpolation. Both translation modes use the uniform
    // solid seed at startup. NativeReplay retains it throughout the run.
    amrex::MultiFab const& tags() const;
    amrex::MultiFab const& velocity() const;
    amrex::MultiFab const& pressure() const;
    amrex::Array<amrex::MultiFab,3> const& flux() const;
    std::vector<BodyMotion> const& body_motions() const;
    std::vector<BodyMotion> const& trial_body_motions() const;

    // Collective. Each moment center is specified in the reference frame.
    // Add only the corresponding translation, keeping rotor centers fixed.
    // Both schemes return integrated forces and right-handed world moments.
    // LegacyFaces uses grid stresses and ignores triangle shear sampling.
    std::vector<Loads> body_loads(std::vector<Vec> const& reference_centers,
                                  ShearScheme scheme = ShearScheme::LinearFit,
                                  LoadScheme loads = LoadScheme::Triangles) const;
    std::vector<Loads> trial_body_loads(std::vector<Vec> const& reference_centers,
                                        ShearScheme scheme = ShearScheme::LinearFit,
                                        LoadScheme loads = LoadScheme::Triangles) const;

    // Collective projected areas of the Cartesian forcing layer for
    // legacy translation coefficients. Computed only when requested.
    std::vector<Vec> body_projected_areas() const;
    std::vector<Vec> trial_body_projected_areas() const;

    // These three convenience accessors apply to single-body instances.
    Vec const& displacement() const;
    Vec const& wall_velocity() const;
    Rotor const& rotor() const;

private:
    void commit_trial();
    std::unique_ptr<detail::AdvanceImpl> impl_;
};

} // namespace avwis::ibm

#endif
