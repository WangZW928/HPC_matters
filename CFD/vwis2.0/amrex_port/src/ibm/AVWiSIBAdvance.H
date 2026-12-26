#ifndef AVWIS_IB_ADVANCE_H_
#define AVWIS_IB_ADVANCE_H_

#include "AVWiSIBProjection.H"
#include "AVWiSIBSurface.H"

#include <memory>
#include <string>

namespace avwis::ibm {

namespace detail {
struct AdvanceImpl;
}

struct AdvanceOptions {
    double inlet_velocity = 1;
    double viscosity = 0.01;
    double projection_tolerance = 1.e-10;
    int projection_max_iterations = 1000;
    // Experimental fixed-wall mode: apply mirror interpolation to increments.
    bool stationary_increment = false;
    // Experimental: carry flux only across faces that remain fluid on both sides.
    // Newly opened faces still use the current predictor trace.
    bool persistent_increment = false;
};

struct AdvanceReport {
    ProjectionReport projection{};
    amrex::Long fluid = 0;  // Regular fluid cells.
    amrex::Long forced = 0;
    amrex::Long solid = 0;
    amrex::Long newly_revealed = 0;
    amrex::Long newly_covered = 0;
    amrex::Long fallback_stencils = 0;
};

// Single-level Cartesian incompressible flow with a translating or rotating no-slip body.
// The surface search must outlive this object. It is queried in reference
// coordinates. Displacement is absolute and changes by at most one cell
// spacing per axis per step. Maintain at least one cell spacing to the x/y
// boundaries. A surface spanning the periodic z interval must match across
// the seam and keep its end caps outside the interval throughout motion.
// A rotor has a fixed shaft, zero translation, and a swept disk interior
// to the transverse domain. Limit tip travel to one transverse grid spacing per step.
class Advance {
public:
    Advance(amrex::Geometry const& geometry, amrex::BoxArray const& cells,
            amrex::DistributionMapping const& mapping, SurfaceSearch const& surface,
            AdvanceOptions const& options);
    ~Advance();

    Advance(Advance const&) = delete;
    Advance& operator=(Advance const&) = delete;

    // Project uniform inflow over the initialized body geometry.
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
    bool has_trial() const noexcept;
    amrex::MultiFab const& trial_tags() const;
    amrex::MultiFab const& trial_velocity() const;
    amrex::MultiFab const& trial_pressure() const;
    void accept_trial();
    void reject_trial() noexcept;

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
    // slip at y. The outlet pressure halo is odd about the zero-pressure face.
    amrex::MultiFab const& tags() const;
    amrex::MultiFab const& velocity() const;
    amrex::MultiFab const& pressure() const;
    amrex::Array<amrex::MultiFab,3> const& flux() const;
    Vec const& displacement() const;
    Vec const& wall_velocity() const;
    Rotor const& rotor() const;

private:
    std::unique_ptr<detail::AdvanceImpl> impl_;
};

} // namespace avwis::ibm

#endif
