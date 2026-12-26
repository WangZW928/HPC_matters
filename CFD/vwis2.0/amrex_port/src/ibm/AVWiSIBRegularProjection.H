#ifndef AVWIS_IB_REGULAR_PROJECTION_H_
#define AVWIS_IB_REGULAR_PROJECTION_H_

#include "AVWiSIBProjection.H"

namespace avwis::ibm::detail {

enum class RegularRepair {
    interface_flux, // VolumeFlux, -imm 1
    legacy_outlet,  // AddIBMFluxtoOutlet, -imm 2. Incompatible RHS fails.
    zero_interface  // VolumeFlux(Vec,...), -imm 3. All regular/forced faces.
};

struct RegularFaceReport {
    amrex::Long regular_to_forced{};
    amrex::Long forced_to_regular{};
    amrex::Long selected{}; // Every interface face in -imm 3, otherwise above threshold.
    double raw_flux{};
    double clipped_flux{};
    double corrected_flux{};
};

struct RegularReport {
    ProjectionReport projection{};
    amrex::Long active_cells{};
    std::array<RegularFaceReport,3> faces{};
    double inlet{};
    double outlet_before{};
    double selected_area{};
    double correction_velocity{};
    double outlet_change{};
    double net_before_solve{};
};

// Fixed Cartesian mask, one connected regular domain, unblocked x boundaries,
// slip y and matching mask across periodic z. Layout and halos as for project().
// The caller supplies the clipped momentum predictor. This diagnostic preserves
// forced and solid fluxes except at the regular-to-forced interface. Only tag
// zero participates in the pressure solve. The correction has zero mean there
// and vanishes elsewhere. All fluxes are integrated. Failure leaves both outputs
// unchanged. No motion history or pressure accumulation is performed here.
RegularReport project_regular(amrex::Geometry const& geometry, amrex::MultiFab const& tags,
                              amrex::Array<amrex::MultiFab,3>& flux, amrex::MultiFab& pressure,
                              double dt, double tolerance, int max_iterations,
                              RegularRepair repair = RegularRepair::interface_flux);

// Report the unprojected initial field with its actual compatibility gap
// and maximum divergence. No face correction or pressure solve is applied.
RegularReport regular_seed_report(amrex::Geometry const& geometry, amrex::MultiFab const& tags,
                                  amrex::Array<amrex::MultiFab,3> const& flux,
                                  amrex::MultiFab const& pressure, double dt,
                                  RegularRepair repair = RegularRepair::interface_flux);

} // namespace avwis::ibm::detail

#endif
