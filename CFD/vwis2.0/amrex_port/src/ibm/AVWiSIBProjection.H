#ifndef AVWIS_IB_PROJECTION_H_
#define AVWIS_IB_PROJECTION_H_

#include "AVWiSIBRotor.H"

#include <AMReX_Array.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include <array>

namespace avwis::ibm {

struct ProjectionReport {
    int iterations;
    double initial_divergence;
    double divergence;
    double wall_flux_error;
    double inlet_flux;
    double outlet_flux;
};

// Project integrated volume flux on a complete 3D Cartesian level at unit density. The x-low
// flux is prescribed, x-high has zero pressure at the face, y is impermeable,
// and z is periodic. A translating body can cross the periodic seam.
// A compact rotor adds a position-dependent wall velocity. Tags 0 and 1 are fluid; tag 3 is solid. Cell fields share one
// layout, and face fields use its directional conversions. Each field has one
// component and at least one ghost layer. Tags have fresh internal and periodic
// halos. Tags and pressure must have disjoint storage. Physical tag halos are unused.
// The absolute tolerance bounds the maximum fluid-cell volume-normalized
// divergence. On success valid fluxes and the pressure increment and their internal
// and periodic halos are updated. The pressure increment is zero in solid cells.
// Physical output halos are left to the caller.
// Inlet and outlet fluxes are totals signed along +x. Wall flux error is the
// maximum absolute integrated flux discrepancy over the fluid-solid faces.
// Throws std::runtime_error on invalid data or failure to meet the tolerance.
ProjectionReport project(amrex::Geometry const& geometry, amrex::MultiFab const& tags,
                         amrex::Array<amrex::MultiFab,3>& flux, amrex::MultiFab& pressure,
                         std::array<double,3> const& wall_velocity, double dt,
                         double tolerance, int max_iterations, Rotor const& rotor = {});

}

#endif
