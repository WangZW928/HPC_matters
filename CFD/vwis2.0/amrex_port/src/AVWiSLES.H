#ifndef AVWIS_LES_H
#define AVWIS_LES_H

#include "AVWiSGeneralVelocityBoundary.H"

enum class LESModel { None, Smagorinsky, Dynamic };
enum class LESFilter { Full, IK };
enum class LESAverage { Local, I, J, K, IK };

struct LESOptions {
    LESModel model = LESModel::None;
    LESFilter filter = LESFilter::Full;
    LESAverage average = LESAverage::Local;
    // VWiS stores the square of the Smagorinsky coefficient.
    amrex::Real cs2 = 0.01;
    amrex::Real max_cs2 = 0.5;
    amrex::Real epsilon = 1.e-7;
};

void validate_les_options(LESOptions const& options, amrex::Geometry const* geometry = nullptr);

struct LESStatistics {
    amrex::Real cs2_min = 0, cs2_max = 0;
    amrex::Real eddy_viscosity_min = 0, eddy_viscosity_max = 0;
    amrex::Real modeled_dissipation = 0; // integral of nu_t |S|^2 with physical cell volumes
    amrex::Real discrete_work = 0;       // sum of U dot the integrated SGS force
    amrex::Real boundary_work = 0;       // U at the physical face dot outward SGS traction
    amrex::Real outlet_work = 0;         // outflow contribution to boundary_work
    amrex::Real interior_work = 0;       // interior jumps and boundary half-cell corrections
    amrex::Real work_residual = 0;       // discrete_work - (interior_work + boundary_work)
};

struct LESDiagnostics {
    amrex::MultiFab cs2, eddy_viscosity, strain_magnitude;
    amrex::MultiFab stress; // +2 nu_t S in Cartesian order xx,xy,xz,yy,yz,zz
    amrex::Array<amrex::MultiFab,3> traction; // integrated Cartesian vector, positive logical orientation
    amrex::MultiFab lm, mm; // raw Germano contractions for the dynamic model
};

// One workspace owns one time step's frozen coefficients and old-state diagnostics.
struct LESWorkspace {
    explicit LESWorkspace(LESOptions config) : options(config) {}
    // Drop old-state fields once their work audit has been computed.
    // Trials continue to use the frozen eddy viscosity.
    void release_snapshot();

    LESOptions const options;
    bool native_type4_outlet = false;
    bool frozen = false;
    LESStatistics statistics;
    LESDiagnostics diagnostics;
};

// Freeze from valid, reconstructed Cartesian velocity and one fresh layer of
// inter-box, periodic and physical velocity halos. Face areas are integrated
// and need one halo in each direction. The optional native Jacobian supplies
// the model width and gradient scale. Physical volume supplies the integral
// of modeled dissipation and the gradient scale for a general metric.
void freeze_les_model(
    amrex::MultiFab const& velocity,
    amrex::Array<amrex::MultiFab const*,3> const& face_area,
    amrex::MultiFab const& physical_volume,
    amrex::Geometry const& geometry,
    amrex::MultiFab const* native_jacobian_volume,
    LESWorkspace& workspace);

// Use the synchronized old-state tractions and the velocity that produced
// them. The work identity uses the arithmetic face velocity on exterior faces.
void measure_les_work(amrex::MultiFab const& velocity, amrex::Geometry const& geometry,
                      GeneralVelocityBoundaryData const& boundary, LESWorkspace& workspace);

#endif
