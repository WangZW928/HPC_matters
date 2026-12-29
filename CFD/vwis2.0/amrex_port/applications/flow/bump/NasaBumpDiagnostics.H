#ifndef AVWIS_NASA_BUMP_DIAGNOSTICS_H_
#define AVWIS_NASA_BUMP_DIAGNOSTICS_H_

#include "AVWiSGeneralRunOptions.H"
#include "AVWiSMetricData.H"

#include <AMReX_GpuContainers.H>

#include <array>
#include <iosfwd>

namespace bump_channel {

struct DiscreteWork;

struct WallDiagnostics {
    amrex::Real area = 0;
    std::array<amrex::Real,3> viscous_force{};
    std::array<amrex::Real,3> shear_force{};
};

struct StepDiagnostics {
    amrex::Real kinetic_energy = 0;
    amrex::Real max_speed = 0;
    amrex::Real divergence = 0;
    amrex::Real boundary_flux_error = 0;
    amrex::Real wall_trace_linf = 0;
    amrex::Real pressure_min = 0;
    amrex::Real pressure_max = 0;
    std::array<amrex::Real,3> velocity_min{};
    std::array<amrex::Real,3> velocity_max{};
    amrex::Vector<amrex::Real> section_flux;
    amrex::Real inlet_pressure = 0;
    amrex::Real outlet_pressure = 0;
    amrex::Real outlet_backflow_flux = 0;
    std::array<WallDiagnostics,2> wall;
};

// Face fluxes must be synchronized and velocity boundary halos filled. Only
// reduced scalars and one integrated flux per K plane are copied to the host.
class ChannelDiagnostics {
public:
    explicit ChannelDiagnostics(amrex::Box const& domain);
    StepDiagnostics measure(GeneralAdvanceState const& state, MetricData const& metric,
                            amrex::Real viscosity, amrex::Real inlet_velocity);

private:
    amrex::Box domain_;
    amrex::Gpu::DeviceVector<amrex::Real> device_sums_;
    amrex::Gpu::PinnedVector<amrex::Real> host_sums_;
};

void write_step(std::ostream& out, GeneralAdvanceState const& state,
                StepDiagnostics const& values, GeneralTimeMethod time_method, GeneralAdvanceResult const* update,
                VWiSIncrementalAdvanceResult const* incremental,
                amrex::Real dt, amrex::Real step_seconds, DiscreteWork const* work = nullptr);

// Unit channel, axial plug velocity, zero initial pressure.
void verify_analytic_initial_state(StepDiagnostics const& values, amrex::Real viscosity,
                                   int wall_normal_cells, amrex::Real inlet_velocity);

}

#endif
