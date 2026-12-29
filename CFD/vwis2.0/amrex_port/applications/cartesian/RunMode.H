#ifndef AVWIS_RUN_MODE_H_
#define AVWIS_RUN_MODE_H_

#include <AMReX_REAL.H>
#include <AMReX_Array.H>

#include <functional>
#include <string>

namespace amrex {
class ParmParse;
}

class AVWiSSolver;

struct RunModePolicy {
    bool solve = false;
    bool require_implicit_trapezoidal = false;
    bool configurable_projection = false;
};

struct RunConfiguration {
    amrex::Real dt = 1.0e-3;
    int run_steps = 0;
    bool implicit_trapezoidal = false;
    bool periodic_vortex = false;
    int implicit_max_iterations = 100;
    amrex::Real viscosity = 0.1;
    amrex::Real final_time = 8.0e-3;
    amrex::Real projection_time_coefficient = 1.0;
    amrex::Array<amrex::Real, AMREX_SPACEDIM> body_force{};
    std::string metadata_file;
    std::string checkpoint_file;
    std::string restart_file;
    std::string plane_file;
    std::string field_file;
    std::string centerline_file;
    std::string history_file;
    std::string c3_pressure_plot;
    std::string plot_dir;
};

RunConfiguration read_run_configuration(amrex::ParmParse& pp, RunModePolicy policy);
/** Select the new product namespace, falling back to legacy `vwis.*` inputs. */
char const* avwis_input_namespace();
// A null rejection message allows face-authoritative evolution for this mode.
void run_configured_mode(amrex::ParmParse& pp, RunConfiguration const& config,
                         char const* face_authoritative_rejection,
                         std::function<void(AVWiSSolver&)> const& dispatch);
void run_production_mode(amrex::ParmParse& pp, std::string const& name);
int run_avwis(int argc, char* argv[], void (*run)(amrex::ParmParse&, std::string const&));

#endif
