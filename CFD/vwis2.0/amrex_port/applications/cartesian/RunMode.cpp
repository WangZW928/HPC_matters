#include "RunMode.H"
#include "AVWiSCaseRunnerAccess.H"
#include <AMReX_PlotFileUtil.H>
#include <limits>

#include "CartesianBenchmarkCase.H"
#include "LidDrivenCavityCase.H"
#include "MappedPressureWaveCase.H"
#include "NonlinearTaylorGreenCase.H"
#include "PhysicalChannelCase.H"
#include "MappedChannelReferenceCase.H"
#include "TaylorGreenMMSCase.H"
#include "AVWiSInput.H"
#include "AVWiSOutputPaths.H"
#include "AVWiSPublish.H"
#include "AVWiSSolver.H"

#include <AMReX.H>
#include <AMReX_AsyncOut.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Utility.H>
#include <AMReX_Vector.H>

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>

void AVWiSCaseRunnerAccess::write_c3_pressure_plot(
    AVWiSSolver const& solver, std::string const& path)
{
    auto const& cfg = solver.m_mapping_operator;
    if (cfg.mapping_type != "analytic_shear" || cfg.shear_epsilon == 0 ||
        cfg.state_contract != "experimental_dual_state" ||
        cfg.pressure_contract != "accumulated_correction" || solver.m_step == 0 ||
        solver.m_step > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("c3_pressure_plot requires a completed nonzero shear dual-state step");
    }
    // The pressure-free predictor makes Phi the last discrete multiplier.
    // Preserve P for history. The plot time labels the completed step.
    amrex::MultiFab fields(solver.m_ba, solver.m_dm, 5, 0);
    amrex::MultiFab::Copy(fields, solver.m_phi, 0, 0, 1, 0);
    amrex::MultiFab::Copy(fields, solver.m_p, 0, 1, 1, 0);
    amrex::MultiFab::Copy(fields, solver.m_metric_data.cell_center_coordinates_cc(), 0, 2, 3, 0);
    if (!fields.is_finite()) throw std::runtime_error("nonfinite C3 plot field");
    amrex::WriteSingleLevelPlotfile(path, fields,
        {"pressure_estimate_phi", "accumulated_correction", "physical_x", "physical_y", "physical_z"},
        solver.m_geom, solver.m_time, static_cast<int>(solver.m_step));
}

namespace {
namespace fs = std::filesystem;

fs::path plot_destination(std::string const& path)
{
    auto const absolute = fs::absolute(path);
    return absolute.has_filename() || absolute == absolute.root_path() ? absolute : absolute.parent_path();
}

void broadcast_plot_text(std::string& text)
{
#ifdef AMREX_USE_MPI
    amrex::BroadcastString(text, amrex::ParallelDescriptor::MyProc(),
                           amrex::ParallelDescriptor::IOProcessorNumber(),
                           amrex::ParallelDescriptor::Communicator());
#else
    amrex::ignore_unused(text);
#endif
}

void check_plot_destination(RunConfiguration const& config)
{
    std::string error;
    if (amrex::ParallelDescriptor::IOProcessor()) {
        try {
            const auto destination = avwis::resolved_path(config.plot_dir);
            for (auto const* other : {&config.metadata_file, &config.checkpoint_file,
                                      &config.restart_file, &config.field_file, &config.plane_file,
                                      &config.centerline_file, &config.history_file,
                                      &config.c3_pressure_plot}) {
                if (!other->empty() && avwis::paths_overlap(destination, avwis::resolved_path(*other))) {
                    throw std::runtime_error("avwis.plot_dir overlaps another run path: " + *other);
                }
            }
            if (fs::exists(fs::symlink_status(plot_destination(config.plot_dir)))) {
                throw std::runtime_error("avwis.plot_dir destination already exists: " + config.plot_dir);
            }
        } catch (std::exception const& exception) {
            error = exception.what();
        }
    }
    broadcast_plot_text(error);
    if (!error.empty()) throw std::runtime_error(error);
}

void write_plot_field_description(fs::path const& directory, bool incremental)
{
    std::ofstream out(directory / "AVWiSFields.txt");
    out << "u, v, w: cell-centered Cartesian velocity\n"
        << (incremental ? "P: cumulative discrete projection multiplier\n"
                          "Phi: last accepted projection increment\n"
                        : "P: accumulated discrete projection correction\n"
                          "Phi: most recent discrete projection correction\n");
    out.close();
    if (!out) throw std::runtime_error("cannot write Cartesian plotfile field descriptions");
}

} // namespace

void AVWiSCaseRunnerAccess::write_cartesian_plot(
    AVWiSSolver const& solver, std::string const& path)
{
    if (solver.m_step > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("Cartesian plotfile step exceeds the AMReX step range");
    }
    amrex::MultiFab fields(solver.m_ba, solver.m_dm, 5, 0);
    amrex::MultiFab::Copy(fields, solver.m_ucat, 0, 0, 3, 0);
    amrex::MultiFab::Copy(fields, solver.m_p, 0, 3, 1, 0);
    amrex::MultiFab::Copy(fields, solver.m_phi, 0, 4, 1, 0);
    if (!fields.is_finite()) throw std::runtime_error("nonfinite Cartesian plot field");

    const bool io = amrex::ParallelDescriptor::IOProcessor();
    fs::path destination;
    std::string staging, error;
    if (io) {
        try {
            destination = plot_destination(path);
            fs::create_directories(destination.parent_path());
            auto pattern = (destination.parent_path() / ".avwis-plot-XXXXXX").string();
            if (::mkdtemp(pattern.data()) == nullptr) {
                throw fs::filesystem_error("cannot create Cartesian plot staging directory", path,
                                           std::error_code(errno, std::generic_category()));
            }
            staging = std::move(pattern);
        } catch (std::exception const& exception) {
            error = exception.what();
        }
    }
    broadcast_plot_text(error);
    if (!error.empty()) throw std::runtime_error(error);
    broadcast_plot_text(staging);

    // AMReX can queue the plot writes and renames any pre-existing output.
    // Write inside the private staging directory and publish only after all ranks finish.
    auto const plot = fs::path(staging) / "Plot";
    amrex::WriteSingleLevelPlotfile(plot.string(), fields, {"u", "v", "w", "P", "Phi"},
        solver.m_geom, solver.m_time, static_cast<int>(solver.m_step));
    amrex::AsyncOut::Finish();
    amrex::ParallelDescriptor::Barrier();
    if (io) {
        try {
            write_plot_field_description(plot, solver.m_mapping_operator.pressure_contract == "incremental_pressure");
            avwis::publish_directory(plot, destination);
        } catch (std::exception const& exception) {
            error = exception.what();
        }
        std::error_code ignored;
        fs::remove_all(staging, ignored);
    }
    broadcast_plot_text(error);
    if (!error.empty()) throw std::runtime_error(error);
}

namespace {
constexpr char usage[] = R"(Usage
  avwis [inputs] avwis.mode=<mode> [name=value ...]
  avwis [-h | --help]

Modes
  solve, benchmark_cartesian, benchmark_cartesian_mms,
  benchmark_physical_channel, benchmark_mapped_channel_reference,
  case_lid_cavity, case_mapped_pressure_wave, case_nonlinear_taylor_green

Run controls use avwis.* and Cartesian boundaries use avwisbcs.*.
In Cartesian solve, avwis.prob_lo and avwis.prob_hi set three physical bounds
per corner (default: 0 0 0 and 1 1 1). Use avwis.run_steps and avwis.dt for time
advance, avwis.metadata_file for a run manifest, and avwis.checkpoint_file or
avwis.restart_file for checkpoint output or input.
Set avwis.plot_dir to a new directory for the final Cartesian state plotfile.
It contains u, v, w, and the discrete projection fields P and Phi.
)";

enum class RunMode {
    Solve,
    BenchmarkCartesian,
    BenchmarkCartesianMMS,
    BenchmarkPhysicalChannel,
    BenchmarkMappedChannelReference,
    CaseLidCavity,
    CaseMappedPressureWave,
    CaseNonlinearTaylorGreen
};

bool use_legacy_input_namespace()
{
    amrex::ParmParse current("avwis");
    if (current.contains("mode")) return false;
    amrex::ParmParse legacy("vwis");
    return legacy.contains("mode");
}

RunMode parse_run_mode(std::string const& name)
{
    static const std::unordered_map<std::string, RunMode> modes = {
        {"solve", RunMode::Solve},
        {"benchmark_cartesian", RunMode::BenchmarkCartesian},
        {"benchmark_cartesian_mms", RunMode::BenchmarkCartesianMMS},
        {"benchmark_physical_channel", RunMode::BenchmarkPhysicalChannel},
        {"benchmark_mapped_channel_reference", RunMode::BenchmarkMappedChannelReference},
        {"case_lid_cavity", RunMode::CaseLidCavity},
        {"case_mapped_pressure_wave", RunMode::CaseMappedPressureWave},
        {"case_nonlinear_taylor_green", RunMode::CaseNonlinearTaylorGreen},
    };
    const auto found = modes.find(name);
    if (found == modes.end()) {
        if (name.compare(0, 9, "contract_") == 0)
            throw std::runtime_error("run contract modes with avwis_contracts (BUILD_TESTING=ON)");
        throw std::runtime_error("unknown avwis.mode '" + name + "'");
    }
    return found->second;
}

void require_file(std::string const& value, char const* message)
{
    if (value.empty()) throw std::runtime_error(message);
}

// The formal solve lifecycle is intentionally separate from mode dispatch:
// cases and benchmarks own their complete stepping/output flows.
void run_solve_loop(AVWiSSolver& solver, RunConfiguration const& config)
{
    for (int step = 0; step < config.run_steps; ++step) {
        solver.advance_one_step(config.dt, config.viscosity, config.body_force);
    }
    if (!config.c3_pressure_plot.empty()) {
        AVWiSCaseRunnerAccess::write_c3_pressure_plot(solver, config.c3_pressure_plot);
    }
    if (!config.plot_dir.empty()) {
        AVWiSCaseRunnerAccess::write_cartesian_plot(solver, config.plot_dir);
    }
    if (!config.checkpoint_file.empty()) {
        solver.write_checkpoint(config.checkpoint_file);
    }
    if (!config.metadata_file.empty()) {
        solver.write_metadata_manifest(config.metadata_file);
    }
}

MappingOperatorConfig read_mapping_operator_config(amrex::ParmParse& pp)
{
    MappingOperatorConfig config;
    std::string coordinates = "cartesian";
    std::string projection = "cartesian_mlmg";
    pp.query("coordinates", coordinates);
    config.coordinates = parse_coordinate_system_mode(coordinates);

    std::string const root = avwis_input_namespace();
    amrex::ParmParse mapping_pp(root + ".mapping");
    amrex::ParmParse projection_pp(root + ".projection");
    mapping_pp.query("type", config.mapping_type);
    projection_pp.query("operator", projection);
    mapping_pp.query("epsilon", config.shear_epsilon);
    projection_pp.query("max_iterations", config.deferred_max_iterations);
    projection_pp.query("diagonal_max_iterations", config.diagonal_max_iterations);
    config.projection = parse_projection_operator_mode(projection);

    // An explicit opt-in chooses face-authority evolution. Pressure selection
    // names the discrete multiplier's time semantics, not physical validation.
    pp.query("state_contract", config.state_contract);
    pp.query("pressure_contract", config.pressure_contract);
    pp.query("failure_contract", config.failure_contract);
    if (config.mapping_type == "analytic_shear") {
        if (config.state_contract != "experimental_dual_state" &&
            config.state_contract != "face_authoritative")
            throw std::runtime_error(
                "M2 analytic_shear state_contract supports experimental_dual_state or face_authoritative; "
                "time-converged physical pressure remain open");
    }

    amrex::Vector<amrex::Real> scale(AMREX_SPACEDIM, 1.0);
    amrex::Vector<amrex::Real> stretch(AMREX_SPACEDIM, 0.0);
    mapping_pp.queryarr("scale", scale, 0, AMREX_SPACEDIM);
    mapping_pp.queryarr("stretch", stretch, 0, AMREX_SPACEDIM);
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        config.analytic_parameters.scale[dir] = scale[dir];
        config.analytic_parameters.stretch[dir] = stretch[dir];
    }
    return config;
}
} // namespace

char const* avwis_input_namespace()
{
    static const bool legacy = use_legacy_input_namespace();
    static const bool warned = [] {
        if (use_legacy_input_namespace()) {
            amrex::Print() << "WARNING: legacy vwis.* input namespace is deprecated; use avwis.*\n";
        }
        return true;
    }();
    (void)warned;
    return legacy ? "vwis" : "avwis";
}

static std::string read_run_mode_name(amrex::ParmParse& pp)
{
    std::string name;
    if (!pp.query("mode", name)) throw std::runtime_error("avwis.mode is required");
    return name;
}

RunConfiguration read_run_configuration(amrex::ParmParse& pp, RunModePolicy policy)
{
    RunConfiguration config;
    std::string integrator = "explicit_euler";
    pp.query("time_integrator", integrator);
    config.implicit_trapezoidal = integrator == "implicit_trapezoidal";
    if (integrator != "explicit_euler" && !config.implicit_trapezoidal)
        throw std::runtime_error(
            "time_integrator supports explicit_euler or implicit_trapezoidal");
    if (config.implicit_trapezoidal && !policy.solve && !policy.require_implicit_trapezoidal)
        throw std::runtime_error("implicit_trapezoidal requires solve or contract_implicit_projection mode");
    if (policy.require_implicit_trapezoidal && !config.implicit_trapezoidal)
        throw std::runtime_error("contract_implicit_projection requires implicit_trapezoidal");
    if (pp.query("implicit_max_iterations", config.implicit_max_iterations) &&
        !config.implicit_trapezoidal)
        throw std::runtime_error("implicit_max_iterations requires implicit_trapezoidal");
    std::string const required_viscosity = config.implicit_trapezoidal
        ? "symmetric_stress" : "component_laplacian";
    std::string viscous_operator = required_viscosity;
    pp.query("viscous_operator", viscous_operator);
    if (viscous_operator != required_viscosity) {
        throw std::runtime_error(config.implicit_trapezoidal
            ? "implicit_trapezoidal requires viscous_operator=symmetric_stress"
            : "M6 viscous_operator supports only component_laplacian with explicit_euler");
    }
    pp.query("dt", config.dt);
    pp.query("run_steps", config.run_steps);
    if (policy.solve && config.run_steps < 0) {
        throw std::runtime_error("avwis.run_steps must be non-negative in solve mode");
    }
    pp.query("viscosity", config.viscosity);
    pp.query("final_time", config.final_time);
    pp.query("projection_time_coefficient", config.projection_time_coefficient);
    if (!policy.configurable_projection && config.projection_time_coefficient != 1.0)
        throw std::runtime_error(
            "P5-005 projection_time_coefficient must be 1 outside standalone projection contracts; "
            "explicit_euler fixes alpha=1, SNES/semi-implicit/BDF2 remain open");
    amrex::Vector<amrex::Real> body_force(
        config.body_force.begin(), config.body_force.end());
    pp.queryarr("body_force", body_force, 0, AMREX_SPACEDIM);
    for (int comp = 0; comp < AMREX_SPACEDIM; ++comp) {
        config.body_force[comp] = body_force[comp];
    }
    pp.query("metadata_file", config.metadata_file);
    pp.query("checkpoint_file", config.checkpoint_file);
    pp.query("restart_file", config.restart_file);
    std::string initial_condition = "zero";
    pp.query("initial_condition", initial_condition);
    config.periodic_vortex = initial_condition == "periodic_vortex";
    if (initial_condition != "zero" && !config.periodic_vortex)
        throw std::runtime_error("initial_condition supports zero or periodic_vortex");
    if (config.periodic_vortex &&
        (!config.implicit_trapezoidal || !policy.solve ||
         !config.restart_file.empty()))
        throw std::runtime_error("periodic_vortex requires a fresh implicit_trapezoidal solve");
    pp.query("plane_file", config.plane_file);
    pp.query("field_file", config.field_file);
    pp.query("centerline_file", config.centerline_file);
    pp.query("history_file", config.history_file);
    if (policy.solve) {
        pp.query("c3_pressure_plot", config.c3_pressure_plot);
        pp.query("plot_dir", config.plot_dir);
    }
    return config;
}

static void dispatch_run_mode(AVWiSSolver& solver, RunMode mode, RunConfiguration const& config)
{
    switch (mode) {
    case RunMode::CaseNonlinearTaylorGreen:
        require_file(config.metadata_file, "nonlinear Taylor-Green requires avwis.metadata_file");
        if (!config.restart_file.empty() || !config.checkpoint_file.empty())
            throw std::runtime_error("nonlinear Taylor-Green initializes its analytic state");
        for (auto value : config.body_force)
            if (value != 0)
                throw std::runtime_error("nonlinear Taylor-Green requires zero body_force");
        run_nonlinear_taylor_green_case(solver, config.dt, config.final_time,
                                        config.viscosity, config.metadata_file);
        return;
    case RunMode::CaseMappedPressureWave:
        require_file(config.metadata_file, "mapped pressure wave requires avwis.metadata_file");
        if (!config.restart_file.empty() || !config.checkpoint_file.empty())
            throw std::runtime_error("mapped pressure wave initializes its analytic state; checkpoint/restart is not supported");
        for (auto value : config.body_force)
            if (value != 0)
                throw std::runtime_error("mapped pressure wave supplies analytic forcing; uniform body_force must be zero");
        run_mapped_pressure_wave_case(solver, config.dt, config.final_time,
                                     config.viscosity, config.metadata_file, config.field_file);
        return;
    case RunMode::Solve:
        if (config.implicit_trapezoidal) {
            avwis::ImplicitMomentumOptions options;
            options.max_iterations = config.implicit_max_iterations;
            solver.configure_implicit_momentum(options);
            if (config.periodic_vortex) solver.initialize_periodic_vortex();
        }
        run_solve_loop(solver, config);
        return;
    case RunMode::BenchmarkCartesian:
        require_file(config.metadata_file,
                     "avwis.metadata_file is required for the Cartesian benchmark");
        run_cartesian_benchmark(solver, config.dt, config.run_steps, config.viscosity,
                                config.metadata_file);
        return;
    case RunMode::BenchmarkCartesianMMS:
        require_file(config.metadata_file,
                     "avwis.metadata_file is required for the Cartesian MMS benchmark");
        run_taylor_green_mms(solver, config.dt, config.final_time,
                             config.viscosity, config.metadata_file);
        return;
    case RunMode::BenchmarkPhysicalChannel:
        require_file(config.metadata_file,
                     "avwis.metadata_file is required for the physical benchmark");
        run_physical_channel_benchmark(solver, config.dt, config.run_steps,
                                       config.viscosity, config.metadata_file);
        return;
    case RunMode::BenchmarkMappedChannelReference:
        if (config.metadata_file.empty() || config.plane_file.empty()) {
            throw std::runtime_error(
                "mapped channel reference requires avwis.metadata_file and plane_file");
        }
        run_mapped_channel_reference(
            solver, config.dt, config.final_time, config.viscosity,
            config.body_force, config.metadata_file, config.plane_file);
        return;
    case RunMode::CaseLidCavity:
        if (config.metadata_file.empty() || config.field_file.empty() ||
            config.centerline_file.empty() || config.history_file.empty()) {
            throw std::runtime_error(
                "lid cavity requires avwis.metadata_file, field_file, centerline_file, and history_file");
        }
        run_lid_driven_cavity_case(
            solver, config.dt, config.run_steps, config.viscosity, config.metadata_file,
            config.field_file, config.centerline_file, config.history_file);
        return;
    }

    throw std::runtime_error("unhandled avwis run mode");
}

static amrex::RealBox read_physical_domain(amrex::ParmParse const& pp, bool allow_custom_domain)
{
    amrex::Vector<amrex::Real> lo, hi;
    if (!pp.queryarr("prob_lo", lo)) lo.assign(AMREX_SPACEDIM, 0.0);
    if (!pp.queryarr("prob_hi", hi)) hi.assign(AMREX_SPACEDIM, 1.0);
    if (lo.size() != AMREX_SPACEDIM || hi.size() != AMREX_SPACEDIM) {
        throw std::runtime_error("avwis.prob_lo and avwis.prob_hi require three values each");
    }
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        const auto length = hi[dir] - lo[dir];
        if (!std::isfinite(lo[dir]) || !std::isfinite(hi[dir]) ||
            !std::isfinite(length) || length <= 0) {
            throw std::runtime_error("avwis.prob_lo and avwis.prob_hi require finite bounds with positive finite lengths");
        }
        if (!allow_custom_domain && (lo[dir] != 0 || hi[dir] != 1)) {
            throw std::runtime_error("a non-unit physical domain requires Cartesian solve with identity mapping and zero initial_condition");
        }
    }
    return amrex::RealBox(lo.data(), hi.data());
}

static void run_configured_mode(amrex::ParmParse& pp, RunConfiguration const& config,
                                char const* face_authoritative_rejection,
                                std::optional<RunMode> production_mode,
                                std::function<void(AVWiSSolver&)> const& dispatch)
{
    amrex::Vector<int> n_cell(AMREX_SPACEDIM, 16);
    amrex::Vector<int> is_periodic(AMREX_SPACEDIM, 0);
    pp.queryarr("n_cell", n_cell, 0, AMREX_SPACEDIM);
    pp.queryarr("is_periodic", is_periodic, 0, AMREX_SPACEDIM);

    int max_grid_size = 32;
    int nghost = 2;
    pp.query("max_grid_size", max_grid_size);
    pp.query("nghost", nghost);

    auto boundary = read_cartesian_boundary_config(is_periodic);
    auto mapping_operator = read_mapping_operator_config(pp);
    if (face_authoritative_rejection && mapping_operator.state_contract == "face_authoritative")
        throw std::runtime_error(face_authoritative_rejection);
    bool const allow_custom_domain = production_mode == RunMode::Solve && !config.periodic_vortex &&
        mapping_operator.coordinates == CoordinateSystemMode::Cartesian &&
        mapping_operator.mapping_type == "identity";
    auto const physical_domain = read_physical_domain(pp, allow_custom_domain);
    if (production_mode) {
        avwis::input::check_unused(pp, {"avwis", "avwisbcs", "vwis", "vwisbcs"});
    }
    if (!config.plot_dir.empty()) {
        if (mapping_operator.coordinates != CoordinateSystemMode::Cartesian ||
            mapping_operator.mapping_type != "identity") {
            throw std::runtime_error("avwis.plot_dir requires Cartesian solve with identity mapping");
        }
        check_plot_destination(config);
    }
    AVWiSSolver solver(n_cell, max_grid_size, nghost,
                       physical_domain, is_periodic, boundary, mapping_operator);
    if (config.restart_file.empty()) solver.initialize();
    else solver.read_checkpoint(config.restart_file);

    dispatch(solver);
    solver.diagnostics();
    if (!production_mode) {
        // Contract callbacks can read additional inputs during dispatch.
        avwis::input::check_unused(pp, {pp.getPrefix()}, false);
    }
}

void run_configured_mode(amrex::ParmParse& pp, RunConfiguration const& config,
                         char const* face_authoritative_rejection,
                         std::function<void(AVWiSSolver&)> const& dispatch)
{
    run_configured_mode(pp, config, face_authoritative_rejection, std::nullopt, dispatch);
}

void run_production_mode(amrex::ParmParse& pp, std::string const& name)
{
    RunMode const mode = parse_run_mode(name);
    RunModePolicy policy;
    policy.solve = mode == RunMode::Solve;
    const auto config = read_run_configuration(pp, policy);
    bool const allow_face_authoritative = policy.solve ||
        mode == RunMode::CaseMappedPressureWave || mode == RunMode::CaseNonlinearTaylorGreen;
    char const* face_authoritative_rejection = allow_face_authoritative ? nullptr :
        "M2 face_authoritative supports solve, case_mapped_pressure_wave, or case_nonlinear_taylor_green";
    run_configured_mode(pp, config, face_authoritative_rejection, mode, [&](AVWiSSolver& solver) {
        dispatch_run_mode(solver, mode, config);
    });
}

int run_avwis(int argc, char* argv[], void (*run)(amrex::ParmParse&, std::string const&))
{
    if (run == run_production_mode && avwis::input::print_help(argc, argv, usage, "avwis")) {
        return 0;
    }
    amrex::Initialize(argc, argv);
    int status = 0;
    try {
        amrex::ParmParse pp(avwis_input_namespace());
        run(pp, read_run_mode_name(pp));
    } catch (std::exception const& error) {
        amrex::Print() << "AVWiS port error: " << error.what() << "\n";
        status = 1;
    }
    amrex::Finalize();
    return status;
}
