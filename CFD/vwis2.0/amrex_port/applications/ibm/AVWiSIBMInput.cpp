#include "AVWiSIBMApp.H"
#include "AVWiSOutputPaths.H"

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>

#include <cmath>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <utility>

namespace avwis::ibm::app {

template <typename T>
void read_scalar(amrex::ParmParse const& inputs, char const* name, T& value, bool required = true)
{
    if (inputs.countval(name) == 1) {
        inputs.get(name,value);
    } else if (required || inputs.contains(name)) {
        throw std::runtime_error("IBM input requires one value for "+inputs.prefixedName(name));
    }
}

template <typename T>
std::array<T,3> read_vector(amrex::ParmParse const& inputs, char const* name)
{
    if (inputs.countval(name) != 3) {
        throw std::runtime_error("IBM input requires three values for "+inputs.prefixedName(name));
    }
    std::vector<T> values;
    inputs.getarr(name,values);
    return {values[0],values[1],values[2]};
}

// These switches are documented as 0 or 1. Do not apply the more
// permissive ParmParse bool conversion to integer mode selectors.
static bool read_switch(amrex::ParmParse const& inputs, char const* name)
{
    int value = 0;
    read_scalar(inputs,name,value,false);
    if (value != 0 && value != 1) {
        throw std::invalid_argument(inputs.prefixedName(name)+" requires 0 or 1");
    }
    return value != 0;
}

bool positive(double value)
{
    return std::isfinite(value) && value > 0;
}

bool has_motion(Vec const& amplitude)
{
    return amplitude[0] != 0 || amplitude[1] != 0 || amplitude[2] != 0;
}

double angular_frequency(Config const& config)
{
    return has_motion(config.motion_amplitude) ? 2*std::acos(-1.0)/config.motion_period : 0;
}

static void read_surface_output(Config& config, amrex::ParmParse const& global)
{
    if (!global.contains("surface_dir") && !global.contains("surface_interval") &&
        !global.contains("surface_format")) return;
    read_scalar(global,"surface_dir",config.surface_dir);
    read_scalar(global,"surface_interval",config.surface_interval);
    std::string format = "csv";
    read_scalar(global,"surface_format",format,false);
    if (format == "tecplot") config.surface_format = SurfaceFormat::tecplot;
    else if (format != "csv") throw std::invalid_argument("ibm.surface_format requires csv or tecplot");
    if (config.surface_interval <= 0 || config.surface_dir.empty() ||
        config.surface_dir == config.plot_dir || config.surface_dir == config.output ||
        config.surface_dir == config.checkpoint || config.surface_dir == config.restart) {
        throw std::invalid_argument("IBM surface output requires a positive interval and a separate directory");
    }
    if (global.contains("bodies") || config.thin || config.rotor.enabled || config.coupling ||
        has_motion(config.motion_amplitude) || config.y_stretch != 0 || config.advance.legacy_regular ||
        config.advance.legacy_cn || config.advance.mirror_remap || config.advance.viscosity <= 0 ||
        config.load_scheme != LoadScheme::Triangles) {
        throw std::invalid_argument("IBM surface statistics require one stationary closed body, positive "
            "viscosity, uniform fluid projection and triangle loads without mirror remap");
    }
    config.advance.surface_statistics = true;
}

static void read_motion(Config& config, amrex::ParmParse const& inputs,
                        amrex::ParmParse const& global)
{
    if (inputs.contains("rotor_omega")) {
        config.rotor.enabled = true;
        config.rotor.center = config.moment_center;
        read_scalar(inputs,"rotor_omega",config.rotor.omega);
        read_scalar(inputs,"rotor_angle",config.rotor.angle,false);
        // The same right-handed axis convention is used for rfsi below.
        // The prescribed shaft defaults to the streamwise x direction.
        read_scalar(inputs,"rotdir",config.rotor.axis,false);
        config.rotor.validate();
        if (config.rotor.axis != 0 && (inputs.contains("rotor_inertia") ||
            inputs.contains("generator_damping") || inputs.contains("rotor_hold_steps"))) {
            throw std::invalid_argument("IBM generator and inertia options require the x-axis rotor");
        }
        if (has_motion(config.motion_amplitude) || config.advance.stationary_increment) {
            throw std::runtime_error("IBM rotor requires zero translation and moving-wall mode");
        }
        if (inputs.contains("rotor_inertia")) {
            read_scalar(inputs,"rotor_inertia",config.inertia);
            read_scalar(inputs,"generator_damping",config.damping,false);
            read_scalar(inputs,"rotor_hold_steps",config.rotor_hold_steps,false);
            if (config.rotor_hold_steps < 1) {
                throw std::runtime_error("IBM rotor_hold_steps must be at least one");
            }
            if (!positive(config.inertia) || !std::isfinite(config.damping) || config.damping < 0) {
                throw std::runtime_error("IBM rotor requires positive inertia and nonnegative damping");
            }
        }
    }
    int fsi = 0, rfsi = 0;
    read_scalar(inputs,"fsi",fsi,false);
    read_scalar(inputs,"rfsi",rfsi,false);
    if (fsi < 0 || fsi > 1 || rfsi < 0 || rfsi > 1 || (fsi && rfsi)) {
        throw std::invalid_argument("Choose a translating or rotating FSI body");
    }
    int legacy = 0;
    read_scalar(inputs,"legacy_force_scaling",legacy,false);
    if (legacy < 0 || legacy > 1 || (legacy && !fsi)) {
        throw std::invalid_argument("ibm.legacy_force_scaling requires 0 or 1 and can only enable scaling for translation");
    }
    std::string fsi_force = "surface";
    read_scalar(global,"fsi_force",fsi_force,false);
    if (fsi_force != "surface" && fsi_force != "reaction") {
        throw std::invalid_argument("ibm.fsi_force requires surface or reaction");
    }
    if (global.contains("fsi_force") && (!fsi || global.contains("bodies"))) {
        throw std::invalid_argument("ibm.fsi_force requires a single translating body with ibm.fsi=1");
    }
    if (fsi || rfsi) {
        if (config.rotor.enabled || has_motion(config.motion_amplitude) || config.advance.stationary_increment) {
            throw std::invalid_argument("FSI requires a moving wall without prescribed motion");
        }
        auto& model = config.coupling.emplace();
        model.center = config.moment_center;
        model.legacy_force_scaling = legacy != 0;
        model.reaction_force = fsi_force == "reaction";
        if (model.reaction_force) {
            if (global.contains("interface_reaction") && !config.advance.interface_reaction) {
                throw std::invalid_argument("ibm.fsi_force=reaction conflicts with ibm.interface_reaction=0");
            }
            config.advance.interface_reaction = true;
        }
        auto& structure = model.structure;
        read_scalar(inputs,"mu_s",structure.mu_s);
        read_scalar(inputs,"damp",structure.damp);
        read_scalar(inputs,"red_vel",structure.red_vel,fsi != 0);
        read_scalar(global,"str",model.iterations,false);
        read_scalar(global,"str_tol",model.tolerance,false);
        read_scalar(global,"relaxation",model.relaxation,false);
        read_scalar(global,"aitken",model.aitken,false);
        if (fsi) {
            std::string solver = "checked23";
            read_scalar(inputs,"structure_solve",solver,false);
            if (solver == "direct") {
                model.structure_solve = StructureSolve::Direct;
            } else if (solver != "checked23") {
                throw std::invalid_argument("structure_solve requires checked23 or direct");
            }
            std::string startup = "projected";
            read_scalar(inputs,"fsi_startup",startup,false);
            if (startup == "viscous_only") {
                config.viscous_start = true;
            } else if (startup != "projected") {
                throw std::invalid_argument("fsi_startup requires projected or viscous_only");
            }
            structure.dgf = read_vector<int>(inputs,"dgf");
            if (inputs.contains("initial_displacement")) {
                config.initial.displacement = read_vector<double>(inputs,"initial_displacement");
            }
            if (inputs.contains("initial_velocity")) {
                config.initial.velocity = read_vector<double>(inputs,"initial_velocity");
            }
            for (int d = 0; d < 3; ++d) {
                if (!structure.dgf[d] && config.initial.velocity[d] != 0) {
                    throw std::invalid_argument("Inactive FSI axis has nonzero initial speed");
                }
            }
        } else {
            read_scalar(inputs,"rotdir",structure.rotation_axis);
            read_scalar(inputs,"initial_angle",config.initial.angle,false);
            read_scalar(inputs,"initial_omega",config.initial.omega,false);
            if (inputs.contains("applied_moment")) {
                structure.applied_moment = read_vector<double>(inputs,"applied_moment");
            }
        }
        model.validate();
        if (!config.initial.finite()) throw std::invalid_argument("Non-finite FSI initial state");
    }
}

static void read_load_options(Config& config, amrex::ParmParse const& global)
{
    std::string load_scheme = "triangles";
    read_scalar(global,"load_scheme",load_scheme,false);
    if (load_scheme == "legacy_faces") {
        config.load_scheme = LoadScheme::LegacyFaces;
        if (global.contains("shear_scheme")) {
            throw std::invalid_argument("ibm.shear_scheme is only valid for triangle loads");
        }
    } else if (load_scheme != "triangles") {
        throw std::invalid_argument("ibm.load_scheme requires triangles or legacy_faces");
    }
    read_scalar(global,"load_offset",config.advance.load_offset,false);
    double const offset = config.advance.load_offset;
    if (!std::isfinite(offset) || offset < 1 || offset > 2) {
        throw std::invalid_argument("ibm.load_offset must be finite and in [1, 2]");
    }
    if (global.contains("load_offset") &&
        (config.load_scheme != LoadScheme::Triangles || config.y_stretch != 0)) {
        throw std::invalid_argument("ibm.load_offset requires triangle loads on a uniform grid");
    }
    std::string shear = "linear_fit";
    read_scalar(global,"shear_scheme",shear,false);
    if (shear == "quadratic") {
        config.shear_scheme = ShearScheme::Quadratic;
    } else if (shear != "linear_fit") {
        throw std::runtime_error("ibm.shear_scheme requires linear_fit or quadratic");
    }
}

static void read_projection_options(Config& config, amrex::ParmParse const& global)
{
    read_scalar(global,"inlet_velocity",config.advance.inlet_velocity,false);
    read_scalar(global,"viscosity",config.advance.viscosity,false);
    read_scalar(global,"projection_tolerance",config.advance.projection_tolerance,false);
    read_scalar(global,"projection_max_iterations",config.advance.projection_max_iterations,false);
    std::string projection = "fluid";
    read_scalar(global,"projection_scheme",projection,false);
    if (projection == "legacy_regular") {
        if (config.y_stretch != 0) {
            throw std::invalid_argument("ibm.y_stretch cannot be combined with legacy_regular");
        }
        if (config.load_scheme != LoadScheme::LegacyFaces) {
            throw std::invalid_argument("legacy_regular requires explicit ibm.load_scheme=legacy_faces");
        }
        config.advance.legacy_regular = true;
        std::string seed = "uniform";
        read_scalar(global,"regular_start",seed,false);
        if (seed != "uniform" && seed != "projected") {
            throw std::invalid_argument("ibm.regular_start requires uniform or projected");
        }
        config.advance.projected_regular_start = seed == "projected";
    } else if (projection != "fluid") {
        throw std::invalid_argument("ibm.projection_scheme requires fluid or legacy_regular");
    } else if (global.contains("regular_start")) {
        throw std::invalid_argument("ibm.regular_start requires ibm.projection_scheme=legacy_regular");
    }
    if (global.contains("legacy_imm")) {
        if (!config.advance.legacy_regular) {
            throw std::invalid_argument("ibm.legacy_imm requires ibm.projection_scheme=legacy_regular");
        }
        read_scalar(global,"legacy_imm",config.advance.legacy_imm);
    }
}

static void read_momentum_options(Config& config, amrex::ParmParse const& global)
{
    std::string momentum = "explicit";
    read_scalar(global,"momentum_scheme",momentum,false);
    if (momentum == "legacy_cn") {
        config.advance.legacy_cn = true;
        read_scalar(global,"momentum_tolerance",config.advance.momentum_tolerance,false);
        read_scalar(global,"momentum_max_iterations",config.advance.momentum_max_iterations,false);
    } else if (momentum != "explicit") {
        throw std::invalid_argument("ibm.momentum_scheme requires explicit or legacy_cn");
    } else if (global.contains("momentum_tolerance") || global.contains("momentum_max_iterations")) {
        throw std::invalid_argument("momentum iteration controls require ibm.momentum_scheme=legacy_cn");
    }
    config.advance.regular_les = read_switch(global,"regular_les");
    config.advance.regular_symmetry = read_switch(global,"regular_symmetry");
    config.advance.regular_refresh = read_switch(global,"regular_refresh");
    if (global.contains("regular_wall")) {
        std::string style;
        read_scalar(global,"regular_wall",style);
        if (style == "integral") config.advance.regular_wall = RegularWallModel::Integral;
        else if (style == "power") config.advance.regular_wall = RegularWallModel::Power;
        else throw std::invalid_argument("ibm.regular_wall requires integral or power");
    }
}

static void read_output_paths(Config& config, amrex::ParmParse const& global)
{
    bool const plot_requested = global.contains("plot_interval") || global.contains("plot_dir");
    if (plot_requested) {
        read_scalar(global,"plot_interval",config.plot_interval);
        read_scalar(global,"plot_dir",config.plot_dir);
        if (config.plot_interval <= 0 || config.plot_dir.empty()) {
            throw std::runtime_error("IBM plots require a positive interval and a new plot directory");
        }
    }
    read_scalar(global,"restart",config.restart,false);
    read_scalar(global,"checkpoint",config.checkpoint,false);
    if ((global.contains("checkpoint") && config.checkpoint.empty()) ||
        (global.contains("restart") && config.restart.empty()) ||
        (!config.restart.empty() && config.restart == config.checkpoint)) {
        throw std::invalid_argument("IBM checkpoint and restart require distinct directories");
    }
}

// Grid and discretization parameters are common to all bodies. Parse
// them once, then fill in one independent configuration per named body.
static Config read_common(amrex::ParmParse const& global)
{
    Config config{};
    config.prob_lo = read_vector<double>(global,"prob_lo");
    config.prob_hi = read_vector<double>(global,"prob_hi");
    config.n_cell = read_vector<int>(global,"n_cell");
    read_scalar(global,"max_grid_size",config.max_grid_size,false);
    read_scalar(global,"y_stretch",config.y_stretch,false);
    if (!std::isfinite(config.y_stretch) || std::abs(config.y_stretch) >= 1) {
        throw std::invalid_argument("ibm.y_stretch must be finite and strictly between -1 and 1");
    }
    read_scalar(global,"steps",config.steps);
    read_scalar(global,"stationary_increment",config.advance.stationary_increment,false);
    read_scalar(global,"persistent_increment",config.advance.persistent_increment,false);
    read_scalar(global,"dt",config.dt);
    auto& advance = config.advance;
    advance.wallfunction = read_switch(global,"wallfunction");
    read_scalar(global,"roughness_size",advance.roughness_size,false);
    advance.mirror_remap = read_switch(global,"mirror_remap");
    advance.open_sweep = read_switch(global,"open_sweep");
    advance.momentum_budget = read_switch(global,"momentum_budget");
    advance.interface_reaction = read_switch(global,"interface_reaction");
    advance.rotor_reaction = read_switch(global,"rotor_reaction");
    advance.rotor_shear_stages = read_switch(global,"rotor_shear_stages");
    std::string kinematics = "analytic";
    read_scalar(global,"rotor_kinematics",kinematics,false);
    if (kinematics == "vwis") {
        config.kinematics = RotorKinematics::VWiS;
    } else if (kinematics == "indexed") {
        config.kinematics = RotorKinematics::Indexed;
    } else if (kinematics != "analytic") {
        throw std::invalid_argument("ibm.rotor_kinematics requires analytic, indexed or vwis");
    }
    read_scalar(global,"rotor_step_offset",config.rotor_step_offset,false);
    if (config.rotor_step_offset < 0 || (global.contains("rotor_step_offset") && !config.step_angle())) {
        throw std::invalid_argument("ibm.rotor_step_offset must be nonnegative and requires ibm.rotor_kinematics=indexed or vwis");
    }
    std::string shaft_torque = "surface";
    read_scalar(global,"shaft_torque",shaft_torque,false);
    if (shaft_torque != "surface" && shaft_torque != "reaction") {
        throw std::invalid_argument("ibm.shaft_torque requires surface or reaction");
    }
    config.shaft_reaction = shaft_torque == "reaction";
    if (config.shaft_reaction) {
        if (global.contains("rotor_reaction") && !advance.rotor_reaction) {
            throw std::invalid_argument("ibm.shaft_torque=reaction conflicts with ibm.rotor_reaction=0");
        }
        advance.rotor_reaction = true;
    }
    if (advance.rotor_reaction && global.contains("bodies")) {
        throw std::invalid_argument("ibm.rotor_reaction requires one body without ibm.bodies");
    }
    read_scalar(global,"shaft_applied_torque",config.shaft_applied_torque,false);
    if (!std::isfinite(config.shaft_applied_torque)) {
        throw std::invalid_argument("ibm.shaft_applied_torque must be finite");
    }
    std::string shaft_quadrature = "endpoint";
    read_scalar(global,"shaft_quadrature",shaft_quadrature,false);
    if (shaft_quadrature != "endpoint" && shaft_quadrature != "trapezoidal") {
        throw std::invalid_argument("ibm.shaft_quadrature requires endpoint or trapezoidal");
    }
    config.shaft_trapezoidal = shaft_quadrature == "trapezoidal";
    read_scalar(global,"shaft_iterations",config.shaft_iterations,false);
    if (config.shaft_trapezoidal && config.shaft_iterations < 2) {
        throw std::invalid_argument("ibm.shaft_quadrature=trapezoidal requires ibm.shaft_iterations >= 2");
    }
    read_scalar(global,"shaft_tolerance",config.shaft_tolerance,false);
    read_scalar(global,"shaft_relaxation",config.shaft_relaxation,false);
    config.shaft_aitken = read_switch(global,"shaft_aitken");
    if (config.shaft_iterations < 1) {
        throw std::invalid_argument("ibm.shaft_iterations must be at least one");
    }
    if (!positive(config.shaft_tolerance)) {
        throw std::invalid_argument("ibm.shaft_tolerance must be finite and positive");
    }
    if (!positive(config.shaft_relaxation) || config.shaft_relaxation > 1) {
        throw std::invalid_argument("ibm.shaft_relaxation must be in (0,1]");
    }
    if (config.shaft_aitken && (config.shaft_iterations < 2 || config.shaft_relaxation < 0.1)) {
        throw std::invalid_argument(
            "ibm.shaft_aitken requires ibm.shaft_iterations >= 2 and ibm.shaft_relaxation in [0.1,1]");
    }
    if (config.shaft_iterations == 1 &&
        (global.contains("shaft_tolerance") || global.contains("shaft_relaxation"))) {
        throw std::invalid_argument("ibm.shaft_tolerance and ibm.shaft_relaxation require ibm.shaft_iterations >= 2");
    }
    advance.wall_extrapolation = read_switch(global,"wall_extrapolation");
    if (advance.open_sweep && !advance.mirror_remap) {
        throw std::invalid_argument("ibm.open_sweep requires ibm.mirror_remap=1");
    }
    if (advance.stationary_increment && advance.persistent_increment) {
        throw std::runtime_error("IBM increment modes are mutually exclusive");
    }
    read_load_options(config,global);
    advance.rotor_shear_scheme = config.shear_scheme;
    read_projection_options(config,global);
    read_momentum_options(config,global);
    read_output_paths(config,global);
    return config;
}

static void configure_regular_translation(Config& config, amrex::ParmParse const& global)
{
    bool const fsi = config.coupling && config.coupling->structure.rotation_axis < 0;
    if (config.advance.legacy_regular && fsi) {
        if (!config.advance.legacy_cn || config.advance.projected_regular_start) {
            throw std::invalid_argument("regular translation requires legacy_cn and uniform startup");
        }
        if (has_motion(config.initial.displacement) || has_motion(config.initial.velocity)) {
            throw std::invalid_argument("regular translation requires zero initial displacement and velocity");
        }
        std::string mode;
        read_scalar(global,"regular_translation",mode,false);
        if (mode == "moving_wall") {
            config.advance.regular_translation = RegularTranslation::MovingWall;
        } else if (mode == "native_replay") {
            if (config.coupling->iterations != 1) {
                throw std::invalid_argument("native_replay is diagnostic only and requires ibm.str=1");
            }
            config.advance.regular_translation = RegularTranslation::NativeReplay;
        } else {
            throw std::invalid_argument("choose ibm.regular_translation=moving_wall or native_replay");
        }
    } else if (global.contains("regular_translation")) {
        throw std::invalid_argument("ibm.regular_translation requires legacy_regular and ibm.fsi=1");
    }
}

static void check_body_modes(Config const& config, bool multiple, amrex::ParmParse const& global)
{
    auto const& advance = config.advance;
    bool const rfsi = config.coupling && config.coupling->structure.rotation_axis >= 0;
    bool const fsi = config.coupling && !rfsi;
    bool const independent_shaft = config.rotor.enabled && config.rotor.axis == 0 &&
        config.inertia > 0 && !config.coupling;
    if (config.step_angle()) {
        if (multiple || !config.rotor.enabled || config.coupling || config.inertia > 0) {
            throw std::invalid_argument("ibm.rotor_kinematics requires one prescribed-speed rotor without inertia");
        }
        if (config.rotor.angle != 0) {
            throw std::invalid_argument("ibm.rotor_kinematics=indexed or vwis requires ibm.rotor_angle=0, use ibm.rotor_step_offset");
        }
        // Check the full prescribed phase range before creating any output.
        config.prescribed_wall(config.steps);
    }
    if (config.shaft_reaction && !independent_shaft) {
        throw std::invalid_argument("ibm.shaft_torque=reaction requires an independent x-axis rotor with positive ibm.rotor_inertia");
    }
    bool const triangle_rotor = !multiple && config.rotor.enabled &&
        !config.thin && !config.coupling && !has_motion(config.motion_amplitude) && config.y_stretch == 0 &&
        config.load_scheme == LoadScheme::Triangles && !advance.wallfunction &&
        !advance.stationary_increment && !advance.mirror_remap && !advance.legacy_regular;
    if (advance.rotor_shear_stages && !triangle_rotor) {
        throw std::invalid_argument(
            "ibm.rotor_shear_stages requires one closed fixed-axis rotor with triangle loads and standard projection");
    }
    bool const standard_rotor = triangle_rotor && config.rotor.axis == 0;
    if (advance.rotor_reaction && !standard_rotor) {
        throw std::invalid_argument(
            "ibm.rotor_reaction requires one closed non-thin fixed-center x-axis rotor on the standard uniform grid"
            " with triangle loads, without FSI, wallfunction, stationary_increment, mirror_remap or legacy_regular");
    }
    if (global.contains("shaft_applied_torque") && (multiple || !independent_shaft)) {
        throw std::invalid_argument(
            "ibm.shaft_applied_torque requires one independent x-axis rotor with positive ibm.rotor_inertia");
    }
    if (global.contains("shaft_quadrature") && (multiple || !independent_shaft)) {
        throw std::invalid_argument(
            "ibm.shaft_quadrature requires one independent x-axis rotor with positive ibm.rotor_inertia");
    }
    if (global.contains("shaft_iterations") && (multiple || !independent_shaft)) {
        throw std::invalid_argument(
            "ibm.shaft_iterations requires one independent x-axis rotor with positive ibm.rotor_inertia");
    }
    if (config.shaft_iterations > 1 && !standard_rotor) {
        throw std::invalid_argument(
            "ibm.shaft_iterations >= 2 requires a closed non-thin fixed-center x-axis rotor on the standard uniform grid"
            " with triangle loads, without wallfunction, stationary_increment, mirror_remap or legacy_regular");
    }
    if (advance.legacy_regular &&
        (multiple || rfsi || config.rotor.enabled || has_motion(config.motion_amplitude))) {
        throw std::invalid_argument("legacy_regular requires one fixed body or a single translating FSI body");
    }
    if (config.viscous_start && (advance.legacy_regular || config.coupling->iterations != 1)) {
        throw std::invalid_argument("viscous_only requires weak translation with fluid projection");
    }
    if (advance.regular_les && config.coupling) {
        throw std::invalid_argument("ibm.regular_les requires a stationary body");
    }
    if (advance.regular_symmetry && fsi) {
        throw std::invalid_argument("ibm.regular_symmetry requires a stationary body");
    }
    if (advance.regular_refresh && fsi) {
        throw std::invalid_argument("ibm.regular_refresh requires a stationary body");
    }
    if ((advance.interface_reaction || advance.wall_extrapolation) &&
        (!advance.mirror_remap || multiple || config.thin || config.rotor.enabled || rfsi)) {
        std::string const option = advance.wall_extrapolation ? "wall_extrapolation" : "interface_reaction";
        throw std::invalid_argument("ibm."+option+" requires mirror_remap and one closed nonrotating body");
    }
    if (config.coupling && config.coupling->reaction_force &&
        (config.viscous_start || config.coupling->legacy_force_scaling ||
         config.load_scheme != LoadScheme::Triangles)) {
        throw std::invalid_argument("ibm.fsi_force=reaction requires projected startup and unscaled triangle loads");
    }
    if (advance.open_sweep && (config.y_stretch != 0 || config.rotor.enabled || rfsi || multiple)) {
        throw std::invalid_argument("ibm.open_sweep requires a single translating body on a uniform grid");
    }
    if (config.y_stretch != 0) {
        if (multiple || config.thin || config.rotor.enabled ||
            has_motion(config.motion_amplitude) || config.coupling) {
            throw std::invalid_argument("ibm.y_stretch requires one stationary closed body without thin mode or FSI");
        }
        if (config.advance.wallfunction || config.advance.mirror_remap ||
            config.load_scheme != LoadScheme::Triangles) {
            throw std::invalid_argument("ibm.y_stretch requires triangle loads without a wall profile or mirror remap");
        }
        if (config.plot_interval > 0 || !config.restart.empty() || !config.checkpoint.empty()) {
            throw std::invalid_argument("ibm.y_stretch supports CSV output only, without plots or checkpoint/restart");
        }
    }
}

static void check_dimensions(Config const& config)
{
    double const inlet = config.advance.inlet_velocity;
    double const force_scale = 0.5*config.reference_area*inlet*inlet;
    if (config.surface.empty() || config.output.empty() || config.steps < 0 ||
        config.max_grid_size <= 0 || !positive(config.dt) ||
        !std::isfinite(config.steps*config.dt) || !positive(config.reference_area) ||
        (config.rotor.enabled && config.rotor.axis == 0 && !positive(force_scale*inlet)) ||
        !positive(force_scale) || !positive(config.motion_period) ||
        !std::isfinite(config.advance.viscosity) || config.advance.viscosity < 0 ||
        !positive(config.advance.projection_tolerance) || config.advance.projection_max_iterations <= 0) {
        throw std::runtime_error("Invalid IBM input for time integration, output, material properties or force normalization");
    }
    double const omega = angular_frequency(config);
    for (int d = 0; d < 3; ++d) {
        double const amplitude = std::abs(config.motion_amplitude[d]);
        if (config.n_cell[d] <= 0 || !std::isfinite(config.prob_lo[d]) || !std::isfinite(config.prob_hi[d]) ||
            !positive(config.prob_hi[d]-config.prob_lo[d]) ||
            !std::isfinite(config.moment_center[d]-amplitude) ||
            !std::isfinite(config.moment_center[d]+amplitude) || !std::isfinite(amplitude*omega)) {
            throw std::runtime_error("Invalid IBM Cartesian bounds, cell counts, center or sinusoidal motion");
        }
    }
}

static Config read_body(Config config, std::string const& name, amrex::ParmParse const& global)
{
    amrex::ParmParse const inputs(name.empty() ? "ibm" : "ibm."+name);
    if (!name.empty() && (inputs.contains("rotor_kinematics") || inputs.contains("rotor_step_offset"))) {
        throw std::invalid_argument("ibm.rotor_kinematics and ibm.rotor_step_offset require a single unnamed rotor");
    }
    if (!name.empty() && inputs.contains("shaft_applied_torque")) {
        throw std::invalid_argument("Set shaft_applied_torque in the global ibm namespace");
    }
    if (!name.empty() && inputs.contains("shaft_quadrature")) {
        throw std::invalid_argument("Set shaft_quadrature in the global ibm namespace");
    }
    config.id = name.empty() ? "body" : name;
    read_scalar(inputs,"char_length_ibm",config.transform.char_length,false);
    if (inputs.contains("offset")) config.transform.offset = read_vector<double>(inputs,"offset");
    read_scalar(inputs,"surface",config.surface);
    int thin = 0;
    read_scalar(inputs,"thin",thin,false);
    if (thin != 0 && thin != 1) throw std::invalid_argument("IBM thin must be 0 or 1");
    config.thin = thin != 0;
    read_scalar(inputs,"output",config.output);
    config.moment_center = read_vector<double>(inputs,"moment_center");
    // The center is already in grid units and shares the body's translation.
    for (int d = 0; d < 3; ++d) config.moment_center[d] += config.transform.offset[d];
    if (inputs.contains("motion_amplitude")) {
        config.motion_amplitude = read_vector<double>(inputs,"motion_amplitude");
    }
    read_scalar(inputs,"motion_period",config.motion_period,has_motion(config.motion_amplitude));
    if (config.advance.stationary_increment && has_motion(config.motion_amplitude)) {
        throw std::runtime_error("IBM stationary_increment requires a fixed body");
    }
    read_scalar(inputs,"reference_area",config.reference_area);
    if (config.thin && config.load_scheme == LoadScheme::LegacyFaces) {
        throw std::invalid_argument("legacy_faces cannot differentiate across a thin IBM body");
    }
    if (config.thin && global.contains("load_offset")) {
        throw std::invalid_argument("ibm.load_offset requires closed bodies without thin mode");
    }
    read_motion(config,inputs,global);
    check_body_modes(config,!name.empty(),global);
    configure_regular_translation(config,global);
    check_dimensions(config);
    read_surface_output(config,global);
    return config;
}

// Validate the whole set before any rank creates output. The exclusive
// opens and no-replace checkpoint publish still guard against races.
static void check_paths(std::vector<Config> const& configs)
{
    namespace fs = std::filesystem;
    using amrex::ParallelDescriptor::Bcast;
    int const root = amrex::ParallelDescriptor::IOProcessorNumber();
    std::string error;
    if (amrex::ParallelDescriptor::IOProcessor()) {
        try {
            auto const& global = configs.front();
            std::vector<fs::path> paths;
            paths.reserve(2*configs.size()+4);
            for (auto const& body : configs) paths.push_back(resolved_path(body.surface));
            if (!global.restart.empty()) paths.push_back(resolved_path(global.restart));

            auto output = [&](std::string const& name, char const* kind) {
                if (name.empty()) return;
                auto const path = resolved_path(name);
                for (auto const& earlier : paths) {
                    if (paths_overlap(path,earlier)) {
                        throw std::invalid_argument("Overlapping IBM input/output paths: "+name+
                                                    " and "+earlier.string());
                    }
                }
                auto const parent = fs::absolute(name).parent_path();
                if (fs::exists(fs::symlink_status(name)) || !fs::is_directory(parent)) {
                    throw std::runtime_error(std::string("Cannot create ")+kind+" "+name+
                                             ": use a new path in an existing directory");
                }
                paths.push_back(path);
            };
            for (auto const& body : configs) output(body.output,"IBM CSV");
            output(global.plot_dir,"new IBM plot directory");
            output(global.surface_dir,"new IBM surface directory");
            output(global.checkpoint,"new IBM checkpoint directory");
        } catch (std::exception const& failure) {
            error = failure.what();
        }
    }
    int size = static_cast<int>(error.size());
    Bcast(&size,1,root);
    if (size > 0) {
        error.resize(size);
        Bcast(error.data(),size,root);
        throw std::runtime_error(error);
    }
}

std::vector<Config> read_bodies()
{
    amrex::ParmParse const global("ibm");
    std::vector<std::string> names;
    if (global.contains("bodies")) {
        global.getarr("bodies",names);
        if (names.size() < 2) throw std::invalid_argument("ibm.bodies requires at least two names");
    } else {
        names.emplace_back();
    }
    auto const common = read_common(global);
    std::vector<Config> result;
    result.reserve(names.size());
    std::set<std::string> ids, paths;
    for (auto const& name : names) {
        if ((names.size() > 1 && name.empty()) || !ids.insert(name).second ||
            name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
                != std::string::npos) {
            throw std::invalid_argument("IBM body names must be distinct identifiers");
        }
        Config c{};
        try {
            c = read_body(common,name,global);
        } catch (std::exception const& error) {
            if (name.empty()) throw;
            throw std::invalid_argument("IBM body "+name+": "+error.what());
        }
        if (!paths.insert(c.output).second) throw std::invalid_argument("IBM bodies require distinct outputs");
        result.push_back(std::move(c));
    }
    auto const unused = amrex::ParmParse::getUnusedInputs("ibm");
    if (!unused.empty()) throw std::runtime_error("Unrecognized IBM input "+unused.front());
    check_paths(result);
    return result;
}

} // namespace avwis::ibm::app
