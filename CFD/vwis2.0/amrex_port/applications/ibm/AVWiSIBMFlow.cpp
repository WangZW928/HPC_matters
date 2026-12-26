#include "AVWiSIBAdvance.H"
#include "AVWiSIBMultiCoupling.H"
#include "AVWiSIBLoads.H"
#include "AVWiSIBShaft.H"
#include "AVWiSIBSurface.H"
#include "AVWiSIBSurfaceStats.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_Print.H>

#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <string>
#include <vector>

namespace {

using namespace avwis::ibm;

struct Config {
    std::string surface, output, plot_dir, id;
    UcdTransform transform;
    bool thin = false;
    Vec prob_lo, prob_hi, moment_center, motion_amplitude{};
    std::array<int,3> n_cell;
    AdvanceOptions advance;
    ShearScheme shear_scheme = ShearScheme::LinearFit;
    LoadScheme load_scheme = LoadScheme::Triangles;
    int max_grid_size = 16;
    int plot_interval = 0;
    int steps;
    double dt, reference_area;
    double motion_period = 1;
    double y_stretch = 0;
    Rotor rotor{};
    double inertia = 0;
    double damping = 0;
    int rotor_hold_steps = 1;
    std::optional<CouplingOptions> coupling;
    StructureState initial{};
    std::string restart, checkpoint;
    std::string surface_dir;
    int surface_interval = 0;
    SurfaceFormat surface_format = SurfaceFormat::csv;
};

template <typename T>
void read_scalar(amrex::ParmParse const& inputs, char const* name, T& value, bool required = true)
{
    if (inputs.countval(name) == 1) {
        inputs.get(name,value);
    } else if (required || inputs.contains(name)) {
        throw std::runtime_error(std::string("IBM input requires one value for ibm.")+name);
    }
}

template <typename T>
std::array<T,3> read_vector(amrex::ParmParse const& inputs, char const* name)
{
    if (inputs.countval(name) != 3) {
        throw std::runtime_error(std::string("IBM input requires three values for ibm.")+name);
    }
    std::vector<T> values;
    inputs.getarr(name,values);
    return {values[0],values[1],values[2]};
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

void read_surface_output(Config& config, amrex::ParmParse const& global)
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

Config read_config(std::string const& name)
{
    amrex::ParmParse const global("ibm");
    amrex::ParmParse const inputs(name.empty() ? "ibm" : "ibm."+name);
    Config config{};
    config.id = name.empty() ? "body" : name;
    read_scalar(inputs,"char_length_ibm",config.transform.char_length,false);
    if (inputs.contains("offset")) config.transform.offset = read_vector<double>(inputs,"offset");
    read_scalar(inputs,"surface",config.surface);
    int thin = 0;
    read_scalar(inputs,"thin",thin,false);
    if (thin != 0 && thin != 1) throw std::invalid_argument("IBM thin must be 0 or 1");
    config.thin = thin != 0;
    read_scalar(inputs,"output",config.output);
    config.prob_lo = read_vector<double>(global,"prob_lo");
    config.prob_hi = read_vector<double>(global,"prob_hi");
    config.moment_center = read_vector<double>(inputs,"moment_center");
    // The center is already in grid units and shares the body's translation.
    for (int d = 0; d < 3; ++d) config.moment_center[d] += config.transform.offset[d];
    config.n_cell = read_vector<int>(global,"n_cell");
    if (inputs.contains("motion_amplitude")) {
        config.motion_amplitude = read_vector<double>(inputs,"motion_amplitude");
    }
    read_scalar(inputs,"motion_period",config.motion_period,has_motion(config.motion_amplitude));
    read_scalar(global,"max_grid_size",config.max_grid_size,false);
    read_scalar(global,"y_stretch",config.y_stretch,false);
    if (!std::isfinite(config.y_stretch) || std::abs(config.y_stretch) >= 1) {
        throw std::invalid_argument("ibm.y_stretch must be finite and strictly between -1 and 1");
    }
    read_scalar(global,"steps",config.steps);
    read_scalar(global,"stationary_increment",config.advance.stationary_increment,false);
    read_scalar(global,"persistent_increment",config.advance.persistent_increment,false);
    int wallfunction = 0;
    read_scalar(global,"wallfunction",wallfunction,false);
    if (wallfunction != 0 && wallfunction != 1) {
        throw std::invalid_argument("ibm.wallfunction requires 0 or 1");
    }
    config.advance.wallfunction = wallfunction != 0;
    read_scalar(global,"roughness_size",config.advance.roughness_size,false);
    int remap = 0;
    read_scalar(global,"mirror_remap",remap,false);
    if (remap != 0 && remap != 1) throw std::invalid_argument("ibm.mirror_remap requires 0 or 1");
    config.advance.mirror_remap = remap != 0;
    int sweep = 0;
    read_scalar(global,"open_sweep",sweep,false);
    if (sweep != 0 && sweep != 1) throw std::invalid_argument("ibm.open_sweep requires 0 or 1");
    if (sweep && !remap) throw std::invalid_argument("ibm.open_sweep requires ibm.mirror_remap=1");
    config.advance.open_sweep = sweep != 0;
    if (config.advance.stationary_increment && config.advance.persistent_increment) {
        throw std::runtime_error("IBM increment modes are mutually exclusive");
    }
    if (config.advance.stationary_increment && has_motion(config.motion_amplitude)) {
        throw std::runtime_error("IBM stationary_increment requires a fixed body");
    }
    read_scalar(global,"dt",config.dt);
    read_scalar(inputs,"reference_area",config.reference_area);
    std::string load_scheme = "triangles";
    read_scalar(global,"load_scheme",load_scheme,false);
    if (load_scheme == "legacy_faces") {
        config.load_scheme = LoadScheme::LegacyFaces;
        if (config.thin) {
            throw std::invalid_argument("legacy_faces cannot differentiate across a thin IBM body");
        }
        if (global.contains("shear_scheme")) {
            throw std::invalid_argument("ibm.shear_scheme is only valid for triangle loads");
        }
    } else if (load_scheme != "triangles") {
        throw std::invalid_argument("ibm.load_scheme requires triangles or legacy_faces");
    }
    std::string shear = "linear_fit";
    read_scalar(global,"shear_scheme",shear,false);
    if (shear == "quadratic") {
        config.shear_scheme = ShearScheme::Quadratic;
    } else if (shear != "linear_fit") {
        throw std::runtime_error("ibm.shear_scheme requires linear_fit or quadratic");
    }
    bool const plot_requested = global.contains("plot_interval") || global.contains("plot_dir");
    if (plot_requested) {
        read_scalar(global,"plot_interval",config.plot_interval);
        read_scalar(global,"plot_dir",config.plot_dir);
        if (config.plot_interval <= 0 || config.plot_dir.empty()) {
            throw std::runtime_error("IBM plots require a positive interval and a new plot directory");
        }
    }
    read_scalar(global,"inlet_velocity",config.advance.inlet_velocity,false);
    read_scalar(global,"viscosity",config.advance.viscosity,false);
    read_scalar(global,"projection_tolerance",config.advance.projection_tolerance,false);
    read_scalar(global,"projection_max_iterations",config.advance.projection_max_iterations,false);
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
    if (fsi || rfsi) {
        if (config.rotor.enabled || has_motion(config.motion_amplitude) || config.advance.stationary_increment) {
            throw std::invalid_argument("FSI requires a moving wall without prescribed motion");
        }
        auto& model = config.coupling.emplace();
        model.center = config.moment_center;
        model.legacy_force_scaling = legacy != 0;
        auto& structure = model.structure;
        read_scalar(inputs,"mu_s",structure.mu_s);
        read_scalar(inputs,"damp",structure.damp);
        read_scalar(inputs,"red_vel",structure.red_vel,fsi != 0);
        read_scalar(global,"str",model.iterations,false);
        read_scalar(global,"str_tol",model.tolerance,false);
        read_scalar(global,"relaxation",model.relaxation,false);
        read_scalar(global,"aitken",model.aitken,false);
        if (fsi) {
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
    std::string projection = "fluid";
    read_scalar(global,"projection_scheme",projection,false);
    if (projection == "legacy_regular") {
        if (config.y_stretch != 0) {
            throw std::invalid_argument("ibm.y_stretch cannot be combined with legacy_regular");
        }
        if (config.load_scheme != LoadScheme::LegacyFaces) {
            throw std::invalid_argument("legacy_regular requires explicit ibm.load_scheme=legacy_faces");
        }
        if (global.contains("bodies") || rfsi || config.rotor.enabled || has_motion(config.motion_amplitude)) {
            throw std::invalid_argument("legacy_regular requires one fixed body or a single translating FSI body");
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
    int les = 0;
    read_scalar(global,"regular_les",les,false);
    if (les != 0 && les != 1) throw std::invalid_argument("ibm.regular_les requires 0 or 1");
    config.advance.regular_les = les != 0;
    if (global.contains("regular_wall")) {
        std::string style;
        read_scalar(global,"regular_wall",style);
        if (style == "integral") config.advance.regular_wall = RegularWallModel::Integral;
        else if (style == "power") config.advance.regular_wall = RegularWallModel::Power;
        else throw std::invalid_argument("ibm.regular_wall requires integral or power");
    }
    if (les && (fsi || rfsi)) throw std::invalid_argument("ibm.regular_les requires a stationary body");
    int symmetry = 0;
    read_scalar(global,"regular_symmetry",symmetry,false);
    if (symmetry != 0 && symmetry != 1) throw std::invalid_argument("ibm.regular_symmetry requires 0 or 1");
    if (symmetry && fsi) throw std::invalid_argument("ibm.regular_symmetry requires a stationary body");
    config.advance.regular_symmetry = symmetry != 0;
    int refresh = 0;
    read_scalar(global,"regular_refresh",refresh,false);
    if (refresh != 0 && refresh != 1) throw std::invalid_argument("ibm.regular_refresh requires 0 or 1");
    config.advance.regular_refresh = refresh != 0;
    if (refresh && fsi) throw std::invalid_argument("ibm.regular_refresh requires a stationary body");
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
    read_scalar(global,"restart",config.restart,false);
    read_scalar(global,"checkpoint",config.checkpoint,false);
    if ((global.contains("checkpoint") && config.checkpoint.empty()) ||
        (global.contains("restart") && config.restart.empty()) ||
        (!config.restart.empty() && config.restart == config.checkpoint)) {
        throw std::invalid_argument("IBM checkpoint and restart require distinct directories");
    }
    if (sweep && (config.y_stretch != 0 || config.rotor.enabled || rfsi || global.contains("bodies"))) {
        throw std::invalid_argument("ibm.open_sweep requires a single translating body on a uniform grid");
    }
    if (config.y_stretch != 0) {
        if (global.contains("bodies") || config.thin || config.rotor.enabled ||
            has_motion(config.motion_amplitude) || config.coupling) {
            throw std::invalid_argument("ibm.y_stretch requires one stationary closed body without thin mode or FSI");
        }
        if (config.advance.wallfunction || config.advance.mirror_remap ||
            config.load_scheme != LoadScheme::Triangles) {
            throw std::invalid_argument("ibm.y_stretch requires triangle loads without a wall profile or mirror remap");
        }
        if (plot_requested || !config.restart.empty() || !config.checkpoint.empty()) {
            throw std::invalid_argument("ibm.y_stretch supports CSV output only, without plots or checkpoint/restart");
        }
    }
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
    read_surface_output(config,global);
    return config;
}

SurfaceSearch load_surface(Config const& config)
{
    std::optional<SurfaceSearch> search;
    std::string error;
    try {
        search.emplace(read_ucd(config.surface,config.transform));
        if (!search->closed() && !config.thin) throw std::runtime_error("IBM body surface must be closed");
        if (!search->closed() && !search->planar_sheet()) {
            throw std::runtime_error("An open thin IBM body must be planar");
        }
        if (config.rotor.enabled) {
            double const radius = config.rotor.radius(search->surface());
            if (!positive(radius)) throw std::runtime_error("IBM rotor requires a positive swept radius");
            // Only the x-axis turbine model normalizes thrust and power by
            // a swept disk perpendicular to the imposed inlet velocity.
            if (config.rotor.axis == 0) {
                double const area = std::acos(-1.0)*radius*radius;
                if (!positive(area) || std::abs(area-config.reference_area) > 1.e-6*area) {
                    throw std::runtime_error("IBM rotor reference_area must equal the swept disk area");
                }
            }
        }
        for (auto const& point : search->surface().points) {
            for (int d = 0; d < 2; ++d) {
                double const amplitude = std::abs(config.motion_amplitude[d]);
                if (point[d]-amplitude <= config.prob_lo[d] ||
                    point[d]+amplitude >= config.prob_hi[d]) {
                    throw std::runtime_error("IBM body motion reaches a nonperiodic boundary");
                }
            }
        }
    } catch (std::exception const& failure) {
        error = failure.what();
    }
    int failed = !error.empty();
    amrex::ParallelDescriptor::ReduceIntMax(failed);
    if (failed) {
        if (error.empty()) error = "IBM surface could not be loaded on another rank";
        throw std::runtime_error(error);
    }
    return std::move(*search);
}

struct Motion {
    Vec position, displacement, velocity;
};

Motion motion_at(Config const& config, double time)
{
    Motion motion{config.moment_center,{},{}};
    if (has_motion(config.motion_amplitude)) {
        double const revolution = std::fmod(time,config.motion_period)/config.motion_period;
        double const phase = 2*std::acos(-1.0)*revolution;
        double const speed = angular_frequency(config)*std::cos(phase);
        for (int d = 0; d < 3; ++d) {
            motion.displacement[d] = config.motion_amplitude[d]*std::sin(phase);
            motion.velocity[d] = config.motion_amplitude[d]*speed;
            motion.position[d] += motion.displacement[d];
        }
    }
    return motion;
}

// The driver owns time, force and structural histories. Grid, surface, fluid
// controls, accepted pose and face fields are covered by Advance::checkpoint.
struct History {
    int step = 0;
    StructureHistory structure;
    BodyLoad load;
};

void put_state(std::ostream& os, StructureState const& s)
{
    for (double q : s.displacement) os << ' ' << q;
    for (double v : s.velocity) os << ' ' << v;
    os << ' ' << s.angle << ' ' << s.omega;
}

std::string signature(Config const& c)
{
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(std::numeric_limits<double>::max_digits10)
       << "ibm-flow-v1 " << c.dt << ' ' << c.reference_area << ' ' << int(c.shear_scheme)
       << ' ' << c.motion_period << ' ' << c.rotor.enabled << ' ' << c.rotor.angle
       << ' ' << c.rotor.omega << ' ' << c.inertia << ' ' << c.damping << ' ' << c.rotor_hold_steps;
    for (double x : c.moment_center) os << ' ' << x;
    for (double x : c.motion_amplitude) os << ' ' << x;
    // Older prescribed rotors always used x. Preserve their signature.
    if (c.rotor.enabled && c.rotor.axis != 0) os << " prescribed-axis-v1 " << c.rotor.axis;
    if (c.load_scheme == LoadScheme::LegacyFaces) os << " legacy-faces-v1";
    if (c.coupling) {
        auto const& m = *c.coupling;
        auto const& s = m.structure;
        os << " fsi " << s.red_vel << ' ' << s.damp << ' ' << s.mu_s << ' ' << s.rotation_axis
           << ' ' << m.iterations << ' ' << m.tolerance << ' ' << m.relaxation << ' ' << m.aitken;
        for (int x : s.dgf) os << ' ' << x;
        for (double x : s.applied_moment) os << ' ' << x;
        put_state(os,c.initial);
        if (m.legacy_force_scaling) os << " legacy-force-v1";
    }
    return os.str();
}

std::string save_history(History const& h)
{
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(std::numeric_limits<double>::max_digits10)
       << (h.load.projected_area ? "history-v2 " : "history-v1 ") << h.step;
    put_state(os,h.structure.accepted);
    put_state(os,h.structure.previous);
    for (auto const& v : {h.structure.previous_moment,h.load.force,h.load.moment}) {
        for (double x : v) os << ' ' << x;
    }
    if (h.load.projected_area) {
        for (double x : *h.load.projected_area) os << ' ' << x;
    }
    return os.str();
}

History restore_history(std::string const& text, Config const& c, BodyMotion const& fluid,
                        Vec const& area)
{
    std::istringstream in(text);
    in.imbue(std::locale::classic());
    std::string version;
    History h;
    in >> version >> h.step;
    for (auto p : {&h.structure.accepted,&h.structure.previous}) {
        for (double& x : p->displacement) in >> x;
        for (double& x : p->velocity) in >> x;
        in >> p->angle >> p->omega;
    }
    for (auto v : {&h.structure.previous_moment,&h.load.force,&h.load.moment}) {
        for (double& x : *v) in >> x;
    }
    bool const legacy = c.coupling && c.coupling->legacy_force_scaling;
    if (legacy) {
        for (double& x : h.load.projected_area.emplace()) in >> x;
    }
    if (!in || version != (legacy ? "history-v2" : "history-v1") || h.step < 0 || h.step >= c.steps ||
        !h.structure.accepted.finite() || !h.structure.previous.finite() ||
        !detail::finite_structure_vector(h.structure.previous_moment) ||
        !detail::finite_structure_vector(h.load.force) || !detail::finite_structure_vector(h.load.moment)) {
        throw std::runtime_error("Invalid IBM history or non-increasing final step");
    }
    in >> std::ws;
    if (!in.eof()) throw std::runtime_error("Trailing IBM history data");
    if (legacy && *h.load.projected_area != area) {
        throw std::runtime_error("Legacy FSI projected area disagrees with checkpoint geometry");
    }
    if (c.rotor.enabled) {
        auto const& saved = fluid.rotor;
        if (!saved.enabled || saved.axis != c.rotor.axis || saved.center != c.rotor.center ||
            (c.inertia == 0 && saved.omega != c.rotor.omega)) {
            throw std::runtime_error("IBM checkpoint shaft disagrees with configured rotor");
        }
    }
    if (c.coupling) {
        auto const& body = h.structure.accepted;
        auto const r = structure_rotor(*c.coupling,body);
        auto const& f = fluid.rotor;
        if (body.displacement != fluid.displacement || body.velocity != fluid.wall_velocity ||
            r.enabled != f.enabled || r.axis != f.axis || r.angle != f.angle ||
            r.omega != f.omega || r.center != f.center) {
            throw std::runtime_error("FSI and fluid checkpoint states disagree");
        }
    }
    return h;
}

class Csv {
public:
    Csv(std::string const& path, Rotor const& rotor, bool fsi, bool legacy, bool thin, LoadScheme method,
        bool regular, bool cn, RegularTranslation translation)
        : m_file(nullptr,std::fclose), m_path(path), m_thin(thin),
          m_faces(method == LoadScheme::LegacyFaces), m_regular(regular), m_cn(cn),
          m_translation(translation)
    {
        int error = 0;
        if (amrex::ParallelDescriptor::IOProcessor()) {
            m_file.reset(std::fopen(path.c_str(),"wx"));
            if (!m_file) error = errno ? errno : EIO;
        }
        check_io(error,"create");
        std::string header = "step,time,position_x,position_y,position_z,velocity_x,velocity_y,velocity_z,"
              "fluid,forced,solid,newly_revealed,newly_covered,fallback_stencils,"
              "projection_iterations,initial_divergence,divergence,wall_flux_error,inlet_flux,outlet_flux,wetted_area,"
              "pressure_force_x,pressure_force_y,pressure_force_z,viscous_force_x,viscous_force_y,viscous_force_z,"
              "pressure_moment_x,pressure_moment_y,pressure_moment_z,viscous_moment_x,viscous_moment_y,viscous_moment_z,"
              "Cd,Cl";
        if (rotor.enabled) {
            header += ",rotor_angle,rotor_omega,torque_";
            header += "xyz"[rotor.axis];
            if (rotor.axis == 0) header += ",aero_power,torque_used,generator_power,tsr,Ct,Cp";
        }
        if (fsi) header += ",fsi_iterations,fsi_residual,fsi_angle,fsi_omega";
        if (legacy) header += ",fsi_area_x,fsi_area_y,fsi_area_z";
        if (thin) header += ",thin_faces,thin_forced";
        if (m_faces) header += ",native_raw_moment_x,native_raw_moment_y,native_raw_moment_z";
        if (m_regular) {
            header += ",regular_projected,regular_rejected_stencils,regular_raw_flux,regular_selected_area,"
                      "regular_corrected_flux,regular_outlet_change,regular_net";
        }
        if (m_cn) header += ",momentum_iterations,momentum_residual";
        if (m_translation != RegularTranslation::Disabled) header += ",regular_native_replay";
        write(header+"\n");
    }

    void append(int step, double time, Motion const& motion, CouplingReport const& report,
                double force_scale, double inlet, double radius, ShaftStep const& shaft,
                StructureState const* body, std::optional<Vec> const& projected_area)
    {
        auto const& state = report.flow;
        auto const& loads = report.loads;
        std::string row;
        if (amrex::ParallelDescriptor::IOProcessor()) {
            std::ostringstream out;
            out.imbue(std::locale::classic());
            out << std::setprecision(std::numeric_limits<double>::max_digits10);
            auto const vector = [&out](Vec const& values) {
                for (double value : values) out << ',' << value;
            };
            out << step << ',' << time;
            vector(motion.position);
            vector(motion.velocity);
            auto const& projection = state.projection;
            out << ',' << state.fluid << ',' << state.forced << ',' << state.solid
                << ',' << state.newly_revealed << ',' << state.newly_covered << ',' << state.fallback_stencils
                << ',' << projection.iterations << ',' << projection.initial_divergence << ',' << projection.divergence
                << ',' << projection.wall_flux_error << ',' << projection.inlet_flux << ',' << projection.outlet_flux
                << ',' << loads.area;
            vector(loads.pressure_force);
            vector(loads.viscous_force);
            vector(loads.pressure_moment);
            vector(loads.viscous_moment);
            double const drag = loads.pressure_force[0]+loads.viscous_force[0];
            double const lift = loads.pressure_force[1]+loads.viscous_force[1];
            out << ',' << drag/force_scale << ',' << lift/force_scale;
            if (shaft.rotor.enabled) {
                double const omega = shaft.rotor.omega;
                int const axis = shaft.rotor.axis;
                double const torque = loads.pressure_moment[axis]+loads.viscous_moment[axis];
                out << ',' << shaft.rotor.angle << ',' << omega << ',' << torque;
                if (axis == 0) {
                    out << ',' << torque*omega << ',' << shaft.torque_used << ',' << shaft.generator_power
                        << ',' << omega*radius/inlet << ',' << drag/force_scale
                        << ',' << torque*omega/(force_scale*inlet);
                }
            }
            if (body) {
                out << ',' << report.iterations << ',' << report.residual
                    << ',' << body->angle << ',' << body->omega;
            }
            if (projected_area) vector(*projected_area);
            if (m_thin) out << ',' << state.thin_faces << ',' << state.thin_forced;
            if (m_faces) {
                for (int d = 0; d < 3; ++d) {
                    out << ',' << -(loads.pressure_moment[d]+loads.viscous_moment[d]);
                }
            }
            if (m_regular) {
                out << ',' << state.regular_projected << ',' << state.regular_rejected_stencils
                    << ',' << state.regular_raw_flux
                    << ',' << state.regular_selected_area << ',' << state.regular_corrected_flux
                    << ',' << state.regular_outlet_change << ',' << state.regular_net;
            }
            if (m_cn) out << ',' << state.momentum_iterations << ',' << state.momentum_residual;
            if (m_translation != RegularTranslation::Disabled) {
                out << ',' << (m_translation == RegularTranslation::NativeReplay);
            }
            out << '\n';
            row = out.str();
        }
        write(row);
    }

    void close()
    {
        int error = 0;
        if (m_file && std::fclose(m_file.release()) != 0) error = errno ? errno : EIO;
        check_io(error,"close");
    }

private:
    void write(std::string const& row)
    {
        int error = 0;
        if (m_file && (std::fputs(row.c_str(),m_file.get()) < 0 || std::fflush(m_file.get()) != 0)) {
            error = errno ? errno : EIO;
        }
        check_io(error,"write");
    }

    void check_io(int error, char const* operation) const
    {
        amrex::ParallelDescriptor::Bcast(&error,1,amrex::ParallelDescriptor::IOProcessorNumber());
        if (error != 0) {
            throw std::runtime_error(std::string("Cannot ")+operation+" IBM CSV "+m_path+": "+std::strerror(error));
        }
    }

    std::unique_ptr<std::FILE,decltype(&std::fclose)> m_file;
    std::string m_path;
    bool m_thin;
    bool m_faces;
    bool m_regular;
    bool m_cn;
    RegularTranslation m_translation;
};

void create_output_directory(std::string const& path, std::string const& kind)
{
    int created = 0;
    if (amrex::ParallelDescriptor::IOProcessor()) {
        std::error_code error;
        created = std::filesystem::create_directory(path,error);
    }
    amrex::ParallelDescriptor::Bcast(&created,1,amrex::ParallelDescriptor::IOProcessorNumber());
    if (!created) throw std::runtime_error("Cannot create new IBM "+kind+" directory "+path);
}

void write_surface_output(Advance& advance, Config const& config, int step, double time)
{
    if (!config.surface_interval || (step%config.surface_interval && step != config.steps)) return;
    std::ostringstream name;
    name << config.surface_dir << "/surface" << std::setfill('0') << std::setw(6) << step
         << (config.surface_format == SurfaceFormat::csv ? "_0.csv" : "_0.dat");
    advance.write_surface(name.str(),step,time,config.surface_format);
}

void write_plot(Config const& config, amrex::Geometry const& geometry, Advance const& state,
                int step, double time, amrex::MultiFab& plot)
{
    using namespace amrex;
    MultiFab::Copy(plot,state.velocity(),0,0,3,0);
    MultiFab::Copy(plot,state.pressure(),0,3,1,0);
    MultiFab::Copy(plot,state.tags(),0,4,1,0);
    auto const h = geometry.CellSizeArray();
    Real const inverse_volume = 1/(h[0]*h[1]*h[2]);
    auto const& flux = state.flux();
    for (MFIter mfi(plot,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const fields = plot.array(mfi);
        auto const x = flux[0].const_array(mfi);
        auto const y = flux[1].const_array(mfi);
        auto const z = flux[2].const_array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            fields(i,j,k,5) = ((x(i+1,j,k)-x(i,j,k)) + (y(i,j+1,k)-y(i,j,k)) +
                               (z(i,j,k+1)-z(i,j,k)))*inverse_volume;
        });
    }
    std::ostringstream filename;
    filename.imbue(std::locale::classic());
    filename << config.plot_dir << "/plt" << std::setfill('0') << std::setw(5) << step;
    WriteSingleLevelPlotfile(filename.str(),plot,{"u","v","w","p","ib_tag","div"},geometry,time,step);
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
    std::vector<Config> result;
    std::set<std::string> ids, paths;
    for (auto const& name : names) {
        if ((names.size() > 1 && name.empty()) || !ids.insert(name).second ||
            name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
                != std::string::npos) {
            throw std::invalid_argument("IBM body names must be distinct identifiers");
        }
        auto c = read_config(name);
        if (!paths.insert(c.output).second) throw std::invalid_argument("IBM bodies require distinct outputs");
        result.push_back(std::move(c));
    }
    auto const unused = amrex::ParmParse::getUnusedInputs("ibm");
    if (!unused.empty()) throw std::runtime_error("Unrecognized IBM input "+unused.front());
    return result;
}

std::string pack(std::vector<std::string> const& parts)
{
    if (parts.size() == 1) return parts.front();
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << "bodies-v1";
    for (auto const& entry : parts) text << ' ' << std::quoted(entry);
    return text.str();
}

std::vector<std::string> unpack(std::string const& text, std::size_t count)
{
    if (count == 1) return {text};
    std::istringstream input(text);
    input.imbue(std::locale::classic());
    std::string version;
    input >> version;
    std::vector<std::string> parts(count);
    for (auto& entry : parts) input >> std::quoted(entry);
    if (!input || version != "bodies-v1") throw std::runtime_error("Invalid IBM body histories");
    input >> std::ws;
    if (!input.eof()) throw std::runtime_error("Trailing IBM body histories");
    return parts;
}

void run()
{
    auto const configs = read_bodies();
    auto const& config = configs.front();
    if (config.advance.regular_translation == RegularTranslation::NativeReplay) {
        amrex::Print() << "WARNING: native_replay is diagnostic only. No moving-wall feedback "
                          "after startup. Use moving_wall for coupled motion.\n";
    }
    auto const count = configs.size();
    std::vector<SurfaceSearch> searches;
    searches.reserve(count);
    std::vector<Body> bodies;
    std::vector<CouplingOptions> models;
    std::vector<Vec> centers;
    std::vector<std::string> signatures;
    std::vector<ShaftStep> shafts;
    std::vector<StructureHistory> history(count);
    std::vector<BodyLoad> loads(count);
    bool need_areas = false;
    CouplingOptions controls;
    for (auto const& c : configs) {
        if (c.coupling) {
            controls = *c.coupling;
            controls.structure = {};
            controls.legacy_force_scaling = false;
            break;
        }
    }
    for (auto const& c : configs) {
        searches.emplace_back(load_surface(c));
        bodies.push_back({c.id,&searches.back(),c.thin});
        models.push_back(c.coupling.value_or(controls));
        models.back().center = c.moment_center;
        need_areas = need_areas || models.back().legacy_force_scaling;
        centers.push_back(c.moment_center);
        signatures.push_back(signature(c));
        shafts.push_back(ShaftStep{c.rotor});
    }
    auto const& n = config.n_cell;
    amrex::Box const domain({0,0,0},{n[0]-1,n[1]-1,n[2]-1});
    auto const& lo = config.prob_lo;
    auto const& hi = config.prob_hi;
    amrex::RealBox const physical(
        {static_cast<amrex::Real>(lo[0]),static_cast<amrex::Real>(lo[1]),static_cast<amrex::Real>(lo[2])},
        {static_cast<amrex::Real>(hi[0]),static_cast<amrex::Real>(hi[1]),static_cast<amrex::Real>(hi[2])});
    amrex::Geometry const geometry(domain,&physical,0,amrex::Array<int,3>{0,0,1}.data());
    amrex::BoxArray boxes(domain);
    boxes.maxSize(config.max_grid_size);
    amrex::DistributionMapping const distribution(boxes);
    std::optional<MetricData> metric;
    std::optional<Advance> flow;
    if (config.y_stretch != 0) {
        AnalyticOrthogonalMappingParameters params;
        params.stretch[1] = config.y_stretch;
        metric.emplace().define(boxes,distribution);
        metric->build(AnalyticOrthogonalCoordinateMapping(params),
                      LogicalGrid::from_cartesian_geometry(geometry),geometry);
        flow.emplace(geometry,*metric,metric->epoch(),searches.front(),config.advance);
    } else {
        flow.emplace(geometry,boxes,distribution,bodies,config.advance);
    }
    auto& advance = *flow;
    std::optional<amrex::MultiFab> plot;
    if (config.plot_interval > 0) {
        create_output_directory(config.plot_dir,"plot");
        plot.emplace(boxes,distribution,6,0);
    }
    int first = 0;
    auto const key = pack(signatures);
    if (!config.restart.empty()) {
        auto const saved = unpack(advance.restart(config.restart,key),count);
        auto const area = need_areas ? advance.body_projected_areas() : std::vector<Vec>{};
        for (std::size_t i = 0; i < count; ++i) {
            auto const& motion = advance.body_motions()[i];
            auto const h = restore_history(saved[i],configs[i],motion,need_areas ? area[i] : Vec{});
            if (i && first != h.step+1) throw std::runtime_error("Mismatched IBM restart steps");
            first = h.step+1;
            history[i] = h.structure;
            loads[i] = h.load;
            if (configs[i].rotor.enabled) shafts[i].rotor = motion.rotor;
        }
    } else {
        for (std::size_t i = 0; i < count; ++i) {
            auto const& initial = configs[i].initial;
            history[i].accepted = initial;
            history[i].previous = initial;
            for (int d = 0; d < 3; ++d) {
                history[i].previous.displacement[d] -= config.dt*initial.velocity[d];
            }
        }
    }
    if (config.surface_interval) {
        if (first && !advance.surface_written(first-1,(first-1)*config.dt)) {
            throw std::runtime_error("IBM surface checkpoint step, time or output mismatch");
        }
        create_output_directory(config.surface_dir,"surface");
    }
    std::vector<Csv> outputs;
    outputs.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        auto const& c = configs[i];
        outputs.emplace_back(c.output,c.rotor,c.coupling.has_value(),
                             models[i].legacy_force_scaling,c.thin,c.load_scheme,c.advance.legacy_regular,
                             c.advance.legacy_cn,c.advance.regular_translation);
    }
    double const inlet = config.advance.inlet_velocity;
    std::vector<BodyMotion> prescribed(count);
    for (int step = first; ; ++step) {
        double const time = step*config.dt;
        for (std::size_t i = 0; i < count; ++i) {
            auto const& c = configs[i];
            if (c.coupling) {
                if (step == 0) prescribed[i] = {c.initial.displacement,c.initial.velocity,
                                                structure_rotor(models[i],c.initial)};
                continue;
            }
            if (step > 0 && c.rotor.enabled) {
                std::optional<double> torque;
                if (c.inertia > 0 && step-1 >= c.rotor_hold_steps) torque = loads[i].moment[c.rotor.axis];
                shafts[i] = advance_shaft(shafts[i].rotor,c.dt,c.inertia,c.damping,torque);
            }
            auto const motion = motion_at(c,time);
            prescribed[i] = {motion.displacement,motion.velocity,shafts[i].rotor};
        }
        MultiCouplingReport report;
        if (step == 0) {
            report.flow = advance.initialize_bodies(config.dt,prescribed);
            report.loads = advance.body_loads(centers,config.shear_scheme,config.load_scheme);
            auto const area = need_areas ? advance.body_projected_areas() : std::vector<Vec>{};
            for (std::size_t i = 0; i < count; ++i) {
                loads[i] = BodyLoad::total(report.loads[i]);
                if (models[i].legacy_force_scaling) loads[i].projected_area = area[i];
            }
        } else {
            report = couple_bodies(advance,config.shear_scheme,models,prescribed,config.dt,history,
                                   loads,config.load_scheme);
        }
        for (std::size_t i = 0; i < count; ++i) {
            auto const& c = configs[i];
            auto const& state = advance.body_motions()[i];
            Motion motion{c.moment_center,state.displacement,state.wall_velocity};
            for (int d = 0; d < 3; ++d) motion.position[d] += state.displacement[d];
            CouplingReport const one{report.flow,report.loads[i],report.iterations,report.residual};
            double const scale = 0.5*c.reference_area*inlet*inlet;
            double const radius = std::sqrt(c.reference_area/std::acos(-1.0));
            outputs[i].append(step,time,motion,one,scale,inlet,radius,shafts[i],
                              c.coupling ? &history[i].accepted : nullptr,loads[i].projected_area);
        }
        write_surface_output(advance,config,step,time);
        if (plot && (step%config.plot_interval == 0 || step == config.steps)) {
            write_plot(config,geometry,advance,step,time,*plot);
        }
        if (step == config.steps) break;
    }
    for (auto& output : outputs) output.close();
    if (!config.checkpoint.empty()) {
        std::vector<std::string> saved;
        for (std::size_t i = 0; i < count; ++i) {
            saved.push_back(save_history({config.steps,history[i],loads[i]}));
        }
        advance.checkpoint(config.checkpoint,key,pack(saved));
    }
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        run();
    } catch (std::exception const& error) {
        amrex::Print() << "IBM flow: " << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
