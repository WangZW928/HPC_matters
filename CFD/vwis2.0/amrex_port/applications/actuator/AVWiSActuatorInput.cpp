#include "AVWiSActuatorApp.H"
#include "AVWiSOutputPaths.H"

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace avwis::actuator::app {
namespace {

template <typename T>
void scalar(amrex::ParmParse const& pp, char const* name, T& value)
{
    if (!pp.contains(name)) return;
    if (pp.countval(name) != 1) {
        throw std::invalid_argument("Expected one value for "+pp.prefixedName(name));
    }
    pp.get(name,value);
}

template <typename T>
void triple(amrex::ParmParse const& pp, char const* name, std::array<T,3>& value)
{
    if (!pp.contains(name)) return;
    if (pp.countval(name) != 3) {
        throw std::invalid_argument("Expected three values for "+pp.prefixedName(name));
    }
    std::vector<T> items;
    pp.getarr(name,items);
    std::copy(items.begin(),items.end(),value.begin());
}

struct AirfoilRow {
    int id;
    Polar data;
};

struct TipRow {
    double radius, tsr, pitch_deg;
    int blades;
    double axial, tangential;
};

template <typename Row>
bool read_columns(std::istream& in, Row& row)
{
    double a, b, c;
    if (!(in >> a >> b >> c)) return false;
    row = {a,b,c};
    return true;
}

bool read_columns(std::istream& in, Element& row)
{
    return bool(in >> row.radius >> row.width >> row.chord >> row.twist_deg >> row.foil);
}

bool read_columns(std::istream& in, AirfoilRow& row)
{
    return bool(in >> row.id) && read_columns(in,row.data);
}

bool read_columns(std::istream& in, TipRow& row)
{
    return bool(in >> row.radius >> row.tsr >> row.pitch_deg >> row.blades
                   >> row.axial >> row.tangential);
}

// Read tables once. Every rank must construct exactly the same source points.
template <typename Row>
void read_table(std::string const& path, std::vector<Row>& rows)
{
    using namespace amrex::ParallelDescriptor;
    if (path.empty()) return;
    std::string text;
    int size = -1;
    if (IOProcessor()) {
        std::ifstream file(path);
        std::ostringstream content;
        if (file && (content << file.rdbuf()) && !file.bad()) {
            text = content.str();
            if (text.size() <= std::numeric_limits<int>::max()) size = static_cast<int>(text.size());
        }
    }
    Bcast(&size,1,IOProcessorNumber());
    if (size <= 0) throw std::invalid_argument("Cannot read actuator table "+path);
    text.resize(size);
    Bcast(text.data(),size,IOProcessorNumber());
    std::istringstream input(text);
    std::string line;
    int number = 0;
    while (std::getline(input,line)) {
        ++number;
        std::istringstream fields(line.substr(0,line.find('#')));
        fields >> std::ws;
        if (fields.eof()) continue;
        Row row{};
        std::string excess;
        if (!read_columns(fields,row) || fields >> excess) {
            throw std::invalid_argument("Invalid actuator table "+path+" at line "+std::to_string(number));
        }
        rows.push_back(row);
    }
    if (rows.empty()) throw std::invalid_argument("Empty actuator table "+path);
}

void read_elements(amrex::ParmParse const& pp, Parameters& p)
{
    std::string elements, airfoils;
    scalar(pp,"elements",elements);
    scalar(pp,"airfoils",airfoils);
    if (elements.empty() || airfoils.empty()) {
        throw std::invalid_argument("Supply both actuator.elements and actuator.airfoils");
    }
    read_table(elements,p.elements);
    std::vector<AirfoilRow> rows;
    read_table(airfoils,rows);
    for (auto const& row : rows) {
        if (row.id < 1 || static_cast<std::size_t>(row.id) > p.airfoils.size()+1) {
            throw std::invalid_argument("Airfoil tables require consecutive IDs starting from one");
        }
        if (static_cast<std::size_t>(row.id) == p.airfoils.size()+1) p.airfoils.emplace_back();
        if (static_cast<std::size_t>(row.id) != p.airfoils.size()) {
            throw std::invalid_argument("Group the airfoil rows by increasing ID");
        }
        p.airfoils.back().push_back(row.data);
    }
}

// A BEM velocity-ratio table describes one prescribed operating point.
// A freely rotating shaft would require a new table as its speed changes.
void read_tip_ratios(amrex::ParmParse const& pp, Config& c)
{
    if (!pp.contains("tip_ratios")) return;
    std::string path;
    scalar(pp,"tip_ratios",path);
    auto& p = c.model;
    if (path.empty() || p.elements.empty() || c.inertia != 0) {
        throw std::invalid_argument("actuator.tip_ratios requires fixed speed and tabulated elements");
    }
    std::vector<TipRow> rows;
    read_table(path,rows);
    auto const matches = [](double x, double y) {
        return std::isfinite(x) && std::isfinite(y) && std::abs(x-y) <= 1.e-10*std::max(1.,std::abs(y));
    };
    double const tsr = c.rotor.omega*p.radius/c.flow.inlet_velocity;
    if (rows.size() != p.elements.size()) {
        throw std::invalid_argument("Expected one tip correction per element");
    }
    for (std::size_t i = 0; i < rows.size(); ++i) {
        auto const& row = rows[i];
        auto& e = p.elements[i];
        if (!matches(row.radius,e.radius) || !matches(row.tsr,tsr) ||
            !matches(row.pitch_deg,p.pitch_deg) || row.blades != p.blades) {
            throw std::invalid_argument("Incompatible tip correction radius, TSR, pitch or blade count");
        }
        e.axial_ratio = row.axial;
        e.tangential_ratio = row.tangential;
    }
}

void check_paths(Config const& c)
{
    using namespace amrex::ParallelDescriptor;
    int ok = 1;
    if (IOProcessor()) {
        try {
            std::vector<std::filesystem::path> paths;
            if (!c.restart.empty()) paths.push_back(resolved_path(c.restart));
            for (auto const& file : {c.output,c.checkpoint,c.plot_dir}) {
                if (file.empty()) continue;
                auto const path = resolved_path(file);
                if (std::filesystem::exists(std::filesystem::symlink_status(file)) ||
                    !std::filesystem::is_directory(path.parent_path())) ok = 0;
                for (auto const& other : paths) if (paths_overlap(path,other)) ok = 0;
                paths.push_back(path);
            }
        } catch (std::exception const&) {
            ok = 0;
        }
    }
    Bcast(&ok,1,IOProcessorNumber());
    if (!ok) throw std::invalid_argument("Actuator outputs need new, distinct paths with existing parents");
}

void check_grid(Config& c)
{
    auto const& p = c.model;
    double const chord = max_chord(p);
    if (!std::isfinite(c.kernel_width) || c.kernel_width < 0) {
        throw std::invalid_argument("actuator.kernel_width must be finite and nonnegative");
    }
    c.sweep_radius = p.model == Model::Surface ? std::hypot(p.radius,0.5*chord) : p.radius;
    double courant = 0;
    for (int d = 0; d < 3; ++d) {
        double const length = c.hi[d]-c.lo[d];
        if (c.cells[d] < 4 || !std::isfinite(length) || length <= 0) {
            throw std::invalid_argument("Invalid actuator grid");
        }
        double const h = length/c.cells[d];
        double const r = d == 0 ? (p.model == Model::Surface ? 0.5*chord : 0) : c.sweep_radius;
        double const width = c.kernel_width == 0 ? h : c.kernel_width;
        if (width < h) throw std::invalid_argument("actuator.kernel_width below the grid spacing");
        if (p.center[d]-r < c.lo[d]+2*width || p.center[d]+r > c.hi[d]-2*width) {
            throw std::invalid_argument("Actuator sweep requires a margin of two kernel widths");
        }
        if (d == 0) courant += c.flow.inlet_velocity*c.dt/h;
        courant += 2*c.flow.viscosity*c.dt/(h*h);
    }
    if (!std::isfinite(courant) || courant > 1) {
        throw std::invalid_argument("Reduce actuator.dt for inlet speed and viscosity");
    }
    check_travel(c,c.rotor.omega);
}

} // namespace

void check_travel(Config const& c, double omega)
{
    if (c.model.model == Model::Disk) return;
    double const h = std::min((c.hi[1]-c.lo[1])/c.cells[1],(c.hi[2]-c.lo[2])/c.cells[2]);
    if (c.sweep_radius*std::abs(omega)*c.dt > h) {
        throw std::invalid_argument("Actuator tip travel exceeds one transverse cell per step");
    }
}

Config read_config()
{
    amrex::ParmParse const pp("actuator");
    Config c;
    auto& p = c.model;
    std::string name;
    scalar(pp,"model",name);
    if (name == "line") p.model = Model::Line;
    else if (name == "surface") p.model = Model::Surface;
    else if (name == "disk") p.model = Model::Disk;
    else throw std::invalid_argument("actuator.model must be line, surface or disk");
    triple(pp,"center",p.center);
    scalar(pp,"radius",p.radius);
    scalar(pp,"hub_radius",p.hub_radius);
    bool const table = pp.contains("elements") || pp.contains("airfoils");
    if (table) read_elements(pp,p);
    else scalar(pp,"radial",p.radial);
    if (p.model == Model::Disk) scalar(pp,"azimuthal",p.azimuthal);
    if (p.model == Model::Disk && !table) {
        std::string curve;
        scalar(pp,"disk_curve",curve);
        if (curve.empty()) {
            scalar(pp,"disk_ct",p.disk_ct);
            scalar(pp,"disk_cq",p.disk_cq);
        } else {
            read_table(curve,p.disk_curve);
        }
    } else {
        scalar(pp,"blades",p.blades);
        scalar(pp,"pitch_deg",p.pitch_deg);
        if (p.model == Model::Surface) {
            scalar(pp,"chordwise",p.chordwise);
            if (p.chordwise < 2) throw std::invalid_argument("Surface requires actuator.chordwise >= 2");
        }
        if (!table) {
            std::string sections, polar;
            scalar(pp,"sections",sections);
            scalar(pp,"polar",polar);
            if (sections.empty()) scalar(pp,"chord",p.chord);
            read_table(sections,p.sections);
            read_table(polar,p.polar);
        }
    }
    triple(pp,"n_cell",c.cells);
    triple(pp,"prob_lo",c.lo);
    triple(pp,"prob_hi",c.hi);
    scalar(pp,"max_grid_size",c.max_grid_size);
    scalar(pp,"steps",c.steps);
    scalar(pp,"dt",c.dt);
    scalar(pp,"inlet_velocity",c.flow.inlet_velocity);
    scalar(pp,"viscosity",c.flow.viscosity);
    scalar(pp,"projection_tolerance",c.flow.projection_tolerance);
    scalar(pp,"projection_max_iterations",c.flow.projection_max_iterations);
    c.flow.persistent_increment = true;
    c.rotor = {true,p.center,0,3,0};
    scalar(pp,"angle",c.rotor.angle);
    scalar(pp,"omega",c.rotor.omega);
    c.rotor.validate();
    scalar(pp,"inertia",c.inertia);
    scalar(pp,"generator_damping",c.generator_damping);
    scalar(pp,"applied_torque",c.applied_torque);
    scalar(pp,"hold_steps",c.hold_steps);
    scalar(pp,"scale",c.scale);
    scalar(pp,"kernel_width",c.kernel_width);
    std::string coupling = "explicit";
    scalar(pp,"coupling",coupling);
    if (coupling == "predict_correct") c.correct_loads = true;
    else if (coupling != "explicit") {
        throw std::invalid_argument("actuator.coupling must be explicit or predict_correct");
    }
    scalar(pp,"plot_interval",c.plot_interval);
    scalar(pp,"plot_dir",c.plot_dir);
    scalar(pp,"output",c.output);
    scalar(pp,"checkpoint",c.checkpoint);
    scalar(pp,"restart",c.restart);
    if (c.steps < 0 || c.steps == std::numeric_limits<int>::max() ||
        c.max_grid_size < 4 || !std::isfinite(c.dt) || c.dt <= 0 || !std::isfinite(c.dt*c.steps) ||
        !std::isfinite(c.flow.inlet_velocity) || c.flow.inlet_velocity <= 0 ||
        !std::isfinite(c.scale) || c.scale < 0 || !std::isfinite(c.inertia) || c.inertia < 0 ||
        !std::isfinite(c.generator_damping) || c.generator_damping < 0 ||
        !std::isfinite(c.applied_torque) || c.hold_steps < 0 ||
        (c.inertia == 0 && (c.generator_damping != 0 || c.applied_torque != 0 || c.hold_steps))) {
        throw std::invalid_argument("Invalid actuator step, grid, load or shaft controls");
    }
    if (c.output.empty() || c.plot_interval < 0 || (c.plot_interval > 0) != !c.plot_dir.empty()) {
        throw std::invalid_argument("Supply actuator.output and pair plot_dir with a positive plot_interval");
    }
    read_tip_ratios(pp,c);
    validate(p);
    for (auto const& prefix : {"actuator","ibm"}) {
        auto const unused = amrex::ParmParse::getUnusedInputs(prefix);
        if (!unused.empty()) throw std::invalid_argument("Unexpected input "+unused.front());
    }
    check_grid(c);
    check_paths(c);
    return c;
}

std::string signature(Config const& c)
{
    // Advance covers the grid and fluid controls. Include the resolved data,
    // so modifying a table in place cannot silently change a resumed model.
    auto const& p = c.model;
    std::ostringstream key;
    key << std::setprecision(std::numeric_limits<double>::max_digits10)
        << "actuator-v1 " << static_cast<int>(p.model) << ' ' << p.radius << ' ' << p.hub_radius
        << ' ' << p.blades << ' ' << p.radial << ' ' << p.chordwise << ' ' << p.azimuthal
        << ' ' << p.chord << ' ' << p.pitch_deg << ' ' << p.disk_ct << ' ' << p.disk_cq;
    for (double x : p.center) key << ' ' << x;
    key << ' ' << c.rotor.angle << ' ' << c.rotor.omega << ' ' << c.dt << ' ' << c.scale
        << ' ' << c.inertia << ' ' << c.generator_damping << ' ' << c.applied_torque
        << ' ' << c.hold_steps << ' ' << p.sections.size();
    for (auto s : p.sections) key << ' ' << s.radius << ' ' << s.chord << ' ' << s.twist_deg;
    key << ' ' << p.polar.size();
    for (auto s : p.polar) key << ' ' << s.alpha_deg << ' ' << s.cl << ' ' << s.cd;
    key << ' ' << p.disk_curve.size();
    for (auto s : p.disk_curve) key << ' ' << s.tsr << ' ' << s.ct << ' ' << s.cq;
    // Leave the v1 key byte-for-byte identical for existing checkpoints.
    if (c.kernel_width != 0) key << " width " << c.kernel_width;
    if (c.correct_loads) key << " predict-correct-v1";
    if (!p.elements.empty()) {
        key << " elements-v1 " << p.elements.size();
        for (auto const& e : p.elements) {
            key << ' ' << e.radius << ' ' << e.width << ' ' << e.chord
                << ' ' << e.twist_deg << ' ' << e.foil << ' ' << e.axial_ratio << ' ' << e.tangential_ratio;
        }
        key << ' ' << p.airfoils.size();
        for (auto const& foil : p.airfoils) {
            key << ' ' << foil.size();
            for (auto const& s : foil) key << ' ' << s.alpha_deg << ' ' << s.cl << ' ' << s.cd;
        }
    }
    return key.str();
}

} // namespace avwis::actuator::app
