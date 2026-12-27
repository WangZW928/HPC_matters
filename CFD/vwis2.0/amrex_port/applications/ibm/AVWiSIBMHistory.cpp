#include "AVWiSIBMApp.H"

#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace avwis::ibm::app {

static void put_state(std::ostream& os, StructureState const& s)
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
    if (c.kinematics == RotorKinematics::VWiS) os << " vwis-prescribed-v1 " << c.rotor_step_offset;
    if (c.kinematics == RotorKinematics::Indexed) os << " indexed-prescribed-v1 " << c.rotor_step_offset;
    if (c.shaft_reaction) os << " reaction-shaft-v1";
    if (c.shaft_trapezoidal) os << " trapezoidal-shaft-v1";
    if (c.shaft_iterations > 1) {
        os << " coupled-shaft-v1 " << c.shaft_iterations << ' ' << c.shaft_tolerance
           << ' ' << c.shaft_relaxation;
        if (c.shaft_aitken) os << " shaft-aitken-v1";
    }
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
        if (m.reaction_force) os << " reaction-force-v1";
        // The checked default preserves the existing small-step contract.
        if (m.structure_solve == StructureSolve::Direct) os << " direct-bdf2-v1";
        if (c.viscous_start) os << " viscous-start-v1";
    }
    if (c.shaft_applied_torque != 0) os << " applied-shaft-torque-v1 " << c.shaft_applied_torque;
    // The accepted surface load seeds the next structural or shaft step.
    if (c.advance.load_offset != default_load_offset) {
        os << " load-offset-v1 " << c.advance.load_offset;
    }
    return os.str();
}

std::string save_history(History const& h)
{
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(std::numeric_limits<double>::max_digits10)
       << (h.shaft_reaction_torque ? "history-v3 " :
           h.load.projected_area ? "history-v2 " : "history-v1 ") << h.step;
    put_state(os,h.structure.accepted);
    put_state(os,h.structure.previous);
    for (auto const& v : {h.structure.previous_moment,h.load.force,h.load.moment}) {
        for (double x : v) os << ' ' << x;
    }
    if (h.load.projected_area) {
        for (double x : *h.load.projected_area) os << ' ' << x;
    }
    if (h.shaft_reaction_torque) os << ' ' << *h.shaft_reaction_torque;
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
    if (c.shaft_reaction) in >> h.shaft_reaction_torque.emplace();
    char const* const expected = c.shaft_reaction ? "history-v3" : legacy ? "history-v2" : "history-v1";
    if (!in || version != expected || h.step < 0 || h.step >= c.steps ||
        (h.shaft_reaction_torque && (!std::isfinite(*h.shaft_reaction_torque) ||
                                     (h.step == 0 && *h.shaft_reaction_torque != 0))) ||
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
        auto const expected_rotor = c.step_angle() ? c.prescribed_wall(h.step) : c.rotor;
        if (!saved.enabled || saved.axis != expected_rotor.axis || saved.center != expected_rotor.center ||
            (c.inertia == 0 && saved.omega != expected_rotor.omega) ||
            (c.step_angle() && saved.angle != expected_rotor.angle)) {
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

} // namespace avwis::ibm::app
