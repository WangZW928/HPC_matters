#include "AVWiSActuatorModel.H"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace avwis::actuator {
namespace {

constexpr double pi = 3.14159265358979323846;

bool finite(Vec const& v)
{
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

std::size_t point_count(Parameters const& p)
{
    auto const count = static_cast<std::size_t>(radial_count(p));
    // Three scalar components per point in the MPI velocity reduction.
    auto const limit = static_cast<std::size_t>(std::numeric_limits<int>::max()/3);
    int const circumferential = p.model == Model::Disk ? p.azimuthal : p.blades;
    int const chordwise = p.model == Model::Surface ? p.chordwise : 1;
    if (count > limit/static_cast<std::size_t>(circumferential)/static_cast<std::size_t>(chordwise)) {
        throw std::invalid_argument("Actuator quadrature size exceeds the velocity reduction limit");
    }
    return count*static_cast<std::size_t>(circumferential)*static_cast<std::size_t>(chordwise);
}

template <typename T, typename GetKey>
auto upper_sample(std::vector<T> const& table, double key, GetKey get_key)
{
    // Keep both interpolation endpoints available at the table boundaries.
    return std::upper_bound(table.begin()+1,table.end()-1,key,
                            [&](double x, T const& row) { return x < get_key(row); });
}

Element blade_element(Parameters const& p, double radius, double width)
{
    if (p.sections.empty()) return {radius,width,p.chord,0.0,0};

    auto const upper = upper_sample(p.sections,radius,[](Section const& s) { return s.radius; });
    auto const& lo = upper[-1];
    auto const& hi = *upper;
    double const weight = (radius-lo.radius)/(hi.radius-lo.radius);
    return {radius,width,(1.0-weight)*lo.chord+weight*hi.chord,
            (1.0-weight)*lo.twist_deg+weight*hi.twist_deg,0};
}

Polar coefficients(std::vector<Polar> const& table, double alpha_deg)
{
    if (table.empty()) {
        // Synthetic full-angle polar for cases without measured airfoil data.
        double const alpha = alpha_deg*(pi/180.0);
        double const s = std::sin(alpha);
        return {alpha_deg,pi*std::sin(2.0*alpha),0.01+1.5*s*s};
    }

    auto const upper = upper_sample(table,alpha_deg,[](Polar const& row) { return row.alpha_deg; });
    auto const& lo = upper[-1];
    auto const& hi = *upper;
    double const weight = (alpha_deg-lo.alpha_deg)/(hi.alpha_deg-lo.alpha_deg);
    return {alpha_deg,(1.0-weight)*lo.cl+weight*hi.cl,(1.0-weight)*lo.cd+weight*hi.cd};
}

void validate_polar(std::vector<Polar> const& table)
{
    double previous_alpha = -std::numeric_limits<double>::infinity();
    for (auto const& row : table) {
        if (!std::isfinite(row.alpha_deg) || row.alpha_deg <= previous_alpha ||
            (std::isfinite(previous_alpha) && !std::isfinite(row.alpha_deg-previous_alpha)) ||
            !std::isfinite(row.cl) || !std::isfinite(row.cd) || row.cd < 0.0) {
            throw std::invalid_argument(
                "Actuator polar needs strictly increasing angles, finite lift and nonnegative drag");
        }
        previous_alpha = row.alpha_deg;
    }
    if (table.empty() || table.front().alpha_deg > -180.0 || table.back().alpha_deg < 180.0) {
        throw std::invalid_argument("Actuator polar must cover angles from -180 to 180 degrees");
    }
}

void validate_elements(Parameters const& p)
{
    if (!p.sections.empty() || !p.polar.empty() || !p.disk_curve.empty()) {
        throw std::invalid_argument("Actuator blade elements cannot use sections, polar or a disk coefficient table");
    }
    if (p.model != Model::Line && p.model != Model::Surface && p.model != Model::Disk) {
        throw std::invalid_argument("Unknown actuator model");
    }
    if (p.blades < 1 || !std::isfinite(p.pitch_deg) ||
        (p.model == Model::Disk && p.azimuthal < 1) ||
        (p.model == Model::Surface && p.chordwise < 1)) {
        throw std::invalid_argument("Actuator blade needs finite pitch and positive quadrature sizes");
    }
    point_count(p);
    auto const foil_count = p.airfoils.size();
    // Check neighboring edges to the precision of the supplied radial geometry.
    auto const tolerance = 1.0e-8*p.radius;
    double previous_radius = p.hub_radius;
    double previous_edge = p.hub_radius;
    for (auto const& row : p.elements) {
        if (!std::isfinite(row.radius) || row.radius <= previous_radius || row.radius >= p.radius ||
            !std::isfinite(row.width) || !(row.width > 0.0) ||
            !std::isfinite(row.chord) || !(row.chord > 0.0) || !std::isfinite(row.twist_deg)) {
            throw std::invalid_argument(
                "Actuator blade elements need increasing interior radii, positive width and chord and finite twist");
        }
        if (row.foil < 1 || static_cast<std::size_t>(row.foil) > foil_count) {
            throw std::invalid_argument("Actuator blade element airfoil index is out of range");
        }
        if (!std::isfinite(row.axial_ratio) || row.axial_ratio <= 0.0 ||
            !std::isfinite(row.tangential_ratio) || row.tangential_ratio <= 0.0) {
            throw std::invalid_argument("Actuator blade element velocity ratios must be positive and finite");
        }

        double const inner_edge = row.radius-0.5*row.width;
        double const outer_edge = row.radius+0.5*row.width;
        if (!(inner_edge < row.radius && row.radius < outer_edge) ||
            !std::isfinite(outer_edge) || outer_edge <= previous_edge ||
            std::abs(inner_edge-previous_edge) > tolerance) {
            throw std::invalid_argument("Actuator blade elements must be contiguous from hub to tip");
        }
        previous_radius = row.radius;
        previous_edge = outer_edge;
    }
    if (std::abs(previous_edge-p.radius) > tolerance) {
        throw std::invalid_argument("Actuator blade elements must extend to the tip");
    }
    for (auto const& table : p.airfoils) validate_polar(table);
}

DiskPoint disk_coefficients(Parameters const& p, double omega, double axial)
{
    auto const& curve = p.disk_curve;
    if (curve.empty()) return {0.0,p.disk_ct,p.disk_cq};

    double tsr = 0.0;
    if (omega != 0.0) {
        // Keep the intermediate tip speed in range before dividing by the disk speed.
        int omega_exp, radius_exp, axial_exp, scale_exp;
        double const omega_fraction = std::frexp(omega,&omega_exp);
        double const radius_fraction = std::frexp(p.radius,&radius_exp);
        double const axial_fraction = std::frexp(std::abs(axial),&axial_exp);
        double const fraction = std::frexp(omega_fraction*radius_fraction/axial_fraction,&scale_exp);
        int const exponent = omega_exp+radius_exp-axial_exp+scale_exp;
        tsr = exponent > std::numeric_limits<double>::max_exponent
            ? std::copysign(std::numeric_limits<double>::infinity(),fraction)
            : std::scalbn(fraction,exponent);
    }
    if (tsr <= curve.front().tsr) return curve.front();
    if (tsr >= curve.back().tsr) return curve.back();

    auto const upper = upper_sample(curve,tsr,[](DiskPoint const& row) { return row.tsr; });
    auto const& lo = upper[-1];
    auto const& hi = *upper;
    // Scaling very wide intervals keeps their difference representable.
    double const half_max = 0.5*std::numeric_limits<double>::max();
    double const scale = lo.tsr < -half_max || hi.tsr > half_max ? 0.5 : 1.0;
    double const weight = (scale*tsr-scale*lo.tsr)/(scale*hi.tsr-scale*lo.tsr);
    return {tsr,(1.0-weight)*lo.ct+weight*hi.ct,(1.0-weight)*lo.cq+weight*hi.cq};
}

double disk_area(Parameters const& p)
{
    return pi*(p.radius-p.hub_radius)*p.radius*(1.0+p.hub_radius/p.radius);
}

template <typename Visit>
void for_disk_points(Parameters const& p, Visit visit)
{
    double const hub = p.hub_radius/p.radius;
    double const span_squared = ((p.radius-p.hub_radius)/p.radius)*(1.0+hub);
    for (int sector = 0; sector < p.azimuthal; ++sector) {
        double const azimuth = 2.0*pi*(sector+0.5)/p.azimuthal;
        double const cy = std::cos(azimuth);
        double const sz = std::sin(azimuth);
        for (int ring = 0; ring < p.radial; ++ring) {
            // Uniform spacing in r^2 gives every sector the same physical area.
            double const r = std::sqrt(hub*hub+((ring+0.5)/p.radial)*span_squared);
            visit(r,cy,sz);
        }
    }
}

template <typename Visit>
void for_blade_elements(Parameters const& p, double angle, Visit visit)
{
    bool const disk = p.model == Model::Disk;
    double const phase = disk ? 0.0 : std::remainder(angle,2.0*pi);
    double const dr = p.elements.empty() ? (p.radius-p.hub_radius)/p.radial : 0.0;
    int const directions = disk ? p.azimuthal : p.blades;
    for (int direction = 0; direction < directions; ++direction) {
        double const azimuth = disk ? 2.0*pi*(direction+0.5)/p.azimuthal
                                    : phase+2.0*pi*direction/p.blades;
        double const cy = std::cos(azimuth);
        double const sz = std::sin(azimuth);
        auto const visit_element = [&](Element const& element) {
            double const beta_deg = std::remainder(p.pitch_deg,360.0)
                                  + std::remainder(element.twist_deg,360.0);
            visit(element,beta_deg,cy,sz);
        };
        if (p.elements.empty()) {
            for (int strip = 0; strip < p.radial; ++strip) {
                visit_element(blade_element(p,p.hub_radius+(strip+0.5)*dr,dr));
            }
        } else {
            for (auto const& strip : p.elements) {
                if (p.subdivisions == 1) {
                    visit_element(strip);
                    continue;
                }
                Element sample = strip;
                sample.width = strip.width/p.subdivisions;
                for (int j = 0; j < p.subdivisions; ++j) {
                    sample.radius = strip.radius+(j+0.5-0.5*p.subdivisions)*sample.width;
                    visit_element(sample);
                }
            }
        }
    }
}

void append_point(std::vector<Vec>& out, Vec const& position)
{
    if (!finite(position)) {
        throw std::invalid_argument("Actuator sample position exceeds the finite range");
    }
    out.push_back(position);
}

void add_force(Loading& result, Vec const& force, Vec const& velocity)
{
    for (int d = 0; d < 3; ++d) {
        result.rotor_force[d] -= force[d];
        result.fluid_power += force[d]*velocity[d];
    }
    result.fluid_forces.push_back(force);
}

} // namespace

int radial_count(Parameters const& p)
{
    if (p.elements.empty()) {
        if (p.subdivisions != 1) throw std::invalid_argument("Subdivisions require tabulated blade elements");
        return p.radial;
    }
    if (p.subdivisions < 1 ||
        p.elements.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()/p.subdivisions)) {
        throw std::invalid_argument("Actuator blade element count exceeds the radial count limit");
    }
    return static_cast<int>(p.elements.size())*p.subdivisions;
}

double max_chord(Parameters const& p)
{
    double chord = 0.0;
    if (!p.elements.empty()) {
        for (auto const& element : p.elements) chord = std::max(chord,element.chord);
    } else if (!p.sections.empty()) {
        for (auto const& section : p.sections) chord = std::max(chord,section.chord);
    } else {
        chord = p.chord;
    }
    return chord;
}

void validate(Parameters const& p)
{
    if (!finite(p.center) || !std::isfinite(p.hub_radius) || !std::isfinite(p.radius) ||
        p.hub_radius < 0.0 || !(p.radius > p.hub_radius) || (p.elements.empty() && p.radial < 1)) {
        throw std::invalid_argument("Actuator needs a finite center and positive rotor span and radial count");
    }

    if (!p.elements.empty()) {
        validate_elements(p);
        return;
    }
    if (!p.airfoils.empty()) {
        throw std::invalid_argument("Actuator airfoils require a blade element table");
    }

    switch (p.model) {
    case Model::Disk: {
        double const area = disk_area(p);
        if (p.azimuthal < 1 || !std::isfinite(p.disk_ct) || p.disk_ct < 0.0 ||
            !std::isfinite(p.disk_cq) || !std::isfinite(area) || !(area > 0.0)) {
            throw std::invalid_argument("Actuator disk needs finite coefficients, positive area and azimuthal count");
        }
        if (!p.disk_curve.empty() && p.disk_curve.size() < 2) {
            throw std::invalid_argument("Actuator disk coefficient table needs at least two rows");
        }
        double previous_tsr = -std::numeric_limits<double>::infinity();
        for (auto const& row : p.disk_curve) {
            if (!std::isfinite(row.tsr) || row.tsr <= previous_tsr ||
                !std::isfinite(row.ct) || row.ct < 0.0 || !std::isfinite(row.cq)) {
                throw std::invalid_argument(
                    "Actuator disk coefficient table needs increasing finite TSR, nonnegative Ct and finite Cq");
            }
            previous_tsr = row.tsr;
        }
        break;
    }
    case Model::Line:
    case Model::Surface: {
        if (!p.disk_curve.empty()) {
            throw std::invalid_argument("The actuator disk coefficient table is only valid for the disk model");
        }
        if (p.blades < 1 || (p.model == Model::Surface && p.chordwise < 1) ||
            !std::isfinite(p.chord) || !(p.chord > 0.0) || !std::isfinite(p.pitch_deg) ||
            !((p.radius-p.hub_radius)/p.radial > 0.0)) {
            throw std::invalid_argument("Actuator blade needs finite pitch, positive chord and quadrature sizes");
        }
        double previous_radius = -1.0;
        for (auto const& row : p.sections) {
            if (!std::isfinite(row.radius) || row.radius < 0.0 || row.radius <= previous_radius ||
                !std::isfinite(row.chord) || !(row.chord > 0.0) || !std::isfinite(row.twist_deg)) {
                throw std::invalid_argument(
                    "Actuator blade sections need strictly increasing radii, positive chord and finite twist");
            }
            previous_radius = row.radius;
        }
        if (!p.sections.empty() &&
            (p.sections.front().radius > p.hub_radius || p.sections.back().radius < p.radius)) {
            throw std::invalid_argument("Actuator blade section table must cover the hub through the tip");
        }

        if (!p.polar.empty()) validate_polar(p.polar);
        break;
    }
    default:
        throw std::invalid_argument("Unknown actuator model");
    }
    point_count(p);
}

std::vector<Vec> points(Parameters const& p, double angle)
{
    validate(p);
    if (!std::isfinite(angle)) throw std::invalid_argument("Actuator angle must be finite");

    std::vector<Vec> result;
    result.reserve(point_count(p));
    if (p.model == Model::Disk && p.elements.empty()) {
        for_disk_points(p,[&](double relative_radius, double cy, double sz) {
            double const r = p.radius*relative_radius;
            append_point(result,{p.center[0],p.center[1]+r*cy,p.center[2]+r*sz});
        });
    } else {
        int const chordwise = p.model == Model::Surface ? p.chordwise : 1;
        for_blade_elements(p,angle,[&](Element const& element, double beta_deg, double cy, double sz) {
            double const beta = beta_deg*(pi/180.0);
            double const dx = -element.chord*std::sin(beta);
            double const dt = element.chord*std::cos(beta);
            for (int j = 0; j < chordwise; ++j) {
                double const fraction = (j+0.5)/chordwise-0.5;
                double const tangent = fraction*dt;
                append_point(result,{p.center[0]+fraction*dx,
                                     p.center[1]+element.radius*cy-tangent*sz,
                                     p.center[2]+element.radius*sz+tangent*cy});
            }
        });
    }
    return result;
}

Loading evaluate(Parameters const& p, double angle, double omega, std::vector<Vec> const& velocity)
{
    validate(p);
    if (!std::isfinite(angle) || !std::isfinite(omega)) {
        throw std::invalid_argument("Actuator angle and angular velocity must be finite");
    }
    auto const count = point_count(p);
    if (velocity.size() != count ||
        !std::all_of(velocity.begin(),velocity.end(),finite)) {
        throw std::invalid_argument("Actuator requires one finite velocity per sample point");
    }

    Loading result;
    result.fluid_forces.reserve(count);
    std::size_t sample = 0;
    if (p.model == Model::Disk && p.elements.empty()) {
        double const inverse_count = 1.0/count;
        double axial = 0.0;
        for (auto const& u : velocity) axial += u[0]*inverse_count;
        if (axial == 0.0) {
            result.fluid_forces.resize(count);
            return result;
        }
        if (!std::isfinite(axial)) {
            throw std::invalid_argument("Actuator disk mean axial velocity exceeds the finite range");
        }

        auto const coefficients = disk_coefficients(p,omega,axial);
        double const sector_area = disk_area(p)*inverse_count;
        double const dynamic_load = (0.5*sector_area*axial)*axial;
        double const hub = p.hub_radius/p.radius;
        double const mean_radius_squared = 0.5*(1.0+hub*hub);
        double const fluid_axial = -std::copysign(dynamic_load*coefficients.ct,axial);
        double const fluid_tangent_scale = -dynamic_load*coefficients.cq/mean_radius_squared;
        for_disk_points(p,[&](double relative_radius, double cy, double sz) {
            // The midpoint rule in r^2 integrates r^2 dA exactly.
            double const tangent = fluid_tangent_scale*relative_radius;
            Vec const force{fluid_axial,-tangent*sz,tangent*cy};
            add_force(result,force,velocity[sample++]);
            result.torque -= (p.radius*relative_radius)*tangent;
        });
    } else {
        int const chordwise = p.model == Model::Surface ? p.chordwise : 1;
        double const weight = 1.0/chordwise;
        double const blade_weight = p.model == Model::Disk ? static_cast<double>(p.blades)/p.azimuthal : 1.0;
        for_blade_elements(p,angle,[&](Element const& element, double beta_deg, double cy, double sz) {
            double axial = 0.0;
            double tangent = 0.0;
            for (int j = 0; j < chordwise; ++j) {
                auto const& u = velocity[sample+static_cast<std::size_t>(j)];
                axial += weight*u[0];
                tangent += weight*(-u[1]*sz+u[2]*cy);
            }

            double const corrected_axial = element.axial_ratio*axial;
            double const counter_rotation = element.tangential_ratio*(omega*element.radius-tangent);
            double const speed = std::hypot(corrected_axial,counter_rotation);
            if (!std::isfinite(speed)) {
                throw std::invalid_argument("Actuator relative speed exceeds the finite range");
            }
            Vec fluid_force{};
            if (speed > 0.0) {
                double const phi_deg = std::atan2(corrected_axial,counter_rotation)*(180.0/pi);
                double const alpha_deg = std::remainder(phi_deg-beta_deg,360.0);
                auto const& table = element.foil == 0 ? p.polar : p.airfoils[element.foil-1];
                auto const polar = coefficients(table,alpha_deg);
                double const scale = (0.5*element.chord*element.width)*speed*blade_weight;
                double const rotor_axial = scale*(polar.cl*counter_rotation+polar.cd*corrected_axial);
                double const rotor_tangent = scale*(polar.cl*corrected_axial-polar.cd*counter_rotation);
                fluid_force = {-weight*rotor_axial,weight*rotor_tangent*sz,-weight*rotor_tangent*cy};
                // Equal chord weights center the strip load. The tangential chord
                // offset is collinear with that force, so it adds no shaft moment.
                result.torque += element.radius*rotor_tangent;
            }

            for (int j = 0; j < chordwise; ++j) {
                add_force(result,fluid_force,velocity[sample++]);
            }
        });
    }

    if (!finite(result.rotor_force) || !std::isfinite(result.torque) || !std::isfinite(result.fluid_power)) {
        throw std::invalid_argument("Actuator load exceeds the finite range");
    }
    return result;
}

} // namespace avwis::actuator
