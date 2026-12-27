#ifndef AVWIS_ACTUATOR_MODEL_H_
#define AVWIS_ACTUATOR_MODEL_H_

#include <array>
#include <vector>

namespace avwis::actuator {

using Vec = std::array<double, 3>;

enum class Model { Line, Surface, Disk };

struct Section {
    double radius;
    double chord;
    double twist_deg;
};

struct Polar {
    double alpha_deg;
    double cl;
    double cd;
};

struct Element {
    double radius; // Radial midpoint.
    double width;  // Spanwise length.
    double chord;
    double twist_deg;
    int foil;      // One-based index into airfoils.
    // Dimensionless multipliers for the sampled axial and relative tangential
    // velocities used to calculate blade loads.
    double axial_ratio = 1.0;
    double tangential_ratio = 1.0;
};

struct DiskPoint {
    double tsr;
    double ct;
    double cq;
};

// Unit density, fixed +x shaft. Lengths are in the flow's physical units.
// Blade twist adds to the collective pitch. Disk coefficients reference
// the annular area and disk-averaged axial speed, with signed torque along +x.
struct Parameters {
    Model model = Model::Line;
    Vec center{};
    double hub_radius = 0.2;
    double radius = 1.0;
    double chord = 0.15;
    double pitch_deg = 10.0;
    double disk_ct = 0.8;
    double disk_cq = 0.06;
    int blades = 3;
    int radial = 8;
    int chordwise = 5;
    int azimuthal = 24;
    std::vector<Section> sections;
    std::vector<Polar> polar;
    // Signed omega*radius/abs(mean axial velocity), in increasing order.
    // Empty uses disk_ct and disk_cq. Out-of-range TSR uses the nearest endpoint.
    std::vector<DiskPoint> disk_curve;
    // Increasing contiguous strips from hub to tip.
    // Together with airfoils, this replaces radial, chord, sections and polar.
    // The disk uses local blade-element loading in fixed azimuthal sectors
    // with weights blades/azimuthal instead of disk_ct, disk_cq or disk_curve.
    std::vector<Element> elements;
    // Increasing angle in degrees, covering [-180,180] in each table.
    std::vector<std::vector<Polar>> airfoils;
    // Composite midpoint integration within each tabulated strip. The strip's
    // chord, twist, airfoil and velocity multipliers remain piecewise constant.
    int subdivisions = 1;
};

struct Loading {
    std::vector<Vec> fluid_forces; // Integrated forces in points() order.
    Vec rotor_force{};              // Opposite of their sum.
    double torque = 0.0;            // Shaft moment on the rotor.
    double fluid_power = 0.0;       // Sum of fluid forces dotted with sampled velocity.
};

void validate(Parameters const& parameters);
// Number of radial quadrature points per blade or disk sector.
int radial_count(Parameters const& parameters);
double max_chord(Parameters const& parameters);
// Angle in radians from +y toward +z. The disk has fixed quadrature points.
std::vector<Vec> points(Parameters const& parameters, double angle);
// Supply the accepted flow sampled at points(parameters,angle). Omega is in rad/time.
Loading evaluate(Parameters const& parameters, double angle, double omega,
                 std::vector<Vec> const& velocity);

} // namespace avwis::actuator

#endif
