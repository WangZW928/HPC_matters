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

struct DiskPoint {
    double tsr;
    double ct;
    double cq;
};

// Unit density, fixed +x shaft. Lengths are in the flow's physical units.
// Section twist adds to the collective pitch. Disk coefficients reference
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
};

struct Loading {
    std::vector<Vec> fluid_forces; // Integrated forces in points() order.
    Vec rotor_force{};              // Opposite of their sum.
    double torque = 0.0;            // Shaft moment on the rotor.
    double fluid_power = 0.0;       // Sum of fluid forces dotted with sampled velocity.
};

void validate(Parameters const& parameters);
// Angle in radians from +y toward +z. The disk has fixed quadrature points.
std::vector<Vec> points(Parameters const& parameters, double angle);
// Supply the accepted flow sampled at points(parameters,angle). Omega is in rad/time.
Loading evaluate(Parameters const& parameters, double angle, double omega,
                 std::vector<Vec> const& velocity);

} // namespace avwis::actuator

#endif
