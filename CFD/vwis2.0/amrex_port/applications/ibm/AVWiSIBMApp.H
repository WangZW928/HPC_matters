#ifndef AVWIS_IBM_APP_H_
#define AVWIS_IBM_APP_H_

#include "AVWiSIBMultiCoupling.H"
#include "AVWiSIBShaft.H"
#include "AVWiSIBSurfaceStats.H"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace avwis::ibm::app {

enum class RotorKinematics { Analytic, Indexed, VWiS };

struct Config {
    std::string surface, output, plot_dir, id;
    UcdTransform transform;
    bool thin = false;
    Vec prob_lo{}, prob_hi{}, moment_center{}, motion_amplitude{};
    std::array<int,3> n_cell{};
    AdvanceOptions advance;
    ShearScheme shear_scheme = ShearScheme::LinearFit;
    LoadScheme load_scheme = LoadScheme::Triangles;
    int max_grid_size = 16;
    int plot_interval = 0;
    int steps = 0;
    double dt = 0;
    double reference_area = 0;
    double motion_period = 1;
    double y_stretch = 0;
    Rotor rotor{};
    RotorKinematics kinematics = RotorKinematics::Analytic;
    int rotor_step_offset = 0;
    double inertia = 0;
    double damping = 0;
    int rotor_hold_steps = 1;
    int shaft_iterations = 1;
    double shaft_tolerance = 1.e-9;
    double shaft_relaxation = 0.5;
    bool shaft_trapezoidal = false;
    bool shaft_aitken = false;
    bool shaft_reaction = false;
    double shaft_applied_torque = 0;
    std::optional<CouplingOptions> coupling;
    StructureState initial{};
    // The weak predictor normally takes the full projected load. The
    // viscous-only diagnostic changes its seed, never the reported load.
    bool viscous_start = false;
    std::string restart, checkpoint;
    std::string surface_dir;
    int surface_interval = 0;
    SurfaceFormat surface_format = SurfaceFormat::csv;

    bool step_angle() const { return kinematics != RotorKinematics::Analytic; }

    Rotor prescribed_wall(int step) const
    {
        // Use identical geometry in the two step-indexed wall velocity tests.
        auto wall = vwis_prescribed_rotor(rotor,dt,step,rotor_step_offset);
        if (kinematics == RotorKinematics::Indexed) wall.omega = rotor.omega;
        return wall;
    }
};

// The driver owns time, force and structural histories. Grid, surface, fluid
// controls, accepted pose and face fields are covered by Advance::checkpoint.
struct History {
    int step = 0;
    StructureHistory structure;
    BodyLoad load;
    std::optional<double> shaft_reaction_torque;
};

std::vector<Config> read_bodies();
bool has_motion(Vec const& amplitude);
double angular_frequency(Config const& config);
bool positive(double value);

// The body order in settings, history and signatures must be identical.
std::string signature(Config const& config);
std::string save_history(History const& history);
History restore_history(std::string const& text, Config const& config,
                        BodyMotion const& fluid, Vec const& area);
std::string pack(std::vector<std::string> const& parts);
std::vector<std::string> unpack(std::string const& text, std::size_t count);

} // namespace avwis::ibm::app
#endif
