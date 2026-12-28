#ifndef AVWIS_ACTUATOR_APP_H_
#define AVWIS_ACTUATOR_APP_H_

#include "AVWiSActuatorModel.H"
#include "AVWiSIBAdvance.H"

namespace avwis::actuator::app {

struct TipStation {
    double tsr;
    std::vector<std::array<double,2>> ratios;
};

struct Config {
    Parameters model;
    ibm::AdvanceOptions flow;
    ibm::Rotor rotor;
    std::array<int,3> cells{48,32,32};
    Vec lo{-1.4,-1.6,-1.6};
    Vec hi{3.4,1.6,1.6};
    int max_grid_size = 16;
    int steps = 1;
    double dt = 0.02;
    double inertia = 0;
    double generator_damping = 0;
    double applied_torque = 0;
    int hold_steps = 0;
    double scale = 1;
    double kernel_width = 0;
    bool correct_loads = false;
    std::vector<TipStation> tip_curve;
    double sweep_radius = 0;
    int plot_interval = 0;
    int plot_start = 0;
    bool plot_vortex = false;
    std::string plot_dir;
    std::string output;
    std::string checkpoint;
    std::string restart;
};

Config read_config();
void update_tip_ratios(std::vector<TipStation> const& curve, double tsr, std::vector<Element>& elements);
std::string signature(Config const& config);
void check_travel(Config const& config, double omega);

} // namespace avwis::actuator::app

#endif
