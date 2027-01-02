#pragma once

#include "conditions/Boundary.H"
#include <string>

namespace avwis {

enum class Integrator { euler, midpoint, rk3, imex };

constexpr const char* integrator_name(Integrator method)
{
    switch (method) {
    case Integrator::euler:
        return "euler";
    case Integrator::midpoint:
        return "midpoint";
    case Integrator::imex:
        return "imex";
    case Integrator::rk3:
        return "rk3";
    }
    return "unknown";
}

struct RunOptions {
    Integrator integrator = Integrator::euler;
    Initial initial = Initial::uniform;
    double bulk = 1.0;
    double viscosity = 0.0;
    Point force{};
    Point rate{};
    bool user_source = false;
    double dt = 0.0;
    double max_cfl = 0.0;
    int steps = 0;
    int max_iter = 200;
    double rtol = 1.e-12;
    double div_tol = 5.e-11;
    std::string snapshot;
    std::string checkpoint;
    std::string restart;
    int interval = 0;
    int log_interval = 1;
};

} // namespace avwis
