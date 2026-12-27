#ifndef AVWIS_IB_SHAFT_H_
#define AVWIS_IB_SHAFT_H_

#include "AVWiSIBRotor.H"

#include <optional>

namespace avwis::ibm {

struct ShaftStep {
    Rotor rotor;
    double torque_used = 0;
    double generator_power = 0;
    int iterations = 0;
    double residual = 0; // Absolute torque defect for a converged coupled step.
};

// Unit density. Treat the supplied torque as constant over the step and use
// the midpoint speed for linear damping and angular travel. A missing torque
// holds speed, including the first physical step after projecting the initial inflow.
inline ShaftStep advance_shaft(Rotor const& old, double dt, double inertia,
                               double damping, std::optional<double> torque)
{
    old.validate();
    if (!old.enabled || !std::isfinite(dt) || dt <= 0 ||
        !std::isfinite(inertia) || inertia < 0 || !std::isfinite(damping) || damping < 0 ||
        (inertia == 0 && (damping != 0 || torque)) || (torque && !std::isfinite(*torque))) {
        throw std::invalid_argument("Invalid IBM shaft parameters");
    }
    ShaftStep next{old};
    if (torque) {
        next.torque_used = *torque;
        next.rotor.omega += dt*(*torque-damping*old.omega)/(inertia+0.5*dt*damping);
    }
    double const mid = 0.5*(old.omega+next.rotor.omega);
    next.rotor.angle += dt*mid;
    if (torque) next.generator_power = damping*mid*mid;
    next.rotor.validate();
    if (!std::isfinite(next.generator_power)) {
        throw std::runtime_error("Non-finite IBM generator power");
    }
    return next;
}

} // namespace avwis::ibm
#endif
