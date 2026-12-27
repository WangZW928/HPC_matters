#ifndef AVWIS_IB_SHAFT_H_
#define AVWIS_IB_SHAFT_H_

#include "AVWiSIBRotor.H"

#include <algorithm>
#include <limits>
#include <optional>

namespace avwis::ibm {

struct ShaftStep {
    Rotor rotor;
    double torque_used = 0;
    double generator_power = 0;
    double applied_torque = 0;
    double applied_power = 0;
    int iterations = 0;
    double residual = 0; // Absolute torque defect for a converged coupled step.
    double weight = 0; // Last relaxation used to form the accepted trial torque.
    double previous_torque = 0; // Previous accepted fluid torque endpoint.
    double torque_target = 0; // Trapezoidal fluid torque of the accepted trial.
};

// Construct one history per physical step. Supply a finite signed torque defect
// only when another trial is required.
class ShaftAitken {
public:
    explicit ShaftAitken(double initial) : weight_(initial) {}

    double update(double defect)
    {
        if (previous_) {
            double const scale = std::max(std::abs(*previous_),std::abs(defect));
            if (scale > 0) {
                // Scale both defects before forming the product and square, as
                // in StructureAitken. A nearly constant defect gives no update.
                double const prev = *previous_/scale;
                double const change = defect/scale-prev;
                double const denominator = change*change;
                if (denominator > std::numeric_limits<double>::epsilon()) {
                    weight_ = std::clamp(-weight_*(prev*change)/denominator,0.1,1.2);
                }
            }
        }
        previous_ = defect;
        return weight_;
    }

private:
    double weight_;
    std::optional<double> previous_;
};

// Unit density. Treat the supplied torque as constant over the step and use
// the midpoint speed for linear damping and angular travel. Applied torque
// is positive along +x. A missing fluid torque holds speed and suppresses
// both applied torque and damping.
inline ShaftStep advance_shaft(Rotor const& old, double dt, double inertia,
                               double damping, std::optional<double> torque,
                               double applied_torque = 0)
{
    old.validate();
    if (!old.enabled || !std::isfinite(dt) || dt <= 0 ||
        !std::isfinite(inertia) || inertia < 0 || !std::isfinite(damping) || damping < 0 ||
        (inertia == 0 && (damping != 0 || torque)) || (torque && !std::isfinite(*torque))) {
        throw std::invalid_argument("Invalid IBM shaft parameters");
    }
    if (!std::isfinite(applied_torque) ||
        (applied_torque != 0 && (inertia <= 0 || old.axis != 0))) {
        throw std::invalid_argument("Invalid IBM shaft applied torque");
    }
    ShaftStep next{old};
    if (torque) {
        next.torque_used = *torque;
        next.applied_torque = applied_torque;
        if (applied_torque == 0) {
            next.rotor.omega += dt*(*torque-damping*old.omega)/(inertia+0.5*dt*damping);
        } else {
            double const impulse = dt*((*torque+applied_torque)-damping*old.omega);
            double const effective_inertia = inertia+0.5*dt*damping;
            if (!std::isfinite(impulse) || !std::isfinite(effective_inertia)) {
                throw std::runtime_error("Non-finite IBM shaft update with applied torque");
            }
            next.rotor.omega += impulse/effective_inertia;
        }
    }
    double const mid = 0.5*(old.omega+next.rotor.omega);
    next.rotor.angle += dt*mid;
    if (torque) next.generator_power = damping*mid*mid;
    next.rotor.validate();
    if (!std::isfinite(next.generator_power)) {
        throw std::runtime_error("Non-finite IBM generator power");
    }
    if (next.applied_torque != 0) {
        next.applied_power = next.applied_torque*mid;
        if (!std::isfinite(next.applied_power)) {
            throw std::runtime_error("Non-finite IBM shaft applied power");
        }
    }
    return next;
}

} // namespace avwis::ibm
#endif
