#ifndef AVWIS_IB_STRUCTURE_H_
#define AVWIS_IB_STRUCTURE_H_

#include "AVWiSIBSurface.H"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace avwis::ibm {

namespace detail {

inline bool finite_structure_vector(Vec const& v)
{
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

} // namespace detail

// Host-side, per body. As in FSI.C, red_vel is the coefficient multiplying
// time in the oscillator, damp the damping ratio, and mu_s scales fluid loads.
// Values in this API use the same nondimensionalization as the fluid solve.
struct StructureOptions {
    std::array<int,3> dgf{};  // Translation switches in x, y, z order.
    double red_vel = 0.52;
    double damp = 0;
    double mu_s = 1;
    int rotation_axis = -1;  // -1 disables rotation, 0/1/2 select x/y/z.
    Vec applied_moment{};

    void validate() const
    {
        if (rotation_axis < -1 || rotation_axis > 2 ||
            (rotation_axis == -1 && dgf == std::array<int,3>{})) {
            throw std::invalid_argument("FSI needs an active direction and a valid rotation axis");
        }
        for (int active : dgf) {
            if (active != 0 && active != 1) {
                throw std::invalid_argument("FSI translation switches must be zero or one");
            }
        }
        if (!std::isfinite(red_vel) || red_vel < 0 || !std::isfinite(damp) || damp < 0 ||
            !std::isfinite(mu_s) || mu_s <= 0 || !detail::finite_structure_vector(applied_moment)) {
            throw std::invalid_argument("FSI requires nonnegative red_vel and damp, positive mu_s and finite moments");
        }
    }
};

struct StructureState {
    Vec displacement{};
    Vec velocity{};
    double angle = 0;  // Unwrapped, in radians.
    double omega = 0;

    bool finite() const
    {
        return detail::finite_structure_vector(displacement) && detail::finite_structure_vector(velocity)
            && std::isfinite(angle) && std::isfinite(omega);
    }
};

struct StructureHistory {
    StructureState accepted{};   // n
    StructureState previous{};   // n-1, explicitly supply starting history.
    Vec previous_moment{};       // Fluid moment used at the last commit.
};

enum class StructureSolve { Checked23, Direct };

struct TranslationResidual {
    Vec displacement{};
    Vec velocity{};

    double norm() const
    {
        double result = 0;
        for (int d = 0; d < 3; ++d) {
            result = std::max({result,std::abs(displacement[d]),std::abs(velocity[d])});
        }
        return result;
    }
};

namespace detail {

inline void validate_structure_trial(StructureOptions const& options, StructureHistory const& history,
                                     double dt, Vec const& force, Vec const& moment)
{
    options.validate();
    if (!std::isfinite(dt) || 0.5*dt <= 0 || !history.accepted.finite() ||
        !history.previous.finite() || !finite_structure_vector(history.previous_moment) ||
        !finite_structure_vector(force) || !finite_structure_vector(moment)) {
        throw std::invalid_argument("Invalid FSI time step, history or load");
    }
}

// FSI::CalculateFSIPosition: 23 pseudo-time sweeps on both BDF2 equations.
// The spring uses q from BEFORE the position update.
inline void sweep_translation(StructureOptions const& options, StructureHistory const& history,
                              double dt, double force, int d, double& q, double& v)
{
    auto const& n = history.accepted;
    auto const& old = history.previous;
    double const h = 0.5*dt;
    double const r = options.red_vel;
    for (int i = 0; i < 23; ++i) {
        double const q_old = q;
        q = q - 0.25*(3*q - 4*n.displacement[d] + old.displacement[d]) + h*v;
        v = v - 0.25*(3*v - 4*n.velocity[d] + old.velocity[d])
            + h*(-2*options.damp*r*v - r*r*q_old + options.mu_s*force);
    }
}

inline StructureState rotation_trial(StructureOptions const& options, StructureHistory const& history,
                                     double dt, Vec const& moment)
{
    auto const& n = history.accepted;
    StructureState next = n;
    int const axis = options.rotation_axis;
    if (axis >= 0) {
        // FSI::CalculateFSIRotation: the applied moment is added once.
        // Only the x-axis equation includes damping in the original solver.
        double const torque = 0.5*(moment[axis]+history.previous_moment[axis])
                              + options.applied_moment[axis];
        double const b = axis == 0 ? options.damp*dt : 0;
        next.omega = (1-b)/(1+b)*n.omega + dt/(1+b)*(options.mu_s*torque);
        next.angle = n.angle + (0.5*dt)*(next.omega+n.omega);
    }
    return next;
}

inline bool representable_structure_scalar(long double value)
{
    return std::abs(value) <= std::numeric_limits<double>::max();
}

struct TranslationEquation {
    long double step, damping, spring, drive;
    long double n_q, n_v, old_q, old_v;

    TranslationEquation(StructureOptions const& options, StructureHistory const& history,
                        double dt, double force, int d)
        : step((2.L/3)*dt), damping(2.L*options.damp*options.red_vel),
          spring(static_cast<long double>(options.red_vel)*options.red_vel),
          drive(static_cast<long double>(options.mu_s)*force),
          n_q(history.accepted.displacement[d]), n_v(history.accepted.velocity[d]),
          old_q(history.previous.displacement[d]), old_v(history.previous.velocity[d]) {}

    // Multiplying BDF2 by 2*dt/3 gives residuals in displacement and
    // velocity units. Use differences of time levels before scaling.
    std::array<long double,2> residual(long double q, long double v) const
    {
        return {(q-n_q) + (old_q-n_q)/3 - step*v,
                (v-n_v) + (old_v-n_v)/3 + step*(damping*v + spring*q - drive)};
    }

    bool resolved(long double q, long double v) const
    {
        auto const defect = residual(q,v);
        if (!std::isfinite(defect[0]) || !std::isfinite(defect[1])) return false;

        // Bound the remaining defect at the scale of the equation terms.
        // This inner check is independent of the outer coupling tolerance.
        long double const rounding = 16*std::numeric_limits<double>::epsilon();
        long double const q_scale = std::max({1.L,std::abs(q),std::abs(n_q),std::abs(old_q),
                                             std::abs(step*v)});
        long double const v_scale = std::max({1.L,std::abs(v),std::abs(n_v),std::abs(old_v),
                                             std::abs(step*damping*v),std::abs(step*spring*q),
                                             std::abs(step*drive)});
        return std::isfinite(q_scale) && std::isfinite(v_scale) &&
            std::abs(defect[0]) <= rounding*q_scale && std::abs(defect[1]) <= rounding*v_scale;
    }

    void solve(double& q, double& v) const
    {
        long double const rhs_q = n_q + (n_q-old_q)/3;
        long double const rhs_v = n_v + (n_v-old_v)/3 + step*drive;
        // System: [1,-step; c,d] * [q,v] = [rhs_q,rhs_v].
        long double const c = step*spring;
        long double const d = 1 + step*damping;
        long double const determinant = d + step*c;
        long double const next_q = (d*rhs_q + step*rhs_v)/determinant;
        long double const next_v = (rhs_v - c*rhs_q)/determinant;
        if (!std::isfinite(determinant) ||
            !representable_structure_scalar(next_q) || !representable_structure_scalar(next_v)) {
            throw std::runtime_error("Non-finite FSI translation solution");
        }
        q = static_cast<double>(next_q);
        v = static_cast<double>(next_v);
    }
};

} // namespace detail

// Replay FSI.C with the original 23 sweeps, including finite iterates that
// have not solved the BDF2 equations. Do not use this path to accept a step.
inline StructureState structure_trial(StructureOptions const& options,
                                      StructureHistory const& history, double dt,
                                      Vec const& force, Vec const& moment = {})
{
    detail::validate_structure_trial(options,history,dt,force,moment);
    auto next = detail::rotation_trial(options,history,dt,moment);
    for (int d = 0; d < 3; ++d) {
        if (options.dgf[d]) {
            detail::sweep_translation(options,history,dt,force[d],d,next.displacement[d],next.velocity[d]);
        }
    }
    if (!next.finite()) throw std::runtime_error("Non-finite FSI structure trial");
    return next;
}

// Each trial reads the same two accepted physical time levels with a fixed
// step size. Preserve the replay result when its equations are resolved.
inline StructureState solve_structure_trial(StructureOptions const& options,
                                            StructureHistory const& history, double dt,
                                            Vec const& force, Vec const& moment = {},
                                            StructureSolve solver = StructureSolve::Checked23)
{
    detail::validate_structure_trial(options,history,dt,force,moment);
    if (solver != StructureSolve::Checked23 && solver != StructureSolve::Direct) {
        throw std::invalid_argument("Invalid FSI structure solver");
    }
    auto next = detail::rotation_trial(options,history,dt,moment);
    for (int d = 0; d < 3; ++d) {
        if (!options.dgf[d]) continue;

        auto& q = next.displacement[d];
        auto& v = next.velocity[d];
        detail::TranslationEquation const equation(options,history,dt,force[d],d);
        if (solver == StructureSolve::Checked23) {
            detail::sweep_translation(options,history,dt,force[d],d,q,v);
            if (equation.resolved(q,v)) continue;
        }
        equation.solve(q,v);
        if (!equation.resolved(q,v)) {
            throw std::runtime_error("FSI translation equations did not converge");
        }
    }
    if (!next.finite()) throw std::runtime_error("Non-finite FSI structure trial");
    return next;
}

// Evaluate the signed BDF2 defects of the state to be committed, using
// the force actually applied to its structural equations. Inactive axes
// contribute zero. The history still holds n and n-1.
inline TranslationResidual translation_residual(StructureOptions const& options,
                                                StructureHistory const& history, double dt,
                                                Vec const& force, StructureState const& state)
{
    detail::validate_structure_trial(options,history,dt,force,{});
    if (!state.finite()) throw std::runtime_error("Non-finite FSI candidate structure");
    TranslationResidual result;
    for (int d = 0; d < 3; ++d) {
        if (!options.dgf[d]) continue;
        detail::TranslationEquation const equation(options,history,dt,force[d],d);
        auto const defect = equation.residual(state.displacement[d],state.velocity[d]);
        if (!detail::representable_structure_scalar(defect[0]) ||
            !detail::representable_structure_scalar(defect[1])) {
            throw std::runtime_error("Non-finite FSI translation residual");
        }
        result.displacement[d] = static_cast<double>(defect[0]);
        result.velocity[d] = static_cast<double>(defect[1]);
    }
    return result;
}

// Call exactly once after the coupled physical step succeeds. Pass by value
// so that a source aliasing either time level survives the history shift.
inline void commit_structure(StructureHistory& history, StructureState next, Vec moment = {})
{
    if (!next.finite() || !history.accepted.finite() || !detail::finite_structure_vector(moment)) {
        throw std::invalid_argument("Invalid FSI structure commit");
    }
    history.previous = history.accepted;
    history.accepted = next;
    history.previous_moment = moment;
}

namespace detail {

using StructureResidual = std::array<double,8>;

inline StructureResidual structure_difference(StructureState const& guess, StructureState const& raw)
{
    StructureResidual delta{};
    for (int d = 0; d < 3; ++d) {
        delta[2*d] = raw.displacement[d] - guess.displacement[d];
        delta[2*d+1] = raw.velocity[d] - guess.velocity[d];
    }
    delta[6] = raw.angle - guess.angle;
    delta[7] = raw.omega - guess.omega;
    for (double x : delta) {
        if (!std::isfinite(x)) throw std::runtime_error("Non-finite FSI coupling residual");
    }
    return delta;
}

} // namespace detail

// Check this unrelaxed fixed-point defect before accepting. A small
// relaxation factor must never manufacture convergence.
inline double structure_residual(StructureState const& guess, StructureState const& raw)
{
    double norm = 0;
    for (double x : detail::structure_difference(guess,raw)) norm = std::max(norm,std::abs(x));
    return norm;
}

inline StructureState relax_structure(StructureState const& guess, StructureState const& raw,
                                      double weight)
{
    if (!std::isfinite(weight) || weight <= 0 || weight > 1.2) {
        throw std::invalid_argument("FSI relaxation weight must lie in (0, 1.2]");
    }
    auto const delta = detail::structure_difference(guess,raw);
    if (weight == 1) return raw;
    StructureState next = guess;
    for (int d = 0; d < 3; ++d) {
        next.displacement[d] += weight*delta[2*d];
        next.velocity[d] += weight*delta[2*d+1];
    }
    next.angle += weight*delta[6];
    next.omega += weight*delta[7];
    if (!next.finite()) throw std::runtime_error("Non-finite relaxed FSI iterate");
    return next;
}

// Construct anew for each physical step (including retries). Apply
// relax_structure(guess,raw,aitken.update(guess,raw)) after a failed
// convergence check. This vector Aitken update uses all state components,
// with the original rotation solver's default weight limits.
class StructureAitken {
public:
    explicit StructureAitken(double initial = 0.7, double minimum = 0.1, double maximum = 1.2)
        : weight_(initial), minimum_(minimum), maximum_(maximum)
    {
        if (!(0 < minimum && minimum <= initial && initial <= maximum && maximum <= 1.2)) {
            throw std::invalid_argument("FSI requires 0 < min <= initial <= max <= 1.2");
        }
    }

    double update(StructureState const& guess, StructureState const& raw)
    {
        auto const current = detail::structure_difference(guess,raw);
        if (has_previous_) {
            // Scale both residuals together before taking dot products.
            // A near-constant residual cannot determine a new weight.
            double scale = 0;
            for (std::size_t k = 0; k < current.size(); ++k) {
                scale = std::max(scale,std::max(std::abs(previous_[k]),std::abs(current[k])));
            }
            if (scale > 0) {
                double numerator = 0, denominator = 0;
                for (std::size_t k = 0; k < current.size(); ++k) {
                    double const prev = previous_[k]/scale;
                    double const change = current[k]/scale - prev;
                    numerator += prev*change;
                    denominator += change*change;
                }
                if (denominator > std::numeric_limits<double>::epsilon()) {
                    weight_ = std::clamp(-weight_*numerator/denominator,minimum_,maximum_);
                }
            }
        }
        previous_ = current;
        has_previous_ = true;
        return weight_;
    }

private:
    double weight_, minimum_, maximum_;
    detail::StructureResidual previous_{};
    bool has_previous_ = false;
};

} // namespace avwis::ibm

#endif
