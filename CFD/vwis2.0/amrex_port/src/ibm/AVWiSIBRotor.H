#ifndef AVWIS_IB_ROTOR_H_
#define AVWIS_IB_ROTOR_H_

#include "AVWiSIBSurface.H"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace avwis::ibm {

// Right-handed rotation about a fixed coordinate axis through center. Angle is
// unwrapped (radians), omega is signed (radians per unit time).
struct Rotor {
    bool enabled = false;
    Vec center{};
    double angle = 0;
    double omega = 0;
    int axis = 0;

    int first() const { return (axis+1)%3; }
    int second() const { return (axis+2)%3; }

    void validate() const
    {
        if (axis < 0 || axis > 2 || !std::isfinite(angle) || !std::isfinite(omega) ||
            !std::all_of(center.begin(),center.end(),[](double x) { return std::isfinite(x); }) ||
            (!enabled && (angle != 0 || omega != 0))) {
            throw std::invalid_argument("Invalid IBM rotor state");
        }
    }

    double radius(Surface const& surface) const
    {
        validate();
        double r = 0;
        for (auto const& p : surface.points) {
            r = std::max(r,std::hypot(p[first()]-center[first()],p[second()]-center[second()]));
        }
        return r;
    }
};

// Pose and wall rate used by the flow solve at logical step + offset.
inline Rotor vwis_prescribed_rotor(Rotor const& configured, double dt, int step, int offset)
{
    configured.validate();
    if (!configured.enabled || configured.angle != 0 || !std::isfinite(dt) ||
        dt <= 0 || step < 0 || offset < 0) {
        throw std::invalid_argument("Invalid ibm.rotor_kinematics=vwis pose parameters");
    }

    double const increment = configured.omega * dt;
    Rotor pose = configured;
    double const index = static_cast<double>(step) + static_cast<double>(offset);
    pose.angle = increment * index;
    if (std::abs(increment) < std::numeric_limits<double>::min()) {
        // Scale a factor below one first so a single increment can underflow
        // without losing a representable phase at the requested index.
        pose.angle = dt < 1 ? configured.omega * (dt * index)
                            : (configured.omega * index) * dt;
    }
    if (!std::isfinite(pose.angle)) {
        throw std::invalid_argument("Non-finite ibm.rotor_kinematics=vwis pose angle");
    }

    // The centered difference is omega*sinc(increment). This form retains
    // the instantaneous rate when the timestep is too small to resolve a turn.
    pose.omega = std::abs(increment) < 1e-8 ? configured.omega : std::sin(increment) / dt;
    pose.validate();
    return pose;
}

namespace detail {

// Transform a query into the reference mesh and return normals, offsets
// and quadrature points to the current frame without rebuilding the search.
struct Pose {
    Vec shift;
    Vec center;
    bool rotating;
    int axis, a, b;
    double c, s;

    Pose(Vec const& displacement, Rotor const& rotor)
        : shift(displacement), center(rotor.center), rotating(rotor.enabled),
          axis(rotor.axis), a(rotor.first()), b(rotor.second()),
          c(std::cos(rotor.angle)), s(std::sin(rotor.angle)) {}

    Vec reference(Vec const& p) const
    {
        double const u = p[a]-center[a], v = p[b]-center[b];
        Vec q = p;
        q[a] = center[a]+c*u+s*v;
        q[b] = center[b]-s*u+c*v;
        return q;
    }

    Vec vector(Vec const& v) const
    {
        Vec q = v;
        q[a] = c*v[a]-s*v[b];
        q[b] = s*v[a]+c*v[b];
        return q;
    }

    Vec world(Vec const& p) const
    {
        double const u = p[a]-center[a], v = p[b]-center[b];
        Vec q = p;
        q[a] = center[a]+c*u-s*v;
        q[b] = center[b]+s*u+c*v;
        return q;
    }
};

} // namespace detail
} // namespace avwis::ibm

#endif
