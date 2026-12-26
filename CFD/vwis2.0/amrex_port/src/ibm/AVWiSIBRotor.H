#ifndef AVWIS_IB_ROTOR_H_
#define AVWIS_IB_ROTOR_H_

#include "AVWiSIBSurface.H"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace avwis::ibm {

// Right-handed rotation about a fixed +x shaft through center. Angle is
// unwrapped (radians), omega is signed (radians per unit time).
struct Rotor {
    bool enabled = false;
    Vec center{};
    double angle = 0;
    double omega = 0;

    void validate() const
    {
        if (!std::isfinite(angle) || !std::isfinite(omega) ||
            !std::all_of(center.begin(),center.end(),[](double x) { return std::isfinite(x); }) ||
            (!enabled && (angle != 0 || omega != 0))) {
            throw std::invalid_argument("Invalid IBM rotor state");
        }
    }

    double radius(Surface const& surface) const
    {
        double r = 0;
        for (auto const& p : surface.points) {
            r = std::max(r,std::hypot(p[1]-center[1],p[2]-center[2]));
        }
        return r;
    }
};

namespace detail {

// Transform a query into the reference mesh and return normals, offsets
// and quadrature points to the current frame without rebuilding the search.
struct Pose {
    Vec shift;
    Vec center;
    bool rotating;
    double c, s;

    Pose(Vec const& displacement, Rotor const& rotor)
        : shift(displacement), center(rotor.center), rotating(rotor.enabled),
          c(std::cos(rotor.angle)), s(std::sin(rotor.angle)) {}

    Vec reference(Vec const& p) const
    {
        double const y = p[1]-center[1], z = p[2]-center[2];
        return {p[0],center[1]+c*y+s*z,center[2]-s*y+c*z};
    }

    Vec vector(Vec const& v) const
    {
        return {v[0],c*v[1]-s*v[2],s*v[1]+c*v[2]};
    }

    Vec world(Vec const& p) const
    {
        double const y = p[1]-center[1], z = p[2]-center[2];
        return {p[0],center[1]+c*y-s*z,center[2]+s*y+c*z};
    }
};

} // namespace detail
} // namespace avwis::ibm

#endif
