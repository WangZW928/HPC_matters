#ifndef AVWIS_IB_LEGACY_COLLISION_H_
#define AVWIS_IB_LEGACY_COLLISION_H_

#include "AVWiSIBStructure.H"

#include <utility>
#include <vector>

namespace avwis::ibm {

// Native VWiS coordinate order. The stored center and the displacement
// carried by S_new are independent. This is a replay of a legacy procedure.
struct LegacyCylinder {
    Vec center{};
    StructureState state{};
};

struct LegacyCollision {
    std::size_t first, second;
    double distance;
    Vec direction;                 // Preserves the unnormalized native yz direction.
    double normal_speed;           // Positive for initially separating yz motion.
    bool axial_offset;
    bool axial_velocity_lost;
    Vec second_center_before;
    Vec second_center_after;
};

struct LegacyCollisionReplay {
    std::vector<LegacyCylinder> cylinders;
    std::vector<LegacyCollision> events;
};

namespace detail {

inline double cylinder_distance(Vec const& a, Vec const& b)
{
    double const x = a[0]-b[0], y = a[1]-b[1], z = a[2]-b[2];
    double const distance = std::sqrt(x*x+y*y+z*z);
    if (!std::isfinite(distance) || distance <= 0) {
        throw std::invalid_argument("Legacy cylinder centers coincide or distance is unrepresentable");
    }
    return distance;
}

inline void check_cylinders(std::vector<LegacyCylinder> const& bodies)
{
    for (std::size_t i = 0; i < bodies.size(); ++i) {
        auto const& a = bodies[i];
        if (!finite_structure_vector(a.center) || !a.state.finite()) {
            throw std::invalid_argument("Nonfinite legacy cylinder state");
        }
        for (std::size_t j = i+1; j < bodies.size(); ++j) {
            auto const& b = bodies[j];
            double const distance = cylinder_distance(a.center,b.center);
            if (distance < 1 && a.center[1] == b.center[1] && a.center[2] == b.center[2]) {
                throw std::invalid_argument("Legacy cylinder collision has no transverse direction");
            }
        }
    }
}

} // namespace detail

// Reproduce FSI::CollisionDetectionOfCylinders on a private copy. Strict
// unit diameter, sequential pair visits, and the signs are intentional.
// A returned result does not establish separation of meshes or IBM layers.
// This method is not called by the fluid or coupling drivers.
inline LegacyCollisionReplay replay_legacy_collisions(std::vector<LegacyCylinder> bodies)
{
    detail::check_cylinders(bodies);
    std::vector<LegacyCollision> events;
    for (std::size_t i = 0; i < bodies.size(); ++i) {
        for (std::size_t j = i+1; j < bodies.size(); ++j) {
            auto& a = bodies[i];
            auto& b = bodies[j];
            double const distance = detail::cylinder_distance(a.center,b.center);
            if (distance >= 1.) continue;
            double const y = (a.center[1]-b.center[1])/distance;
            double const z = (a.center[2]-b.center[2])/distance;
            if (y*y+z*z == 0.) {
                throw std::invalid_argument("Legacy cylinder collision has no transverse direction");
            }
            Vec const before = b.center;
            b.center = {a.center[0],a.center[1]+y,a.center[2]+z};
            auto& u = a.state.velocity;
            auto& v = b.state.velocity;
            double const un = u[1]*y+u[2]*z, ut = u[1]*z-u[2]*y;
            double const vn = v[1]*y+v[2]*z, vt = v[1]*z-v[2]*y;
            if (!std::isfinite(un-vn)) throw std::invalid_argument("Nonfinite legacy impact speed");
            events.push_back({i,j,distance,{0,y,z},un-vn,a.center[0] != before[0],
                              u[0] != 0 || v[0] != 0,before,b.center});
            u = {0,vn*y+ut*z,vn*z-ut*y};
            v = {0,un*y+vt*z,un*z-vt*y};
        }
    }
    // A later pair may have placed a cylinder exactly on an earlier one.
    detail::check_cylinders(bodies);
    return {std::move(bodies),std::move(events)};
}

} // namespace avwis::ibm

#endif
