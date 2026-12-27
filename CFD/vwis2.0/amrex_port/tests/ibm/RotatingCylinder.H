#ifndef AVWIS_TEST_ROTATING_CYLINDER_H_
#define AVWIS_TEST_ROTATING_CYLINDER_H_

#include "AVWiSIBSurface.H"

#include <AMReX_Geometry.H>

#include <array>
#include <cmath>

namespace avwis::ibm::test::rotating_cylinder {

inline constexpr double radius = 0.5;
inline constexpr double axial_length = 1;
inline constexpr double viscosity = 0.2;
inline constexpr double omega0 = 1.25;
inline constexpr int sides = 128;
inline constexpr int max_box_size = 16;

inline avwis::ibm::Surface cylinder(double pi)
{
    avwis::ibm::Surface mesh;
    // The periodic slab clips the side faces to [0, axial_length] and omits both caps.
    for (double z : {-0.25, axial_length + 0.25}) {
        for (int i = 0; i < sides; ++i) {
            double const angle = 2 * pi * i / sides;
            mesh.points.push_back({radius * std::cos(angle), radius * std::sin(angle), z});
        }
    }
    mesh.points.push_back({0, 0, -0.25});
    mesh.points.push_back({0, 0, axial_length + 0.25});
    for (int i = 0; i < sides; ++i) {
        int const j = (i + 1) % sides;
        mesh.faces.insert(mesh.faces.end(), {{i, j, j + sides}, {i, j + sides, i + sides},
                          {2 * sides, j, i}, {2 * sides + 1, i + sides, j + sides}});
    }
    return mesh;
}

inline amrex::Geometry cylinder_grid(int n)
{
    using namespace amrex;
    Box const domain(IntVect(0, 0, 0), IntVect(n - 1, n - 1, 3));
    RealBox const bounds({-2, -2, 0}, {2, 2, axial_length});
    std::array<int, 3> const periodic{0, 0, 1};
    return Geometry(domain, &bounds, CoordSys::cartesian, periodic.data());
}

} // namespace avwis::ibm::test::rotating_cylinder

#endif
