#ifndef AVWIS_MAPPED_REFERENCE_H_
#define AVWIS_MAPPED_REFERENCE_H_

#include "AVWiSIBMapped.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_GpuMemory.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace mapped_test {

using namespace amrex;
using namespace avwis::ibm;
using Faces = Array<MultiFab,3>;

constexpr double dt = 0.025;
constexpr double h = 0.25;
constexpr double tolerance = 1.e-10;
constexpr double pi = 3.14159265358979323846;

inline void check(bool valid, char const* message)
{
    if (!valid) throw std::runtime_error(message);
}

template<class Call>
void rejected(Call const& call, char const* diagnostic)
{
    int caught = 0;
    try {
        call();
    } catch (std::exception const& error) {
        caught = std::string(error.what()).find(diagnostic) != std::string::npos;
        if (!caught) Print() << error.what() << '\n';
    }
    ParallelDescriptor::ReduceIntMin(caught);
    check(caught != 0,diagnostic);
}

inline void append_box(Surface& mesh, double a)
{
    int const offset = int(mesh.points.size());
    mesh.points.insert(mesh.points.end(),{{-a,-a,-a},{a,-a,-a},{a,a,-a},{-a,a,-a},
                                         {-a,-a,a},{a,-a,a},{a,a,a},{-a,a,a}});
    Surface const box{{},{{0,2,1},{0,3,2},{4,5,6},{4,6,7},{0,1,5},{0,5,4},
                          {1,2,6},{1,6,5},{2,3,7},{2,7,6},{3,0,4},{3,4,7}}};
    for (auto triangle : box.faces) {
        for (int& index : triangle) index += offset;
        mesh.faces.push_back(triangle);
    }
}

// Independent scalar oracle. The cube straddles the periodic seam. Analytic
// node positions determine all areas, center spacings, tags and volumes.
struct Exact {
    double stretch;

    double y(int j) const { return -2+h*j+(2*stretch/pi)*std::sin(pi*j/8); }
    double dy(int j) const { return y(j+1)-y(j); }
    double yc(int j) const { return 0.5*(y(j)+y(j+1)); }

    Vec center(IntVect const& c) const
    {
        return {-2+h*(c[0]+0.5),yc(c[1]),h*((c[2]+8)%8+0.5)};
    }

    bool solid(IntVect const& c) const
    {
        auto const xyz = center(c);
        return std::abs(xyz[0]) < 0.48 && std::abs(xyz[1]) < 0.48 &&
               std::min(xyz[2],2-xyz[2]) < 0.48;
    }

    int tag(IntVect const& c) const
    {
        if (solid(c)) return 3;
        auto const stencil = grow(Box(c,c),1);
        for (BoxIterator neighbor(stencil); neighbor.ok(); ++neighbor) {
            if (solid(neighbor())) return 1;
        }
        return 0;
    }

    double pressure(IntVect const& c) const
    {
        if (solid(c)) return 0;
        auto const xyz = center(c);
        return 0.29+0.08*xyz[0]+0.17*xyz[1]*xyz[1]-0.30*std::cos(pi*xyz[2])
               +0.02*xyz[0]*xyz[1];
    }

    double flux(IntVect const& c, int d) const
    {
        return d == 0 && yc(c[1]) > 0.8 ? 0.7*h*dy(c[1]) : 0;
    }

    double predicted(IntVect const& right, int d, bool poison) const
    {
        auto left = right;
        --left[d];
        double const target = flux(right,d);
        if (d == 0 && right[0] == 0) return target;
        if ((d == 1 && (right[1] == 0 || right[1] == 16)) || solid(left) || solid(right)) {
            return poison ? 0.73 : 0;
        }
        double const area = d == 1 ? h*h : h*dy(right[1]);
        if (d == 0 && right[0] == 16) return target-dt*area*pressure(left)/(0.5*h);
        double const distance = d == 1 ? yc(right[1])-yc(left[1]) : h;
        return target+dt*area*(pressure(right)-pressure(left))/distance;
    }
};

inline FArrayBox snapshot(FArrayBox const& device)
{
    FArrayBox copy(device.box(),device.nComp(),The_Pinned_Arena());
    Gpu::dtoh_memcpy(copy.dataPtr(),device.dataPtr(),std::size_t(device.size())*sizeof(Real));
    return copy;
}

} // namespace mapped_test
#endif
