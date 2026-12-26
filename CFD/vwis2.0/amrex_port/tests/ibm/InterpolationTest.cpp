#include "AVWiSIBInterpolation.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_BaseFab.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_FArrayBox.H>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

using namespace avwis::ibm;
using amrex::Real;

void check(bool condition, char const* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void check_stencils()
{
    const amrex::IntVect center{4,5,6};
    const auto region = amrex::grow(amrex::Box(center,center),image_radius);
    amrex::BaseFab<int> tags(region,1,amrex::The_Cpu_Arena());
    amrex::FArrayBox velocity(region,3,amrex::The_Cpu_Arena());
    const auto tag = tags.array();
    const auto u = velocity.array();
    const Vec spacing{0.2,0.3,0.5};
    const Vec wall_to_cell{0.08,0.02,-0.01};
    const Vec wall{0.55,-0.20,0.15};
    const Vec gradient{1.5,-0.9,0.4};
    constexpr double tolerance = 64 * std::numeric_limits<Real>::epsilon();

    for (amrex::BoxIterator bit(region); bit.ok(); ++bit) {
        const auto p = bit();
        tag(p) = p[0] <= center[0] ? solid_cell : regular_cell;
        const double distance = (wall_to_cell[0] + (p[0] - center[0])*spacing[0])
                              + 2*(wall_to_cell[1] + (p[1] - center[1])*spacing[1])
                              - (wall_to_cell[2] + (p[2] - center[2])*spacing[2]);
        for (int n = 0; n < 3; ++n) {
            u(p,n) = wall[n] + gradient[n]*distance;
        }
    }
    tag(center) = forced_cell;
    const auto triangle = make_image_stencil(center,spacing,wall_to_cell,{1,0,0},tags.const_array());
    check(triangle.method == ImageMethod::triangle,"Expected an oblique three-point image");
    check(std::abs(triangle.wall_ratio - 2.0/7.0) < tolerance,"Unexpected sb/sc");
    for (int n = 0; n < 3; ++n) {
        const double expected = wall[n] + gradient[n]*0.13;
        const double actual = triangle.velocity(velocity.const_array(),n,wall[n]);
        check(std::abs(actual - expected) < tolerance,"Wall velocity or affine image mismatch");
    }

    for (amrex::BoxIterator bit(region); bit.ok(); ++bit) {
        tag(bit()) = solid_cell;
    }
    const auto donor = center + amrex::IntVect(1,0,0);
    tag(donor) = regular_cell;
    const auto single = make_image_stencil(center,spacing,{0.1,0,0},{1,0,0},tags.const_array());
    check(single.method == ImageMethod::nearest_fluid,"Expected a single outward donor");
    check(std::abs(single.wall_ratio - 1.0/3.0) < tolerance,"Unexpected projected donor distance");

    for (int sign : {-1,1}) {
        auto const aligned = center + amrex::IntVect(0,0,sign);
        tag(aligned) = regular_cell;
        auto const tie = make_image_stencil(center,{1,1,1},{0.05,0,sign*0.1},{1,0,0},tags.const_array());
        check(tie.method == ImageMethod::nearest_fluid && tie.donors[0] == aligned,
              "Equal-distance fallback must prefer the outward ray in either direction");
        tag(aligned) = solid_cell;
    }
    tag(donor) = solid_cell;
    const auto empty = make_image_stencil(center,spacing,wall_to_cell,{1,0,0},tags.const_array());
    check(empty.method == ImageMethod::wall_value,"Expected the wall-value fallback");
    check(empty.velocity(velocity.const_array(),0,wall[0]) == static_cast<Real>(wall[0]),
          "Wall-value fallback did not recover the wall velocity");
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    try {
        check_stencils();
    } catch (...) {
        amrex::Finalize();
        throw;
    }
    amrex::Finalize();
    return 0;
}
