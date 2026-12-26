#include "AVWiSIBInterpolation.H"
#include "AVWiSIBWallFunction.H"

#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Print.H>

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_BaseFab.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_FArrayBox.H>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <vector>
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
    check(std::abs(triangle.sb-std::hypot(0.08,0.02,0.01)) < tolerance &&
          std::abs(triangle.sb/triangle.sc-triangle.wall_ratio) < tolerance,"Invalid image distances");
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
    check(std::abs(single.sb-0.1) < tolerance && std::abs(single.sc-0.3) < tolerance,
          "Invalid single-donor distances");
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

struct Sample {
    Real nu, ks, sc, sb;
    WallVector ua, uc, normal;
    bool valid;
};

void check_wall_profiles()
{
    WallVector const wall{0.3,-0.4,0.2}, image{2.3,-1.4,0.7}, normal{0.6,0.8,0};
    std::vector<Sample> const cases{
        {0.01,0,0.2,0.04,wall,image,normal,true},
        {1.e-5,0,0.2,0.04,wall,image,normal,true},
        {1.e-5,0.01,0.2,0.04,wall,image,normal,true},
        {0.01,0.01,0.2,0.04,wall,image,normal,true},
        {1.e-5,1.e-9,0.2,0.04,wall,image,normal,true},
        {1.e-5,0.01,0.2,0,wall,image,normal,true},
        {1.e-5,0,0.2,0.04,wall,wall,normal,true},
        {1.e-5,0,0.2,0.04,{},{1,1.e-11,0},{1,0,0},true},
        {1.e-5,0.01,0.2,0.04,{},{2,-1,0.5},normal,true},
        {1.e-5,-1,0.2,0.04,wall,image,normal,false},
        {1.e-5,10,0.2,0.04,wall,image,normal,false},
        {1.e-8,0.1,0.2,0.001,wall,image,normal,false},
        {0,0,0.2,0.04,wall,image,normal,false},
        {0.01,0,0.2,0.2,wall,image,normal,false},
        {0.01,0,0.2,0.04,wall,image,{},false}
    };
    amrex::Gpu::DeviceVector<Sample> input(cases.size());
    amrex::Gpu::DeviceVector<WallProfile> output(cases.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice,cases.begin(),cases.end(),input.begin());
    auto const* data = input.data();
    auto* profile = output.data();
    amrex::ParallelFor(int(cases.size()),[=] AMREX_GPU_DEVICE (int i) noexcept {
        auto const& s = data[i];
        profile[i] = wall_function_s(s.nu,s.ks,s.sc,s.sb,s.ua,s.uc,s.normal);
    });
    std::vector<WallProfile> results(cases.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost,output.begin(),output.end(),results.begin());

    for (std::size_t i = 0; i < cases.size(); ++i) {
        auto const& s = cases[i];
        auto const& out = results[i];
        check(out.valid == s.valid,"Wall profile accepted invalid input or rejected a valid sample");
        if (!out.valid) continue;
        // Closed form of the tangential velocity ratio and friction velocity.
        Real un = 0;
        for (int d = 0; d < 3; ++d) un += (s.uc[d]-s.ua[d])*s.normal[d];
        WallVector ut{};
        for (int d = 0; d < 3; ++d) ut[d] = s.uc[d]-s.ua[d]-un*s.normal[d];
        Real const speed = std::hypot(ut[0],ut[1],ut[2]);
        Real const k = 0.033*s.ks;
        bool const rough = k > 1.e-9;
        Real const ustar = rough ? 0.4*speed/std::log(s.sc/k)
            : std::pow(speed/8.3,0.875)*std::pow(s.nu/s.sc,0.125);
        Real factor = s.sb/s.sc;
        if (s.sb*ustar > 12*s.nu) {
            factor = rough ? std::log(s.sb/k)/std::log(s.sc/k) : std::pow(factor,1./7.);
        }
        if (speed <= 1.e-10) factor = 0;
        check(std::abs(out.ustar-ustar) < 2.e-13,"Incorrect friction velocity");
        for (int d = 0; d < 3; ++d) {
            Real const expected = s.ua[d]+factor*ut[d]+s.sb/s.sc*un*s.normal[d];
            check(std::abs(out.velocity[d]-expected) < 2.e-13,"Incorrect wall profile velocity");
        }
        if (std::getenv("AVWIS_CHECK_WALL_PROFILES")) {
            std::ostringstream line;
            line << std::setprecision(17) << "wall-sample " << s.nu << ' ' << s.ks << ' ' << s.sc << ' ' << s.sb;
            for (auto const& v : {s.ua,s.uc,s.normal,out.velocity}) {
                for (int d = 0; d < 3; ++d) line << ' ' << v[d];
            }
            amrex::Print() << line.str() << ' ' << std::setprecision(17) << out.ustar << '\n';
        }
    }
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    try {
        check_stencils();
        check_wall_profiles();
    } catch (...) {
        amrex::Finalize();
        throw;
    }
    amrex::Finalize();
    return 0;
}
