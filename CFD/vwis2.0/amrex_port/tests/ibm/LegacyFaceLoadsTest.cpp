#include "AVWiSIBLegacyFaceLoads.H"

#include <AMReX.H>
#include <AMReX_Geometry.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_iMultiFab.H>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

using namespace avwis::ibm;
using namespace amrex;
constexpr double h = .125;
constexpr double a = h*h;

void check(Vec actual, Vec expected, char const* reason)
{
    for (int d = 0; d < 3; ++d) {
        if (!std::isfinite(actual[d]) || std::abs(actual[d]-expected[d]) > 1.e-12) {
            throw std::runtime_error(reason);
        }
    }
}

void fill(Geometry const& g, MultiFab& t, MultiFab& u, MultiFab& p)
{
    t.FillBoundary(g.periodicity());
    u.FillBoundary(g.periodicity());
    p.FillBoundary(g.periodicity());
}

void manufactured(Geometry const& g, MultiFab& tags, MultiFab& vel, MultiFab& pressure)
{
    // Two disjoint one-face probes with different pressures. The first
    // donor is across a box boundary. The stress has both shear components.
    iMultiFab owners(tags.boxArray(),tags.DistributionMap(),1,0);
    for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const t = tags.array(mfi);
        auto const u = vel.array(mfi);
        auto const p = pressure.array(mfi);
        auto const owner = owners.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            bool const row = j == 7 && k == 1;
            bool const forced = row && (i == 7 || i == 27);
            bool const donor = row && (i == 8 || i == 28);
            t(i,j,k) = forced ? 1 : donor ? 0 : 3;
            owner(i,j,k) = i < 20 ? 0 : 1;
            p(i,j,k) = donor ? (i == 8 ? 2 : 4) : 99;
            u(i,j,k,0) = 3*i*h;
            u(i,j,k,1) = 2*i*h;
            u(i,j,k,2) = -i*h;
        });
    }
    fill(g,tags,vel,pressure);
    Vec const center{-2.,-3.0625,-2.8125}; // first face arm (1,2,3)
    auto const first = legacy_face_loads(g,center,tags,vel,pressure,.5,&owners,0);
    auto const other = legacy_face_loads(g,center,tags,vel,pressure,.5,&owners,1);
    check(first.projected_area,{a*.5,0,0},"one exposed face");
    check(first.cartesian.pressure_force,{-2*a,0,0},"wrong pressure donor");
    check(other.cartesian.pressure_force,{-4*a,0,0},"incorrect owner filtering");
    check(first.cartesian.viscous_force,{3*a,a,-.5*a},"one-sided shear");
    check(first.cartesian.pressure_moment,{0,-6*a,4*a},"Cartesian pressure moment");
    check(first.cartesian.viscous_moment,{-4*a,9.5*a,-5*a},"Cartesian shear moment");
    check(first.native_pressure_moment,{0,6*a,-4*a},"native pressure moment sign");
    check(first.native_viscous_moment,{4*a,-9.5*a,5*a},"native shear moment sign");

    // A forced shell around a rectangular extrusion. Constant shear cancels
    // on opposite sides. Pressure is sampled one cell beyond each side.
    for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const t = tags.array(mfi);
        auto const u = vel.array(mfi);
        auto const p = pressure.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            bool const inside = i >= 12 && i <= 19 && j >= 13 && j <= 18;
            bool const outer = i == 12 || i == 19 || j == 13 || j == 18;
            t(i,j,k) = inside ? (outer ? 1 : 3) : 0;
            Real const x = (i+.5)*h-2, y = (j+.5)*h-2;
            u(i,j,k,0) = 2*x+3*y;
            u(i,j,k,1) = 2*y-x;
            u(i,j,k,2) = 0;
            p(i,j,k) = 4+2*x+3*y;
        });
    }
    fill(g,tags,vel,pressure);
    auto const prism = legacy_face_loads(g,{0,0,.25},tags,vel,pressure,.5);
    check(prism.projected_area,{24*a,32*a,0},"extrusion area");
    check(prism.cartesian.pressure_force,{-2*9*h*24*a,-3*7*h*32*a,0},"linear pressure");
    check(prism.cartesian.viscous_force,{},"constant shear must cancel");
    check(prism.cartesian.pressure_moment,{},"symmetric prism pressure moment");
    check(prism.cartesian.viscous_moment,{},"symmetric prism shear moment");
}

void compact_seam(Geometry const& g, MultiFab& tags, MultiFab& vel, MultiFab& pressure)
{
    // Two exposures of a compact body, at z = +/-h/2 in the image
    // centered at zero. The affine pressure p = 10 + 2*x drives a
    // nonzero force in x and its center of action is z = 0.
    for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const t = tags.array(mfi);
        auto const p = pressure.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            bool const row = j == 15 && (k == 0 || k == 3);
            t(i,j,k) = row && i == 15 ? 1 : row && (i == 14 || i == 16) ? 0 : 3;
            p(i,j,k) = 10+2*((i+.5)*h-2);
        });
    }
    vel.setVal(0);
    fill(g,tags,vel,pressure);
    Vec const center{0,0,-h};
    double const period = g.ProbLength(2);
    auto const reference = legacy_face_loads(g,center,tags,vel,pressure,0,nullptr,0,0)
                           .cartesian;
    auto const image = legacy_face_loads(g,{0,0,center[2]+period},tags,vel,pressure,
                                        0,nullptr,0,period).cartesian;
    auto const recentered = legacy_face_loads(g,{0,0,center[2]+period},tags,vel,pressure,
                                             0,nullptr,0,0).cartesian;
    double const fx = -8*h*a;
    check(reference.pressure_force,{fx,0,0},"compact body affine pressure force");
    check(reference.pressure_moment,{0,h*fx,.5*h*fx},"compact body unwrapped moment");
    check(image.pressure_force,reference.pressure_force,"periodic body force");
    check(image.pressure_moment,reference.pressure_moment,"periodic body moment");
    check(recentered.pressure_moment,{0,(h-period)*fx,.5*h*fx},"moment center translation");
}

void probe(char const* path, Geometry const& g, MultiFab& tags, MultiFab& vel, MultiFab& pressure)
{
    // Test-only interchange. The Python fixture rotates the PETSc arrays
    // into AMReX axes and writes native-endian rows of (u,v,w,p,tag).
    std::vector<double> host(48*32*4*5);
    std::ifstream stream(path,std::ios::binary);
    if (!stream.read(reinterpret_cast<char*>(host.data()),host.size()*sizeof(double)) ||
        stream.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("Legacy face fixture has an invalid byte count");
    }
    Gpu::DeviceVector<double> device(host.size());
    Gpu::copy(Gpu::hostToDevice,host.begin(),host.end(),device.begin());
    auto const* values = device.data();
    for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const t = tags.array(mfi);
        auto const u = vel.array(mfi);
        auto const p = pressure.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            auto const* row = values+5*((k*32+j)*48+i);
            for (int c = 0; c < 3; ++c) u(i,j,k,c) = row[c];
            p(i,j,k) = row[3];
            t(i,j,k) = row[4];
        });
    }
    fill(g,tags,vel,pressure);
    auto const r = legacy_face_loads(g,{0,0,.25},tags,vel,pressure,.01);
    auto const& c = r.cartesian;
    std::ostringstream line;
    line << std::setprecision(17) << "LEGACY_FACE";
    for (auto const& v : {r.projected_area,c.pressure_force,c.viscous_force,
                          c.pressure_moment,c.viscous_moment,
                          r.native_pressure_moment,r.native_viscous_moment}) {
        for (auto x : v) line << ' ' << x;
    }
    Print() << line.str() << '\n';
}

void run(char const* path)
{
    Box const domain({0,0,0},{47,31,3});
    RealBox const bounds({-2.,-2.,0.},{4.,2.,.5});
    Geometry const g(domain,bounds,CoordSys::cartesian,{0,0,1});
    BoxArray boxes(domain);
    boxes.maxSize(8);
    DistributionMapping const mapping(boxes);
    MultiFab t(boxes,mapping,1,1), u(boxes,mapping,3,1), p(boxes,mapping,1,1);
    manufactured(g,t,u,p);
    compact_seam(g,t,u,p);
    if (path) probe(path,g,t,u,p);
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv,false);
    int result = 0;
    try {
        if (argc > 2) throw std::invalid_argument("Use at most one legacy field file");
        run(argc == 2 ? argv[1] : nullptr);
    } catch (std::exception const& e) {
        amrex::Print() << e.what() << '\n';
        result = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(result);
    amrex::Finalize();
    return result;
}
