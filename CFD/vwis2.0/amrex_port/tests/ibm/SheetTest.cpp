#include "AVWiSIBAdvance.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace avwis::ibm;
constexpr double dt = 0.005;
constexpr double area = 1.1*1.1;

void check(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

template<class Call>
void rejected(Call const& call, char const* reason)
{
    int expected = 0;
    try {
        call();
    } catch (std::invalid_argument const& error) {
        expected = std::string(error.what()).find(reason) != std::string::npos;
    }
    amrex::ParallelDescriptor::ReduceIntMin(expected);
    check(expected != 0,reason);
}

SurfaceSearch panel(bool reverse = false, bool bent = false)
{
    Surface sheet;
    sheet.points = {{0,-0.55,0.45},{0,0.55,0.45},{0,0.55,1.55},{bent ? 0.05 : 0.,-0.55,1.55}};
    sheet.faces = {{0,1,2},{0,2,3}};
    if (reverse) {
        for (auto& tri : sheet.faces) std::swap(tri[1],tri[2]);
    }
    return SurfaceSearch(std::move(sheet));
}

// A closed shell thinner than a cell leaves an isolated fluid cavity,
// even though neither of its two shells contains a solid cell center.
SurfaceSearch cavity()
{
    Surface mesh;
    for (double a : {0.45,0.55}) {
        int const base = int(mesh.points.size());
        mesh.points.insert(mesh.points.end(),{{-a,-a,1-a},{a,-a,1-a},{a,a,1-a},{-a,a,1-a},
                                              {-a,-a,1+a},{a,-a,1+a},{a,a,1+a},{-a,a,1+a}});
        for (auto f : std::vector<Triangle>{{0,2,1},{0,3,2},{4,5,6},{4,6,7},{0,1,5},{0,5,4},
                                            {1,2,6},{1,6,5},{2,3,7},{2,7,6},{3,0,4},{3,4,7}}) {
            for (int& i : f) i += base;
            mesh.faces.push_back(f);
        }
    }
    return SurfaceSearch(std::move(mesh));
}

void check_loads(amrex::Geometry const& grid, SurfaceSearch const& sheet, amrex::MultiFab const& tags)
{
    amrex::MultiFab pressure(tags.boxArray(),tags.DistributionMap(),1,1);
    amrex::MultiFab velocity(tags.boxArray(),tags.DistributionMap(),3,1);
    velocity.setVal(0);
    pressure.setVal(4);
    auto const integrate = [&](ShearScheme scheme) {
        return integrate_loads(grid,sheet,{},{},{0,-0.25,1},tags,velocity,pressure,0.01,scheme,{},true);
    };
    auto const balanced = integrate(ShearScheme::LinearFit);
    check(std::abs(balanced.area-2*area) < 1.e-12,"two-sided wetted area");
    for (int d = 0; d < 3; ++d) {
        check(std::abs(balanced.pressure_force[d]) < 1.e-12 &&
              std::abs(balanced.pressure_moment[d]) < 1.e-12,"constant pressure did not cancel");
    }
    for (amrex::MFIter mfi(pressure); mfi.isValid(); ++mfi) {
        auto const p = pressure.array(mfi);
        auto const u = velocity.array(mfi);
        amrex::ParallelFor(mfi.fabbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            double const x = (i+0.5)*0.25-2;
            p(i,j,k) = x < 0 ? 5 : 2;
            u(i,j,k,1) = x < 0 ? -2*x : 3*x;
        });
    }
    for (auto scheme : {ShearScheme::LinearFit,ShearScheme::Quadratic}) {
        auto const result = integrate(scheme);
        for (int d = 0; d < 3; ++d) {
            check(std::abs(result.pressure_force[d]-(d == 0 ? 3*area : 0)) < 1.e-12 &&
                  std::abs(result.pressure_moment[d]-(d == 2 ? -0.75*area : 0)) < 1.e-12,
                  "wrong sheet pressure jump or moment arm");
            check(std::abs(result.viscous_force[d]-(d == 1 ? 0.05*area : 0)) < 1.e-12 &&
                  std::abs(result.viscous_moment[d]) < 1.e-12,"wrong sum of sheet shear forces");
        }
    }
}

void run()
{
    amrex::Box const domain({0,0,0},{15,15,7});
    amrex::RealBox const physical({-2.,-2.,0.},{2.,2.,2.});
    amrex::Geometry const grid(domain,physical,amrex::CoordSys::cartesian,{0,0,1});
    amrex::BoxArray cells(domain);
    cells.maxSize(4);
    amrex::DistributionMapping const mapping(cells);
    auto const sheet = panel(), reverse = panel(true), bent = panel(false,true);
    check(sheet.planar_sheet() && !bent.planar_sheet(),"sheet planarity check");
    rejected([&] { Advance off(grid,cells,mapping,sheet,{}); },"thin mode");
    rejected([&] {
        Advance curved(grid,cells,mapping,std::vector<Body>{{"bent",&bent,true}},{});
    },"planar surface");
    auto const enclosed = cavity();
    Advance isolated(grid,cells,mapping,std::vector<Body>{{"cavity",&enclosed,true}},{});
    rejected([&] { isolated.initialize(dt); },"isolates a fluid region");
    Advance flow(grid,cells,mapping,std::vector<Body>{{"sheet",&sheet,true}},{});
    auto const initial = flow.initialize(dt);
    check(initial.solid == 0 && initial.thin_faces == 16 && initial.thin_forced == 72 &&
          initial.projection.wall_flux_error == 0 && initial.projection.divergence <= 1.e-10,
          "unexpected sheet geometry or flux leakage");
    check_loads(grid,sheet,flow.tags());
    check_loads(grid,reverse,flow.tags());
    rejected([&] { flow.trial(dt,{0.125,0,0},{0.1,0,0}); },"coincides with a cell center");
    check(!flow.has_trial() && flow.displacement() == Vec{},"ambiguous cut escaped rejection");
    auto const moved = flow.advance(dt,{0.25,0,0},{0.2,0,0});
    check(moved.thin_faces == 16 && moved.projection.wall_flux_error == 0 &&
          std::abs(flow.body_loads({{0,0,1}})[0].area-2*area) < 1.e-12,"moving sheet failed");

    Advance rotating(grid,cells,mapping,std::vector<Body>{{"blade",&sheet,true}},{});
    Rotor rotor{true,{0,0,1},0.15,0.2,2};
    rotating.initialize(dt,{},{},rotor);
    rotor.angle += dt*rotor.omega;
    auto const step = rotating.advance(dt,{},{},rotor);
    check(step.thin_faces > 0 && step.projection.wall_flux_error == 0 &&
          step.projection.divergence <= 1.e-10,"oblique sheet leaked");
    auto const loads = rotating.body_loads({rotor.center});
    check(std::abs(loads.front().area-2*area) < 1.e-12,"rotated sheet area");
    amrex::Print() << "Open sheet area " << loads.front().area
                   << ", oblique divergence " << step.projection.divergence << '\n';
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        run();
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(status);
    amrex::Finalize();
    return status;
}
