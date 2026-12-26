#include "AVWiSIBAdvance.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <cmath>
#include <stdexcept>
#include <utility>

namespace {

using namespace avwis::ibm;
using amrex::MultiFab;
constexpr double dt = 0.005;
constexpr int segments = 16;
constexpr double radius = 0.51;

void check(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

SurfaceSearch box(double a, double b, double c, double center)
{
    Surface mesh;
    mesh.points = {{-a,-b,center-c},{a,-b,center-c},{a,b,center-c},{-a,b,center-c},
                   {-a,-b,center+c},{a,-b,center+c},{a,b,center+c},{-a,b,center+c}};
    mesh.faces = {{0,2,1},{0,3,2},{4,5,6},{4,6,7},{0,1,5},{0,5,4},
                  {1,2,6},{1,6,5},{2,3,7},{2,7,6},{3,0,4},{3,4,7}};
    return SurfaceSearch(std::move(mesh));
}

SurfaceSearch cylinder()
{
    Surface mesh;
    for (double z : {-0.25,2.25}) {
        for (int i = 0; i < segments; ++i) {
            double const theta = 2*std::acos(-1.)*i/segments;
            mesh.points.push_back({radius*std::cos(theta),radius*std::sin(theta),z});
        }
    }
    for (int i = 0; i < segments; ++i) {
        int const j = (i+1)%segments;
        mesh.faces.push_back({i,j,j+segments});
        mesh.faces.push_back({i,j+segments,i+segments});
    }
    for (int i = 1; i+1 < segments; ++i) {
        mesh.faces.push_back({0,i+1,i});
        mesh.faces.push_back({segments,segments+i,segments+i+1});
    }
    return SurfaceSearch(std::move(mesh));
}

void compare(MultiFab const& a, MultiFab const& b, double tolerance)
{
    MultiFab delta(b.boxArray(),b.DistributionMap(),b.nComp(),0);
    MultiFab::Copy(delta,a,0,0,a.nComp(),0);
    MultiFab::Subtract(delta,b,0,0,b.nComp(),0);
    check(delta.is_finite(0,b.nComp(),0),"nonfinite periodic field");
    for (int n = 0; n < b.nComp(); ++n) {
        check(delta.norm0(n) <= tolerance,"inconsistent periodic rotor field");
    }
}

void compare(Advance const& a, Advance const& b)
{
    compare(a.tags(),b.tags(),0);
    compare(a.velocity(),b.velocity(),1.e-10);
    compare(a.pressure(),b.pressure(),1.e-8);
    for (int d = 0; d < 3; ++d) compare(a.flux()[d],b.flux()[d],1.e-10);
}

void run()
{
    // A nonzero index origin catches wrapping by absolute array index.
    amrex::Box const domain({-8,-8,3},{7,7,10});
    amrex::RealBox const physical({-2.,-2.,0.},{2.,2.,2.});
    amrex::Geometry const grid(domain,physical,amrex::CoordSys::cartesian,{0,0,1});
    amrex::BoxArray cells(domain);
    cells.maxSize(4);
    amrex::DistributionMapping const mapping(cells);

    // The two end caps leave one fluid cell each. An image ray across
    // the seam sees forced cells followed by solid cells. Treating the
    // ghost points as exterior would create spurious regular donors.
    for (int axis : {0,1}) {
        auto const body = box(axis == 0 ? 0.52 : 0.22,axis == 1 ? 0.52 : 0.22,0.68,1);
        Advance fixed(grid,cells,mapping,body,{}), spin(grid,cells,mapping,body,{});
        Rotor const rotor{true,{0,0,1},0,0,axis};
        auto const reference = fixed.initialize(dt);
        auto const trial = spin.initialize(dt,{},{},rotor);
        check(reference.fallback_stencils > 0 &&
              reference.fallback_stencils == trial.fallback_stencils,
              "transverse rotation changed periodic image donors");
        compare(fixed,spin);
        fixed.advance(dt,{},{});
        spin.advance(dt,{},{},rotor);
        compare(fixed,spin);
        amrex::Print() << "Axis " << axis << " periodic fallback count "
                       << trial.fallback_stencils << '\n';
    }

    // Shifting a compact z rotor and its center by one period must
    // preserve both the fluid state and the world-frame moment arms.
    auto const lower = box(0.5,0.25,0.25,0);
    auto const upper = box(0.5,0.25,0.25,2);
    Advance a(grid,cells,mapping,lower,{}), b(grid,cells,mapping,upper,{});
    Rotor one{true,{0,0,0},0.13,0.3,2};
    Rotor two{true,{0,0,2},0.13,0.3,2};
    a.initialize(dt,{},{},one);
    b.initialize(dt,{},{},two);
    compare(a,b);
    one.angle += dt*one.omega;
    two.angle += dt*two.omega;
    a.advance(dt,{},{},one);
    b.advance(dt,{},{},two);
    compare(a,b);
    auto const p = a.body_loads({one.center}).front();
    auto const q = b.body_loads({two.center}).front();
    check(std::abs(p.area-2.5) < 1.e-12 && std::abs(q.area-p.area) < 1.e-12,
          "compact rotor was clipped at the seam");
    for (int d = 0; d < 3; ++d) {
        check(std::abs(p.pressure_force[d]-q.pressure_force[d]) < 1.e-8 &&
              std::abs(p.viscous_force[d]-q.viscous_force[d]) < 1.e-8 &&
              std::abs(p.pressure_moment[d]-q.pressure_moment[d]) < 1.e-8 &&
              std::abs(p.viscous_moment[d]-q.viscous_moment[d]) < 1.e-8,
              "a periodic image changed compact-rotor loads");
    }

    // The z-spanning extrusion includes all side panels over one period
    // and neither cap. The pressure and velocity have no axial variation.
    auto const tube = cylinder();
    Advance column(grid,cells,mapping,tube,{});
    Rotor shaft{true,{0,0,1},0.07,0.2,2};
    column.initialize(dt,{},{},shaft);
    shaft.angle += dt*shaft.omega;
    column.advance(dt,{},{},shaft);
    auto const loads = column.body_loads({shaft.center}).front();
    double const perimeter = segments*2*radius*std::sin(std::acos(-1.)/segments);
    check(std::abs(loads.area-2*perimeter) < 1.e-12 &&
          column.body_projected_areas()[0][2] == 0,"spanning rotor included cap faces");
    check(std::abs(loads.pressure_force[2]) < 1.e-12 && std::abs(loads.viscous_force[2]) < 1.e-10 &&
          column.velocity().norm0(2) < 1.e-10,"spurious axial flow on a spanning cylinder");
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
