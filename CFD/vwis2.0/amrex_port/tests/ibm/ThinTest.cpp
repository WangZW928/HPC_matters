#include "AVWiSIBAdvance.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace avwis::ibm;
constexpr double dt = 0.005;
constexpr double h = 0.25;

void check(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

template<class Call>
void rejected(Call const& call, char const* message)
{
    int failed = 0;
    try {
        call();
    } catch (std::invalid_argument const&) {
        failed = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMin(failed);
    check(failed != 0,message);
}

SurfaceSearch slab(double a, double b = 0.55, double c = 0.55)
{
    Surface mesh;
    mesh.points = {{-a,-b,1-c},{a,-b,1-c},{a,b,1-c},{-a,b,1-c},
                   {-a,-b,1+c},{a,-b,1+c},{a,b,1+c},{-a,b,1+c}};
    mesh.faces = {{0,2,1},{0,3,2},{4,5,6},{4,6,7},{0,1,5},{0,5,4},
                  {1,2,6},{1,6,5},{2,3,7},{2,7,6},{3,0,4},{3,4,7}};
    return SurfaceSearch(std::move(mesh));
}

void check_segments(SurfaceSearch const& plate)
{
    Vec const a{-0.125,0,1}, b{0.125,0,1};
    check(!plate.inside(a) && !plate.inside(b) && plate.crosses(a,b) && plate.crosses(b,a),
          "missed two crossings on shared triangle edges");
    check(plate.crosses(a,{0,0,1}) && !plate.crosses(a,{-0.02,0,1}),
          "incorrect interior or endpoint crossing");
    check(!plate.crosses({-0.02,0,1},{-0.02,0.1,1}) && !plate.crosses(a,a) &&
          !plate.crosses({-1,0.56,1},{1,0.56,1}),"coplanar, collapsed or exterior segment");
    rejected([&] { plate.crosses(a,{0,std::numeric_limits<double>::infinity(),1}); },
             "nonfinite query accepted");
    Surface mesh;
    mesh.points = {{0,0,0},{0,1,0},{0,0,1}};
    mesh.faces = {{0,1,2}};
    SurfaceSearch const triangle(std::move(mesh));
    check(triangle.crosses({-1,0,0},{1,0,0}) && triangle.crosses({-1,0.25,0.25},{1,0.25,0.25}) &&
          !triangle.crosses({-1,0.9,0.9},{1,0.9,0.9}),"triangle vertex or edge inclusion");
}

// The x segments cross on four by four faces. Diagonals extend the
// supplemented band to six by six centers in each of the two x layers.
void check_slab(Advance const& flow, AdvanceReport const& report, int face, double speed)
{
    check(report.solid == 0 && report.forced == 72 && report.thin_faces == 16 &&
          report.thin_forced == 72 && report.projection.wall_flux_error == 0 &&
          report.projection.divergence <= 1.e-10,"wrong supplemental counts or projection");
    amrex::ReduceOps<amrex::ReduceOpMax> reduce;
    amrex::ReduceData<int> data(reduce);
    using Tuple = decltype(data)::Type;
    for (amrex::MFIter mfi(flow.tags()); mfi.isValid(); ++mfi) {
        auto const tag = flow.tags().const_array(mfi);
        auto const q = flow.flux()[0].const_array(mfi);
        reduce.eval(mfi.validbox(),data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
            bool const forced = (i == face-1 || i == face) && j >= 5 && j <= 10 && k >= 1 && k <= 6;
            bool const cut = i == face && j >= 6 && j <= 9 && k >= 2 && k <= 5;
            return {tag(i,j,k) != int(forced) || (cut && std::abs(q(i,j,k)-speed*h*h) > 1.e-14)};
        });
    }
    int invalid = amrex::get<0>(data.value());
    amrex::ParallelDescriptor::ReduceIntMax(invalid);
    check(!invalid,"incorrect thin forcing stencil or flux leakage across the plate");
}

void check_pressure_jump(amrex::Geometry const& grid, SurfaceSearch const& plate, Advance const& flow)
{
    auto const& tags = flow.tags();
    amrex::MultiFab pressure(tags.boxArray(),tags.DistributionMap(),1,1);
    amrex::MultiFab velocity(tags.boxArray(),tags.DistributionMap(),3,1);
    velocity.setVal(0);
    for (amrex::MFIter mfi(pressure); mfi.isValid(); ++mfi) {
        auto const p = pressure.array(mfi);
        amrex::ParallelFor(mfi.fabbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            p(i,j,k) = i < 8 ? 5 : 2;
        });
    }
    auto const loads = integrate_loads(grid,plate,{},{},{0,0,1},tags,velocity,pressure,0.01);
    check(std::abs(loads.area-2*(1.1*1.1+2*0.04*1.1)) < 1.e-12 &&
          std::abs(loads.pressure_force[0]-3*1.1*1.1) < 1.e-12,
          "closed thin-body pressure jump or area");
    for (int d = 0; d < 3; ++d) {
        check(std::abs(loads.pressure_moment[d]) < 1.e-12 &&
              std::abs(loads.viscous_force[d]) < 1.e-12,"unexpected thin-body moment or shear");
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
    auto const plate = slab(0.02);
    check_segments(plate);
    Advance disabled(grid,cells,mapping,plate,{});
    rejected([&] { disabled.initialize(dt); },"thin supplement should be opt-in");
    auto const tiny = slab(0.01,0.01,0.01);
    Advance unresolved(grid,cells,mapping,std::vector<Body>{{"tiny",&tiny,true}},{});
    rejected([&] { unresolved.initialize(dt); },"diagonal-only body has no blocked grid face");

    AdvanceOptions options;
    options.persistent_increment = true;
    Advance flow(grid,cells,mapping,std::vector<Body>{{"plate",&plate,true}},options);
    auto const start = flow.initialize(dt);
    check_slab(flow,start,8,0);
    check_pressure_jump(grid,plate,flow);
    flow.trial(dt,{-h,0,0},{-0.2,0,0});
    flow.reject_trial();
    check_slab(flow,start,8,0);
    auto const moved = flow.advance(dt,{h,0,0},{0.2,0,0});
    check_slab(flow,moved,9,0.2);
    auto const back = flow.advance(dt,{},{-0.2,0,0});
    check_slab(flow,back,8,-0.2);

    // The two thin instances share a reference search, not a wall speed.
    Advance both(grid,cells,mapping,std::vector<Body>{{"a",&plate,true},{"b",&plate,true}},{});
    auto const pair = both.initialize_bodies(dt,{{{-0.75,0,0},{0.2,0,0}},{{0.75,0,0},{-0.3,0,0}}});
    check(pair.thin_faces == 32 && pair.thin_forced == 144,"wrong global thin-face counts");
    amrex::ReduceOps<amrex::ReduceOpMax> reduce;
    amrex::ReduceData<int> data(reduce);
    using Tuple = decltype(data)::Type;
    for (amrex::MFIter mfi(both.tags()); mfi.isValid(); ++mfi) {
        auto const q = both.flux()[0].const_array(mfi);
        reduce.eval(mfi.validbox(),data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
            if ((i != 5 && i != 11) || j < 6 || j > 9 || k < 2 || k > 5) return {0};
            return {std::abs(q(i,j,k)-(i == 5 ? 0.2 : -0.3)*h*h) > 1.e-14};
        });
    }
    int invalid = amrex::get<0>(data.value());
    amrex::ParallelDescriptor::ReduceIntMax(invalid);
    check(!invalid,"thin-face owner selected another wall speed");

    // A thin disk crossing the periodic seam must block the shared
    // boundary face, never a chord through the middle of the domain.
    auto const disk = slab(0.55,0.55,0.02);
    Advance seam(grid,cells,mapping,std::vector<Body>{{"seam",&disk,true}},{});
    auto const z = seam.initialize(dt,{0,0,-1},{0,0,0.2});
    check(z.thin_faces == 16 && z.thin_forced == 72 && z.projection.wall_flux_error == 0,
          "periodic thin plate has inconsistent cuts");
    auto const thick = slab(0.22);
    Advance resolved(grid,cells,mapping,std::vector<Body>{{"thick",&thick,true}},{});
    auto const volume = resolved.initialize(dt);
    check(volume.solid == 32 && volume.thin_faces == 0,"thin mode lost resolved solid centers");
    amrex::Print() << "Thin plate faces " << start.thin_faces << ", forced " << start.thin_forced
                   << ", divergence " << start.projection.divergence << '\n';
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
