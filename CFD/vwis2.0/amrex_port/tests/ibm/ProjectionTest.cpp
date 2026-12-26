#include "AVWiSIBProjection.H"
#include "AVWiSIBWall.H"

#include <AMReX.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using namespace amrex;
using Faces = Array<MultiFab,3>;
using Cell = GpuArray<int,3>;

constexpr Real time_step = 0.073;
constexpr double tolerance = sizeof(Real) == sizeof(double) ? 2e-10 : 2e-4;
constexpr double epsilon = std::numeric_limits<Real>::epsilon();

struct Problem {
    GpuArray<Real,3> h, velocity;
    bool moving, weighted;
};

AMREX_GPU_HOST_DEVICE
int wrap_z(int z)
{
    return (z+9)%9;
}

AMREX_GPU_HOST_DEVICE
bool solid(Cell const& c, bool moving)
{
    int const z = wrap_z(c[2]);
    int const last_x = moving && z == 0 ? 6 : 7;
    return c[0] >= 4 && c[0] <= last_x && c[1] >= 3 && c[1] <= 6 &&
        (moving ? z >= 7 || z <= 2 : z >= 2 && z <= 5);
}

AMREX_GPU_HOST_DEVICE
Real exact_pressure(Cell const& c)
{
    return Real(0.23) + Real(0.017)*c[0] + Real(0.006)*c[1]*c[1] -
        Real(0.023)*wrap_z(c[2]) + Real(0.012)*c[0]*c[1];
}

// A discrete streamfunction gives the x/y flux exactly zero net outflow in
// each cell, while its linear portion matches the rigid-body velocity.
AMREX_GPU_HOST_DEVICE
Real streamfunction(int x, int y, Problem const& problem)
{
    int const interior = y != 0 && y != 10;
    return problem.velocity[0]*y*problem.h[1] -
        problem.velocity[1]*x*problem.h[0]*interior;
}

AMREX_GPU_HOST_DEVICE
Real exact_face(Cell const& c, int d, Problem const& problem)
{
    auto const h = problem.h;
    if (d == 0) {
        Real const bypass = c[1] == 0 || c[1] == 9 ? Real(0.13)*h[1] : 0;
        return (streamfunction(c[0],c[1]+1,problem) -
                streamfunction(c[0],c[1],problem) + bypass)*h[2];
    }
    if (d == 1) {
        return (streamfunction(c[0],c[1],problem) -
                streamfunction(c[0]+1,c[1],problem))*h[2];
    }
    return problem.velocity[2]*h[0]*h[1];
}

AMREX_GPU_HOST_DEVICE
Real exact_mobility(Cell const& right, int d, Problem const& problem)
{
    if (!problem.weighted || (d == 0 && right[0] == 0) ||
        (d == 1 && (right[1] == 0 || right[1] == 10))) return Real(1);
    int const value = (right[0] + 3*right[1] + 5*wrap_z(right[2]) + d)%7;
    return Real(1 + value)/7;
}

AMREX_GPU_HOST_DEVICE
Real predicted_face(Cell const& right, int d, Problem const& problem)
{
    Real const target = exact_face(right,d,problem);
    auto const h = problem.h;
    Real const area = h[(d+1)%3]*h[(d+2)%3];
    if (d == 0 && right[0] == 0) return target;
    if (d == 1 && (right[1] == 0 || right[1] == 10)) return Real(-0.19);

    auto left = right;
    --left[d];
    if (d == 0 && right[0] == 12) {
        return target-time_step*exact_mobility(right,d,problem)*area*exact_pressure(left)/(Real(0.5)*h[0]);
    }
    if (solid(left,problem.moving) || solid(right,problem.moving)) return target+Real(0.11);
    return target+time_step*exact_mobility(right,d,problem)*area*(exact_pressure(right)-exact_pressure(left))/h[d];
}

void check(bool condition, char const* message)
{
    if (!condition) throw std::runtime_error(message);
}

template <typename Run>
void check_failure(Run&& run, char const* expected)
{
    try {
        run();
    } catch (std::runtime_error const& error) {
        check(std::string(error.what()).find(expected) != std::string::npos,error.what());
        return;
    }
    throw std::runtime_error("IBM projection accepted invalid input or a failed solve");
}

void check_cells(MultiFab const& pressure, Faces const& flux, Problem const& problem,
                 avwis::ibm::ProjectionReport const& report)
{
    auto const h = problem.h;
    Real const volume = h[0]*h[1]*h[2];
    ReduceOps<ReduceOpMax,ReduceOpMax> reduce;
    ReduceData<double,double> data(reduce);
    using Tuple = decltype(data)::Type;
    for (MFIter mfi(pressure,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const p = pressure.const_array(mfi);
        auto const x = flux[0].const_array(mfi);
        auto const y = flux[1].const_array(mfi);
        auto const z = flux[2].const_array(mfi);
        reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept -> Tuple {
            Cell const cell{i+2,j-3,k+4};
            if (solid(cell,problem.moving)) return {0,std::abs(p(i,j,k))};
            double const divergence = (x(i+1,j,k)-x(i,j,k) +
                                       y(i,j+1,k)-y(i,j,k) +
                                       z(i,j,k+1)-z(i,j,k))/volume;
            return {std::abs(divergence),std::abs(p(i,j,k)-exact_pressure(cell))};
        });
    }
    auto const local = data.value();
    double errors[]{amrex::get<0>(local),amrex::get<1>(local)};
    ParallelDescriptor::ReduceRealMax(errors,2);
    check(errors[0] <= tolerance*(1+10*epsilon),"independent fluid divergence exceeds tolerance");
    check(std::abs(errors[0]-report.divergence) <= 30*epsilon,
          "reported and independently recomputed divergences differ");
    check(errors[1] <= 30*tolerance,"pressure differs from the manufactured pressure or solid zero");
}

void check_faces(Faces const& flux, Problem const& problem, double reported_wall_error)
{
    double wall_error = 0;
    for (int d = 0; d < 3; ++d) {
        ReduceOps<ReduceOpMax,ReduceOpMax,ReduceOpSum,ReduceOpSum> reduce;
        ReduceData<double,double,int,int> data(reduce);
        using Tuple = decltype(data)::Type;
        for (MFIter mfi(flux[d],TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const q = flux[d].const_array(mfi);
            reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept -> Tuple {
                Cell const right{i+2,j-3,k+4};
                auto left = right;
                --left[d];
                bool const boundary = (d == 0 && (right[0] == 0 || right[0] == 12)) ||
                                      (d == 1 && (right[1] == 0 || right[1] == 10));
                bool const interface = !boundary && solid(left,problem.moving) != solid(right,problem.moving);
                Real const expected_wall = problem.velocity[d]*problem.h[(d+1)%3]*problem.h[(d+2)%3];
                return {std::abs(q(i,j,k)-exact_face(right,d,problem)),
                        interface ? std::abs(q(i,j,k)-expected_wall) : 0,
                        interface,interface && d == 2 && right[2] == 0};
            });
        }
        auto const local = data.value();
        double errors[]{amrex::get<0>(local),amrex::get<1>(local)};
        int counts[]{amrex::get<2>(local),amrex::get<3>(local)};
        ParallelDescriptor::ReduceRealMax(errors,2);
        ParallelDescriptor::ReduceIntSum(counts,2);
        check(errors[0] <= tolerance,"face flux differs from the manufactured solenoidal flux");
        check(counts[0] > 0,"manufactured body did not exercise an interface in the tested direction");
        if (d == 2 && problem.moving) check(counts[1] > 0,"periodic seam has no fluid-solid face");
        if (errors[1] > wall_error) wall_error = errors[1];
    }
    check(wall_error <= 8*epsilon && std::abs(wall_error-reported_wall_error) <= 8*epsilon,
          "incorrect wall-normal face flux");
}

void run_projection(bool moving, bool weighted = false)
{
    Box const domain({-2,3,-4},{9,12,4});
    RealBox const physical({0,0,0},{1.8,2.2,0.9});
    Geometry const geometry(domain,&physical,0,Array<int,3>{0,0,1}.data());
    Problem const problem{geometry.CellSizeArray(),
        moving ? GpuArray<Real,3>{Real(-0.28),Real(0.17),Real(-0.09)} : GpuArray<Real,3>{}, moving,weighted};
    std::array<double,3> const velocity{problem.velocity[0],problem.velocity[1],problem.velocity[2]};
    BoxArray boxes(domain);
    boxes.maxSize(4);
    DistributionMapping const distribution(boxes);
    MultiFab tags(boxes,distribution,1,1);
    MultiFab pressure(boxes,distribution,1,1);
    Faces flux, mobility;
    for (MFIter mfi(tags,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const mask = tags.array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            Cell const cell{i+2,j-3,k+4};
            Real tag = 0;
            for (int d = 0; d < 3; ++d) {
                auto lo = cell, hi = cell;
                --lo[d];
                ++hi[d];
                if (solid(lo,moving) || solid(hi,moving)) tag = 1;
            }
            mask(i,j,k) = solid(cell,moving) ? 3 : tag;
        });
    }
    tags.FillBoundary(geometry.periodicity());
    for (int d = 0; d < 3; ++d) {
        flux[d].define(amrex::convert(boxes,IntVect::TheDimensionVector(d)),distribution,1,1);
        mobility[d].define(flux[d].boxArray(),distribution,1,0);
        for (MFIter mfi(flux[d],TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const q = flux[d].array(mfi);
            auto const m = mobility[d].array(mfi);
            ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                q(i,j,k) = predicted_face({i+2,j-3,k+4},d,problem);
                m(i,j,k) = exact_mobility({i+2,j-3,k+4},d,problem);
            });
        }
    }

    pressure.setVal(97);
    if (!moving) {
        double const flux_norm = flux[0].norm1(0);
        check_failure([&] { avwis::ibm::project(geometry,tags,flux,pressure,velocity,time_step,tolerance,1); },
                      "did not converge in 1 iterations");
        check(pressure.min(0) == 97 && pressure.max(0) == 97 && flux[0].norm1(0) == flux_norm,
              "failed projection changed its input fields");
        check_failure([&] { avwis::ibm::project(geometry,tags,flux,pressure,velocity,0,tolerance,2000); },
                      "positive finite time step");
        MultiFab alias(tags,make_alias,0,1);
        auto const tag_sum = tags.sum(0);
        check_failure([&] {
            avwis::ibm::project(geometry,tags,flux,alias,velocity,time_step,tolerance,2000);
        },"disjoint tag and pressure storage");
        check(tags.sum(0) == tag_sum,"rejected pressure alias changed tags");

        MultiFab invalid_tags(boxes,distribution,1,1);
        invalid_tags.setVal(2);
        check_failure([&] {
            avwis::ibm::project(geometry,invalid_tags,flux,pressure,velocity,time_step,tolerance,2000);
        },"invalid tags");
    }

    avwis::ibm::detail::WallTable const walls({avwis::ibm::detail::wall_field(geometry,velocity,{})});
    auto const solve = [&] {
        if (!weighted) return avwis::ibm::project(geometry,tags,flux,pressure,velocity,time_step,tolerance,2000);
        return avwis::ibm::detail::project_bodies(geometry,tags,flux,pressure,walls,time_step,
                                                   tolerance,2000,nullptr,&mobility);
    };
    auto const report = solve();
    check(report.iterations > 0 && report.initial_divergence > 100*tolerance,
          "manufactured flux did not exercise the pressure solve");
    check_cells(pressure,flux,problem,report);
    check_faces(flux,problem,report.wall_flux_error);

    double expected_inlet = 0;
    for (int j = 0; j < 10; ++j) expected_inlet += 9*exact_face({0,j,0},0,problem);
    check(std::abs(report.inlet_flux-expected_inlet) <= 90*epsilon &&
          std::abs(report.outlet_flux-expected_inlet) <= tolerance,
          "reported inlet and outlet totals fail the signed global mass balance");

    auto const repeat = solve();
    check(repeat.iterations == 0 && pressure.norminf() == 0,
          "a second projection of the accepted flux did not return a zero pressure increment");

    if (weighted) {
        Faces empty;
        check_failure([&] {
            avwis::ibm::detail::project_bodies(geometry,tags,flux,pressure,walls,time_step,tolerance,2000,nullptr,&empty);
        },"Invalid IBM projection mobility layout");
        for (Real invalid : {Real(0),Real(1.01),std::numeric_limits<Real>::quiet_NaN()}) {
            mobility[0].setVal(invalid);
            check_failure([&] {
                solve();
            },"Invalid IBM projection mobility");
        }
    }
    if (!moving) {
        flux[0].setVal(std::numeric_limits<Real>::quiet_NaN());
        check_failure([&] {
            avwis::ibm::project(geometry,tags,flux,pressure,velocity,time_step,tolerance,2000);
        },"nonfinite input face flux");
    }
    Print() << "IBM projection " << (moving ? "moving" : "stationary")
            << (weighted ? " variable mobility" : "")
            << " iterations " << report.iterations << " initial divergence " << report.initial_divergence
            << " final divergence " << report.divergence << " wall flux error " << report.wall_flux_error
            << " inlet " << report.inlet_flux << " outlet " << report.outlet_flux << '\n';
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        run_projection(false);
        run_projection(true);
        run_projection(false,true);
        run_projection(true,true);
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
