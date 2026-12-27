#include "AVWiSActuatorTransfer.H"

#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_BoxList.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace amrex;
using avwis::actuator::Transfer;
using avwis::actuator::Vec;
using DeviceVec = GpuArray<double,3>;

constexpr int point_count = 5;
using PointData = GpuArray<DeviceVec,point_count>;
constexpr double ghost_value = 3621.0;

void close(double value, double expected, char const* message)
{
    if (!(std::abs(value-expected) <= 5.e-13*std::max(1.0,std::abs(expected)))) {
        std::ostringstream error;
        error.precision(17);
        error << message << " (got " << value << ", expected " << expected << ')';
        throw std::runtime_error(error.str());
    }
}

template <typename Action>
void reject(Action const& action, char const* message)
{
    int accepted = 1;
    try { action(); }
    catch (std::invalid_argument const&) { accepted = 0; }
    ParallelDescriptor::ReduceIntMax(accepted);
    if (accepted) throw std::runtime_error(message);
}

AMREX_GPU_HOST_DEVICE
DeviceVec manufactured(DeviceVec const& p, bool quadratic) noexcept
{
    double const x = p[0], y = p[1], z = p[2];
    DeviceVec u{3 + x - 2*y + 0.25*z,
                -1 + 0.5*x + y + 2*z,
                2 - 1.25*x + 0.125*y - z};
    if (quadratic) {
        u[0] += 0.125*x*x - 0.25*y*z;
        u[1] += -0.375*y*y + 0.5*z*x;
        u[2] += 0.25*z*z - 0.125*x*y;
    }
    return u;
}

AMREX_GPU_HOST_DEVICE
DeviceVec cell_center(int i, int j, int k, IntVect const& first,
                      DeviceVec const& lo, DeviceVec const& h) noexcept
{
    return {lo[0] + (i-first[0]+0.5)*h[0], lo[1] + (j-first[1]+0.5)*h[1],
            lo[2] + (k-first[2]+0.5)*h[2]};
}

void fill_velocity(Geometry const& geometry, MultiFab& velocity, bool quadratic)
{
    auto const lo = geometry.ProbLoArray();
    auto const h = geometry.CellSizeArray();
    auto const first = geometry.Domain().smallEnd();
    velocity.setVal(ghost_value);
    for (MFIter mfi(velocity); mfi.isValid(); ++mfi) {
        auto const u = velocity.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            auto const exact = manufactured(cell_center(i,j,k,first,lo,h),quadratic);
            for (int d = 0; d < 3; ++d) u(i,j,k,d) = exact[d];
        });
    }
}

AMREX_GPU_HOST_DEVICE
double cardinal(double offset) noexcept
{
    double const x = std::abs(offset);
    if (x < 1) return 2.0/3 - x*x*(1-0.5*x);
    if (x >= 2) return 0;
    double const t = 2-x;
    return t*t*t/6;
}

struct AxisReference {
    double mass = 1;
    double mean = 0;
    double variance = 1;
};
using Reference = GpuArray<GpuArray<AxisReference,3>,point_count>;

Reference reference_moments(Geometry const& geometry, PointData const& positions, double width)
{
    Reference result{};
    if (width == 0) return result;
    auto const lo = geometry.ProbLoArray();
    auto const h = geometry.CellSizeArray();
    for (int point = 0; point < point_count; ++point) {
        for (int d = 0; d < 3; ++d) {
            // Enumerate all cell centers and measure the raw kernel's mean
            // and variance in scale units independently of the stencil bounds.
            double mass = 0, sum = 0, squares = 0;
            for (int i = 0; i < geometry.Domain().length(d); ++i) {
                double const x = lo[d]+(i+0.5)*h[d];
                double const distance = (x-positions[point][d])/width;
                double const w = cardinal(distance);
                mass += w;
                sum += w*distance;
                squares += w*distance*distance;
            }
            double const mean = sum/mass;
            result[point][d] = {mass,mean,squares/mass-mean*mean};
        }
    }
    return result;
}

AMREX_GPU_HOST_DEVICE
double reference_weight(DeviceVec const& cell, DeviceVec const& point, DeviceVec const& h,
                        GpuArray<AxisReference,3> const& moments, double width) noexcept
{
    double weight = 1;
    for (int d = 0; d < 3; ++d) {
        auto const& axis = moments[d];
        double const distance = (cell[d]-point[d])/(width > 0 ? width : h[d]);
        double const shift = 1-axis.mean*(distance-axis.mean)/axis.variance;
        weight *= cardinal(distance)/axis.mass*shift;
    }
    return weight;
}

DeviceVec reference_quadratic(Geometry const& geometry, DeviceVec const& point,
                              GpuArray<AxisReference,3> const& moments, double width)
{
    auto const lo = geometry.ProbLoArray();
    auto const h = geometry.CellSizeArray();
    auto const first = geometry.Domain().smallEnd();
    DeviceVec result{};
    for (BoxIterator it(geometry.Domain()); it.ok(); ++it) {
        auto const cell = it();
        auto const x = cell_center(cell[0],cell[1],cell[2],first,lo,h);
        double const w = reference_weight(x,point,h,moments,width);
        auto const u = manufactured(x,true);
        for (int d = 0; d < 3; ++d) result[d] += w*u[d];
    }
    return result;
}

AMREX_GPU_HOST_DEVICE
DeviceVec cross(DeviceVec const& r, DeviceVec const& f) noexcept
{
    return {r[1]*f[2]-r[2]*f[1], r[2]*f[0]-r[0]*f[2], r[0]*f[1]-r[1]*f[0]};
}

void audit_spread(Geometry const& geometry, MultiFab const& velocity, MultiFab const& acceleration,
                  PointData const& positions, PointData const& forces, DeviceVec origin,
                  std::vector<Vec> const& sampled, Reference const& moments, double width)
{
    auto const lo = geometry.ProbLoArray();
    auto const h = geometry.CellSizeArray();
    auto const first = geometry.Domain().smallEnd();
    double const volume = h[0]*h[1]*h[2];
    ReduceOps<ReduceOpSum,ReduceOpSum,ReduceOpSum,ReduceOpSum,ReduceOpSum,ReduceOpSum,
              ReduceOpSum,ReduceOpMax> reduce;
    ReduceData<double,double,double,double,double,double,double,double> data(reduce);
    using Tuple = decltype(data)::Type;
    for (MFIter mfi(acceleration); mfi.isValid(); ++mfi) {
        auto const a = acceleration.const_array(mfi);
        auto const u = velocity.const_array(mfi);
        auto const valid = mfi.validbox();
        reduce.eval(acceleration[mfi].box(),data,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Tuple {
            auto const p = cell_center(i,j,k,first,lo,h);
            bool const ghost = !valid.contains(IntVect(i,j,k));
            DeviceVec expected{};
            if (ghost) {
                for (int d = 0; d < 3; ++d) expected[d] = ghost_value;
            } else {
                for (int point = 0; point < point_count; ++point) {
                    double const weight = reference_weight(p,positions[point],h,moments[point],width);
                    for (int d = 0; d < 3; ++d) expected[d] += weight*forces[point][d]/volume;
                }
            }
            double error = 0, power = 0;
            DeviceVec force{}, arm{};
            for (int d = 0; d < 3; ++d) {
                double const observed = a(i,j,k,d);
                double const delta = std::abs(expected[d]-observed);
                // An invalid value must reach the max reduction as a failure.
                if (!(delta < 1.e99)) error = 1.e99;
                if (delta > error) error = delta;
                if (!ghost) {
                    force[d] = observed*volume;
                    arm[d] = p[d]-origin[d];
                    power += force[d]*u(i,j,k,d);
                }
            }
            auto const torque = cross(arm,force);
            return {force[0],force[1],force[2],torque[0],torque[1],torque[2],power,error};
        });
    }

    auto const values = data.value();
    double totals[]{amrex::get<0>(values),amrex::get<1>(values),amrex::get<2>(values),
                    amrex::get<3>(values),amrex::get<4>(values),amrex::get<5>(values),
                    amrex::get<6>(values)};
    double error = amrex::get<7>(values);
    ParallelDescriptor::ReduceRealSum(totals,7);
    ParallelDescriptor::ReduceRealMax(error);
    close(error,0,"wrong acceleration or ghost value");
    double expected[7]{};
    for (std::size_t point = 0; point < sampled.size(); ++point) {
        DeviceVec arm{};
        for (int d = 0; d < 3; ++d) arm[d] = positions[point][d]-origin[d];
        auto const torque = cross(arm,forces[point]);
        for (int d = 0; d < 3; ++d) {
            expected[d] += forces[point][d];
            expected[3+d] += torque[d];
            expected[6] += forces[point][d]*sampled[point][d];
        }
    }
    for (int d = 0; d < 3; ++d) {
        close(totals[d],expected[d],"net force is not conserved");
        close(totals[3+d],expected[3+d],"net torque is not conserved");
    }
    close(totals[6],expected[6],"grid and point power differ");
}

void verify(Geometry const& geometry, BoxArray const& boxes, double width = 0)
{
    Vector<int> owners(boxes.size());
    for (int i = 0; i < boxes.size(); ++i) owners[i] = i%ParallelDescriptor::NProcs();
    DistributionMapping const mapping(std::move(owners));
    MultiFab velocity(boxes,mapping,3,1), acceleration(boxes,mapping,3,1);
    auto const lo = geometry.ProbLoArray();
    auto const h = geometry.CellSizeArray();
    // The first three supports overlap across both split planes. Two of their
    // centers coincide. The last two reach the permitted boundary margin.
    PointData points{}, forces{};
    std::array<Vec,point_count> grid_points{{{4.75,4.5,4.25}, {5.125,4.125,4.5},
                                            {5.125,4.125,4.5}, {2,2,2}, {11,9,7}}};
    if (width > 0) {
        grid_points[0][0] = 5.75;
        grid_points[1][0] = grid_points[2][0] = 7.125;
    }
    std::vector<Vec> const input_forces{{2.25,-1.5,0.75},{-0.25,1,2.5}, {1,0.5,-2},
                                        {-1.5,0.125,1.5},{2,3.25,0.125}};
    std::vector<Vec> positions(point_count);
    for (int point = 0; point < point_count; ++point) {
        for (int d = 0; d < 3; ++d) {
            double x = lo[d]+grid_points[point][d]*h[d];
            if (width > 0 && point == point_count-2) x = lo[d]+2*width;
            if (width > 0 && point == point_count-1) x = geometry.ProbHi(d)-2*width;
            positions[point][d] = points[point][d] = x;
            forces[point][d] = input_forces[point][d];
        }
    }
    auto const moments = reference_moments(geometry,points,width);
    Transfer const transfer(geometry,velocity,positions,width);
    velocity.setVal(1.75);
    Gpu::streamSynchronizeAll();
    for (auto const& sample : transfer.sample(velocity)) {
        for (double value : sample) close(value,1.75,"wrong constant velocity sample");
    }
    std::vector<Vec> samples;
    for (bool quadratic : {false,true}) {
        fill_velocity(geometry,velocity,quadratic);
        samples = transfer.sample(velocity);
        if (samples.size() != point_count) throw std::runtime_error("wrong actuator sample count");
        for (int point = 0; point < point_count; ++point) {
            auto exact = manufactured(points[point],quadratic);
            if (quadratic && width > 0) {
                exact = reference_quadratic(geometry,points[point],moments[point],width);
            } else if (quadratic) {
                // The cell-scale cubic spline has second central moment h²/3.
                exact[0] += 0.125*h[0]*h[0]/3;
                exact[1] -= 0.375*h[1]*h[1]/3;
                exact[2] += 0.25*h[2]*h[2]/3;
            }
            for (int d = 0; d < 3; ++d) {
                close(samples[point][d],exact[d],"wrong sample in manufactured velocity");
            }
        }
    }
    DeviceVec const origin{0.75,-1.25,3.125};
    acceleration.setVal(ghost_value);
    transfer.spread(input_forces,acceleration);
    audit_spread(geometry,velocity,acceleration,points,forces,origin,samples,moments,width);

    Transfer const empty(geometry,velocity,{},width);
    if (!empty.sample(velocity).empty()) throw std::runtime_error("unexpected sample for empty points");
    empty.spread({},acceleration);
    audit_spread(geometry,velocity,acceleration,points,PointData{},origin,{},moments,width);

    for (int d = 0; d < 3; ++d) {
        double const margin = width > 0 ? 2*width-0.125*h[d] : 1.875*h[d];
        for (double coordinate : {lo[d]+margin, geometry.ProbHi(d)-margin}) {
            auto candidate = positions.front();
            candidate[d] = coordinate;
            reject([&] { Transfer invalid(geometry,velocity,{candidate},width); },
                   "accepted truncated support");
        }
    }
    auto bad = positions.front();
    bad[2] = std::numeric_limits<double>::quiet_NaN();
    reject([&] { Transfer invalid(geometry,velocity,{bad},width); }, "accepted a nonfinite position");
    if (width > 0) {
        for (double invalid_width : {-width, std::numeric_limits<double>::infinity(),
                                     std::numeric_limits<double>::quiet_NaN(), 0.5*h[2], 1.e90}) {
            reject([&] { Transfer invalid(geometry,velocity,positions,invalid_width); },
                   "accepted an invalid physical kernel width");
        }
    }
    reject([&] { transfer.spread({},acceleration); }, "accepted the wrong number of forces");
    auto bad_forces = input_forces;
    bad_forces.back()[1] = std::numeric_limits<double>::infinity();
    reject([&] { transfer.spread(bad_forces,acceleration); }, "accepted a nonfinite force");
}

void run()
{
    Box const domain({-3,5,-2},{9,15,6});
    RealBox const physical({-1.5,2.,-3.5},{0.125,4.75,1.});
    Geometry const geometry(domain,physical,CoordSys::cartesian,{0,0,1});
    RealBox const wide_physical({-1.5,2.,-3.5},{1.75,6.125,1.});
    Geometry const wide_geometry(domain,wide_physical,CoordSys::cartesian,{0,0,1});
    double constexpr width = 0.6875;
    verify(geometry,BoxArray(domain));
    verify(wide_geometry,BoxArray(domain),width);

    BoxList split;
    split.push_back(Box({-3,5,-2},{1,15,6}));
    split.push_back(Box({2,5,-2},{9,8,6}));
    split.push_back(Box({2,9,-2},{9,15,6}));
    BoxArray const split_boxes(std::move(split));
    verify(geometry,split_boxes);
    verify(wide_geometry,split_boxes,width);
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv,false);
    int result = 0;
    try { run(); }
    catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        result = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(result);
    amrex::Finalize();
    return result;
}
