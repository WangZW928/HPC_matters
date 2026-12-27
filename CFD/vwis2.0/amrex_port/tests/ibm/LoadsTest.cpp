#include "AVWiSIBLoads.H"

#include <AMReX.H>
#include <AMReX_Geometry.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using avwis::ibm::Loads;
using avwis::ibm::ShearScheme;
using avwis::ibm::Surface;
using avwis::ibm::SurfaceSearch;
using avwis::ibm::Vec;
using avwis::ibm::integrate_loads;

constexpr Vec displacement{0.125, -0.125, 0.125};
constexpr Vec moment_center{-0.5, 0.25, -0.25};
constexpr double fluid_reference_speed = 1.5;
constexpr double shear_rate = 0.8;

void check_close(double actual, double expected, char const* message)
{
    if (!std::isfinite(actual) || std::abs(actual - expected) > 2.0e-11) {
        throw std::runtime_error(std::string(message) + " (actual " + std::to_string(actual)
                                 + ", expected " + std::to_string(expected) + ")");
    }
}

void check_close(Vec const& actual, Vec const& expected, char const* message)
{
    for (int d = 0; d < 3; ++d) {
        check_close(actual[d], expected[d], message);
    }
}

Vec moment(Vec const& center, Vec const& force)
{
    Vec const arm{center[0] - moment_center[0], center[1] - moment_center[1],
                  center[2] - moment_center[2]};
    return {arm[1] * force[2] - arm[2] * force[1],
            arm[2] * force[0] - arm[0] * force[2],
            arm[0] * force[1] - arm[1] * force[0]};
}

Surface prism(std::initializer_list<double> heights, bool symmetric_sides = false)
{
    Surface surface;
    int ring = 0;
    for (double z : heights) {
        surface.points.insert(surface.points.end(),
                              {{-0.5, -0.375, z}, {0.5, -0.375, z},
                               {0.5, 0.375, z}, {-0.5, 0.375, z}});
        if (ring > 0 && !symmetric_sides) {
            int const base = 4 * (ring - 1);
            for (int corner = 0; corner < 4; ++corner) {
                int const a = base + corner;
                int const b = base + (corner + 1) % 4;
                surface.faces.push_back({a, b, b + 4});
                surface.faces.push_back({a, b + 4, a + 4});
            }
        }
        ++ring;
    }
    int const cap = 4 * (ring - 1);
    surface.faces.insert(surface.faces.end(),
                         {{0, 2, 1}, {0, 3, 2}, {cap, cap + 1, cap + 2}, {cap, cap + 2, cap + 3}});
    if (symmetric_sides) {
        // A centered fan makes each rectangular rule symmetric in both
        // tangential directions, so odd moment terms cancel in pairs.
        for (int base = 0; base < cap; base += 4) {
            for (int corner = 0; corner < 4; ++corner) {
                int const a = base + corner;
                int const b = base + (corner + 1) % 4;
                int const center = static_cast<int>(surface.points.size());
                Vec position{};
                for (int d = 0; d < 3; ++d) {
                    position[d] = (surface.points[a][d] + surface.points[b + 4][d]) / 2;
                }
                surface.points.push_back(position);
                surface.faces.insert(surface.faces.end(), {{a, b, center}, {b, b + 4, center},
                    {b + 4, a + 4, center}, {a + 4, a, center}});
            }
        }
    }
    return surface;
}

void fill_fields(amrex::Geometry const& geometry, amrex::MultiFab& tags,
                 amrex::MultiFab& velocity, amrex::MultiFab& pressure,
                 bool affine_pressure, bool compact)
{
    tags.setVal(-1, 0, 1, 1);
    auto const spacing = geometry.CellSizeArray();
    auto const lower = geometry.ProbLoArray();
    for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const tag = tags.array(mfi);
        auto const u = velocity.array(mfi);
        auto const p = pressure.array(mfi);
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            double const x = lower[0] + (i + 0.5) * spacing[0];
            double const y = lower[1] + (j + 0.5) * spacing[1];
            double const z = lower[2] + (k + 0.5) * spacing[2];
            double const dx = x > 0.125 ? x - 0.625 : -0.375 - x;
            double const dy = y > -0.125 ? y - 0.25 : -0.5 - y;
            double const distance = dx > dy ? dx : dy;
            bool const in_body_z = !compact || z > 0.875 || z < 0.125;
            tag(i, j, k) = distance <= 0 && in_body_z ? 3 : (distance < 0.25 ? 1 : 0);
            p(i, j, k) = affine_pressure ? 4 + 2 * x - 0.75 * y : 4;
            u(i, j, k, 0) = 0;
            u(i, j, k, 1) = 0;
            u(i, j, k, 2) = fluid_reference_speed + shear_rate * (distance > 0 ? distance : 0);
        });
    }
    tags.FillBoundary(geometry.periodicity());
    velocity.FillBoundary(geometry.periodicity());
    pressure.FillBoundary(geometry.periodicity());
}

double load_error(Vec const& actual, Vec const& expected)
{
    return std::hypot(actual[0] - expected[0], actual[1] - expected[1],
                      actual[2] - expected[2]);
}

void check_load_offsets(amrex::Geometry const& geometry, SurfaceSearch const& surface,
                        amrex::MultiFab const& tags, amrex::MultiFab const& velocity,
                        amrex::MultiFab const& pressure)
{
    double const h = geometry.CellSize(0);
    Vec const center{0.125, -0.125, 0.625};
    Vec const wall_speed{0, 0, fluid_reference_speed};
    double const viscosity = 0.2;
    auto const evaluate = [&](double offset, ShearScheme scheme) {
        return integrate_loads(geometry, surface, displacement, wall_speed, moment_center,
                               tags, velocity, pressure, viscosity, scheme, {}, false, offset);
    };

    for (double offset : {1., 1.5, 2.}) {
        double const d1 = offset * h;
        double const d2 = d1 + h;
        // Integer offsets sample halfway between cell centers. Interpolation
        // adds variance to the quadratic term and 3*x*variance to the cubic.
        double const variance = offset == 1.5 ? 0 : h * h / 4;
        double const a = 0.5;
        double const wall_cubic = a*a*a - d1*d2*(3*a + d1 + d2) + 3*a*variance;
        Vec const pressure_force{-2 * (2*a + wall_cubic) * 0.75 * 0.5, 0, 0};

        // Each side has relative tangential speed A + B*d + C*d^2 + D*d^3
        // after interpolation. Z caps contribute no tangential traction.
        double const A = 0.5 * variance;
        double const B = shear_rate + 0.75 * variance;
        double const C = 0.5;
        double const D = 0.25;
        double const linear_slope = B + (A*(d1+d2) + C*(d1*d1*d1 + d2*d2*d2)
                                       + D*(d1*d1*d1*d1 + d2*d2*d2*d2))
                                      / (d1*d1 + d2*d2);
        double const quadratic_slope = B + A*(d1+d2)/(d1*d2) - D*d1*d2;

        for (auto scheme : {ShearScheme::LinearFit, ShearScheme::Quadratic}) {
            auto const loads = evaluate(offset, scheme);
            double const slope = scheme == ShearScheme::LinearFit ? linear_slope : quadratic_slope;
            Vec const shear_force{0, 0, viscosity * 1.75 * slope};
            check_close(loads.area, 3.25, "offset preserves area");
            check_close(loads.pressure_force, pressure_force, "offset pressure force");
            check_close(loads.pressure_moment, moment(center, pressure_force), "offset pressure moment");
            check_close(loads.viscous_force, shear_force, "offset shear force");
            check_close(loads.viscous_moment, moment(center, shear_force), "offset shear moment");
        }
    }
    for (double offset : {0.99, 2.01, std::numeric_limits<double>::infinity(),
                          std::numeric_limits<double>::quiet_NaN()}) {
        bool rejected = false;
        try {
            evaluate(offset, ShearScheme::LinearFit);
        } catch (std::runtime_error const& error) {
            rejected = std::string(error.what()).find("load_offset must be finite and in [1, 2]")
                != std::string::npos;
        }
        if (!rejected) {
            throw std::runtime_error("invalid load offset did not produce the expected diagnostic");
        }
    }
}

void check_load_refinement()
{
    SurfaceSearch const surface(prism({0.25, 0.75}, true));
    Vec const center{0.125, -0.125, 0.625};
    Vec const wall_speed{0, 0, fluid_reference_speed};
    double const viscosity = 0.2;
    double const side_area = 1.75;
    // The X faces are at x - center.x = +/- 0.5. The manufactured
    // pressure jump is 2.25 across area 0.75*0.5. The pressure at
    // corresponding tangential locations is identical on the other opposing faces.
    Vec const pressure_force{-2.25 * 0.75 * 0.5, 0, 0};
    // The Z caps have no tangential shear. The four side faces each
    // see wall-normal slope shear_rate and tangential direction Z.
    Vec const shear_force{0, 0, viscosity * shear_rate * side_area};
    Vec const pressure_moment = moment(center, pressure_force);
    Vec const shear_moment = moment(center, shear_force);
    std::array<double, 6> previous{};
    for (int n : {32, 64, 128}) {
        amrex::Box const domain(amrex::IntVect(0, 0, 0), amrex::IntVect(n - 1, n - 1, n / 4 - 1));
        amrex::RealBox const bounds({-2, -2, 0}, {2, 2, 1});
        std::array<int, 3> const periodic{0, 0, 1};
        amrex::Geometry const geometry(domain, &bounds, amrex::CoordSys::cartesian, periodic.data());
        amrex::BoxArray boxes(domain);
        boxes.maxSize(amrex::IntVect(16, 16, 8));
        amrex::DistributionMapping const distribution(boxes);
        amrex::MultiFab tags(boxes, distribution, 1, 1);
        amrex::MultiFab velocity(boxes, distribution, 3, 1);
        amrex::MultiFab pressure(boxes, distribution, 1, 1);
        tags.setVal(-1);
        auto const lower = geometry.ProbLoArray();
        auto const h = geometry.CellSizeArray();
        for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
            auto const tag = tags.array(mfi);
            auto const u = velocity.array(mfi);
            auto const p = pressure.array(mfi);
            amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                double const x = lower[0] + (i + 0.5) * h[0] - 0.125;
                double const y = lower[1] + (j + 0.5) * h[1] + 0.125;
                double const z = lower[2] + (k + 0.5) * h[2];
                double const dx = std::abs(x) - 0.5;
                double const dy = std::abs(y) - 0.375;
                double const distance = amrex::max(dx, dy);
                tag(i, j, k) = distance <= 0 && z > 0.375 && z < 0.875 ? 3 : 0;
                double const d = amrex::max(distance, 0.0);
                p(i, j, k) = 4 + 2 * x + x * x * x;
                u(i, j, k, 0) = 0;
                u(i, j, k, 1) = 0;
                u(i, j, k, 2) = fluid_reference_speed + d * (shear_rate + d * (0.5 + 0.25 * d));
            });
        }
        tags.FillBoundary(geometry.periodicity());
        velocity.FillBoundary(geometry.periodicity());
        pressure.FillBoundary(geometry.periodicity());

        if (n == 32) {
            check_load_offsets(geometry, surface, tags, velocity, pressure);
        }
        auto const linear = integrate_loads(geometry, surface, displacement, wall_speed,
                                            moment_center, tags, velocity, pressure, viscosity);
        auto const quadratic = integrate_loads(geometry, surface, displacement, wall_speed,
                                               moment_center, tags, velocity, pressure,
                                               viscosity, ShearScheme::Quadratic);
        check_close(linear.area, 3.25, "manufactured surface area");
        check_close(quadratic.area, linear.area, "load scheme preserves area");
        check_close(quadratic.pressure_force, linear.pressure_force, "load scheme preserves pressure force");
        check_close(quadratic.pressure_moment, linear.pressure_moment, "load scheme preserves pressure moment");

        std::array<double, 6> const errors{
            load_error(linear.pressure_force, pressure_force),
            load_error(linear.pressure_moment, pressure_moment),
            load_error(linear.viscous_force, shear_force),
            load_error(linear.viscous_moment, shear_moment),
            load_error(quadratic.viscous_force, shear_force),
            load_error(quadratic.viscous_moment, shear_moment)};
        std::array<char const*, 6> const names{
            "pressure force", "pressure moment", "linear shear force", "linear shear moment",
            "quadratic shear force", "quadratic shear moment"};
        for (int i = 0; i < static_cast<int>(errors.size()); ++i) {
            amrex::Print() << "IBM load n=" << n << " " << names[i] << " error=" << errors[i];
            if (!(errors[i] > 1.0e-12) || !std::isfinite(errors[i])) {
                throw std::runtime_error(std::string(names[i]) + " refinement error is unresolved");
            }
            if (n > 32) {
                double const order = std::log2(previous[i] / errors[i]);
                amrex::Print() << " order=" << order;
                double const minimum = i == 2 || i == 3 ? 0.9 : 1.9;
                double const maximum = i == 2 || i == 3 ? 1.2 : 2.3;
                if (!(order >= minimum && order <= maximum)) {
                    throw std::runtime_error(std::string(names[i]) + " refinement order out of range");
                }
            }
            amrex::Print() << '\n';
        }
        previous = errors;
    }
    // Reject large errors that happen to decrease at the expected rate.
    std::array<double, 6> const finest_limits{0.005, 0.005, 0.014, 0.011, 0.0004, 0.0004};
    for (int i = 0; i < static_cast<int>(previous.size()); ++i) {
        if (previous[i] > finest_limits[i]) {
            throw std::runtime_error("IBM manufactured load error exceeds finest-grid bound");
        }
    }
}

void check_rotor_loads()
{
    using namespace amrex;
    Box const domain(IntVect(0,0,0),IntVect(31,31,31));
    RealBox const bounds({-2,-2,-2},{2,2,2});
    Geometry const geometry(domain,bounds,CoordSys::cartesian,{0,0,1});
    BoxArray boxes(domain);
    boxes.maxSize(8);
    DistributionMapping const distribution(boxes);
    MultiFab tags(boxes,distribution,1,1), velocity(boxes,distribution,3,1),
             pressure(boxes,distribution,1,1);
    tags.setVal(0);
    // p = 4 - 2y. An off-axis body rotates by pi/2, carrying its
    // centroid from (0,0,0.25) to (0,0,0) around (0,0.125,0.125).
    avwis::ibm::Rotor const rotor{true,{0,0.125,0.125},std::acos(-1.0)/2,1.25};
    for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const u = velocity.array(mfi);
        auto const p = pressure.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            double const y = (j+0.5)*0.125-2, z = (k+0.5)*0.125-2;
            p(i,j,k) = 4-2*y;
            u(i,j,k,0) = 0;
            u(i,j,k,1) = -1.25*(z-0.125);
            u(i,j,k,2) = 1.25*(y-0.125);
        });
    }
    pressure.FillBoundary(geometry.periodicity());
    velocity.FillBoundary(geometry.periodicity());
    SurfaceSearch const surface(prism({0,0.5}));
    for (auto scheme : {ShearScheme::LinearFit,ShearScheme::Quadratic}) {
        auto const loads = integrate_loads(geometry,surface,{},{},rotor.center,tags,
                                           velocity,pressure,0.2,scheme,rotor);
        check_close(loads.pressure_force,{0,0.75,0},"rotated pressure force");
        check_close(loads.pressure_moment,{0.09375,0,0},"rotated pressure lever");
        check_close(loads.viscous_force,{0,0,0},"co-rotation shear");
        check_close(loads.viscous_moment,{0,0,0},"co-rotation torque");
    }
}

template<class Evaluate>
void expect_plan_failure(Evaluate const& evaluate, char const* expected)
{
    std::string reason;
    try {
        evaluate();
    } catch (std::runtime_error const& failure) {
        reason = failure.what();
    }
    // A path check is local to the owning rank, but every rank must fail.
    int detailed = reason.find(expected) != std::string::npos;
    int unexpected = !detailed && reason.find("sampling plan failed on another rank") == std::string::npos;
    amrex::ParallelDescriptor::ReduceIntMax(detailed);
    amrex::ParallelDescriptor::ReduceIntMax(unexpected);
    if (unexpected || !detailed) {
        throw std::runtime_error(std::string("Expected IBM planning failure: ") + expected
                                 + ". Local diagnostic: " + reason);
    }
}

void check_occluded_loads(amrex::Geometry const& grid, amrex::MultiFab& tags,
                          amrex::MultiFab& velocity, amrex::MultiFab& pressure)
{
    // Each slab lies between adjacent z centers, so cell tags cannot
    // detect either wall. The second slab obstructs the upper cap
    // of the first through its image above the periodic seam.
    tags.setVal(0,0,1,1);
    velocity.setVal(0,0,3,1);
    pressure.setVal(1,0,1,1);
    SurfaceSearch const slab(prism({0.885,0.90}));
    auto const outer = integrate_loads(grid,slab,
                                       {},{},{},tags,velocity,pressure,0);
    check_close(outer.area,1.5525,"single thin slab remains visible");
    check_close(outer.pressure_force,{},"single thin slab constant pressure force");

    auto check_slab = [&](double lo, double hi, char const* expected) {
        auto mesh = prism({0.885,0.90});
        auto const obstruction = prism({lo,hi});
        int const offset = static_cast<int>(mesh.points.size());
        mesh.points.insert(mesh.points.end(),obstruction.points.begin(),obstruction.points.end());
        for (auto face : obstruction.faces) {
            for (int& index : face) index += offset;
            mesh.faces.push_back(face);
        }
        SurfaceSearch const surface(std::move(mesh));
        expect_plan_failure([&] {
            integrate_loads(grid, surface, {}, {}, {}, tags, velocity, pressure, 0);
        }, expected);
    };

    // The first sample is at z = 1.0875. Its upper donor is at z = 1.1875.
    check_slab(0.008,0.02,"sample path is occluded");
    check_slab(0.12,0.13,"donor path is occluded");

    // Register both slabs as instances of one search. The second displacement
    // places its obstacle below the physical seam, but its image blocks the ray.
    using avwis::ibm::detail::PlacedLoadSurface;
    auto place = [&](double dz) {
        return PlacedLoadSurface{slab,{-0.5,-0.375,0.885+dz},{0.5,0.375,0.90+dz},
                                 {0,0,dz},{},false};
    };
    auto load = [&](double dz) {
        return avwis::ibm::detail::integrate_loads(grid,{place(0),place(dz)},0,
            {},{},tags,velocity,pressure,0,ShearScheme::LinearFit);
    };
    check_close(load(0.5).area, outer.area, "distant registered body leaves the samples visible");
    for (double turns : {0., -32., 32.}) {
        expect_plan_failure([&] {
            load(turns - 0.877);
        }, "sample path is occluded by another immersed body");
    }
    // The old positive image index for this obstacle was too large to increment.
    expect_plan_failure([&] {
        load(-0x1p54);
    }, "exceed the periodic projection range");
}

void check_many_periodic_images()
{
    // The tilted cap sends its first sample across more than 4096 Z periods.
    // A wide X cell makes that projection possible even on this small grid.
    amrex::Box const domain(amrex::IntVect(0, 0, 0), amrex::IntVect(31, 31, 7));
    amrex::RealBox const bounds({-262144, -2, 0}, {262144, 2, 1});
    amrex::Geometry const grid(domain, bounds, amrex::CoordSys::cartesian, {0, 0, 1});
    amrex::BoxArray const boxes(domain);
    amrex::DistributionMapping const distribution(boxes);
    amrex::MultiFab tags(boxes, distribution, 1, 1);
    amrex::MultiFab velocity(boxes, distribution, 3, 1);
    amrex::MultiFab pressure(boxes, distribution, 1, 1);
    tags.setVal(0);
    velocity.setVal(0);
    pressure.setVal(1);

    // A distant flat slab overlaps the conservative reach bounds at many
    // images, but each actual sampling path overlaps only the nearby images.
    SurfaceSearch const flat(prism({0.25, 0.265625}));
    using avwis::ibm::detail::PlacedLoadSurface;
    std::vector<PlacedLoadSurface> const placements{
        {flat, {-0.5, -0.375, 0.25}, {0.5, 0.375, 0.265625}, {}, {}, false},
        {flat, {-0.5, -0.375, 0.75}, {0.5, 0.375, 0.765625}, {0, 0, 0.5}, {}, false}};
    auto const clear = avwis::ibm::detail::integrate_loads(grid, placements, 0, {}, {}, tags,
                                                          velocity, pressure, 0, ShearScheme::LinearFit);
    check_close(clear.area, 1.5 + 3.5 * 0.015625, "periodic reach bounds preserve short clear paths");

    auto mesh = prism({0.375, 0.625});
    for (auto& point : mesh.points) {
        point[2] += 0.25 * point[0];
    }
    SurfaceSearch const surface(std::move(mesh));
    expect_plan_failure([&] {
        integrate_loads(grid, surface, {}, {}, {}, tags, velocity, pressure, 0);
    }, "path spans too many periodic images");
}

void check_batched_loads(amrex::Geometry const& grid, amrex::BoxArray const& boxes)
{
    // Split all edges at shared midpoints. The geometry and analytical
    // load are independent of the number of coplanar triangles.
    Surface mesh = prism({0.75,1});
    for (int level = 0; level < 5; ++level) {
        std::map<std::pair<int,int>,int> midpoints;
        auto midpoint = [&](int a, int b) {
            if (a > b) std::swap(a,b);
            auto const [entry, inserted] =
                midpoints.try_emplace({a,b},static_cast<int>(mesh.points.size()));
            if (inserted) {
                Vec point;
                for (int d = 0; d < 3; ++d) point[d] = (mesh.points[a][d]+mesh.points[b][d])/2;
                mesh.points.push_back(point);
            }
            return entry->second;
        };
        std::vector<avwis::ibm::Triangle> refined;
        refined.reserve(4*mesh.faces.size());
        for (auto const& t : mesh.faces) {
            int const a = midpoint(t[0],t[1]);
            int const b = midpoint(t[1],t[2]);
            int const c = midpoint(t[2],t[0]);
            refined.insert(refined.end(),{{t[0],a,c},{a,t[1],b},{c,b,t[2]},{a,b,c}});
        }
        mesh.faces = std::move(refined);
    }
    // The compact mesh is unclipped, with three points and two requests
    // per triangle. Keep all requested boxes on one rank so MPI cannot
    // divide the requests below the device batch size.
    std::size_t const samples = 6*mesh.faces.size();
    check_close(samples,73728,"dense prism sample count");
    int const owner = amrex::ParallelDescriptor::IOProcessorNumber();
    int const ranks = amrex::ParallelDescriptor::NProcs();
    amrex::Vector<int> owners(boxes.size(),owner);
    if (ranks > 1) {
        for (int box = 0; box < boxes.size(); ++box) {
            // This outer x strip owns no sample. Giving it to another rank
            // tests nontrivial global-to-local indices and empty sample plans.
            if (boxes[box].bigEnd(0) < grid.Domain().smallEnd(0)+8) {
                owners[box] = (owner+1)%ranks;
            }
        }
    }
    amrex::DistributionMapping const distribution(std::move(owners));
    amrex::MultiFab tags(boxes,distribution,1,1);
    amrex::MultiFab velocity(boxes,distribution,3,1);
    amrex::MultiFab pressure(boxes,distribution,1,1);
    fill_fields(grid,tags,velocity,pressure,true,true);
    SurfaceSearch const dense(std::move(mesh));
    double const viscosity = 0.2;
    auto const loads = integrate_loads(grid,dense,displacement,{0,0,fluid_reference_speed},
                                       moment_center,tags,velocity,pressure,viscosity);
    Vec const center{0.125,-0.125,1};
    Vec const pressure_force{-0.375,0.140625,0};
    Vec const viscous_force{0,0,viscosity*shear_rate*0.875};
    check_close(loads.area,2.375,"batched load area");
    check_close(loads.pressure_force,pressure_force,"batched pressure force");
    check_close(loads.pressure_moment,moment(center,pressure_force),"batched pressure moment");
    check_close(loads.viscous_force,viscous_force,"batched viscous force");
    check_close(loads.viscous_moment,moment(center,viscous_force),"batched viscous moment");
    amrex::Print() << "Dense prism samples " << samples << '\n';
}

void run_test()
{
    check_rotor_loads();
    amrex::Box const domain(amrex::IntVect(0, 0, 0), amrex::IntVect(31, 31, 7));
    amrex::RealBox const bounds({-2, -2, 0}, {2, 2, 1});
    std::array<int, 3> const periodic{0, 0, 1};
    amrex::Geometry const geometry(domain, &bounds, amrex::CoordSys::cartesian, periodic.data());
    amrex::BoxArray boxes(domain);
    boxes.maxSize(amrex::IntVect(8, 8, 2));
    amrex::DistributionMapping const distribution(boxes);
    amrex::MultiFab tags(boxes, distribution, 1, 1);
    amrex::MultiFab velocity(boxes, distribution, 3, 1);
    amrex::MultiFab pressure(boxes, distribution, 1, 1);

    // The intermediate side rings put quadrature points next to both periodic halos.
    SurfaceSearch const spanning(prism({-0.5, 0, 0.75, 1.5}));
    Vec const wall_speed{0, 0, fluid_reference_speed};
    fill_fields(geometry, tags, velocity, pressure, false, false);
    Loads const constant = integrate_loads(geometry, spanning, displacement, wall_speed,
                                           moment_center, tags, velocity, pressure, 0);
    check_close(constant.area, 3.5, "clipped side area");
    check_close(constant.pressure_force, {0, 0, 0}, "constant pressure cancellation");
    check_close(constant.pressure_moment, {0, 0, 0}, "constant pressure moment cancellation");

    fill_fields(geometry, tags, velocity, pressure, true, false);
    double const viscosity = 0.2;
    Loads const affine = integrate_loads(geometry, spanning, displacement, wall_speed,
                                         moment_center, tags, velocity, pressure, viscosity);
    Vec const slab_center{0.125, -0.125, 0.5};
    // The two omitted caps have opposite pressure forces and opposite moments.
    // The divergence theorem on the capped prism gives -volume * grad(p).
    Vec const pressure_force{-1.5, 0.5625, 0};
    check_close(affine.pressure_force, pressure_force, "affine pressure force");
    check_close(affine.pressure_moment, moment(slab_center, pressure_force), "world pressure moment");
    Vec const viscous_force{0, 0, viscosity * shear_rate * 3.5};
    check_close(affine.viscous_force, viscous_force, "wall-normal shear force");
    check_close(affine.viscous_moment, moment(slab_center, viscous_force), "wall-normal shear moment");

    Vec const faster_wall{0, 0, fluid_reference_speed + 0.5};
    Loads const moving = integrate_loads(geometry, spanning, displacement, faster_wall,
                                         moment_center, tags, velocity, pressure, viscosity);
    double const first_distance = 1.5 * 0.125;
    double const second_distance = 2.5 * 0.125;
    double const inverse_length = (first_distance + second_distance)
        / (first_distance * first_distance + second_distance * second_distance);
    Vec const moving_force{0, 0, viscosity * (shear_rate - 0.5 * inverse_length) * 3.5};
    check_close(moving.viscous_force, moving_force, "relative moving-wall shear sign");
    check_close(moving.viscous_moment, moment(slab_center, moving_force), "relative moving-wall moment");

    SurfaceSearch const compact(prism({0.75, 1}));
    fill_fields(geometry, tags, velocity, pressure, true, true);
    Loads const seam = integrate_loads(geometry, compact, displacement, wall_speed,
                                       moment_center, tags, velocity, pressure, 0);
    Vec const seam_force{-0.375, 0.140625, 0};
    check_close(seam.area, 2.375, "compact body retains both caps across the Z seam");
    check_close(seam.pressure_force, seam_force, "compact Z-seam pressure force");
    check_close(seam.pressure_moment, moment({0.125, -0.125, 1}, seam_force),
                "compact body moment uses the unwrapped lever arm");

    for (double turns : {-64., 64.}) {
        Vec shifted = displacement;
        shifted[2] += turns;
        Loads const translated = integrate_loads(geometry, compact, shifted, wall_speed,
                                                  moment_center, tags, velocity, pressure, 0);
        check_close(translated.area, seam.area, "multi-period compact surface area");
        check_close(translated.pressure_force, seam_force, "multi-period compact pressure force");
        check_close(translated.pressure_moment, moment({0.125, -0.125, 1 + turns}, seam_force),
                    "multi-period moment retains the world lever arm");
    }
    expect_plan_failure([&] {
        integrate_loads(geometry, compact, {0, 0, 0x1p54}, wall_speed,
                        moment_center, tags, velocity, pressure, 0);
    }, "exceed the periodic projection range");
    check_many_periodic_images();
    check_load_refinement();
    check_batched_loads(geometry,boxes);
    check_occluded_loads(geometry,tags,velocity,pressure);

    tags.setVal(3, 0, 1, 1);
    try {
        integrate_loads(geometry, compact, displacement, wall_speed,
                        moment_center, tags, velocity, pressure, 0);
    } catch (std::runtime_error const& error) {
        if (std::string(error.what()).find("stencil contains solid") != std::string::npos) {
            return;
        }
        throw;
    }
    throw std::runtime_error("load integration accepted solid sampling stencils");
}

} // namespace

int main(int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    int status = 0;
    try {
        run_test();
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
