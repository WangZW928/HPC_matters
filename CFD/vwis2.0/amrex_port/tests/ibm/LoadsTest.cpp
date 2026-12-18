#include "AVWiSIBLoads.H"

#include <AMReX.H>
#include <AMReX_Geometry.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Print.H>

#include <array>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace {

using avwis::ibm::Loads;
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

Surface prism(std::initializer_list<double> heights)
{
    Surface surface;
    int ring = 0;
    for (double z : heights) {
        surface.points.insert(surface.points.end(),
                              {{-0.5, -0.375, z}, {0.5, -0.375, z},
                               {0.5, 0.375, z}, {-0.5, 0.375, z}});
        if (ring > 0) {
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

void run_test()
{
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
