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
#include <limits>
#include <stdexcept>

namespace {

constexpr double radius = 0.5;
constexpr double length = 1;
constexpr double viscosity = 0.2;
constexpr double omega = 1.25;
constexpr int sides = 128;

avwis::ibm::Surface cylinder(double pi)
{
    avwis::ibm::Surface mesh;
    // The periodic slab clips the side faces to [0, length] and omits both caps.
    for (double z : {-0.25, length + 0.25}) {
        for (int i = 0; i < sides; ++i) {
            double const angle = 2 * pi * i / sides;
            mesh.points.push_back({radius * std::cos(angle), radius * std::sin(angle), z});
        }
    }
    mesh.points.push_back({0, 0, -0.25});
    mesh.points.push_back({0, 0, length + 0.25});
    for (int i = 0; i < sides; ++i) {
        int const j = (i + 1) % sides;
        mesh.faces.insert(mesh.faces.end(), {{i, j, j + sides}, {i, j + sides, i + sides},
                          {2 * sides, j, i}, {2 * sides + 1, i + sides, j + sides}});
    }
    return mesh;
}

void fill(amrex::Geometry const& grid, amrex::MultiFab& tags, amrex::MultiFab& velocity,
          double speed, bool co_rotating)
{
    auto const lo = grid.ProbLoArray();
    auto const h = grid.CellSizeArray();
    tags.setVal(-1);
    for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const tag = tags.array(mfi);
        auto const vel = velocity.array(mfi);
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            double const x = lo[0] + (i + 0.5) * h[0];
            double const y = lo[1] + (j + 0.5) * h[1];
            double const r2 = x*x + y*y;
            bool const solid = r2 <= radius * radius;
            tag(i, j, k) = solid ? 3 : 0;
            // v_theta = omega*R^2/r, or rigid-body rotation for the zero-shear control.
            double const rate = solid ? 0 : speed * (co_rotating ? 1 : radius * radius / r2);
            vel(i, j, k, 0) = -rate * y;
            vel(i, j, k, 1) = rate * x;
            vel(i, j, k, 2) = 0;
        });
    }
    tags.FillBoundary(grid.periodicity());
    velocity.FillBoundary(grid.periodicity());
}

double relative_error(double torque, double exact)
{
    if (!std::isfinite(torque) || torque * exact <= 0) {
        throw std::runtime_error("IBM rotating-cylinder torque has the wrong sign or is non-finite");
    }
    return std::abs(torque / exact - 1);
}

void run()
{
    using namespace amrex;
    using namespace avwis::ibm;

    double const pi = std::acos(-1.0);
    SurfaceSearch const surface(cylinder(pi));
    // The wall-relative slope is -2*omega. Multiply by viscosity, the
    // cylindrical side area, and the moment arm R.
    double const exact = -4 * pi * viscosity * omega * radius * radius * length;
    double const polygon_area = 2 * sides * radius * std::sin(pi / sides) * length;
    Print() << "IBM cylinder relative side area deficit=" << 1 - polygon_area / (2*pi*radius*length)
            << " sagitta=" << radius * (1 - std::cos(pi / sides)) << '\n';

    std::array<double, 6> previous;
    previous.fill(std::numeric_limits<double>::infinity());
    for (int n : {32, 64, 128}) {
        Box const domain(IntVect(0, 0, 0), IntVect(n - 1, n - 1, 3));
        RealBox const bounds({-2, -2, 0}, {2, 2, length});
        std::array<int, 3> const periodic{0, 0, 1};
        Geometry const grid(domain, &bounds, CoordSys::cartesian, periodic.data());
        BoxArray boxes(domain);
        boxes.maxSize(16);
        DistributionMapping const mapping(boxes);
        MultiFab tags(boxes, mapping, 1, 1), velocity(boxes, mapping, 3, 1),
                 pressure(boxes, mapping, 1, 1);
        pressure.setVal(0);
        fill(grid, tags, velocity, omega, false);

        auto const torque = [&](double speed, double offset, ShearScheme scheme) {
            Rotor const rotor{true, {}, 0, speed, 2};
            auto const loads = integrate_loads(grid, surface, {}, {}, {}, tags, velocity, pressure,
                                               viscosity, scheme, rotor, false, offset);
            return loads.viscous_moment[2];
        };

        std::array<double, 2> forward{};
        int entry = 0;
        for (double offset : {1., 1.5, 2.}) {
            double linear_error = 0;
            for (auto scheme : {ShearScheme::LinearFit, ShearScheme::Quadratic}) {
                double const actual = torque(omega, offset, scheme);
                if (offset == default_load_offset) {
                    forward[scheme == ShearScheme::LinearFit ? 0 : 1] = actual;
                }
                double const error = relative_error(actual, exact);
                Print() << "IBM rotating shear n=" << n << " offset=" << offset
                        << " scheme=" << (scheme == ShearScheme::Quadratic ? "quadratic" : "linear")
                        << " torque=" << actual << " exact=" << exact << " relative error=" << error << '\n';
                // Bounds for this smooth profile and fixed 128-sided prism.
                // They include both interpolation and surface approximation.
                double const limit = scheme == ShearScheme::LinearFit ? 0.10 : 0.025;
                if (!(error < previous[entry]) || (n == 128 && error > limit)) {
                    throw std::runtime_error("IBM rotating-cylinder torque did not converge to the analytic value");
                }
                if (scheme == ShearScheme::LinearFit) {
                    linear_error = error;
                } else if (error >= linear_error) {
                    throw std::runtime_error("Quadratic shear did not improve the rotating-cylinder torque");
                }
                previous[entry++] = error;
            }
        }

        if (n == 64) {
            fill(grid, tags, velocity, -omega, false);
            for (auto scheme : {ShearScheme::LinearFit, ShearScheme::Quadratic}) {
                double const reverse = torque(-omega, default_load_offset, scheme);
                double const positive = forward[scheme == ShearScheme::LinearFit ? 0 : 1];
                if (!std::isfinite(reverse) || std::abs(reverse + positive) > 1.e-11 * std::abs(exact)) {
                    throw std::runtime_error("IBM rotating-cylinder torque did not reverse with omega");
                }
            }

            fill(grid, tags, velocity, omega, true);
            for (auto scheme : {ShearScheme::LinearFit, ShearScheme::Quadratic}) {
                double const actual = torque(omega, default_load_offset, scheme);
                double const tolerance = 256 * std::numeric_limits<Real>::epsilon() * std::abs(exact);
                if (!std::isfinite(actual) || std::abs(actual) > tolerance) {
                    throw std::runtime_error("IBM co-rotating cylinder has nonzero shear torque");
                }
            }
        }
    }
}

} // namespace

int main(int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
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
