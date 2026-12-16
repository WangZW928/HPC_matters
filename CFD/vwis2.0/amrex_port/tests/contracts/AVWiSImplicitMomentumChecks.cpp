#include "AVWiSImplicitMomentum.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <complex>
#include <utility>
#include <limits>
#include <stdexcept>

namespace {
using namespace amrex;
using avwis::MomentumFaces;

void require(bool condition, char const* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

constexpr int n = 8;
constexpr Real dt = 0.002;
constexpr Real viscosity = 0.07;

AMREX_GPU_HOST_DEVICE int periodic(int i) noexcept
{
    return (i+n)%n;
}

// Independent one-dimensional unit-box specialization. F is stored here
// as normal velocity. R returns normal acceleration before area scaling.
GpuArray<Real, n> momentum_rate(GpuArray<Real, n> const& face)
{
    GpuArray<Real, n> velocity{}, momentum{}, cell_rate{}, rate{};
    for (int i = 0; i < n; ++i) {
        velocity[i] = 0.5*(face[i]+face[periodic(i+1)]);
    }
    for (int i = 0; i < n; ++i) {
        momentum[i] = face[i] * 0.5*(velocity[periodic(i-1)]+velocity[i]);
    }
    for (int i = 0; i < n; ++i) {
        cell_rate[i] = n*(momentum[i]-momentum[periodic(i+1)]) + 2*viscosity*n*n*
            (velocity[periodic(i-1)]+velocity[periodic(i+1)]-2*velocity[i]);
    }
    for (int i = 0; i < n; ++i) {
        rate[i] = 0.5*(cell_rate[periodic(i-1)]+cell_rate[i]);
    }
    return rate;
}

void check_nonlinear()
{
    const Box domain(IntVect(0), IntVect(n-1));
    const RealBox physical({0,0,0}, {1,1,1});
    const int periodicity[3] = {1,1,1};
    const Geometry geometry(domain, &physical, CoordSys::cartesian, periodicity);
    BoxArray boxes(domain);
    boxes.maxSize(4);
    const DistributionMapping distribution(boxes);
    MultiFab pressure(boxes, distribution, 1, 0);
    MomentumFaces old, expected, result;

    constexpr Real pi = 3.14159265358979323846;
    constexpr Real area = Real(1)/(n*n);
    GpuArray<Real, n> old_x{}, target_x{}, p{};
    for (int i = 0; i < n; ++i) {
        old_x[i] = 0.6 + 0.21*std::sin(2*pi*i/n) + 0.07*std::cos(4*pi*i/n);
        target_x[i] = old_x[i] + 0.004*std::cos(2*pi*i/n);
    }
    const auto old_rate = momentum_rate(old_x);
    const auto target_rate = momentum_rate(target_x);
    Real explicit_difference = 0;
    for (int i = 0; i < n; ++i) {
        const Real gradient = (old_x[i]-target_x[i])/dt + 0.5*(old_rate[i]+target_rate[i]);
        if (i != 0) {
            p[i] = p[i-1] + gradient/n;
        } else {
            p[0] = 0;
        }
        explicit_difference = std::max(explicit_difference, dt*std::abs(old_rate[i]-gradient -
                                                                        (target_x[i]-old_x[i])/dt));
    }
    require(explicit_difference > 1.e-6, "manufactured solution differs from explicit Euler");
    for (MFIter mfi(pressure); mfi.isValid(); ++mfi) {
        const auto a = pressure.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            a(i,j,k) = p[i];
        });
    }
    for (int d = 0; d < 3; ++d) {
        const auto face_boxes = convert(boxes, IntVect::TheDimensionVector(d));
        old[d].define(face_boxes, distribution, 1, 0);
        expected[d].define(face_boxes, distribution, 1, 0);
        result[d].define(face_boxes, distribution, 1, 1);
        result[d].setVal(2);
        for (MFIter mfi(old[d]); mfi.isValid(); ++mfi) {
            const auto current = old[d].array(mfi);
            const auto target = expected[d].array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                current(i,j,k) = d == 0 ? area*old_x[periodic(i)] : 0;
                target(i,j,k) = d == 0 ? area*target_x[periodic(i)] : 0;
            });
        }
    }
    const auto rejected = avwis::solve_implicit_momentum(
        geometry, old, pressure, dt, viscosity, result, {1.e-14, 1.e-12, 1});
    require(!rejected.converged && rejected.iterations == 1 && rejected.residual > 0,
            "exhausted iteration budget");
    for (auto const& face : result) {
        require(face.min(0,1) == 2 && face.max(0,1) == 2, "failure changed output");
    }
    bool invalid = false;
    try {
        avwis::solve_implicit_momentum(geometry, old, pressure, dt,
                                      std::numeric_limits<Real>::quiet_NaN(), result);
    } catch (std::invalid_argument const&) {
        invalid = true;
    }
    require(invalid, "nonfinite viscosity accepted");

    MomentumFaces alias;
    for (int d = 0; d < 3; ++d) {
        alias[d] = MultiFab(old[d], make_alias, 0, 1);
    }
    invalid = false;
    try {
        avwis::solve_implicit_momentum(geometry, old, pressure, dt, viscosity, alias);
    } catch (std::invalid_argument const&) {
        invalid = true;
    }
    require(invalid, "history alias accepted");
    for (auto const& face : result) {
        require(face.min(0,1) == 2 && face.max(0,1) == 2, "rejection changed output");
    }

    const auto report = avwis::solve_implicit_momentum(
        geometry, old, pressure, dt, viscosity, result, {1.e-14, 1.e-12, 100});
    require(report.converged && report.iterations > 1 && report.residual < 1.e-11,
            "nonlinear residual did not converge");
    for (int d = 0; d < 3; ++d) {
        MultiFab::Subtract(expected[d], result[d], 0, 0, 1, 0);
        require(expected[d].norm0() < 1.e-13, "wrong manufactured solution");
    }
    Print() << "Implicit momentum contract: iterations=" << report.iterations
            << " residual=" << report.residual << '\n';
}

void check_shear_wave()
{
    const Box domain(IntVect(0), IntVect(n-1));
    const RealBox physical({0,0,0}, {1.25,0.8,1.6});
    const int periodicity[3] = {1,1,1};
    const Geometry geometry(domain, &physical, CoordSys::cartesian, periodicity);
    BoxArray boxes(domain);
    boxes.maxSize(4);
    const DistributionMapping distribution(boxes);
    MultiFab pressure(boxes, distribution, 1, 0);
    pressure.setVal(0);
    const auto h = geometry.CellSizeArray();
    const GpuArray<Real, 3> area{h[1]*h[2], h[0]*h[2], h[0]*h[1]};
    constexpr Real base = 0.45, amplitude = 0.2, theta = 6.2831853071795864769/n;
    constexpr Real shear_viscosity = 0.02, end_time = 0.04;
    // U_y is uniform and U_z varies only with y. Centered y advection
    // and the y Laplacian have this exact eigenvalue for exp(i theta j).
    const std::complex<Real> lambda(
        -4*shear_viscosity*std::pow(std::sin(theta/2)/h[1], 2),
        -base*std::sin(theta)/h[1]);
    const auto exact = std::exp(end_time*lambda);
    Real errors[2]{};
    for (int level = 0; level < 2; ++level) {
        const int steps = 2 << level;
        const Real step = end_time/steps;
        const auto half = 0.5*step*lambda;
        const auto amplification = std::pow((Real(1)+half)/(Real(1)-half), steps);
        MomentumFaces old, result, difference;
        for (int d = 0; d < 3; ++d) {
            const auto face_boxes = convert(boxes, IntVect::TheDimensionVector(d));
            old[d].define(face_boxes, distribution, 1, 0);
            result[d].define(face_boxes, distribution, 1, 0);
            difference[d].define(face_boxes, distribution, 1, 0);
            for (MFIter mfi(old[d]); mfi.isValid(); ++mfi) {
                const auto u = old[d].array(mfi);
                ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    const Real value = d == 0 ? 0 : (d == 1 ? base : amplitude*std::cos(theta*j));
                    u(i,j,k) = area[d]*value;
                });
            }
        }
        for (int m = 0; m < steps; ++m) {
            const auto report = avwis::solve_implicit_momentum(
                geometry, old, pressure, step, shear_viscosity, result, {1.e-14, 1.e-12, 100});
            require(report.converged, "shear wave implicit step failed");
            std::swap(old, result);
        }
        for (int d = 0; d < 3; ++d) {
            const Real cr = amplification.real(), ci = amplification.imag();
            const Real er = exact.real(), ei = exact.imag();
            for (MFIter mfi(old[d]); mfi.isValid(); ++mfi) {
                const auto actual = old[d].const_array(mfi);
                const auto defect = difference[d].array(mfi);
                const auto time_error = result[d].array(mfi);
                ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    const Real c = std::cos(theta*j), s = std::sin(theta*j);
                    const Real discrete = d == 0 ? 0 :
                        (d == 1 ? base : amplitude*(cr*c-ci*s));
                    const Real continuous = d == 0 ? 0 :
                        (d == 1 ? base : amplitude*(er*c-ei*s));
                    defect(i,j,k) = actual(i,j,k) - area[d]*discrete;
                    time_error(i,j,k) = actual(i,j,k) - area[d]*continuous;
                });
            }
            require(difference[d].norm0() < 1.e-13, "wrong shear wave amplification");
            errors[level] = std::max(errors[level], result[d].norm0());
        }
    }
    require(errors[1] > 0 && errors[0]/errors[1] > 3.9 && errors[0]/errors[1] < 4.1,
            "shear wave time error did not converge at order two");
    Print() << "Implicit momentum shear-wave time error ratio=" << errors[0]/errors[1] << '\n';
}

}

int main(int argc, char** argv)
{
    amrex::Initialize(argc, argv);
    int status = 0;
    try {
        check_nonlinear();
        check_shear_wave();
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
