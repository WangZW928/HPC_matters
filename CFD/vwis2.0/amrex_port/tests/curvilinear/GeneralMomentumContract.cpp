#include "AVWiSGeneralMomentum.H"

#include <AMReX.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
using namespace amrex;
using Scalar = GpuArray<Real,3>;
using Matrix = GpuArray<Scalar,3>;
using Faces = Array<MultiFab,3>;

void require(bool condition, char const* message)
{
    if (!condition) throw std::runtime_error(message);
}

Real dot_host(Scalar const& a, Scalar const& b)
{
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

void check_momentum()
{
    constexpr int n = 8;
    constexpr Real shear = 0.2, viscosity = 0.017;
    constexpr Real theta = 6.283185307179586476925286766559/n;
    const Box domain(IntVect(0), IntVect(n-1));
    const RealBox physical({0,0,0},{1,1.5,0.75});
    const int periodic_axes[3]{1,1,1};
    const Geometry geometry(domain,&physical,CoordSys::cartesian,periodic_axes);
    const auto h = geometry.CellSizeArray();
    const Real V = h[0]*h[1]*h[2];
    const Matrix dual{{{1,-shear,0},{0,1,0},{0,0,1}}};
    Matrix area{};
    for (int d = 0; d < 3; ++d)
        for (int c = 0; c < 3; ++c) area[d][c] = V/h[d]*dual[d][c];
    BoxArray boxes(domain);
    boxes.maxSize(4);
    const DistributionMapping dm(boxes);
    MultiFab volume(boxes,dm,1,1), velocity(boxes,dm,3,2);
    volume.setVal(V);
    Faces face, areas, coeff, target, rate, inviscid;
    Array<MultiFab const*,3> face_ptr{}, area_ptr{}, coeff_ptr{};
    Array<MultiFab*,3> target_ptr{}, rate_ptr{}, inviscid_ptr{};
    for (int d = 0; d < 3; ++d) {
        const auto layout = convert(boxes,IntVect::TheDimensionVector(d));
        face[d].define(layout,dm,1,0);
        areas[d].define(layout,dm,3,2);
        coeff[d].define(layout,dm,3,0);
        target[d].define(layout,dm,1,0);
        rate[d].define(layout,dm,1,0);
        inviscid[d].define(layout,dm,1,0);
        for (int c = 0; c < 3; ++c) {
            areas[d].setVal(area[d][c],c,1,2);
            coeff[d].setVal(dot_host(area[d],dual[c]),c,1,0);
        }
        face_ptr[d] = &face[d];
        area_ptr[d] = &areas[d];
        coeff_ptr[d] = &coeff[d];
        target_ptr[d] = &target[d];
        rate_ptr[d] = &rate[d];
        inviscid_ptr[d] = &inviscid[d];
    }
    const GeneralVelocityBoundaryData boundary{};
    GeneralMomentumWorkspace work;
    const Scalar uniform{0.3,-0.2,0.17};
    for (int d = 0; d < 3; ++d) face[d].setVal(dot_host(area[d],uniform));
    // The periodic mapping x_phys = x + A sin(2 pi y/L_y) has a
    // y-dependent x-face normal and constant volume. Its discrete area
    // divergence vanishes because each x-face pair has the same area.
    for (MFIter mfi(face[0]); mfi.isValid(); ++mfi) {
        const auto s = areas[0].array(mfi);
        const auto f = face[0].array(mfi);
        const auto q = coeff[0].array(mfi);
        const Real ax = area[0][0];
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            const Real slope = 0.1*(std::sin(theta*(j+1))-std::sin(theta*j))/h[1];
            s(i,j,k,1) = -ax*slope;
            f(i,j,k) = ax*(uniform[0]-slope*uniform[1]);
            q(i,j,k,0) = ax*(1+slope*slope);
            q(i,j,k,1) = -ax*slope;
        });
    }
    areas[0].OverrideSync(geometry.periodicity());
    areas[0].FillBoundary(geometry.periodicity());
    face[0].OverrideSync(geometry.periodicity());
    compute_general_momentum(face_ptr,area_ptr,coeff_ptr,volume,geometry,boundary,
                             viscosity,velocity,target_ptr,rate_ptr,&work);
    for (int d = 0; d < 3; ++d) {
        require(std::abs(velocity.min(d)-uniform[d]) < 1.e-13 &&
                std::abs(velocity.max(d)-uniform[d]) < 1.e-13, "uniform reconstruction");
        require(rate[d].norm0() < 1.e-13, "uniform momentum preservation");
    }

    for (int c = 0; c < 3; ++c) {
        areas[0].setVal(area[0][c],c,1,2);
        coeff[0].setVal(dot_host(area[0],dual[c]),c,1,0);
    }
    const Scalar amplitude{0.13,-0.07,0.2};
    const Scalar wave{theta,2*theta,0};
    // Choose face averages whose pair averages reproduce the prescribed
    // Cartesian plane wave exactly in each cell.
    for (int d = 0; d < 3; ++d) {
        const auto face_amplitude = dot_host(area[d],amplitude)/std::cos(wave[d]/2);
        for (MFIter mfi(face[d]); mfi.isValid(); ++mfi) {
            const auto f = face[d].array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                f(i,j,k) = face_amplitude*std::cos(wave[0]*i+wave[1]*j-wave[d]/2);
            });
        }
        face[d].OverrideSync(geometry.periodicity());
    }
    compute_general_momentum(face_ptr,area_ptr,coeff_ptr,volume,geometry,boundary,
                             0,velocity,target_ptr,inviscid_ptr,&work);
    compute_general_momentum(face_ptr,area_ptr,coeff_ptr,volume,geometry,boundary,
                             viscosity,velocity,target_ptr,rate_ptr,&work);

    // Fourier symbol of each face's normal and transverse differences, with
    // the common imaginary unit and half-cell phase factored out.
    Scalar acceleration{};
    for (int d = 0; d < 3; ++d) {
        Scalar gradient{};
        for (int m = 0; m < 3; ++m) {
            const Real derivative = (m == d ? 2*std::sin(wave[d]/2)
                : std::sin(wave[m])*std::cos(wave[d]/2))/h[m];
            for (int c = 0; c < 3; ++c) gradient[c] += derivative*dual[m][c];
        }
        const auto normal_gradient = dot_host(area[d],gradient);
        const auto normal_velocity = dot_host(area[d],amplitude);
        const Real divergence = -viscosity*2*std::sin(wave[d]/2)/V;
        for (int c = 0; c < 3; ++c) {
            acceleration[c] += divergence*(normal_gradient*amplitude[c]+normal_velocity*gradient[c]);
        }
    }
    Real maximum = 0;
    for (int d = 0; d < 3; ++d) {
        const Real projected = dot_host(area[d],acceleration)*std::cos(wave[d]/2);
        for (MFIter mfi(rate[d]); mfi.isValid(); ++mfi) {
            const auto residual = rate[d].array(mfi);
            const auto advective = inviscid[d].const_array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                residual(i,j,k) -= advective(i,j,k) +
                    projected*std::cos(wave[0]*i+wave[1]*j-wave[d]/2);
            });
        }
        maximum = std::max(maximum,rate[d].norm0());
    }
    require(maximum < 1.e-13, "affine shear symmetric stress Fourier symbol");
    Print() << "General momentum affine shear stress maximum error " << maximum << '\n';
}
}

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        check_momentum();
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
