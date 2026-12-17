#include "AVWiSChannelDiagnostics.H"
#include "AVWiSChannelProjection.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace avwis::channel;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real test_pressure(MeshView g, int i, int j, int k) noexcept
{
    const Real a = 2.0*pi*(i+0.5)/g.nx;
    const Real b = 4.0*pi*(k+0.5)/g.nz;
    const Real yy = g.yc[j];
    return std::sin(a)*std::cos(b)*(1.0+yy)+0.35*yy*yy;
}

void projection_and_transport_contract()
{
    Options o;
    o.nx = 13;
    o.ny = 16;
    o.nz = 11;
    o.cs = 0.0;
    Mesh mesh(o);
    ChannelProjection pressure(mesh);
    amrex::FArrayBox velocity(mesh.velocity_box,3,amrex::The_Device_Arena());
    amrex::FArrayBox residual(mesh.cells,3,amrex::The_Device_Arena());
    amrex::FArrayBox eddy(mesh.sgs_box,1,amrex::The_Device_Arena());
    const auto g = mesh.view();
    const auto u = velocity.array();

    // A pure MAC gradient includes oscillatory horizontal modes as well as
    // a nontrivial null horizontal mode and must vanish under projection.
    amrex::ParallelFor(mesh.cells,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        const int im = i == 0 ? g.nx-1 : i-1;
        const int km = k == 0 ? g.nz-1 : k-1;
        const Real p = test_pressure(g,i,j,k);
        u(i,j,k,0) = (p-test_pressure(g,im,j,k))*g.inv_dx;
        u(i,j,k,1) = j > 0 ? (p-test_pressure(g,i,j-1,k))*g.inv_dc[j] : 0.0;
        u(i,j,k,2) = (p-test_pressure(g,i,j,km))*g.inv_dz;
    });
    fill_velocity_boundary(velocity,mesh);
    pressure.project(velocity,mesh);
    compute_eddy_viscosity(eddy,velocity,mesh);
    ChannelDiagnostics diagnostics(mesh);
    const auto projected = diagnostics.measure(velocity,eddy,nullptr,0,mesh,o.dt);
    if (!projected.finite || projected.max_abs_divergence > 1.e-11
        || projected.mac_kinetic_energy > 1.e-24) {
        throw std::runtime_error("MAC projection did not annihilate a discrete pressure gradient");
    }

    const amrex::Box top_point({0,g.ny,0},{0,g.ny,0});
    constexpr Real invalid = std::numeric_limits<Real>::quiet_NaN();
    amrex::ParallelFor(top_point,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        u(i,j,k,2) = invalid;
    });
    if (diagnostics.measure(velocity,eddy,nullptr,0,mesh,o.dt).finite) {
        throw std::runtime_error("Channel diagnostics missed a nonfinite top-wall ghost");
    }

    // Isolate the inviscid operator on a projected 3-D velocity and use
    // the native dual volumes in the semidiscrete kinetic energy work.
    initialize_velocity(velocity,mesh,o);
    pressure.project(velocity,mesh);
    mesh.nu = 0.0;
    compute_eddy_viscosity(eddy,velocity,mesh);
    channel_residual(residual,nullptr,velocity,eddy,mesh,0.0,0.0);
    std::vector<Real> u_host(velocity.size()), r_host(residual.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost,velocity.dataPtr(),velocity.dataPtr()+velocity.size(),
                     u_host.begin());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost,residual.dataPtr(),residual.dataPtr()+residual.size(),
                     r_host.begin());

    Real work = 0.0;
    Real absolute_work = 0.0;
    const auto padded_points = mesh.velocity_box.numPts();
    const auto points = mesh.cells.numPts();
    for (int k = 0; k < o.nz; ++k) {
        for (int j = 0; j < o.ny; ++j) {
            for (int i = 0; i < o.nx; ++i) {
                const int padded = ((k+1)*(o.ny+2)+j+1)*(o.nx+2)+i+1;
                const int cell = (k*o.ny+j)*o.nx+i;
                const Real term_x = mesh.dy[j]*u_host[padded]*(r_host[cell]-acceleration);
                const Real term_y = u_host[padded+padded_points]*r_host[cell+points]/mesh.inv_dc[j];
                const Real term_z = mesh.dy[j]*u_host[padded+2*padded_points]*r_host[cell+2*points];
                work += term_x+term_y+term_z;
                absolute_work += std::abs(term_x)+std::abs(term_y)+std::abs(term_z);
            }
        }
    }
    if (!std::isfinite(work) || std::abs(work) > 2.e-13*absolute_work) {
        throw std::runtime_error("Centered MAC transport does spurious kinetic energy work");
    }
    amrex::Print() << "Projection residual kinetic energy " << projected.mac_kinetic_energy
                   << " and inviscid relative work " << std::abs(work)/absolute_work << '\n';
}

void temporal_contract()
{
    Options o;
    o.nx = 8;
    o.ny = 12;
    o.nz = 7;
    o.stretch = 0.0;
    o.retau = 8.0;
    o.cs = 0.0;
    const Mesh mesh(o);
    ChannelProjection pressure(mesh);
    amrex::FArrayBox velocity(mesh.velocity_box,3,amrex::The_Device_Arena());
    amrex::FArrayBox residual(mesh.cells,3,amrex::The_Device_Arena());
    amrex::FArrayBox eddy(mesh.sgs_box,1,amrex::The_Device_Arena());
    ChannelDiagnostics diagnostics(mesh);

    std::vector<Real> profile;
    initialize_laminar_profile(profile,mesh);
    amrex::Gpu::DeviceVector<Real> profile_device(profile.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice,profile.begin(),profile.end(),profile_device.begin());
    const auto* steady = profile_device.data();
    const auto u = velocity.array();

    constexpr int mode = 5;
    constexpr Real amplitude = 0.25;
    constexpr Real duration = 0.15;
    const int ny = o.ny;
    const Real wave = pi*mode/ny;
    const Real discrete_eigenvalue = -4.0*mesh.nu*std::pow(std::sin(0.5*wave)/mesh.dy[0],2);
    const Real final_amplitude = amplitude*std::exp(discrete_eigenvalue*duration);
    std::array<Real,3> errors{};
    for (int level = 0; level < 3; ++level) {
        const int steps = 4 << level;
        const Real dt = duration/steps;
        amrex::ParallelFor(mesh.cells,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            u(i,j,k,0) = steady[j]+amplitude*std::sin(wave*(j+0.5));
            u(i,j,k,1) = 0.0;
            u(i,j,k,2) = 0.0;
        });
        fill_velocity_boundary(velocity,mesh);
        for (int step = 0; step < steps; ++step) {
            advance_channel_step(velocity,residual,eddy,nullptr,pressure,mesh,dt);
        }
        const auto measurement = diagnostics.measure(velocity,eddy,nullptr,0,mesh,dt);
        if (!measurement.finite) {
            throw std::runtime_error("Nonfinite channel temporal test");
        }
        for (int j = 0; j < ny; ++j) {
            const Real expected = profile[j]+final_amplitude*std::sin(wave*(j+0.5));
            errors[level] = std::max(errors[level],std::abs(measurement.center[0][j]-expected));
        }
    }

    const Real first_order = std::log2(errors[0]/errors[1]);
    const Real second_order = std::log2(errors[1]/errors[2]);
    amrex::Print() << "Channel RK3 errors " << errors[0] << ',' << errors[1] << ',' << errors[2]
                   << " observed orders " << first_order << ',' << second_order << '\n';
    if (!(first_order > 2.9 && first_order < 3.4 && second_order > 2.9 && second_order < 3.4)) {
        throw std::runtime_error("Channel time integration did not observe third order");
    }
}

} // namespace

int main(int argc, char* argv[])
{
    amrex::Initialize(argc,argv);
    int code = 0;
    try {
        projection_and_transport_contract();
        temporal_contract();
    } catch (const std::exception& error) {
        amrex::Print() << error.what() << '\n';
        code = 1;
    }
    amrex::Finalize();
    return code;
}
