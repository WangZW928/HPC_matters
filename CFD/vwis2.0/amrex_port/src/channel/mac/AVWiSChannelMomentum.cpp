#include "AVWiSChannelFlux.H"
#include "AVWiSChannelProjection.H"
#include "AVWiSChannelSlab.H"
#include "AVWiSLESClosure.H"

#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace avwis::channel {

Mesh::Mesh(const Options& o)
    : cells({0,0,0},{o.nx-1,o.ny-1,o.nz-1}),
      velocity_box(amrex::grow(cells,1)),
      sgs_box(amrex::grow(cells,amrex::IntVect{1,0,1})),
      y_planes({0,0,0},{o.nx-1,o.ny,o.nz-1}),
      yf(o.ny+1), yc(o.ny), dy(o.ny), inv_dy(o.ny), inv_dc(o.ny+1),
      dx(o.lx/o.nx), dz(o.lz/o.nz), nu(1.0/o.retau), cs2(o.cs*o.cs)
{
    const Real edge = std::tanh(o.stretch);
    for (int j = 0; j <= o.ny/2; ++j) {
        const Real eta = 2.0*j/o.ny-1.0;
        const Real location = 1.0+(edge > 0.0 ? std::tanh(o.stretch*eta)/edge : eta);
        yf[j] = location;
        yf[o.ny-j] = height-location;
    }
    for (int j = 0; j < o.ny; ++j) {
        dy[j] = yf[j+1]-yf[j];
        yc[j] = average(yf[j+1],yf[j]);
        if (dy[j] <= 0.0 || !std::isfinite(1.0/dy[j])) {
            throw std::runtime_error("Channel stretch yields coincident y faces");
        }
        inv_dy[j] = 1.0/dy[j];
    }
    inv_dc.front() = inv_dy.front();
    inv_dc.back() = inv_dy.back();
    for (int j = 1; j < o.ny; ++j) {
        inv_dc[j] = 1.0/(yc[j]-yc[j-1]);
    }
    std::vector<Real> host_metrics;
    host_metrics.reserve(yf.size()+yc.size()+dy.size()+inv_dy.size()+inv_dc.size());
    for (const auto* metric : {&yf,&yc,&dy,&inv_dy,&inv_dc}) {
        host_metrics.insert(host_metrics.end(),metric->begin(),metric->end());
    }
    metrics.resize(host_metrics.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice,host_metrics.begin(),host_metrics.end(),
                     metrics.begin());
}

MeshView Mesh::view() const noexcept
{
    const auto* yf_view = metrics.data();
    const auto* yc_view = yf_view+yf.size();
    const auto* dy_view = yc_view+yc.size();
    const auto* inv_dy_view = dy_view+dy.size();
    const auto* inv_dc_view = inv_dy_view+inv_dy.size();
    return {cells.length(0),cells.length(1),cells.length(2),dx,dz,1.0/dx,1.0/dz,nu,cs2,
            yf_view,yc_view,dy_view,inv_dy_view,inv_dc_view};
}

namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int periodic_index(int n, int length) noexcept
{
    return n == -1 ? length-1 : (n == length ? 0 : n);
}

struct PerturbationMode {
    Real kx, kz, phase, length, amplitude, derivative_x, derivative_z;
    bool upper_wall, roll;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wall_envelope(Real y, const PerturbationMode& mode) noexcept
{
    const Real d = mode.upper_wall ? height-y : y;
    const Real s2 = square(d/mode.length);
    const Real far_wall = square(1.0-square(d/height));
    return far_wall*s2*std::exp(1.0-s2);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wall_law(Real d, Real retau) noexcept
{
    // Reichardt composite law, with a smooth zero slope at the midplane.
    const Real yp = retau*d*(1.0+square(d)*(1.0-d));
    return std::log1p(0.41*yp)/0.41
        + 7.8*(1.0-std::exp(-yp/11.0)-(yp/11.0)*std::exp(-yp/3.0));
}

std::vector<PerturbationMode> perturbation_modes(const Options& o, const Mesh& mesh)
{
    constexpr int count = 20;
    std::mt19937_64 generator(o.seed);
    auto unit = [&]() {
        return static_cast<Real>(generator() >> 11)*0x1p-53;
    };
    auto integer = [&](int lo, int hi) {
        return lo+static_cast<int>((hi+1-lo)*unit());
    };
    const int mz_max = std::clamp(static_cast<int>(std::min(o.lz*o.retau/65.0,
                                                          Real(o.nz/4))),1,o.nz/4);
    const int mz_min = std::clamp(static_cast<int>(std::min(o.lz*o.retau/240.0,
                                                          Real(mz_max))),1,mz_max);
    const int mx_max = std::clamp(static_cast<int>(std::min(o.lx*o.retau/130.0,
                                                          Real(o.nx/4))),1,o.nx/4);

    std::vector<PerturbationMode> modes;
    modes.reserve(4*count);
    for (bool upper : {false,true}) {
        for (bool roll : {false,true}) {
            for (int m = 0; m < count; ++m) {
                const bool outer = m < count/4;
                const int mx = m == 0 ? 0 : integer(-mx_max,mx_max);
                const int mz = integer(outer ? 1 : mz_min,outer ? mz_min : mz_max);
                const Real kx = 2.0*pi*mx/o.lx;
                const Real kz = 2.0*pi*mz/o.lz;
                const Real length_plus = outer ? 60.0+45.0*unit() : 18.0+30.0*unit();
                const Real length = std::clamp(length_plus/o.retau,0.01,0.7);
                const Real scale = roll ? std::hypot(kz,1.0/length) : std::hypot(kx,kz);
                const Real amplitude = (roll ? 4.0 : 5.5)*o.perturbation/(std::sqrt(count)*scale);
                modes.push_back({kx,kz,2.0*pi*unit(),length,amplitude,
                                 2.0*std::sin(0.5*kx*mesh.dx)/mesh.dx,
                                 2.0*std::sin(0.5*kz*mesh.dz)/mesh.dz,upper,roll});
            }
        }
    }
    return modes;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real double_strain_x(Real nu, Velocity u, MeshView g, int i, int j, int k) noexcept
{
    return 2.0*nu*(u(i+1,j,k,x)-u(i,j,k,x))*g.inv_dx;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real double_strain_y(Real nu, Velocity u, MeshView g, int i, int j, int k) noexcept
{
    return 2.0*nu*(u(i,j+1,k,y)-u(i,j,k,y))*g.inv_dy[j];
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real double_strain_z(Real nu, Velocity u, MeshView g, int i, int j, int k) noexcept
{
    return 2.0*nu*(u(i,j,k+1,z)-u(i,j,k,z))*g.inv_dz;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real stress_xz(Velocity u, EddyViscosity nut, MeshView g, int i, int j, int k) noexcept
{
    const Real nu = g.nu+0.25*(nut(i-1,j,k-1)+nut(i,j,k-1)+nut(i-1,j,k)+nut(i,j,k));
    return nu*rate_xz(u,g,i,j,k);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real stress_yz(Velocity u, EddyViscosity nut, MeshView g, int i, int j, int k) noexcept
{
    return (g.nu+sgs_yz(nut,g,i,j,k))*rate_yz(u,g,i,j,k);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real momentum_x(Velocity u, EddyViscosity nut, MeshView g, int i, int j, int k,
                Real shear_below, Real shear_above) noexcept
{
    const Real ux = u(i,j,k,x);
    const Real adv_x = square(average(ux,u(i+1,j,k,x)))-square(average(u(i-1,j,k,x),ux));
    const Real adv_z = average(ux,u(i,j,k+1,x))*average(u(i-1,j,k+1,z),u(i,j,k+1,z))
        - average(u(i,j,k-1,x),ux)*average(u(i-1,j,k,z),u(i,j,k,z));
    const Real vis_x = double_strain_x(g.nu+nut(i,j,k),u,g,i,j,k)
        - double_strain_x(g.nu+nut(i-1,j,k),u,g,i-1,j,k);
    const Real vis_z = stress_xz(u,nut,g,i,j,k+1)-stress_xz(u,nut,g,i,j,k);
    return acceleration+(vis_x-adv_x)*g.inv_dx
        + (shear_above-shear_below)*g.inv_dy[j]+(vis_z-adv_z)*g.inv_dz;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real momentum_y(Velocity u, EddyViscosity nut, MeshView g, int i, int j, int k) noexcept
{
    const Real uy = u(i,j,k,y);
    // Volume-weighting the two adjacent cell velocities makes the
    // convecting divergence the volume-weighted cell divergence.
    // The transported velocity is always a midpoint.
    const Real below = 0.5*g.dy[j-1]*g.inv_dc[j];
    const Real above = 0.5*g.dy[j]*g.inv_dc[j];
    const Real adv_x = average(uy,u(i+1,j,k,y))*(below*u(i+1,j-1,k,x)+above*u(i+1,j,k,x))
        - average(u(i-1,j,k,y),uy)*(below*u(i,j-1,k,x)+above*u(i,j,k,x));
    const Real adv_y = square(average(uy,u(i,j+1,k,y)))-square(average(u(i,j-1,k,y),uy));
    const Real adv_z = average(uy,u(i,j,k+1,y))*(below*u(i,j-1,k+1,z)+above*u(i,j,k+1,z))
        - average(u(i,j,k-1,y),uy)*(below*u(i,j-1,k,z)+above*u(i,j,k,z));
    const Real vis_x = (g.nu+sgs_xy(nut,g,i+1,j,k))*rate_xy(u,g,i+1,j,k)
        - (g.nu+sgs_xy(nut,g,i,j,k))*rate_xy(u,g,i,j,k);
    const Real vis_y = double_strain_y(g.nu+nut(i,j,k),u,g,i,j,k)
        - double_strain_y(g.nu+nut(i,j-1,k),u,g,i,j-1,k);
    const Real vis_z = stress_yz(u,nut,g,i,j,k+1)-stress_yz(u,nut,g,i,j,k);
    return (vis_x-adv_x)*g.inv_dx+(vis_y-adv_y)*g.inv_dc[j]+(vis_z-adv_z)*g.inv_dz;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real momentum_z(Velocity u, EddyViscosity nut, MeshView g, int i, int j, int k) noexcept
{
    const Real uz = u(i,j,k,z);
    const Real adv_x = average(uz,u(i+1,j,k,z))*average(u(i+1,j,k-1,x),u(i+1,j,k,x))
        - average(u(i-1,j,k,z),uz)*average(u(i,j,k-1,x),u(i,j,k,x));
    const Real adv_y = average(uz,u(i,j+1,k,z))*average(u(i,j+1,k-1,y),u(i,j+1,k,y))
        - average(u(i,j-1,k,z),uz)*average(u(i,j,k-1,y),u(i,j,k,y));
    const Real adv_z = square(average(uz,u(i,j,k+1,z)))-square(average(u(i,j,k-1,z),uz));
    const Real vis_x = stress_xz(u,nut,g,i+1,j,k)-stress_xz(u,nut,g,i,j,k);
    const Real vis_y = stress_yz(u,nut,g,i,j+1,k)-stress_yz(u,nut,g,i,j,k);
    const Real vis_z = double_strain_z(g.nu+nut(i,j,k),u,g,i,j,k)
        - double_strain_z(g.nu+nut(i,j,k-1),u,g,i,j,k-1);
    return (vis_x-adv_x)*g.inv_dx+(vis_y-adv_y)*g.inv_dy[j]+(vis_z-adv_z)*g.inv_dz;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void accumulate_flux(amrex::Array4<Real> budget, int i, int j, int k,
                     StreamwiseFlux flux, Real weight) noexcept
{
    budget(i,j,k,0) += weight*flux.transport;
    budget(i,j,k,1) += weight*flux.molecular;
    budget(i,j,k,2) += weight*flux.sgs;
}

amrex::Box slab_cells(amrex::Box box, const ChannelSlab& slab)
{
    box.setSmall(y,slab.begin());
    box.setBig(y,slab.end()-1);
    return box;
}

void fill_boundary_region(amrex::FArrayBox& velocity, const Mesh& mesh, const amrex::Box& region)
{
    const auto u = velocity.array();
    const auto g = mesh.view();
    amrex::ParallelFor(region,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        const int ii = periodic_index(i,g.nx);
        const int kk = periodic_index(k,g.nz);
        const bool transverse_ghost = i != ii || k != kk;
        const bool y_ghost = j < 0 || j == g.ny;
        if (transverse_ghost || y_ghost) {
            const int jj = j == -1 ? 0 : (j == g.ny ? g.ny-1 : j);
            const Real reflection = y_ghost ? -1.0 : 1.0;
            u(i,j,k,x) = reflection*u(ii,jj,kk,x);
            u(i,j,k,z) = reflection*u(ii,jj,kk,z);
        }
        if (j <= 0 || j == g.ny) {
            u(i,j,k,y) = 0.0;
        } else if (transverse_ghost) {
            u(i,j,k,y) = u(ii,j,kk,y);
        }
    });
}

void fill_slab_local_boundary(amrex::FArrayBox& velocity, const Mesh& mesh, const ChannelSlab& slab)
{
    // Keep the physical wall ghost on its owning rank and leave the internal
    // halo to be overwritten by the exchange.
    auto region = velocity.box();
    if (!slab.lower()) {
        region.setSmall(y,slab.begin());
    }
    if (!slab.upper()) {
        region.setBig(y,slab.end()-1);
    }
    fill_boundary_region(velocity,mesh,region);
}

} // namespace

void fill_velocity_boundary(amrex::FArrayBox& velocity, const Mesh& mesh)
{
    fill_boundary_region(velocity,mesh,mesh.velocity_box);
}

void fill_slab_boundary(amrex::FArrayBox& velocity, const Mesh& mesh, ChannelSlab& slab)
{
    fill_slab_local_boundary(velocity,mesh,slab);
    slab.exchange_halos(velocity,x,3);
}

void initialize_laminar_profile(std::vector<Real>& u, const Mesh& mesh)
{
    // Integrate the exact steady discrete shear, tau(y_f) = 1 - y_f.
    u.resize(mesh.yc.size());
    u[0] = 0.5*mesh.dy[0]/mesh.nu;
    for (std::size_t j = 1; j < u.size(); ++j) {
        u[j] = u[j-1]+(1.0-mesh.yf[j])/(mesh.nu*mesh.inv_dc[j]);
    }
}

namespace {

void initialize_velocity_region(amrex::FArrayBox& velocity, const Mesh& mesh,
                                const Options& options, const amrex::Box& cells)
{
    const auto g = mesh.view();
    const auto u = velocity.array();
    const Real retau = options.retau;

    if (options.laminar) {
        std::vector<Real> profile;
        initialize_laminar_profile(profile,mesh);
        const int begin = cells.smallEnd(y);
        const int rows = cells.length(y);
        amrex::Gpu::DeviceVector<Real> initial(rows);
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,profile.begin()+begin,
                         profile.begin()+begin+rows,initial.begin());
        const Real* initial_u = initial.data();
        amrex::ParallelFor(cells,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            u(i,j,k,x) = initial_u[j-begin];
            u(i,j,k,y) = 0.0;
            u(i,j,k,z) = 0.0;
        });
        amrex::Gpu::streamSynchronize();
    } else {
        const auto host_modes = perturbation_modes(options,mesh);
        amrex::Gpu::DeviceVector<PerturbationMode> device_modes(host_modes.size());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,host_modes.begin(),host_modes.end(),
                         device_modes.begin());
        const auto* modes = device_modes.data();
        const int count = static_cast<int>(host_modes.size());
        amrex::ParallelFor(cells,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const Real center = g.yc[j];
            const Real distance = center < 1.0 ? center : height-center;
            Real ux = wall_law(distance,retau);
            Real uy = 0.0;
            Real uz = 0.0;
            // Discrete curls of edge-centered vector potentials give
            // independently seeded streaks (A_y) and rolls (A_x).
            for (int m = 0; m < count; ++m) {
                const PerturbationMode mode = modes[m];
                const Real theta = mode.kx*i*g.dx+mode.kz*k*g.dz+mode.phase;
                const Real half_x = 0.5*mode.kx*g.dx;
                if (mode.roll) {
                    const Real lower = wall_envelope(g.yf[j],mode);
                    const Real upper = wall_envelope(g.yf[j+1],mode);
                    const Real local_phase = theta+half_x;
                    const Real half_z = 0.5*mode.kz*g.dz;
                    uy -= mode.amplitude*mode.derivative_z*lower*std::sin(local_phase+half_z);
                    uz -= mode.amplitude*(upper-lower)*g.inv_dy[j]*std::cos(local_phase);
                } else {
                    const Real streak = mode.amplitude*wall_envelope(center,mode);
                    ux += streak*mode.derivative_z*std::sin(theta+0.5*mode.kz*g.dz);
                    uz -= streak*mode.derivative_x*std::sin(theta+half_x);
                }
            }
            u(i,j,k,x) = ux;
            u(i,j,k,y) = uy;
            u(i,j,k,z) = uz;
        });
        amrex::Gpu::streamSynchronize();
    }
}

} // namespace

void initialize_velocity(amrex::FArrayBox& velocity, const Mesh& mesh, const Options& options)
{
    initialize_velocity_region(velocity,mesh,options,mesh.cells);
    fill_velocity_boundary(velocity,mesh);
}

void initialize_slab_velocity(ChannelSlab& slab, const Mesh& mesh, const Options& options)
{
    auto& velocity = slab.velocity();
    initialize_velocity_region(velocity,mesh,options,slab_cells(mesh.cells,slab));
    fill_slab_boundary(velocity,mesh,slab);
}

namespace {

void compute_eddy_region(amrex::FArrayBox& eddy, const amrex::FArrayBox& velocity,
                         const Mesh& mesh, const amrex::Box& region)
{
    const auto nut = eddy.array();
    const auto u = velocity.const_array();
    const auto g = mesh.view();
    amrex::ParallelFor(region,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        if (g.cs2 == 0.0) {
            nut(i,j,k) = 0.0;
            return;
        }
        const int ii = periodic_index(i,g.nx);
        const int kk = periodic_index(k,g.nz);
        const Real sxx = (u(ii+1,j,kk,x)-u(ii,j,kk,x))*g.inv_dx;
        const Real syy = (u(ii,j+1,kk,y)-u(ii,j,kk,y))*g.inv_dy[j];
        const Real szz = (u(ii,j,kk+1,z)-u(ii,j,kk,z))*g.inv_dz;
        const Real two_sxy = 0.25*(rate_xy(u,g,ii,j,kk)+rate_xy(u,g,ii+1,j,kk)
            +rate_xy(u,g,ii,j+1,kk)+rate_xy(u,g,ii+1,j+1,kk));
        const Real two_syz = 0.25*(rate_yz(u,g,ii,j,kk)+rate_yz(u,g,ii,j,kk+1)
            +rate_yz(u,g,ii,j+1,kk)+rate_yz(u,g,ii,j+1,kk+1));
        const Real two_sxz = 0.25*(rate_xz(u,g,ii,j,kk)+rate_xz(u,g,ii+1,j,kk)
            +rate_xz(u,g,ii,j,kk+1)+rate_xz(u,g,ii+1,j,kk+1));
        const Real strain = std::sqrt(2.0*(square(sxx)+square(syy)+square(szz))
            +square(two_sxy)+square(two_syz)+square(two_sxz));
        const Real center = g.yc[j];
        const Real distance = center < 1.0 ? center : height-center;
        nut(i,j,k) = wall_limited_eddy_viscosity(g.cs2,g.dx*g.dy[j]*g.dz,strain,distance);
    });
}

template <bool UpdateVelocity = false>
void channel_residual_region(amrex::FArrayBox& residual, amrex::FArrayBox* face_budget,
                             const amrex::FArrayBox& velocity, const amrex::FArrayBox& eddy,
                             const Mesh& mesh, const amrex::Box& region, Real carry, Real weight,
                             amrex::Array4<Real> next = {}, Real coefficient = 0.0)
{
    const auto r = residual.array();
    const auto u = velocity.const_array();
    const auto nut = eddy.const_array();
    const auto g = mesh.view();
    const bool collect = face_budget != nullptr;
    const auto budget = collect ? face_budget->array() : amrex::Array4<Real>{};
    amrex::ParallelFor(region,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        const auto lower = streamwise_y_flux(u,nut,g,i,j,k);
        const auto upper = streamwise_y_flux(u,nut,g,i,j+1,k);
        const Real rx = momentum_x(u,nut,g,i,j,k,lower.shear(),upper.shear());
        const Real ry = j == 0 ? 0.0 : momentum_y(u,nut,g,i,j,k);
        const Real rz = momentum_z(u,nut,g,i,j,k);
        const Real stage_x = carry == 0.0 ? rx : carry*r(i,j,k,x)+rx;
        const Real stage_y = carry == 0.0 ? ry : carry*r(i,j,k,y)+ry;
        const Real stage_z = carry == 0.0 ? rz : carry*r(i,j,k,z)+rz;
        r(i,j,k,x) = stage_x;
        r(i,j,k,y) = stage_y;
        r(i,j,k,z) = stage_z;
        if (UpdateVelocity) {
            next(i,j,k,x) = u(i,j,k,x)+coefficient*stage_x;
            next(i,j,k,y) = u(i,j,k,y)+coefficient*stage_y;
            next(i,j,k,z) = u(i,j,k,z)+coefficient*stage_z;
        }
        if (collect) {
            accumulate_flux(budget,i,j,k,lower,weight);
            if (j+1 == g.ny) {
                accumulate_flux(budget,i,j+1,k,upper,weight);
            }
        }
    });
}

void add_residual(amrex::FArrayBox& velocity, const amrex::FArrayBox& residual,
                  const amrex::Box& region, Real coefficient)
{
    const auto u = velocity.array();
    const auto r = residual.const_array();
    amrex::ParallelFor(region,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        u(i,j,k,x) += coefficient*r(i,j,k,x);
        u(i,j,k,y) += coefficient*r(i,j,k,y);
        u(i,j,k,z) += coefficient*r(i,j,k,z);
    });
}

// Williamson's three-stage, two-register RK method. The projection
// acts on the tentative velocity every stage. Since P is linear,
// retaining the unprojected residual gives the same RK step on P F.
constexpr Real rk_carry[] = {0.0,-5.0/9.0,-153.0/128.0};
constexpr Real rk_update[] = {1.0/3.0,15.0/16.0,8.0/15.0};
constexpr Real rk_flux_weight[] = {1.0/6.0,3.0/10.0,8.0/15.0};

} // namespace

void compute_eddy_viscosity(amrex::FArrayBox& eddy, const amrex::FArrayBox& velocity,
                           const Mesh& mesh)
{
    compute_eddy_region(eddy,velocity,mesh,mesh.sgs_box);
}

void compute_slab_eddy(amrex::FArrayBox& eddy, const amrex::FArrayBox& velocity,
                       const Mesh& mesh, ChannelSlab& slab)
{
    compute_eddy_region(eddy,velocity,mesh,slab_cells(mesh.sgs_box,slab));
    slab.exchange_halos(eddy,0,1);
}

void channel_residual(amrex::FArrayBox& residual, amrex::FArrayBox* face_budget,
                      const amrex::FArrayBox& velocity, const amrex::FArrayBox& eddy,
                      const Mesh& mesh, Real carry, Real weight)
{
    channel_residual_region(residual,face_budget,velocity,eddy,mesh,mesh.cells,carry,weight);
}

void advance_channel_step(amrex::FArrayBox& velocity, amrex::FArrayBox& residual,
                          amrex::FArrayBox& eddy, amrex::FArrayBox* face_budget,
                          ChannelProjection& pressure, const Mesh& mesh, Real dt)
{
    for (int stage = 0; stage < 3; ++stage) {
        compute_eddy_viscosity(eddy,velocity,mesh);
        channel_residual(residual,face_budget,velocity,eddy,mesh,rk_carry[stage],rk_flux_weight[stage]);
        add_residual(velocity,residual,mesh.cells,dt*rk_update[stage]);
        fill_velocity_boundary(velocity,mesh);
        pressure.project(velocity,mesh);
    }
}

void advance_channel_slab_step(ChannelSlab& slab, ChannelProjection& pressure,
                               const Mesh& mesh, Real dt, bool collect_budget)
{
    auto& residual = slab.residual_[slab.rank()];
    auto& eddy = slab.eddy();
    auto* face_budget = collect_budget ? slab.budget() : nullptr;
    if (!slab.split()) {
        advance_channel_step(slab.velocity(),residual,eddy,face_budget,pressure,mesh,dt);
        return;
    }

    const auto cells = slab_cells(mesh.cells,slab);
    for (int stage = 0; stage < 3; ++stage) {
        auto& velocity = slab.velocity();
        compute_slab_eddy(eddy,velocity,mesh,slab);
        // The stencil reads only the old field. Rotate the MultiFab index
        // after launching the update without copying either velocity.
        auto& next = slab.velocity_[1-slab.active_][slab.rank()];
        channel_residual_region<true>(residual,face_budget,velocity,eddy,mesh,cells,
                                      rk_carry[stage],rk_flux_weight[stage],
                                      next.array(),dt*rk_update[stage]);
        slab.active_ = 1-slab.active_;
        fill_slab_local_boundary(next,mesh,slab);
        // Divergence needs the tentative y face from the upper neighbor.
        slab.exchange_halos(next,y,1,true);
        pressure.project(next,mesh);
    }
}

} // namespace avwis::channel
