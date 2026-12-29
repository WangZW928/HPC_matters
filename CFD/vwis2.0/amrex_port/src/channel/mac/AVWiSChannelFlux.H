#ifndef AVWIS_CHANNEL_FLUX_H_
#define AVWIS_CHANNEL_FLUX_H_

#include "AVWiSTurbulentChannel.H"

namespace avwis::channel {

constexpr int x = 0;
constexpr int y = 1;
constexpr int z = 2;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real average(Real a, Real b) noexcept
{
    return 0.5*(a+b);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real square(Real a) noexcept
{
    return a*a;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real divergence(Velocity u, MeshView g, int i, int j, int k) noexcept
{
    return (u(i+1,j,k,x)-u(i,j,k,x))*g.inv_dx
        + (u(i,j+1,k,y)-u(i,j,k,y))*g.inv_dy[j]
        + (u(i,j,k+1,z)-u(i,j,k,z))*g.inv_dz;
}

// Face analogues of velocity gradients. xy and yz live on y faces, and
// xz lives along y edges. Off-diagonal rates below are twice S_ij.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real rate_xy(Velocity u, MeshView g, int i, int j, int k) noexcept
{
    return (u(i,j,k,x)-u(i,j-1,k,x))*g.inv_dc[j]
        + (u(i,j,k,y)-u(i-1,j,k,y))*g.inv_dx;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real rate_yz(Velocity u, MeshView g, int i, int j, int k) noexcept
{
    return (u(i,j,k,z)-u(i,j-1,k,z))*g.inv_dc[j]
        + (u(i,j,k,y)-u(i,j,k-1,y))*g.inv_dz;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real rate_xz(Velocity u, MeshView g, int i, int j, int k) noexcept
{
    return (u(i,j,k,z)-u(i-1,j,k,z))*g.inv_dx
        + (u(i,j,k,x)-u(i,j,k-1,x))*g.inv_dz;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real interpolate_to_y_face(Real below, Real above, MeshView g, int j) noexcept
{
    return 0.5*g.inv_dc[j]*(g.dy[j]*below+g.dy[j-1]*above);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real sgs_xy(EddyViscosity nut, MeshView g, int i, int j, int k) noexcept
{
    if (j == 0 || j == g.ny) {
        return 0.0;
    }
    return interpolate_to_y_face(average(nut(i-1,j-1,k),nut(i,j-1,k)),
                                  average(nut(i-1,j,k),nut(i,j,k)),g,j);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real sgs_yz(EddyViscosity nut, MeshView g, int i, int j, int k) noexcept
{
    if (j == 0 || j == g.ny) {
        return 0.0;
    }
    return interpolate_to_y_face(average(nut(i,j-1,k-1),nut(i,j-1,k)),
                                  average(nut(i,j,k-1),nut(i,j,k)),g,j);
}

struct StreamwiseFlux {
    Real transport;
    Real molecular;
    Real sgs;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real shear() const noexcept
    {
        return molecular+sgs-transport;
    }
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
StreamwiseFlux streamwise_y_flux(Velocity u, EddyViscosity nut, MeshView g,
                                int i, int j, int k) noexcept
{
    const Real rate = rate_xy(u,g,i,j,k);
    // The MAC transport flux uses a midpoint of the transported velocity
    // for the kinetic energy identity, including on the stretched mesh.
    const Real transport = average(u(i,j,k,y),u(i-1,j,k,y))
        * average(u(i,j-1,k,x),u(i,j,k,x));
    return {transport,g.nu*rate,sgs_xy(nut,g,i,j,k)*rate};
}

} // namespace avwis::channel

#endif
