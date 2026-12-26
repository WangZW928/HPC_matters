#ifndef AVWIS_IB_WALL_H_
#define AVWIS_IB_WALL_H_

#include "AVWiSIBRotor.H"

#include <AMReX_Geometry.H>

namespace avwis::ibm::detail {

// Evaluate the same rigid field on the surface, cell centers and face centers.
// A normal component is constant along its own axis of evaluation.
struct WallField {
    using Real = amrex::Real;
    amrex::GpuArray<Real,3> base;
    Real omega, y0, z0, dy, dz;

    AMREX_GPU_HOST_DEVICE
    Real trace(int n, Real y, Real z) const noexcept
    {
        if (omega == 0 || n == 0) return base[n];
        return n == 1 ? base[1]-omega*z : base[2]+omega*y;
    }

    AMREX_GPU_HOST_DEVICE
    Real at(int j, int k, int n, int face = -1) const noexcept
    {
        return trace(n,y0+(j-(face == 1 ? Real(0.5) : 0))*dy,
                       z0+(k-(face == 2 ? Real(0.5) : 0))*dz);
    }
};

inline WallField wall_field(amrex::Geometry const& geometry, Vec const& base, Rotor const& rotor)
{
    rotor.validate();
    using amrex::Real;
    auto const origin = [&](int d) {
        return static_cast<Real>(geometry.ProbLo(d)-rotor.center[d] +
                                  (0.5-geometry.Domain().smallEnd(d))*geometry.CellSize(d));
    };
    return {{Real(base[0]),Real(base[1]),Real(base[2])},Real(rotor.omega),
            origin(1),origin(2),geometry.CellSize(1),geometry.CellSize(2)};
}

} // namespace avwis::ibm::detail
#endif
