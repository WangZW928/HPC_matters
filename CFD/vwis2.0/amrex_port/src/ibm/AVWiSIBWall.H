#ifndef AVWIS_IB_WALL_H_
#define AVWIS_IB_WALL_H_

#include "AVWiSIBRotor.H"

#include <AMReX_Geometry.H>

namespace avwis::ibm::detail {

// Evaluate the same rigid field on the surface, cell centers and face centers.
// A normal component is constant along its own axis of evaluation.
struct WallField {
    using Real = amrex::Real;
    amrex::GpuArray<Real,3> base, origin, spacing;
    Real omega;
    int a, b;

    AMREX_GPU_HOST_DEVICE
    Real trace(int n, Real u, Real v) const noexcept
    {
        if (omega == 0) return base[n];
        if (n == a) return base[a]-omega*v;
        if (n == b) return base[b]+omega*u;
        return base[n];
    }

    AMREX_GPU_HOST_DEVICE
    Real at(int i, int j, int k, int n, int face = -1) const noexcept
    {
        if (omega == 0) return base[n];
        int const index[3] = {i,j,k};
        return trace(n,origin[a]+(index[a]-(face == a ? Real(0.5) : 0))*spacing[a],
                       origin[b]+(index[b]-(face == b ? Real(0.5) : 0))*spacing[b]);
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
    return {{Real(base[0]),Real(base[1]),Real(base[2])},
            {origin(0),origin(1),origin(2)},
            {geometry.CellSize(0),geometry.CellSize(1),geometry.CellSize(2)},
            Real(rotor.omega),rotor.first(),rotor.second()};
}

} // namespace avwis::ibm::detail
#endif
