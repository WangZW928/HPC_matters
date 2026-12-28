#ifndef AVWIS_IB_WALL_H_
#define AVWIS_IB_WALL_H_

#include "AVWiSIBInterpolation.H"
#include "AVWiSIBProjection.H"

#include <AMReX_GpuContainers.H>
#include <AMReX_iMultiFab.H>

#include <vector>

class MetricData;

namespace avwis::ibm::detail {

inline constexpr amrex::Real coincident_wall_crossing = 3;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real extrapolated_wall_neighbor(amrex::Array4<amrex::Real const> const& tags,
                                       amrex::Array4<amrex::Real const> const& start,
                                       amrex::Array4<amrex::Real const> const& crossing,
                                       amrex::IntVect const& cell, int d, int side, int n,
                                       amrex::Real wall, amrex::Real fallback,
                                       amrex::IntVect const& lo, amrex::IntVect const& hi) noexcept
{
    const amrex::Real signed_crossing = crossing(cell,1+d);
    const bool coincident = signed_crossing == coincident_wall_crossing;
    const amrex::Real oriented_crossing = signed_crossing*side;
    if (!coincident && !(oriented_crossing >= 1 && oriented_crossing <= 2)) return fallback;
    auto far = cell;
    far[d] -= side;
    if ((d != 2 && (far[d] < lo[d] || far[d] > hi[d])) || tags(far) == solid_cell) {
        return fallback;
    }
    const amrex::Real r = coincident ? 0 : oriented_crossing-1;
    return wall + (r-1)/(1+r)*(start(far,n)-wall);
}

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
    for (double value : base) {
        if (!std::isfinite(value)) throw std::runtime_error("Nonfinite IBM wall velocity");
    }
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

// The singleton path keeps the field inline. Multiple bodies share a
// single level of cell owners and upload only one rigid field per body.
// An all-fluid level has no fields or owners and never queries a wall trace.
struct WallView {
    WallField first;
    WallField const* fields;
    amrex::Array4<int const> owner;

    AMREX_GPU_HOST_DEVICE
    WallField const& by_id(int body) const noexcept
    {
        return fields ? fields[body] : first;
    }

    template<class Index>
    AMREX_GPU_HOST_DEVICE
    WallField const& solid(Index const& cell) const noexcept
    {
        return fields ? fields[owner(cell[0],cell[1],cell[2])] : first;
    }
};

// The d-th bit of a right cell identifies the face (right-e_d, right).
// Both centers can be fluid even though the segment intersects a thin body.
template<class Index>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool cut_face(amrex::Array4<int const> const& cuts, Index const& right, int d) noexcept
{
    return cuts && (cuts(right[0],right[1],right[2]) & (1 << d));
}

inline amrex::Array4<int const> cut_view(amrex::iMultiFab const* cuts, amrex::MFIter const& mfi)
{
    return cuts ? cuts->const_array(mfi) : amrex::Array4<int const>{};
}

struct WallTable {
    explicit WallTable(std::vector<WallField> const& fields,
                       amrex::iMultiFab const* owners = nullptr)
        : host(fields), owner(owners)
    {
        if ((host.size() > 1) != (owner != nullptr)) {
            throw std::logic_error("Invalid IBM wall table");
        }
        if (owner) {
            device.resize(host.size());
            amrex::Gpu::copy(amrex::Gpu::hostToDevice,host.begin(),host.end(),device.begin());
        }
    }

    WallView view(amrex::MFIter const& mfi) const
    {
        if (!owner) return {host.empty() ? WallField{} : host.front(),nullptr,{}};
        return {host.front(),device.data(),owner->const_array(mfi)};
    }

    std::vector<WallField> host;
    amrex::Gpu::DeviceVector<WallField> device;
    amrex::iMultiFab const* owner;
};

class TensorPressure;

// Optional dimensionless face mobility is the inverse diagonal of the
// implicit mirror term. The provisional flux must use the same scaling.
// Values in (0,1] are required on a single-component face layout.
ProjectionReport project_bodies(amrex::Geometry const& geometry, amrex::MultiFab const& tags,
                                amrex::Array<amrex::MultiFab,3>& flux, amrex::MultiFab& pressure,
                                WallTable const& walls, double dt, double tolerance,
                                int max_iterations, amrex::iMultiFab const* cuts = nullptr,
                                amrex::Array<amrex::MultiFab,3> const* mobility = nullptr,
                                MetricData const* stationary_metric = nullptr,
                                TensorPressure* tensor = nullptr);

} // namespace avwis::ibm::detail
#endif
