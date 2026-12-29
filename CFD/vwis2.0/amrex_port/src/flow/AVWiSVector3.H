#ifndef AVWIS_VECTOR3_H_
#define AVWIS_VECTOR3_H_

#include <AMReX_Array.H>
#include <AMReX_REAL.H>

namespace avwis::vector3 {

using Vector = amrex::GpuArray<amrex::Real,3>;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real dot(Vector const& a, Vector const& b) noexcept
{
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Vector cross(Vector const& a, Vector const& b) noexcept
{
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}

} // namespace avwis::vector3
#endif
