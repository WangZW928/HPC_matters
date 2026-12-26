#ifndef AVWIS_IB_REGULAR_WALL_H_
#define AVWIS_IB_REGULAR_WALL_H_

#include "AVWiSIBRegularInterpolation.H"
#include "AVWiSIBWallStress.H"

#include <AMReX_GpuContainers.H>
#include <vector>

namespace avwis::ibm::detail {

// Stationary -IB_wm 1 with -les 1, uniform Cartesian cells, periodic z.
// All input fields have synchronized one-cell halos. Every call starts
// from the accepted velocity, pressure and friction velocity. Scratch
// values in local_velocity never overwrite the accepted forced points.
class RegularWall {
public:
    RegularWall(amrex::Geometry const& geom, amrex::MultiFab const& tags,
                SurfaceSearch const& surface);
    void calculate(amrex::MultiFab const& tags, amrex::MultiFab const& velocity,
                   amrex::MultiFab const& pressure, amrex::MultiFab const& history,
                   amrex::Real nu, bool power, amrex::MultiFab& next);

    amrex::MultiFab const& eddy() const { return m_eddy; }
    amrex::MultiFab const& local_velocity() const { return m_local; }
    amrex::Array<amrex::MultiFab,3> const& stress() const { return m_stress; }

    // Captured by CUDA extended lambdas in the two point kernels.
    struct Point {
        amrex::IntVect cell;
        ImageStencil stencil;
        WallVector normal;
    };

private:
    amrex::Geometry m_geometry;
    amrex::Gpu::DeviceVector<Point> m_points;
    std::vector<amrex::Long> m_offsets;
    amrex::Long m_total = 0;
    amrex::MultiFab m_eddy, m_local, m_previous, m_dp;
    amrex::Gpu::DeviceVector<WallStressPoint> m_profiles;
    amrex::Array<amrex::MultiFab,3> m_stress;
};

// LESModel::ComputeEddyViscosity with constant Cs^2=.01, cube-root filter
// width and no -wallfunction modifier. A solid cell carries zero viscosity.
void regular_eddy_viscosity(amrex::Geometry const& geometry, amrex::MultiFab const& tags,
                           amrex::MultiFab const& velocity, amrex::MultiFab& eddy);

void validate_wall_history(amrex::MultiFab const& tags, amrex::MultiFab const& history, bool seed);

using RegularView = amrex::Array4<amrex::Real const>;

// The regular adjacent tag and nonperiodic one-sided boundary conditions
// in RHSSolver.C differ from the eddy viscosity used in CalculateVisc.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::Real regular_eddy_face(amrex::IntVect const& left, amrex::IntVect const& right, int d,
                              RegularView const& tags, RegularView const& eddy,
                              amrex::Box const& domain) noexcept
{
    if (tags(left) != regular_cell || tags(right) != regular_cell) return 0;
    if (d != 1 && (left[1] == domain.smallEnd(1) || left[1] == domain.bigEnd(1))) return 0;
    if (d != 2 && left[d] < domain.smallEnd(d)) return eddy(right);
    if (d != 2 && right[d] > domain.bigEnd(d)) return eddy(left);
    return .5*(eddy(left)+eddy(right));
}

// Symmetric Newtonian stress, integrated in the positive d direction.
// Native I maps to -z, reversing the priority of two obstructed sides.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::Real regular_stress(amrex::IntVect const& left, amrex::IntVect const& right, int d, int n,
                           RegularView const& u, RegularView const& tags, amrex::Real nu_h,
                           bool centered_blocked = false) noexcept
{
    amrex::Real gradient = u(right,n)-u(left,n);
    if (n == d) {
        gradient *= 2;
    } else {
        auto lp = left, rp = right, lm = left, rm = right;
        ++lp[n]; ++rp[n]; --lm[n]; --rm[n];
        bool const plus = tags(lp) != regular_cell || tags(rp) != regular_cell;
        bool const minus = tags(lm) != regular_cell || tags(rm) != regular_cell;
        auto const vp = .5*(u(lp,d)+u(rp,d));
        auto const vm = .5*(u(lm,d)+u(rm,d));
        auto const mean = .5*(u(left,d)+u(right,d));
        if (centered_blocked && plus && minus) gradient += .5*(vp-vm);
        else if (plus && (!minus || n != 2)) gradient += mean-vm;
        else if (minus) gradient += vp-mean;
        else gradient += .5*(vp-vm);
    }
    return nu_h*gradient;
}

// Each residual applies this rule to the raw integrated wall traction.
// A native cache, where required for diagnostics, is supplied by the test.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::Real regular_wall_difference(amrex::Real wall, amrex::Real base) noexcept
{
    return std::abs(wall) < 1.e-9 ? 0. : wall-base;
}

} // namespace avwis::ibm::detail

#endif
