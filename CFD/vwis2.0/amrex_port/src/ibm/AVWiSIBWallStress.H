#ifndef AVWIS_IB_WALL_STRESS_H_
#define AVWIS_IB_WALL_STRESS_H_

#include "AVWiSIBWallFunction.H"

namespace avwis::ibm::detail {

// WallModel.C with -IB_wm 1, a stationary smooth surface, finite Re,
// d_dh1_wm=.001 and d_dhratio_wm=1.05. Inputs are in one Cartesian frame.
// The caller supplies the actual donor sample and the accepted friction
// velocity, and owns both history commitment and spatial staging.
struct WallStressPoint {
    WallVector velocity{};
    WallVector tangent{};
    WallVector normal{};
    amrex::Real ustar{};
    amrex::Real tau{};
    bool outer{};
    bool valid{};
};

AMREX_GPU_HOST_DEVICE inline amrex::Real wall_dot(WallVector const& a, WallVector const& b) noexcept
{
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

AMREX_GPU_HOST_DEVICE inline WallVector wall_cross(WallVector const& a, WallVector const& b) noexcept
{
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}

// Integrate both moments of inverse effective viscosity. Retain only
// the first interval and the interpolation at sb, with no per-thread
// variable-length arrays. Reproduce the original last grid point.
AMREX_GPU_HOST_DEVICE inline bool wall_inner_profile(
    amrex::Real nu, amrex::Real sb, amrex::Real sc, amrex::Real speed, amrex::Real dp,
    amrex::Real& ustar, amrex::Real& modeled) noexcept
{
    using amrex::Real;
    constexpr Real ratio = 1.05, dh = .001;
    Real const levels = std::log(sc*(ratio-1)/dh+1)/std::log(ratio);
    if (!(levels >= 1 && levels < 4096)) return false;
    Real const up = std::pow(std::abs(nu*dp),1./3.);
    Real const u = std::sqrt(ustar*ustar+up*up);
    Real s0 = 0, s1 = 0, at0 = 0, at1 = 0, first0 = 0, first1 = 0;
    Real z = 0, nut = 0;
    for (int k = 1; k <= int(levels); ++k) {
        Real const dz = dh*std::pow(ratio,Real(k));
        Real const next = z+dz;
        Real const yp = next*u/nu;
        Real const damping = 1-std::exp(-yp/19);
        Real const viscosity = nu*.41*yp*(damping*damping);
        Real const denominator = nu+.5*(nut+viscosity);
        Real const inc0 = (next-z)/denominator;
        Real const inc1 = (next-z)*.5*(next+z)/denominator;
        if (k == 1) {
            first0 = inc0;
            first1 = inc1;
        }
        if (sb >= z && sb <= next) {
            Real const w = (sb-z)/(next-z);
            at0 = s0+w*inc0;
            at1 = s1+w*inc1;
        }
        s0 += inc0;
        s1 += inc1;
        z = next;
        nut = viscosity;
    }
    // The native interpolation index would otherwise be undefined.
    if (!(sb <= z && s0 > 0)) return false;
    Real const coefficient = (speed-dp*s1)/s0;
    ustar = std::sqrt(std::abs(nu*(dp*first1+coefficient*first0)/(dh*ratio)));
    modeled = dp*at1+coefficient*at0;
    return true;
}

AMREX_GPU_HOST_DEVICE inline WallStressPoint wall_stress_point(
    bool power, amrex::Real nu, amrex::Real sb, amrex::Real sc, amrex::Real previous,
    WallVector const& normal, WallVector const& sample, WallVector const& dp) noexcept
{
    using amrex::Real;
    using amrex::Math::isfinite;
    if (!(nu > 0 && sb >= 0 && sc > sb && previous >= 0 &&
          std::abs(wall_dot(normal,normal)-1) < 1.e-10) ||
        !isfinite(nu) || !isfinite(sc) || !isfinite(previous)) return {};
    WallStressPoint result{};
    result.normal = normal;
    Real const un = wall_dot(sample,normal);
    WallVector tangential{}, direction{};
    for (int d=0; d<3; ++d) {
        if (!isfinite(dp[d])) return {};
        tangential[d] = sample[d]-un*normal[d];
    }
    Real const speed = std::sqrt(wall_dot(tangential,tangential));
    for (int d=0; d<3; ++d) {
        result.tangent[d] = tangential[d]/(speed+1.e-11);
        direction[d] = tangential[d]/(speed+1.e-19);
    }
    constexpr Real a = 8.3, b = 1./7.;
    Real const law = std::pow(speed*std::pow(nu,b)/(a*std::pow(sc,b)),1/(1+b));
    Real const viscous = std::sqrt(nu*speed/sc);
    Real modeled = speed*sb/sc;
    if (power) {
        Real const scale = law > viscous ? law : viscous;
        result.outer = sc*scale/nu > 12.;
        result.ustar = result.outer ? law : viscous;
        if (result.outer) modeled = a*law*std::pow(sb*scale/nu,b);
        for (int d=0; d<3; ++d) direction[d] = speed > 1.e-11 ? tangential[d]/speed : 0.;
    } else {
        Real initial = previous;
        if (initial == 0) initial = sc*law/nu > 12. ? law : viscous;
        result.outer = sc*initial/nu > 12.;
        result.ustar = result.outer ? initial : viscous;
        if (result.outer && !wall_inner_profile(nu,sb,sc,speed,wall_dot(dp,direction),
                                                result.ustar,modeled)) return {};
    }
    result.tau = result.ustar*result.ustar;
    if (!isfinite(result.tau)) return {};
    for (int d=0; d<3; ++d) {
        result.velocity[d] = modeled*direction[d]+sb/sc*un*normal[d];
        if (!isfinite(result.velocity[d])) return {};
    }
    result.valid = true;
    return result;
}

using WallGradient = amrex::GpuArray<WallVector,3>; // rows are velocity components
struct WallStressFace {
    WallGradient local{}; // normal, tangent, binormal in both indices
    WallGradient gradient{};
    WallVector traction{}; // stress dotted with the positive coordinate direction times area
    bool valid{};
};

AMREX_GPU_HOST_DEVICE inline WallStressFace wall_stress_face(
    WallStressPoint const& point, WallGradient const& gradient, int axis,
    amrex::Real h, amrex::Real nu, amrex::Real eddy) noexcept
{
    using amrex::Real;
    using amrex::Math::isfinite;
    if (!point.valid || axis < 0 || axis > 2 || !(nu > 0 && h > 0 && eddy >= 0) ||
        !isfinite(nu+eddy) || !isfinite(h)) return {};
    Real const viscosity = nu+eddy;
    WallGradient const basis{point.normal,point.tangent,wall_cross(point.normal,point.tangent)};
    // Comput_du_Compgrid uses the cofactor frame. The small regularization
    // in the tangential unit vector makes this differ from its transpose.
    WallGradient const cofactor{wall_cross(basis[1],basis[2]),wall_cross(basis[2],basis[0]),
                                 wall_cross(basis[0],basis[1])};
    WallStressFace result{};
    for (int j=0; j<3; ++j) {
        WallVector directional{};
        for (int i=0; i<3; ++i) directional[i] = wall_dot(gradient[i],basis[j]);
        for (int i=0; i<3; ++i) {
            result.local[i][j] = wall_dot(basis[i],directional);
            if (!isfinite(result.local[i][j])) return {};
        }
    }
    result.local[1][0] = point.tau/viscosity;
    for (int i=0; i<3; ++i) {
        for (int j=0; j<3; ++j) {
            Real value = 0.;
            for (int a=0; a<3; ++a) {
                Real row = 0.;
                for (int b=0; b<3; ++b) row += result.local[a][b]*cofactor[b][j];
                value += basis[a][i]*row;
            }
            result.gradient[i][j] = value;
            if (!isfinite(value)) return {};
        }
    }
    for (int i=0; i<3; ++i) {
        result.traction[i] = h*h*viscosity*(result.gradient[i][axis]+result.gradient[axis][i]);
        if (!isfinite(result.traction[i])) return {};
    }
    result.valid = true;
    return result;
}

} // namespace avwis::ibm::detail

#endif
