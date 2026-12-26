#ifndef AVWIS_IB_WALL_FUNCTION_H_
#define AVWIS_IB_WALL_FUNCTION_H_

#include <AMReX_Array.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>

#include <cmath>

namespace avwis::ibm {

using WallVector = amrex::GpuArray<amrex::Real,3>;

struct WallProfile {
    WallVector velocity{};
    amrex::Real ustar = 0;
    bool valid = false;
};

// VWiS WallFunctions::wall_function_s. Positions are measured along the
// image ray from the closest wall point to the forcing cell (sb) and the
// interpolated donor (sc). The normal and both velocities are in world axes.
// ustar is the friction velocity used by the profile, not an integrated force.
AMREX_GPU_HOST_DEVICE inline
WallProfile wall_function_s(amrex::Real nu, amrex::Real roughness_size,
                            amrex::Real sc, amrex::Real sb,
                            WallVector const& ua, WallVector const& uc,
                            WallVector const& normal) noexcept
{
    using amrex::Real;
    using amrex::Math::isfinite;
    if (!(nu > 0 && roughness_size >= 0 && sb >= 0 && sc > sb)
        || !isfinite(nu) || !isfinite(roughness_size) || !isfinite(sc)) return {};

    Real un = 0, length2 = 0;
    WallVector tangent{};
    for (int n = 0; n < 3; ++n) {
        tangent[n] = uc[n]-ua[n];
        un += tangent[n]*normal[n];
        length2 += normal[n]*normal[n];
    }
    if (!(std::abs(length2-1) < 1.e-10)) return {};
    Real speed2 = 0;
    for (int n = 0; n < 3; ++n) {
        tangent[n] -= un*normal[n];
        speed2 += tangent[n]*tangent[n];
    }

    Real const speed = std::sqrt(speed2);
    constexpr Real kappa = 0.4, a = 8.3, b = 1./7.;
    Real const ks = 0.033*roughness_size;
    bool const rough = ks > 1.e-9;
    if (rough && sc <= ks) return {};
    Real const ustar = rough ? speed*kappa/std::log(sc/ks)
        : std::pow(speed*std::pow(nu,b)/(a*std::pow(sc,b)),1/(1+b));
    Real const yplus = sb*ustar/nu;
    if (!isfinite(ustar) || !isfinite(yplus)) return {};

    Real modeled = speed*sb/sc;
    if (yplus > 12) {
        if (rough && sb <= ks) return {};
        modeled = rough ? ustar*std::log(sb/ks)/kappa : a*ustar*std::pow(yplus,b);
    }
    if (!isfinite(modeled)) return {};
    Real const ratio = speed > 1.e-10 ? modeled/speed : 0;
    WallProfile result{{},ustar,true};
    for (int n = 0; n < 3; ++n) {
        result.velocity[n] = (ratio*tangent[n]+sb/sc*un*normal[n])+ua[n];
        if (!isfinite(result.velocity[n])) return {};
    }
    return result;
}

} // namespace avwis::ibm
#endif
