#include "AVWiSIBLegacyFaceLoads.H"
#include "AVWiSIBInterpolation.H"

#include <AMReX_Geometry.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_iMultiFab.H>

#include <array>
#include <cmath>
#include <stdexcept>

namespace avwis::ibm {

LegacyFaceLoads legacy_face_loads(amrex::Geometry const& geometry, Vec const& moment_center,
                                  amrex::MultiFab const& tags, amrex::MultiFab const& velocity,
                                  amrex::MultiFab const& pressure, double viscosity,
                                  amrex::iMultiFab const* owners, int body,
                                  std::optional<double> periodic_z_midpoint)
{
    using namespace amrex;
    Box const domain = geometry.Domain();
    if (!tags.isDefined() || tags.nComp() != 1 || tags.nGrowVect().min() < 1 ||
        geometry.Coord() != CoordSys::cartesian || !domain.ok() ||
        geometry.isPeriodic(0) || geometry.isPeriodic(1) || !geometry.isPeriodic(2) ||
        body < 0 || (!owners && body != 0) || !std::isfinite(viscosity) || viscosity < 0) {
        throw std::invalid_argument("Invalid Cartesian legacy face load input");
    }
    auto const& boxes = tags.boxArray();
    auto compatible = [&](auto const& field, int components, int ghosts) {
        return field.isDefined() && field.nComp() == components &&
               field.nGrowVect().min() >= ghosts && field.boxArray() == boxes &&
               field.DistributionMap() == tags.DistributionMap();
    };
    if (!boxes.ixType().cellCentered() || !boxes.isDisjoint() || boxes.minimalBox() != domain ||
        boxes.numPts() != domain.numPts() || !compatible(velocity,3,1) ||
        !compatible(pressure,1,1) || (owners && !compatible(*owners,1,0))) {
        throw std::invalid_argument("Incompatible fields in legacy face loads");
    }

    auto const h = geometry.CellSizeArray();
    auto const lower = geometry.ProbLoArray();
    GpuArray<Real,3> center{}, area{};
    for (int d = 0; d < 3; ++d) {
        center[d] = moment_center[d];
        area[d] = h[(d+1)%3]*h[(d+2)%3];
        if (!std::isfinite(center[d]) || !(h[d] > 0) || !std::isfinite(area[d]) || !(area[d] > 0)) {
            throw std::invalid_argument("Invalid moment center or grid in legacy face loads");
        }
    }

    bool const unwrap = periodic_z_midpoint.has_value();
    Real const period = geometry.ProbLength(2);
    Real wrapped_midpoint = 0, midpoint_to_center = 0;
    if (unwrap) {
        if (!(period > 0) || !std::isfinite(period)) {
            throw std::invalid_argument("Invalid Z period in legacy face loads");
        }
        wrapped_midpoint = std::fmod(*periodic_z_midpoint-lower[2],period);
        if (wrapped_midpoint < 0) wrapped_midpoint += period;
        midpoint_to_center = *periodic_z_midpoint-moment_center[2];
        if (!std::isfinite(wrapped_midpoint) || !std::isfinite(midpoint_to_center)) {
            throw std::invalid_argument("Invalid periodic body midpoint in legacy face loads");
        }
    }

    // A forced cell owns each exposed face. Accumulate only after all its
    // faces have been evaluated. Regular and solid cells have no atomics.
    constexpr int count = 16; // pressure, shear, two moments, face areas, invalid flag
    Gpu::DeviceVector<Real> accumulator(count,0);
    auto* sums = accumulator.data();
    bool const filter = owners != nullptr;
    for (MFIter mfi(tags,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const t = tags.const_array(mfi);
        auto const u = velocity.const_array(mfi);
        auto const p = pressure.const_array(mfi);
        auto const ids = filter ? owners->const_array(mfi) : Array4<int const>{};
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            IntVect const cell(i,j,k);
            if (t(cell) == regular_cell || t(cell) == solid_cell) return;
            if (t(cell) != forced_cell || (filter && ids(cell) < 0) ||
                i == domain.smallEnd(0) || i == domain.bigEnd(0) ||
                j == domain.smallEnd(1) || j == domain.bigEnd(1)) {
                Gpu::Atomic::Add(sums+15,Real(1));
                return;
            }
            if (filter && ids(cell) != body) return;
            Real grad[3][3]{};
            Real offset[3]{};
            for (int d = 0; d < 3; ++d) {
                offset[d] = lower[d]+(cell[d]-domain.smallEnd(d)+0.5)*h[d]-center[d];
                auto lo = cell, hi = cell;
                --lo[d];
                ++hi[d];
                if (!domain.contains(lo) || t(lo) == solid_cell) lo = cell;
                if (!domain.contains(hi) || t(hi) == solid_cell) hi = cell;
                int const length = hi[d]-lo[d];
                if (length > 0) {
                    for (int c = 0; c < 3; ++c) {
                        grad[c][d] = (u(hi,c)-u(lo,c))/(h[d]*length);
                    }
                }
            }
            Real totals[15]{};
            for (int d = 0; d < 3; ++d) {
                for (int side = -1; side <= 1; side += 2) {
                    auto q = cell;
                    q[d] += side;
                    if (t(q) != regular_cell) continue;
                    Real const signed_area = side*area[d];
                    Real arm[] = {offset[0],offset[1],offset[2]};
                    arm[d] += 0.5*side*h[d];
                    if (unwrap) {
                        // Select the periodic image independently of the requested center.
                        Real const z = (cell[2]-domain.smallEnd(2)+0.5)*h[2]
                                       + (d == 2 ? 0.5*side*h[2] : 0);
                        Real dz = z-wrapped_midpoint;
                        if (dz >= 0.5*period) dz -= period;
                        if (dz < -0.5*period) dz += period;
                        arm[2] = midpoint_to_center+dz;
                    }
                    totals[12+d] += area[d];
                    for (int c = 0; c < 3; ++c) {
                        Real const fp = c == d ? -p(q)*signed_area : 0;
                        Real const fv = viscosity*(grad[c][d]+grad[d][c])*signed_area;
                        int const a = (c+1)%3, b = (c+2)%3;
                        totals[c] += fp;
                        totals[3+c] += fv;
                        totals[6+a] += arm[b]*fp;
                        totals[6+b] -= arm[a]*fp;
                        totals[9+a] += arm[b]*fv;
                        totals[9+b] -= arm[a]*fv;
                    }
                }
            }
            for (int c = 0; c < 15; ++c) {
                if (totals[c] != 0) Gpu::Atomic::Add(sums+c,totals[c]);
            }
        });
    }
    std::array<Real,count> sum{};
    Gpu::copy(Gpu::deviceToHost,accumulator.begin(),accumulator.end(),sum.begin());
    ParallelDescriptor::ReduceRealSum(sum.data(),count);
    if (sum[15] != 0) throw std::runtime_error("Invalid legacy face tag, owner or wall contact");
    for (auto x : sum) {
        if (!std::isfinite(x)) throw std::runtime_error("Non-finite legacy face loads");
    }
    LegacyFaceLoads result;
    auto& load = result.cartesian;
    for (int d = 0; d < 3; ++d) {
        load.pressure_force[d] = sum[d];
        load.viscous_force[d] = sum[3+d];
        load.pressure_moment[d] = sum[6+d];
        load.viscous_moment[d] = sum[9+d];
        result.native_pressure_moment[d] = -sum[6+d];
        result.native_viscous_moment[d] = -sum[9+d];
        result.projected_area[d] = 0.5*sum[12+d];
        load.area += sum[12+d];
    }
    if (!(load.area > 0)) throw std::runtime_error("No exposed faces for the requested IBM body");
    return result;
}

} // namespace avwis::ibm
