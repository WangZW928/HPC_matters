#ifndef AVWIS_IB_LEGACY_FORCE_H_
#define AVWIS_IB_LEGACY_FORCE_H_

#include "AVWiSIBSurface.H"

#include <AMReX_Geometry.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

#include <cmath>
#include <stdexcept>

namespace avwis::ibm {

// Cartesian specialization of FSI.C::CalculateForces1. Each forced cell
// contributes a grid-face area for each regular neighbor. Average both sides
// separately for each axis. Use the actual trial pose, including its periodic
// images, not a projection of the reference triangles. All ranks participate.
// Requires one filled ghost layer and a single immersed body.
inline Vec legacy_projected_area(amrex::Geometry const& geometry, amrex::MultiFab const& tags)
{
    using namespace amrex;
    auto const& domain = geometry.Domain();
    if (geometry.Coord() != CoordSys::cartesian || !domain.ok() ||
        geometry.isPeriodic(0) || geometry.isPeriodic(1) || !geometry.isPeriodic(2) ||
        !tags.isDefined() || tags.nComp() != 1 || tags.nGrowVect().min() < 1 ||
        !tags.boxArray().ixType().cellCentered() || !tags.boxArray().isDisjoint() ||
        tags.boxArray().minimalBox() != domain || tags.boxArray().numPts() != domain.numPts()) {
        throw std::invalid_argument("Legacy FSI area requires complete Cartesian tags with halos and periodic z");
    }

    ReduceOps<ReduceOpSum,ReduceOpSum,ReduceOpSum,ReduceOpSum> reduce;
    ReduceData<Long,Long,Long,Long> data(reduce);
    using Tuple = decltype(data)::Type;
    for (MFIter mfi(tags,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const t = tags.const_array(mfi);
        reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept -> Tuple {
            if (t(i,j,k) != 1) return {0,0,0,t(i,j,k) != 0 && t(i,j,k) != 3 ? 1 : 0};
            return {(t(i-1,j,k) == 0) + (t(i+1,j,k) == 0),
                    (t(i,j-1,k) == 0) + (t(i,j+1,k) == 0),
                    (t(i,j,k-1) == 0) + (t(i,j,k+1) == 0),0};
        });
    }
    auto const local = data.value();
    Long faces[] = {amrex::get<0>(local),amrex::get<1>(local),amrex::get<2>(local),amrex::get<3>(local)};
    ParallelDescriptor::ReduceLongSum(faces,4);
    if (faces[3]) throw std::runtime_error("Invalid IBM tag in legacy FSI area");

    auto const h = geometry.CellSizeArray();
    Vec area{};
    for (int d = 0; d < 3; ++d) {
        if (!std::isfinite(h[d]) || h[d] <= 0) throw std::invalid_argument("Invalid FSI grid spacing");
        area[d] = 0.5*static_cast<double>(faces[d])*h[(d+1)%3]*h[(d+2)%3];
        if (!std::isfinite(area[d])) throw std::runtime_error("Non-finite legacy FSI area");
    }
    return area;
}

// FSI.C scales the net force only. In particular, a spanwise-periodic
// extrusion has no end faces, so a zero projected area leaves that component
// unchanged. The fixed cutoff and operation order reproduce the native code.
inline Vec legacy_structure_force(Vec force, Vec const& area)
{
    for (int d = 0; d < 3; ++d) {
        if (!std::isfinite(area[d]) || area[d] < 0 || !std::isfinite(force[d])) {
            throw std::invalid_argument("Invalid legacy FSI area or force");
        }
        if (area[d] > 1.e-6) force[d] = force[d]/area[d]*2;
        if (!std::isfinite(force[d])) throw std::runtime_error("Non-finite legacy FSI force");
    }
    return force;
}

} // namespace avwis::ibm
#endif
