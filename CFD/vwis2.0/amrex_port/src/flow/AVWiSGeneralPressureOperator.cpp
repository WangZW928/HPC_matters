#include "AVWiSGeneralPressureOperator.H"
#include "AVWiSMappedOperators.H"

#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <stdexcept>

void apply_general_pressure_operator(
    amrex::MultiFab const& pressure,
    amrex::Array<amrex::MultiFab const*, 3> const& face_coefficients,
    amrex::Geometry const& logical_geometry, amrex::MultiFab& integrated_result)
{
    static_assert(AMREX_SPACEDIM == 3, "The general pressure operator requires 3D");
    auto const& cells = pressure.boxArray();
    auto const& distribution = pressure.DistributionMap();
    auto const& domain = logical_geometry.Domain();
    if (&pressure == &integrated_result || pressure.nComp() != 1 ||
        pressure.nGrowVect().min() < 1 || !cells.ixType().cellCentered() ||
        !cells.isDisjoint() || cells.minimalBox() != domain ||
        cells.numPts() != domain.numPts() || !logical_geometry.isAllPeriodic() ||
        integrated_result.nComp() != 1 || integrated_result.boxArray() != cells ||
        integrated_result.DistributionMap() != distribution) {
        throw std::invalid_argument("general pressure operator requires matching scalar fields on a complete periodic 3D cell layout with one pressure halo");
    }
    for (int d = 0; d < 3; ++d) {
        auto const* q = face_coefficients[d];
        if (!q || q->nComp() != 3 ||
            q->boxArray() != amrex::convert(cells, amrex::IntVect::TheDimensionVector(d)) ||
            q->DistributionMap() != distribution) {
            throw std::invalid_argument("general pressure operator requires three coefficients on each matching face layout");
        }
    }

    int aliases = 0;
    for (amrex::MFIter mfi(integrated_result); mfi.isValid(); ++mfi) {
        if (pressure[mfi].dataPtr() == integrated_result[mfi].dataPtr()) aliases = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(aliases);
    if (aliases) {
        throw std::invalid_argument("general pressure operator rejects aliased pressure and output");
    }

    auto const inverse_h = logical_geometry.InvCellSizeArray();
    for (amrex::MFIter mfi(integrated_result, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const p = pressure.const_array(mfi);
        auto const qx = face_coefficients[0]->const_array(mfi);
        auto const qy = face_coefficients[1]->const_array(mfi);
        auto const qz = face_coefficients[2]->const_array(mfi);
        auto const result = integrated_result.array(mfi);
        amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            auto const x_low = metric_face_gradient_value(p, qx, i, j, k, 0, 0, inverse_h);
            auto const x_high = metric_face_gradient_value(p, qx, i+1, j, k, 0, 0, inverse_h);
            auto const y_low = metric_face_gradient_value(p, qy, i, j, k, 1, 0, inverse_h);
            auto const y_high = metric_face_gradient_value(p, qy, i, j+1, k, 1, 0, inverse_h);
            auto const z_low = metric_face_gradient_value(p, qz, i, j, k, 2, 0, inverse_h);
            auto const z_high = metric_face_gradient_value(p, qz, i, j, k+1, 2, 0, inverse_h);
            result(i,j,k) = -((x_high-x_low) + (y_high-y_low) + (z_high-z_low));
        });
    }
}
