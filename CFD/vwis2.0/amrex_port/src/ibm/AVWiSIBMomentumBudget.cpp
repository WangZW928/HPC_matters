#include "AVWiSIBMomentumBudget.H"

#include "AVWiSIBInterpolation.H"

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

namespace avwis::ibm::detail {
namespace {

using amrex::IntVect;
using amrex::MultiFab;
using amrex::Real;
using FaceFlux = amrex::Array<MultiFab,3>;
using FaceViews = amrex::GpuArray<amrex::Array4<Real const>,3>;
using Vector = amrex::GpuArray<Real,3>;
using Sum = amrex::ReduceOpSum;

// The local and MPI sums use the same stage-major order.
enum PreprojectionComponent {
    start_x, start_y, start_z,
    predicted_x, predicted_y, predicted_z,
    carried_x, carried_y, carried_z,
    contracted_x, contracted_y, contracted_z,
    implicit_x, implicit_y, implicit_z,
    preprojection_components
};

} // namespace

void record_preprojection_momentum(MultiFab const& tags, MultiFab const& start,
                                    MultiFab const& predicted, FaceFlux const& staged_flux,
                                    FaceFlux const& implicit_flux, Vector const& area,
                                    Vec const& spacing, MomentumBudget& budget)
{
    amrex::ReduceOps<Sum,Sum,Sum, Sum,Sum,Sum, Sum,Sum,Sum, Sum,Sum,Sum, Sum,Sum,Sum> reduce;
    amrex::ReduceData<double,double,double, double,double,double, double,double,double,
                      double,double,double, double,double,double> data(reduce);
    using Tuple = decltype(data)::Type;
    const auto face_area = area;
    for (amrex::MFIter mfi(tags,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto mask = tags.const_array(mfi);
        const auto u0 = start.const_array(mfi);
        const auto u1 = predicted.const_array(mfi);
        const FaceViews staged{staged_flux[0].const_array(mfi),staged_flux[1].const_array(mfi),
                               staged_flux[2].const_array(mfi)};
        const FaceViews implicit{implicit_flux[0].const_array(mfi),implicit_flux[1].const_array(mfi),
                                 implicit_flux[2].const_array(mfi)};
        reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Tuple {
            const IntVect p(i,j,k);
            if (mask(p) == solid_cell) {
                return {};
            }
            Vector carried, contracted, weighted;
            for (int d = 0; d < 3; ++d) {
                carried[d] = cartesian_cell_velocity(staged[d],p,d,face_area[d],carried_flux);
                contracted[d] = cartesian_cell_velocity(staged[d],p,d,face_area[d],contracted_flux);
                weighted[d] = cartesian_cell_velocity(implicit[d],p,d,face_area[d]);
            }
            return {u0(p,0),u0(p,1),u0(p,2),
                    u1(p,0),u1(p,1),u1(p,2),
                    carried[0],carried[1],carried[2],
                    contracted[0],contracted[1],contracted[2],
                    weighted[0],weighted[1],weighted[2]};
        });
    }
    const auto totals = data.value();
    const double volume = spacing[0]*spacing[1]*spacing[2];
    double sums[]{amrex::get<start_x>(totals),amrex::get<start_y>(totals),amrex::get<start_z>(totals),
                  amrex::get<predicted_x>(totals),amrex::get<predicted_y>(totals),amrex::get<predicted_z>(totals),
                  amrex::get<carried_x>(totals),amrex::get<carried_y>(totals),amrex::get<carried_z>(totals),
                  amrex::get<contracted_x>(totals),amrex::get<contracted_y>(totals),amrex::get<contracted_z>(totals),
                  amrex::get<implicit_x>(totals),amrex::get<implicit_y>(totals),amrex::get<implicit_z>(totals)};
    amrex::ParallelDescriptor::ReduceRealSum(sums,preprojection_components);
    for (int d = 0; d < 3; ++d) {
        budget.start[d] = volume*sums[start_x+d];
        budget.predicted[d] = volume*sums[predicted_x+d];
        budget.carried[d] = volume*sums[carried_x+d];
        budget.contracted[d] = volume*sums[contracted_x+d];
        budget.implicit[d] = volume*sums[implicit_x+d];
    }
}

Vec projected_momentum(MultiFab const& tags, MultiFab const& reconstructed, Vec const& spacing)
{
    amrex::ReduceOps<Sum,Sum,Sum> reduce;
    amrex::ReduceData<double,double,double> data(reduce);
    using Tuple = decltype(data)::Type;
    for (amrex::MFIter mfi(reconstructed,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto mask = tags.const_array(mfi);
        const auto velocity = reconstructed.const_array(mfi);
        reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Tuple {
            if (mask(i,j,k) == solid_cell) {
                return {};
            }
            return {velocity(i,j,k,0),velocity(i,j,k,1),velocity(i,j,k,2)};
        });
    }
    const auto totals = data.value();
    const double volume = spacing[0]*spacing[1]*spacing[2];
    double sums[]{amrex::get<0>(totals),amrex::get<1>(totals),amrex::get<2>(totals)};
    amrex::ParallelDescriptor::ReduceRealSum(sums,3);
    return {volume*sums[0],volume*sums[1],volume*sums[2]};
}

} // namespace avwis::ibm::detail
