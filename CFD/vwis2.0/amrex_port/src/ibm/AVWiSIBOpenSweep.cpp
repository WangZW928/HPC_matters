#include "AVWiSIBOpenSweep.H"
#include "AVWiSIBInterpolation.H"

#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuMemory.H>
#include <AMReX_ParallelDescriptor.H>

#include <cmath>
#include <stdexcept>

namespace avwis::ibm::detail {

using amrex::IntVect;
using amrex::MultiFab;
using amrex::Real;

void prepare_sweep_weights(amrex::Geometry const& grid, MultiFab const& tags,
                            MultiFab const& distance, double width,
                            amrex::Array<MultiFab,3>& mobility)
{
    if (!(width > 0 && std::isfinite(width))) {
        throw std::invalid_argument("Invalid IBM open_sweep width");
    }
    const auto lo = grid.Domain().smallEnd();
    const auto hi = grid.Domain().bigEnd();
    for (int d = 0; d < 3; ++d) {
        for (amrex::MFIter mfi(mobility[d]); mfi.isValid(); ++mfi) {
            const auto mask = tags.const_array(mfi);
            const auto gap = distance.const_array(mfi);
            const auto beta = mobility[d].array(mfi);
            amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect right(i,j,k);
                auto left = right;
                --left[d];
                Real value = 1;
                if ((d == 2 || (left[d] >= lo[d] && right[d] <= hi[d])) &&
                    mask(left) != solid_cell && mask(right) != solid_cell) {
                    // Use the more constrained of the two fluid centers.
                    value = sweep_factor(amrex::min(gap(left),gap(right)),width);
                }
                beta(right) = value;
            });
        }
        mobility[d].OverrideSync(grid.periodicity());
    }
}

void transfer_sweep_momentum(amrex::Geometry const& grid, MultiFab const& old_tags,
                             MultiFab const& tags, MultiFab const& velocity,
                             MultiFab& start, MultiFab& scratch, amrex::GpuArray<Real,3> old_wall,
                             amrex::GpuArray<Real,3> new_wall)
{
    const auto lo = grid.Domain().smallEnd();
    const auto hi = grid.Domain().bigEnd();
    amrex::Gpu::DeviceScalar<int> invalid(0);
    int* const fail = invalid.dataPtr();
    // Store the contribution per surviving neighbor, in velocity units
    // because all cells have equal volume. Relative momentum uses the
    // velocity of the wall when the source is fluid. Referencing a
    // covered cell to the new wall velocity would also transfer the
    // wall acceleration at a location now outside the fluid. The lab
    // momentum change in this remap alone is exactly
    // V*(N_revealed*new_wall - N_covered*old_wall) at unit density.
    for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
        const auto old = old_tags.const_array(mfi);
        const auto mask = tags.const_array(mfi);
        const auto before = velocity.const_array(mfi);
        const auto recovered = start.const_array(mfi);
        const auto share = scratch.array(mfi);
        amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const IntVect p(i,j,k);
            bool const covered = mask(p) == solid_cell;
            for (int n = 0; n < 3; ++n) share(p,n) = 0;
            if (covered == (old(p) == solid_cell)) return;
            int count = 0;
            for (int d = 0; d < 3; ++d) {
                for (int s = -1; s <= 1; s += 2) {
                    auto q = p;
                    q[d] += s;
                    if (d != 2 && (q[d] < lo[d] || q[d] > hi[d])) continue;
                    count += old(q) != solid_cell && mask(q) != solid_cell;
                }
            }
            if (count == 0) {
                amrex::Gpu::Atomic::Exch(fail,1);
                return;
            }
            for (int n = 0; n < 3; ++n) {
                Real const delta = covered ? before(p,n)-old_wall[n] : new_wall[n]-recovered(p,n);
                share(p,n) = delta/count;
            }
        });
    }
    int failed = invalid.dataValue();
    amrex::ParallelDescriptor::ReduceIntMax(failed);
    if (failed) {
        throw std::runtime_error("IBM open_sweep needs a surviving fluid face neighbor for every changing cell");
    }
    // Gather in deterministic face order on the owning rank. No remote
    // atomic writes or accumulation into duplicate ghost copies.
    scratch.FillBoundary(0,3,amrex::IntVect(1),grid.periodicity(),false);
    for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
        const auto old = old_tags.const_array(mfi);
        const auto mask = tags.const_array(mfi);
        const auto share = scratch.const_array(mfi);
        const auto u = start.array(mfi);
        amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const IntVect p(i,j,k);
            if (mask(p) == solid_cell || old(p) == solid_cell) return;
            for (int d = 0; d < 3; ++d) {
                for (int s = -1; s <= 1; s += 2) {
                    auto q = p;
                    q[d] += s;
                    if (d != 2 && (q[d] < lo[d] || q[d] > hi[d])) continue;
                    for (int n = 0; n < 3; ++n) u(p,n) += share(q,n);
                }
            }
        });
    }
}

} // namespace avwis::ibm::detail
