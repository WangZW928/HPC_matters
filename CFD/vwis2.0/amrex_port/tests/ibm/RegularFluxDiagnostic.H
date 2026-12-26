#ifndef AVWIS_IB_REGULAR_FLUX_DIAGNOSTIC_H_
#define AVWIS_IB_REGULAR_FLUX_DIAGNOSTIC_H_
#include "AVWiSIBAdvance.H"
#include "AVWiSIBLegacyFaceLoads.H"
#include "AVWiSIBRegularInterpolation.H"
#include "AVWiSIBRegularMomentum.H"
#include "AVWiSIBRegularProjection.H"

#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace {
using namespace avwis::ibm;
using amrex::MultiFab;
using amrex::IntVect;
using Faces = amrex::Array<MultiFab,3>;
constexpr double dt = .005;

void require(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

void copy(Faces& dst, Faces const& src)
{
    for (int d=0; d<3; ++d) {
        if (!dst[d].isDefined()) dst[d].define(src[d].boxArray(),src[d].DistributionMap(),1,1);
        MultiFab::Copy(dst[d],src[d],0,0,1,0);
    }
}

// Cubic cells, with n uniformly spaced cells per cylinder diameter.
struct Cylinder {
    amrex::Box const domain;
    amrex::RealBox const bounds{{-2.,-2.,0.},{4.,2.,.5}};
    amrex::Geometry const grid{domain,&bounds,0,amrex::Array<int,3>{0,0,1}.data()};
    amrex::BoxArray cells{domain};
    amrex::DistributionMapping mapping;
    SurfaceSearch const mesh{read_ucd("cylinder.ucd")};

    explicit Cylinder(int n = 8) : domain({0,0,0},{6*n-1,4*n-1,n/2-1})
    {
        cells.maxSize(16);
        mapping.define(cells);
    }
};

// One host transfer per snapshot on the IO rank of this small diagnostic.
// Pack both faces of each cell. Reflection uses the opposite y face and
// flips only its normal velocity. Do not symmetrize the computed state.
struct Snapshot {
    double forced_div = 0, regular_div = 0, wall = 0, interface_abs = 0;
    double asymmetry = 0, near_asymmetry = 0, exit_asymmetry = 0;
};

Snapshot observe(amrex::Geometry const& grid, MultiFab const& tags, Faces const& q)
{
    MultiFab packed(tags.boxArray(),tags.DistributionMap(),7,0);
    for (amrex::MFIter mfi(packed); mfi.isValid(); ++mfi) {
        auto const t = tags.const_array(mfi);
        auto const values = packed.array(mfi);
        amrex::GpuArray<amrex::Array4<double const>,3> const faces{
            q[0].const_array(mfi),q[1].const_array(mfi),q[2].const_array(mfi)};
        amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            IntVect const c(i,j,k);
            values(c,0) = t(c);
            for (int d=0; d<3; ++d) {
                auto hi = c;
                ++hi[d];
                values(c,1+2*d) = faces[d](c);
                values(c,2+2*d) = faces[d](hi);
            }
        });
    }
    auto const& box = grid.Domain();
    amrex::DistributionMapping const owner(amrex::Vector<int>{amrex::ParallelDescriptor::IOProcessorNumber()});
    MultiFab whole(amrex::BoxArray(box),owner,7,0);
    whole.ParallelCopy(packed,0,0,7,0,0);
    Snapshot result;
    if (!amrex::ParallelDescriptor::IOProcessor()) return result;
    amrex::FArrayBox host(box,7,amrex::The_Pinned_Arena());
    amrex::Gpu::dtoh_memcpy_async(host.dataPtr(),whole[0].dataPtr(),host.size()*sizeof(double));
    amrex::Gpu::streamSynchronizeAll();
    auto const f = host.const_array();
    double const volume = grid.CellSize(0)*grid.CellSize(1)*grid.CellSize(2);
    for (amrex::BoxIterator it(box); it.ok(); ++it) {
        auto const c = it();
        auto mirror = c;
        mirror[1] = box.bigEnd(1)-c[1];
        double net = 0;
        for (int d=0; d<3; ++d) {
            net += f(c,2+2*d)-f(c,1+2*d);
            for (int side=0; side<2; ++side) {
                double const value = f(c,1+2*d+side);
                double const other = f(mirror,1+2*d+(d == 1 ? 1-side : side));
                double const error = std::abs(value-(d == 1 ? -other : other));
                result.asymmetry = std::max(result.asymmetry,error);
                if (c[0] >= box.bigEnd(0)-1) result.exit_asymmetry = std::max(result.exit_asymmetry,error);
                if (f(c,0) != forced_cell) continue;
                result.near_asymmetry = std::max(result.near_asymmetry,error);
                auto adj = c;
                adj[d] += 2*side-1;
                if (d == 2) adj[d] = (adj[d]+box.length(d))%box.length(d);
                if (f(adj,0) == regular_cell) result.interface_abs += std::abs(value);
                if (f(adj,0) == solid_cell) result.wall = std::max(result.wall,std::abs(value));
            }
        }
        if (f(c,0) == regular_cell) result.regular_div = std::max(result.regular_div,std::abs(net)/volume);
        if (f(c,0) == forced_cell) result.forced_div = std::max(result.forced_div,std::abs(net)/volume);
    }
    return result;
}

} // namespace
#endif
