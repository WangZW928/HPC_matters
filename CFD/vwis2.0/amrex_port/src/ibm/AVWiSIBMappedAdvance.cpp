#include "AVWiSIBMappedAdvance.H"

#include <AMReX_Arena.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuMemory.H>

#include <array>
#include <cmath>

namespace avwis::ibm::detail {
namespace {

using amrex::IntVect;
using amrex::MultiFab;
using amrex::Real;
using Values = amrex::Array4<Real const>;
using Faces = amrex::Array<MultiFab,3>;
using Views = amrex::GpuArray<Values,3>;

amrex::FArrayBox host_copy(amrex::FArrayBox const& source)
{
    amrex::FArrayBox host(source.box(),source.nComp(),amrex::The_Pinned_Arena());
    amrex::Gpu::dtoh_memcpy(host.dataPtr(),source.dataPtr(),std::size_t(host.size())*sizeof(Real));
    return host;
}

ImageStencil mapped_image(amrex::Geometry const& grid, SurfaceSearch const& surface,
                          IntVect const& cell, Vec const& point, Values const& xyz,
                          Values const& mask)
{
    auto const hit = surface.nearest(point);
    Vec const ray{point[0]-hit.point[0],point[1]-hit.point[1],point[2]-hit.point[2]};
    ImageOffsets offsets;
    for (int n = -image_radius; n <= image_radius; ++n) {
        auto neighbor = cell;
        neighbor[1] += n;
        // The periodic coordinate halo holds the opposite domain's centers.
        // Use the continuous, signed z distance across the seam instead.
        offsets[image_radius+n] = {n*grid.CellSize(0),xyz(neighbor,1)-xyz(cell,1),
                                   n*grid.CellSize(2)};
    }

    constexpr int width = 2*image_radius+1;
    std::array<int,width*width*width> storage;
    auto const lo = cell-IntVect(image_radius);
    auto const hi = cell+IntVect(image_radius);
    amrex::Array4<int> donors(storage.data(),amrex::Dim3{lo[0],lo[1],lo[2]},
                              amrex::Dim3{hi[0]+1,hi[1]+1,hi[2]+1},1);
    auto const& domain = grid.Domain();
    for (amrex::BoxIterator bit(amrex::Box(lo,hi)); bit.ok(); ++bit) {
        auto const p = bit();
        donors(p) = -1;
        if (p[0] < domain.smallEnd(0) || p[0] > domain.bigEnd(0) ||
            p[1] < domain.smallEnd(1) || p[1] > domain.bigEnd(1) ||
            mask(p) != regular_cell) continue;
        Vec position = point;
        double side = 0;
        for (int d = 0; d < 3; ++d) {
            position[d] += offsets[image_radius+p[d]-cell[d]][d];
            side += ray[d]*(position[d]-hit.point[d]);
        }
        if (side > 0 && !surface.crosses(point,position)) donors(p) = regular_cell;
    }
    return make_orthogonal_stencil(cell,offsets,ray,hit.normal,donors);
}

} // namespace

MappedTile mapped_tile(amrex::Geometry const& grid, MetricData const& metric,
                       SurfaceSearch const& surface, double zmid,
                       MultiFab const& tags, amrex::MFIter const& mfi)
{
    auto const centers = host_copy(metric.cell_center_coordinates_cc()[mfi]);
    auto const labels = host_copy(tags[mfi]);
    auto const xyz = centers.const_array();
    auto const mask = labels.const_array();
    MappedTile result;
    for (amrex::BoxIterator bit(mfi.validbox()); bit.ok(); ++bit) {
        auto const cell = bit();
        result.solid += mask(cell) == solid_cell;
        if (mask(cell) != forced_cell) continue;
        Vec const point{xyz(cell,0),xyz(cell,1),
                        zmid+std::remainder(xyz(cell,2)-zmid,grid.ProbLength(2))};
        result.forced.push_back({cell,mapped_image(grid,surface,cell,point,xyz,mask)});
    }
    return result;
}

void predict_mapped(MetricData const& metric, MultiFab const& tags, Faces const& flux,
                    MultiFab const& velocity, MultiFab& predicted,
                    AdvanceOptions const& options, double dt)
{
    auto const& logical = metric.logical_grid();
    int const inlet_index = logical.cell_domain.smallEnd(0);
    Real const inlet = options.inlet_velocity;
    Real const viscosity = options.viscosity;
    amrex::GpuArray<Real,3> const inv_h{1/logical.spacing[0],1/logical.spacing[1],1/logical.spacing[2]};
    for (amrex::MFIter mfi(predicted,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const v = metric.cell_volume_cc().const_array(mfi);
        auto const mask = tags.const_array(mfi);
        auto const u = velocity.const_array(mfi);
        auto const out = predicted.array(mfi);
        Views face, gradient;
        for (int d = 0; d < 3; ++d) {
            face[d] = flux[d].const_array(mfi);
            gradient[d] = metric.face_gradient_metric_fc(d).const_array(mfi);
        }
        amrex::ParallelFor(mfi.tilebox(),3,[=] AMREX_GPU_DEVICE(int i,int j,int k,int n) noexcept {
            IntVect const p(i,j,k);
            if (mask(p) == solid_cell) {
                out(p,n) = 0;
                return;
            }
            Real const center = u(p,n);
            Real transport = 0, diffusion = 0;
            for (int d = 0; d < 3; ++d) {
                for (int side = -1; side <= 1; side += 2) {
                    auto neighbor = p;
                    neighbor[d] += side;
                    auto const f = side > 0 ? neighbor : p;
                    Real const other = u(neighbor,n);
                    // The accepted q is an integrated volume rate, already
                    // zero at a stationary wall and prescribed at the inlet.
                    Real const outward = side*face[d](f);
                    bool const incoming = d == 0 && side < 0 && i == inlet_index;
                    Real const trace = incoming ? (n == 0 ? inlet : Real(0))
                                                : (outward >= 0 ? center : other);
                    transport += outward*trace;
                    diffusion += (other-center)*gradient[d](f,d)*inv_h[d];
                }
            }
            out(p,n) = center+dt*(viscosity*diffusion-transport)/v(p);
        });
    }
}

void provisional_mapped(MetricData const& metric, MultiFab const& tags, Faces const* accepted,
                        MultiFab const& start, MultiFab const& velocity, Faces& flux,
                        AdvanceOptions const& options, double dt)
{
    auto const& logical = metric.logical_grid();
    auto const lo = logical.cell_domain.smallEnd();
    auto const hi = logical.cell_domain.bigEnd();
    Real const inlet = options.inlet_velocity;
    bool const increments = options.stationary_increment || options.persistent_increment;
    Real const relaxation = increments ? -std::expm1(-dt*inlet/logical.spacing[0]) : 0;
    for (int d = 0; d < 3; ++d) {
        for (amrex::MFIter mfi(flux[d],amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const area = metric.face_area_vector_fc(d).const_array(mfi);
            auto const xyz = metric.cell_center_coordinates_cc().const_array(mfi);
            auto const nodes = metric.node_coordinates_nd().const_array(mfi);
            auto const mask = tags.const_array(mfi);
            auto const before = start.const_array(mfi);
            auto const u = velocity.const_array(mfi);
            auto const old = accepted ? (*accepted)[d].const_array(mfi) : Values{};
            auto const q = flux[d].array(mfi);
            amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                IntVect const r(i,j,k);
                auto l = r;
                --l[d];
                Real const a = area(r,d);
                if (d == 0 && i == lo[0]) {
                    q(r) = inlet*a;
                } else if (d == 0 && i == hi[0]+1) {
                    q(r) = old && mask(l) == regular_cell
                        ? old(r)+a*(u(l,d)-before(l,d)) : a*u(l,d);
                } else if ((d == 1 && (j == lo[1] || j == hi[1]+1)) ||
                           mask(l) == solid_cell || mask(r) == solid_cell) {
                    q(r) = 0;
                } else {
                    Real const right = d == 1 ? (nodes(r,1)-xyz(l,1))/(xyz(r,1)-xyz(l,1)) : 0.5;
                    Real const left = 1-right;
                    bool const forced = mask(l) == forced_cell || mask(r) == forced_cell;
                    if (old && (!forced || increments)) {
                        Real const difference = left*(u(l,d)-before(l,d))+right*(u(r,d)-before(r,d));
                        Real value = old(r)+a*difference;
                        if (forced) {
                            Real const trace = a*(left*before(l,d)+right*before(r,d));
                            value += relaxation*(trace-old(r));
                        }
                        q(r) = value;
                    } else {
                        q(r) = a*(left*u(l,d)+right*u(r,d));
                    }
                }
            });
        }
    }
}

void reconstruct_mapped(MetricData const& metric, MultiFab const& tags,
                        Faces const& flux, MultiFab& velocity)
{
    for (amrex::MFIter mfi(velocity,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const u = velocity.array(mfi);
        auto const mask = tags.const_array(mfi);
        Views face, area;
        for (int d = 0; d < 3; ++d) {
            face[d] = flux[d].const_array(mfi);
            area[d] = metric.face_area_vector_fc(d).const_array(mfi);
        }
        amrex::ParallelFor(mfi.tilebox(),3,[=] AMREX_GPU_DEVICE(int i,int j,int k,int d) noexcept {
            IntVect const p(i,j,k);
            auto high = p;
            ++high[d];
            u(p,d) = mask(p) == solid_cell ? 0 :
                     0.5*(face[d](p)/area[d](p,d)+face[d](high)/area[d](high,d));
        });
    }
}

} // namespace avwis::ibm::detail
