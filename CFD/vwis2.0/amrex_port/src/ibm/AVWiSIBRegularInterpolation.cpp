#include "AVWiSIBRegularInterpolation.H"

#include <AMReX_Arena.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace avwis::ibm::detail {
namespace {

using amrex::IntVect;
using amrex::MultiFab;
using amrex::Real;
using Faces = amrex::Array<MultiFab,3>;
using Areas = amrex::GpuArray<Real,3>;
using TagView = amrex::Array4<Real const>;

struct Point {
    IntVect cell;
    ImageStencil image;
};

constexpr std::array<std::array<int,3>,8> triangles{{
    {0,1,4}, {1,2,4}, {2,4,5}, {4,5,8}, {4,7,8}, {4,6,7}, {3,4,6}, {3,4,0}
}};

// The original triangle test uses physical distance to each edge, so
// unequal spacings also scale the tolerance of each barycentric weight.
bool inside(std::array<int,3> const& tri, double x, double y, double hx, double hy,
            amrex::GpuArray<Real,3>& w)
{
    double a[3], b[3];
    for (int n = 0; n < 3; ++n) {
        a[n] = (tri[n]%3-1)*hx;
        b[n] = (tri[n]/3-1)*hy;
    }
    double const det = (a[0]-a[2])*(b[1]-b[2]) - (a[1]-a[2])*(b[0]-b[2]);
    w[0] = ((b[1]-b[2])*(x-a[2])-(a[1]-a[2])*(y-b[2]))/det;
    w[1] = ((a[0]-a[2])*(y-b[2])-(b[0]-b[2])*(x-a[2]))/det;
    w[2] = 1-w[0]-w[1];
    for (int n = 0; n < 3; ++n) {
        int const j = (n+1)%3, k = (n+2)%3;
        if (w[n] < 0 && -w[n]*std::abs(det) >= 1.e-10*std::hypot(a[j]-a[k],b[j]-b[k])) return false;
    }
    return true;
}

Areas validate(amrex::Geometry const& geometry, MultiFab const& tags,
               Faces const& flux, MultiFab const& velocity)
{
    auto const& domain = geometry.Domain();
    auto const& cells = tags.boxArray();
    auto const& mapping = tags.DistributionMap();
    if (geometry.Coord() != amrex::CoordSys::cartesian || !domain.ok() ||
        geometry.isPeriodic(0) || geometry.isPeriodic(1) || !geometry.isPeriodic(2) ||
        !tags.isDefined() || tags.nComp() != 1 || tags.nGrowVect().min() < 1 ||
        !cells.ixType().cellCentered() || cells.minimalBox() != domain ||
        cells.numPts() != domain.numPts() || !velocity.isDefined() ||
        velocity.nComp() != 3 || velocity.nGrowVect().min() < 1 ||
        velocity.boxArray() != cells || velocity.DistributionMap() != mapping) {
        throw std::runtime_error("IBM regular interpolation requires a Cartesian z-periodic cell layout with halos");
    }
    Areas area{};
    auto const h = geometry.CellSizeArray();
    for (int d = 0; d < 3; ++d) {
        area[d] = h[(d+1)%3]*h[(d+2)%3];
        if (!(h[d] > 0 && area[d] > 0 && std::isfinite(area[d])) ||
            !flux[d].isDefined() || flux[d].nComp() != 1 || flux[d].DistributionMap() != mapping ||
            flux[d].boxArray() != amrex::convert(cells,IntVect::TheDimensionVector(d))) {
            throw std::runtime_error("IBM regular interpolation requires matching scalar face layouts");
        }
    }
    return area;
}

void recover(MultiFab const& tags, Faces const& flux, MultiFab& velocity, Areas const& area,
             bool retain_solid)
{
    for (amrex::MFIter mfi(velocity); mfi.isValid(); ++mfi) {
        auto const u = velocity.array(mfi);
        auto const t = tags.const_array(mfi);
        amrex::GpuArray<amrex::Array4<Real const>,3> q;
        for (int d = 0; d < 3; ++d) q[d] = flux[d].const_array(mfi);
        amrex::ParallelFor(mfi.validbox(),3,[=] AMREX_GPU_DEVICE(int i,int j,int k,int n) noexcept {
            IntVect const cell(i,j,k);
            if (t(cell) == forced_cell || (retain_solid && t(cell) == solid_cell)) return;
            auto hi = cell;
            ++hi[n];
            u(cell,n) = t(cell) == solid_cell ? Real(0) : Real(.5)*(q[n](cell)+q[n](hi))/area[n];
        });
    }
}

} // namespace

ImageStencil regular_stencil(IntVect const& cell, Vec const& spacing,
                             Vec const& wall_to_cell, TagView const& tags)
{
    double const sb = std::hypot(wall_to_cell[0],wall_to_cell[1],wall_to_cell[2]);
    if (!(sb > 0) || !std::isfinite(sb)) return {};
    // I planes first, then J and K. The two tangential indices follow the
    // order of the remaining native axes. Positive I points toward -z.
    for (int d = 2; d >= 0; --d) {
        int const a = d == 2 ? 1 : 2;
        int const b = d == 0 ? 1 : 0;
        double const direction = wall_to_cell[d]/sb;
        if (std::abs(direction)*spacing[a]*spacing[b] <= 1.e-10) continue;
        double const distance = spacing[d]/std::abs(direction);
        int const sign_a = a == 2 ? -1 : 1;
        double const x = sign_a*distance*wall_to_cell[a]/sb;
        double const y = distance*wall_to_cell[b]/sb;
        for (auto const& tri : triangles) {
            ImageStencil s{};
            if (!inside(tri,x,y,spacing[a],spacing[b],s.weights)) continue;
            s.sb = sb;
            s.sc = sb+distance;
            s.wall_ratio = sb/s.sc;
            s.method = ImageMethod::triangle;
            for (int n = 0; n < 3; ++n) {
                auto p = cell;
                p[d] += direction > 0 ? 1 : -1;
                p[a] += sign_a*(tri[n]%3-1);
                p[b] += tri[n]/3-1;
                s.donors[n] = p;
                if (tags && tags(p) != regular_cell) s.method = ImageMethod::wall_value;
            }
            return s;
        }
    }
    return {};
}

RegularInterpolationReport initialize_regular(amrex::Geometry const& geometry,
                                              MultiFab const& tags, Faces& flux,
                                              MultiFab& velocity, SurfaceSearch const& surface,
                                              bool zero_forced_flux, bool retain_valid_seed)
{
    auto const area = validate(geometry,tags,flux,velocity);
    auto const& domain = geometry.Domain();
    if (!surface.closed() || !tags.boxArray().isDisjoint()) {
        throw std::runtime_error("IBM regular interpolation requires a fixed closed surface and disjoint boxes");
    }
    Vec const spacing{geometry.CellSize(0),geometry.CellSize(1),geometry.CellSize(2)};
    // Geometry is queried only once. Stage all tag boxes before the host
    // search and upload the packed point list in a single transfer per rank.
    MultiFab staged(tags.boxArray(),tags.DistributionMap(),1,tags.nGrowVect(),
                    amrex::MFInfo().SetArena(amrex::The_Pinned_Arena()));
    for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
        amrex::Gpu::dtoh_memcpy_async(staged[mfi].dataPtr(),tags[mfi].dataPtr(),
                                      std::size_t(tags[mfi].size())*sizeof(Real));
    }
    amrex::Gpu::streamSynchronizeAll();
    std::vector<Point> points;
    std::vector<amrex::Long> offsets(tags.local_size()+1);
    amrex::Long totals[4]{}; // received, rejected, solid, invalid
    for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const t = staged.const_array(mfi);
        for (int n = 0; n < 3; ++n) if (velocity[mfi].dataPtr(n) == tags[mfi].dataPtr()) ++totals[3];
        for (amrex::BoxIterator bit(mfi.validbox()); bit.ok(); ++bit) {
            auto const& p = bit();
            if (t(p) == regular_cell) continue;
            if (p[0] == domain.smallEnd(0) || p[0] == domain.bigEnd(0) ||
                p[1] == domain.smallEnd(1) || p[1] == domain.bigEnd(1)) {
                ++totals[3];
            } else if (t(p) == solid_cell) {
                ++totals[2];
            } else if (t(p) == forced_cell) {
                Vec center{};
                for (int d = 0; d < 3; ++d) {
                    center[d] = geometry.ProbLo(d)+(p[d]-domain.smallEnd(d)+.5)*spacing[d];
                }
                auto const hit = surface.nearest(center);
                Vec const arm{center[0]-hit.point[0],center[1]-hit.point[1],center[2]-hit.point[2]};
                auto const s = regular_stencil(p,spacing,arm,t);
                if (!(s.sb > 0 && s.sc > s.sb && std::isfinite(s.sc))) ++totals[3];
                ++totals[s.method == ImageMethod::triangle ? 0 : 1];
                points.push_back({p,s});
            } else {
                ++totals[3];
            }
        }
        offsets[mfi.LocalIndex()+1] = amrex::Long(points.size());
    }
    amrex::ParallelDescriptor::ReduceLongSum(totals,4);
    if (totals[3] || !totals[2] || !(totals[0]+totals[1])) {
        throw std::runtime_error("IBM regular interpolation requires a valid interior mask and resolved images");
    }
    amrex::Gpu::DeviceVector<Point> packed(points.size());
    if (!points.empty()) amrex::Gpu::copy(amrex::Gpu::hostToDevice,points.begin(),points.end(),packed.begin());
    velocity.FillBoundary(geometry.periodicity());
    for (amrex::MFIter mfi(velocity); mfi.isValid(); ++mfi) {
        auto const index = mfi.LocalIndex();
        auto const count = offsets[index+1]-offsets[index];
        if (count == 0) continue;
        auto const* entries = packed.data()+offsets[index];
        auto const u = velocity.array(mfi);
        auto const original = velocity.const_array(mfi);
        // Valid stencils read only regular cells. Invalid ones read nothing.
        amrex::ParallelFor(count,[=] AMREX_GPU_DEVICE(amrex::Long m) noexcept {
            auto const& entry = entries[m];
            // With -IB_wm, native startup bypasses noslip for valid
            // triangles only. Rejected stencils still receive zero.
            if (retain_valid_seed && entry.image.method == ImageMethod::triangle) return;
            for (int n = 0; n < 3; ++n) {
                u(entry.cell,n) = entry.image.velocity(original,n,0);
            }
        });
    }
    refresh_regular_faces(geometry,tags,flux,velocity,zero_forced_flux);
    recover(tags,flux,velocity,area,false);
    return {totals[0],totals[1]};
}

void refresh_regular_faces(amrex::Geometry const& geometry, MultiFab const& tags,
                           Faces& flux, MultiFab& velocity, bool zero_forced_flux)
{
    auto const area = validate(geometry,tags,flux,velocity);
    auto const& domain = geometry.Domain();
    velocity.FillBoundary(0,3,IntVect(1),geometry.periodicity());
    for (int d = 0; d < 3; ++d) {
        for (amrex::MFIter mfi(flux[d]); mfi.isValid(); ++mfi) {
            auto const u = velocity.const_array(mfi);
            auto const t = tags.const_array(mfi);
            auto const q = flux[d].array(mfi);
            int const lo = domain.smallEnd(d), hi = domain.bigEnd(d)+1;
            amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                IntVect const right(i,j,k);
                if (d != 2 && (right[d] == lo || right[d] == hi)) return;
                auto left = right;
                --left[d];
                if (t(left) == forced_cell || t(right) == forced_cell) {
                    q(right) = zero_forced_flux ? 0. : Real(.5)*area[d]*(u(left,d)+u(right,d));
                }
            });
        }
        flux[d].OverrideSync(geometry.periodicity());
    }
}

void recover_regular(amrex::Geometry const& geometry, MultiFab const& tags,
                     Faces const& flux, MultiFab& velocity, bool retain_solid)
{
    recover(tags,flux,velocity,validate(geometry,tags,flux,velocity),retain_solid);
}

} // namespace avwis::ibm::detail
