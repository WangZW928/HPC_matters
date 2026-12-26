#include "AVWiSIBRegularWall.H"

#include <AMReX_BoxIterator.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>

#include <cmath>
#include <stdexcept>

namespace avwis::ibm::detail {
namespace {

using amrex::IntVect;
using amrex::MultiFab;
using amrex::MFIter;
using amrex::Real;

// The native list prepends points in increasing K,J,I order. A donor
// on a periodic padding plane retains its pre-loop value until exchange.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
bool visited(IntVect const& p, IntVect const& q, amrex::Box const& domain) noexcept
{
    if (!domain.contains(q)) return false;
    if (p[0] != q[0]) return q[0] > p[0];
    if (p[1] != q[1]) return q[1] > p[1];
    return q[2] <= p[2];
}

// Compute_du_center and Compute_dscalar_center both prefer a backward
// difference if both neighbors are masked. Native I points towards -z.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
void bracket(IntVect const& c, int d, RegularView const& tags, amrex::Box const& domain,
             bool velocity, IntVect& low, IntVect& high) noexcept
{
    low = high = c;
    --low[d]; ++high[d];
    bool const edge = velocity && d != 2;
    bool const plus = tags(high) != regular_cell || (edge && c[d] == domain.bigEnd(d));
    bool const minus = tags(low) != regular_cell || (edge && c[d] == domain.smallEnd(d));
    if (plus && (!minus || d != 2)) high = c;
    else if (minus) low = c;
}

struct OrderedVelocity {
    IntVect point;
    amrex::Box domain;
    RegularView input, updated, tags;

    AMREX_GPU_DEVICE Real operator()(IntVect const& q, int n) const noexcept
    {
        return tags(q) == forced_cell && visited(point,q,domain) ? updated(q,n) : input(q,n);
    }

    // NearestCell leaves the original near-body padding tagged 2.
    // Only interior cells are converted to 1. Thus Compute1_du_* treats
    // a forced periodic copy as blocked (threshold 1.1), whereas the
    // LES and ordinary gradients use the same 0.1 cutoff on either side.
    AMREX_GPU_DEVICE bool blocked(IntVect const& q) const noexcept
    {
        return tags(q) == solid_cell || (tags(q) == forced_cell && !domain.contains(q));
    }

    // Compute1_du_i/j/k ignore solids independently on the two sides
    // before averaging transverse derivatives. A doubly blocked stencil
    // contributes no derivative and no weight to that average.
    AMREX_GPU_DEVICE WallGradient gradient(IntVect const& left, IntVect const& right,
                                           int axis, Real h) const noexcept
    {
        WallGradient g{};
        for (int n=0; n<3; ++n) g[n][axis] = ((*this)(right,n)-(*this)(left,n))/h;
        for (int d=0; d<3; ++d) {
            if (d == axis) continue;
            int count = 0;
            for (int s=0; s<2; ++s) {
                auto const q = s ? right : left;
                auto a = q, b = q;
                --a[d]; ++b[d];
                if (blocked(a)) a = q;
                if (blocked(b)) b = q;
                if (a == b) continue;
                ++count;
                for (int n=0; n<3; ++n) g[n][d] += ((*this)(b,n)-(*this)(a,n))/(b[d]-a[d]);
            }
            if (count) for (int n=0; n<3; ++n) g[n][d] /= count*h;
        }
        return g;
    }
};

int collective(amrex::Gpu::DeviceScalar<int>& status)
{
    amrex::Gpu::streamSynchronizeAll();
    int code = status.dataValue();
    amrex::ParallelDescriptor::ReduceIntMax(code);
    return code;
}

} // namespace

void validate_wall_history(MultiFab const& tags, MultiFab const& history, bool seed)
{
    amrex::Gpu::DeviceScalar<int> invalid(0);
    auto* flag = invalid.dataPtr();
    for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const t = tags.const_array(mfi);
        auto const h = history.const_array(mfi);
        amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            Real const value = h(i,j,k);
            if (!(value >= 0 && amrex::Math::isfinite(value)) ||
                ((seed || t(i,j,k) != forced_cell) && value != 0)) {
                amrex::Gpu::Atomic::Max(flag,1);
            }
        });
    }
    if (collective(invalid)) throw std::runtime_error("invalid regular_wall checkpoint friction history");
}

void regular_eddy_viscosity(amrex::Geometry const& geometry, MultiFab const& tags,
                           MultiFab const& velocity, MultiFab& eddy)
{
    auto const domain = geometry.Domain();
    Real const h = geometry.CellSize(0);
    for (MFIter mfi(eddy); mfi.isValid(); ++mfi) {
        auto const t = tags.const_array(mfi);
        auto const u = velocity.const_array(mfi);
        auto const nut = eddy.array(mfi);
        amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            IntVect const p(i,j,k);
            nut(p) = 0;
            if (t(p) == solid_cell) return;
            WallGradient g{};
            for (int d=0; d<3; ++d) {
                IntVect lo,hi;
                bracket(p,d,t,domain,true,lo,hi);
                for (int n=0; n<3; ++n) g[n][d] = (u(hi,n)-u(lo,n))/(h*(hi[d]-lo[d]));
            }
            Real strain2 = 0;
            for (int a=0; a<3; ++a) {
                for (int b=0; b<3; ++b) {
                    Real const s = .5*(g[a][b]+g[b][a]);
                    strain2 += s*s;
                }
            }
            nut(p) = .01*h*h*std::sqrt(2*strain2);
        });
    }
    eddy.FillBoundary(geometry.periodicity());
}

RegularWall::RegularWall(amrex::Geometry const& geometry, MultiFab const& tags,
                         SurfaceSearch const& surface)
    : m_geometry(geometry), m_offsets(tags.local_size()+1),
      m_eddy(tags.boxArray(),tags.DistributionMap(),1,1),
      m_local(tags.boxArray(),tags.DistributionMap(),4,1),
      m_previous(tags.boxArray(),tags.DistributionMap(),4,1),
      m_dp(tags.boxArray(),tags.DistributionMap(),3,1)
{
    auto const domain = geometry.Domain();
    if (!surface.closed() || geometry.isPeriodic(0) || geometry.isPeriodic(1) ||
        !geometry.isPeriodic(2) || tags.nGrowVect().min() < 1 || tags.nComp() != 1) {
        throw std::invalid_argument("regular_wall requires one fixed closed body and z periodicity");
    }
    Vec const spacing{geometry.CellSize(0),geometry.CellSize(1),geometry.CellSize(2)};
    for (int d=0; d<3; ++d) {
        if (!(spacing[d] > 0) || std::abs(spacing[d]/spacing[0]-1) > 1.e-14) {
            throw std::invalid_argument("regular_wall needs uniform Cartesian spacing");
        }
        m_stress[d].define(amrex::convert(tags.boxArray(),IntVect::TheDimensionVector(d)),
                           tags.DistributionMap(),3,0);
    }

    // Stage the static mask once. Wall interpolation admits forced donors,
    // including points rejected by the separate startup interpolation.
    MultiFab staged(tags.boxArray(),tags.DistributionMap(),1,tags.nGrowVect(),
                    amrex::MFInfo().SetArena(amrex::The_Pinned_Arena()));
    for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
        amrex::Gpu::dtoh_memcpy_async(staged[mfi].dataPtr(),tags[mfi].dataPtr(),
                                      std::size_t(tags[mfi].size())*sizeof(Real));
    }
    amrex::Gpu::streamSynchronizeAll();
    std::vector<Point> list;
    int invalid = 0;
    for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const t = staged.const_array(mfi);
        for (amrex::BoxIterator it(mfi.validbox()); it.ok(); ++it) {
            auto const p = it();
            if (t(p) != forced_cell) continue;
            Vec center{};
            for (int d=0; d<3; ++d) {
                if (d != 2 && (p[d] <= domain.smallEnd(d)+1 || p[d] >= domain.bigEnd(d)-1)) invalid = 1;
                center[d] = geometry.ProbLo(d)+(p[d]-domain.smallEnd(d)+.5)*spacing[d];
            }
            auto const hit = surface.nearest(center);
            Vec const arm{center[0]-hit.point[0],center[1]-hit.point[1],center[2]-hit.point[2]};
            auto s = regular_stencil(p,spacing,arm);
            if (!(s.sb > 0 && s.sc > s.sb && std::isfinite(s.sc))) invalid = 1;
            list.push_back({p,s,{hit.normal[0],hit.normal[1],hit.normal[2]}});
        }
        m_offsets[mfi.LocalIndex()+1] = amrex::Long(list.size());
    }
    m_total = amrex::Long(list.size());
    amrex::ParallelDescriptor::ReduceLongSum(m_total);
    amrex::ParallelDescriptor::ReduceIntMax(invalid);
    if (invalid || m_total == 0) {
        throw std::invalid_argument("regular_wall requires resolved stencils clear of x/y boundaries");
    }
    m_points.resize(list.size());
    m_profiles.resize(list.size());
    if (!list.empty()) amrex::Gpu::copy(amrex::Gpu::hostToDevice,list.begin(),list.end(),m_points.begin());
}

void RegularWall::calculate(MultiFab const& tags, MultiFab const& velocity,
                            MultiFab const& pressure, MultiFab const& history,
                            Real nu, bool power, MultiFab& next)
{
    auto const domain = m_geometry.Domain();
    auto const periodic = m_geometry.periodicity();
    Real const h = m_geometry.CellSize(0);
    if (!(nu > 0 && std::isfinite(nu)) || &history == &next) {
        throw std::invalid_argument("regular_wall requires finite viscosity and separate friction history");
    }
    regular_eddy_viscosity(m_geometry,tags,velocity,m_eddy);
    next.setVal(0);
    for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const t = tags.const_array(mfi);
        auto const p = pressure.const_array(mfi);
        auto const dp = m_dp.array(mfi);
        auto const u = velocity.const_array(mfi);
        auto const v = m_local.array(mfi);
        amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            IntVect const c(i,j,k);
            for (int d=0; d<3; ++d) {
                IntVect lo,hi;
                bracket(c,d,t,domain,false,lo,hi);
                dp(c,d) = (p(hi)-p(lo))/(h*(hi[d]-lo[d]));
                v(c,d) = u(c,d);
            }
            v(c,3) = t(c) == forced_cell ? -1. : 0.;
        });
    }
    m_dp.FillBoundary(periodic);
    // Resolve the acyclic native donor dependencies in parallel layers.
    // Only a completed earlier point may feed a later one. Use a separate
    // read buffer so inter-box and intra-box handling are identical.
    for (amrex::Long pass=0; ; ++pass) {
        if (pass >= m_total) throw std::runtime_error("unresolved regular_wall donor dependency");
        std::swap(m_previous,m_local);
        m_previous.FillBoundary(periodic);
        MultiFab::Copy(m_local,m_previous,0,0,4,0);
        amrex::Gpu::DeviceScalar<int> state(0);
        auto* flag = state.dataPtr();
        for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
            auto const idx = mfi.LocalIndex();
            auto const count = m_offsets[idx+1]-m_offsets[idx];
            if (!count) continue;
            auto const* entries = m_points.data()+m_offsets[idx];
            auto* profiles = m_profiles.data()+m_offsets[idx];
            auto const t = tags.const_array(mfi);
            auto const u = velocity.const_array(mfi);
            auto const prior = history.const_array(mfi);
            auto const old = m_previous.const_array(mfi);
            auto const v = m_local.array(mfi);
            auto const friction = next.array(mfi);
            auto const dp = m_dp.const_array(mfi);
            amrex::ParallelFor(count,[=] AMREX_GPU_DEVICE(amrex::Long n) noexcept {
                auto const& e = entries[n];
                auto const p = e.cell;
                auto const& s = e.stencil;
                if (old(p,3) >= 0) return;
                WallVector sample{}, grad{};
                OrderedVelocity const value{p,domain,u,old,t};
                for (int a=0; a<3; ++a) {
                    auto const q = s.donors[a];
                    if (s.weights[a] == 0) continue;
                    if (visited(p,q,domain) && old(q,3) < 0) {
                        amrex::Gpu::Atomic::Max(flag,1);
                        return;
                    }
                    for (int d=0; d<3; ++d) {
                        sample[d] += s.weights[a]*value(q,d);
                        grad[d] += s.weights[a]*dp(q,d);
                    }
                }
                auto const result = wall_stress_point(power,nu,s.sb,s.sc,prior(p),e.normal,sample,grad);
                if (!result.valid) {
                    amrex::Gpu::Atomic::Max(flag,2);
                    return;
                }
                profiles[n] = result;
                for (int d=0; d<3; ++d) v(p,d) = result.velocity[d];
                v(p,3) = friction(p) = result.ustar;
            });
        }
        int const code = collective(state);
        if (code == 2) throw std::runtime_error("invalid regular_wall friction profile");
        if (code == 0) break;
    }
    m_local.FillBoundary(periodic);

    // Exactly one forced cell contributes to each exposed face. Accumulate
    // that contribution across nodal box copies, including a periodic seam.
    for (auto& f : m_stress) f.setVal(0);
    amrex::Gpu::DeviceScalar<int> error(0);
    auto* flag = error.dataPtr();
    for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const idx = mfi.LocalIndex();
        auto const count = m_offsets[idx+1]-m_offsets[idx];
        if (!count) continue;
        auto const* entries = m_points.data()+m_offsets[idx];
        auto const* profiles = m_profiles.data()+m_offsets[idx];
        auto const t = tags.const_array(mfi);
        auto const u = velocity.const_array(mfi);
        auto const v = m_local.const_array(mfi);
        auto const nut = m_eddy.const_array(mfi);
        amrex::GpuArray<amrex::Array4<Real>,3> const stress{
            m_stress[0].array(mfi),m_stress[1].array(mfi),m_stress[2].array(mfi)};
        amrex::ParallelFor(count,[=] AMREX_GPU_DEVICE(amrex::Long n) noexcept {
            auto const p = entries[n].cell;
            OrderedVelocity const value{p,domain,u,v,t};
            for (int d=0; d<3; ++d) {
                for (int side=-1; side<=1; side+=2) {
                    auto q = p;
                    q[d] += side;
                    if (t(q) != regular_cell) continue;
                    auto const a = side < 0 ? q : p;
                    auto const b = side < 0 ? p : q;
                    auto const g = value.gradient(a,b,d,h);
                    auto const result = wall_stress_face(profiles[n],g,d,h,nu,nut(q));
                    if (!result.valid) amrex::Gpu::Atomic::Max(flag,1);
                    for (int c=0; c<3; ++c) stress[d](b,c) = result.traction[c];
                }
            }
        });
    }
    if (collective(error)) throw std::runtime_error("invalid regular_wall stress");
    for (auto& face : m_stress) face.SumBoundary(periodic);
}

} // namespace avwis::ibm::detail
