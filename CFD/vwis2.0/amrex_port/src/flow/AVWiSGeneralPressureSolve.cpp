#include "AVWiSGeneralPressureSolve.H"
#include "AVWiSPressureTwofold.H"
#include "AVWiSMappedOperators.H"
#include "AVWiSGeneralPressureMG.H"

#ifdef AVWIS_HAVE_NORMAL_LDLT
#include "AVWiSGeneralPressureNormalFactor.H"
#include <AMReX_GpuContainers.H>
#endif

#ifdef AVWIS_HAVE_BOOMERAMG
#include "AVWiSGeneralPressureBoomerAMG.H"
#endif

#include <AMReX_MFIter.H>
#include <AMReX_Math.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>
#include <AMReX_Utility.H>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
using amrex::Real;
using Index = amrex::GpuArray<int,3>;
using Values = amrex::Array4<Real const>;
using Coefficients = amrex::Array<amrex::MultiFab const*,3>;

struct Grid {
    Index low, high, periodic;
    amrex::GpuArray<Real,3> inverse_h;
};

Grid grid_data(amrex::Geometry const& geometry)
{
    Grid grid{};
    for (int d = 0; d < 3; ++d) {
        grid.low[d] = geometry.Domain().smallEnd(d);
        grid.high[d] = geometry.Domain().bigEnd(d);
        grid.periodic[d] = geometry.isPeriodic(d);
    }
    grid.inverse_h = geometry.InvCellSizeArray();
    return grid;
}

bool has_datum(amrex::Geometry const& geometry, GeneralPressureBoundaryData const& boundary)
{
    for (int d = 0; d < 3; ++d) {
        if (geometry.isPeriodic(d)) continue;
        for (int side = 0; side < 2; ++side) {
            if (boundary.type[2*d+side] == GeneralPressureBoundary::Dirichlet) return true;
        }
    }
    return false;
}

void require_scalar_layout(amrex::MultiFab const& field, amrex::MultiFab const& layout)
{
    if (field.nComp() != 1 || field.boxArray() != layout.boxArray() ||
        field.DistributionMap() != layout.DistributionMap()) {
        throw std::invalid_argument("general pressure requires matching scalar layouts");
    }
}

void validate(amrex::MultiFab const& layout, Coefficients const& coefficients,
              amrex::Geometry const& geometry, GeneralPressureBoundaryData const& boundary)
{
    auto const& cells = layout.boxArray();
    if (!cells.ixType().cellCentered() || !cells.isDisjoint() ||
        cells.minimalBox() != geometry.Domain() || cells.numPts() != geometry.Domain().numPts()) {
        throw std::invalid_argument("general pressure requires a complete disjoint cell layout");
    }
    for (int d = 0; d < 3; ++d) {
        auto const faces = amrex::convert(cells,amrex::IntVect::TheDimensionVector(d));
        auto const* q = coefficients[d];
        if (!q || q->nComp() != 3 || q->boxArray() != faces ||
            q->DistributionMap() != layout.DistributionMap()) {
            throw std::invalid_argument("general pressure requires three metric coefficients on each face");
        }
        if (geometry.isPeriodic(d)) continue;
        if (geometry.Domain().length(d) < 3) {
            throw std::invalid_argument("physical pressure boundary requires at least three cells per axis");
        }
        for (int side = 0; side < 2; ++side) {
            int const index = 2*d+side;
            auto const* g = boundary.value[index];
            if (g && (g->nComp() != 1 || g->boxArray() != faces ||
                      g->DistributionMap() != layout.DistributionMap() ||
                      (boundary.type[index] == GeneralPressureBoundary::Dirichlet &&
                       g->nGrowVect().min() < 2))) {
                throw std::invalid_argument("general pressure boundary data have invalid face layout or halos");
            }
        }
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real at(Values const& values, Index const& i, int component = 0)
{
    return values(i[0],i[1],i[2],component);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real tangent(Values const& p, Index i, int d, Grid const& grid)
{
    int const coordinate = i[d];
    if (!grid.periodic[d] && (coordinate == grid.low[d] || coordinate == grid.high[d])) {
        int const sign = coordinate == grid.low[d] ? 1 : -1;
        Real const center = at(p,i);
        i[d] += sign;
        Real const first = at(p,i);
        i[d] += sign;
        return sign*(-3*center + 4*first - at(p,i))*0.5*grid.inverse_h[d];
    }
    ++i[d];
    Real const plus = at(p,i);
    i[d] -= 2;
    return (plus-at(p,i))*0.5*grid.inverse_h[d];
}

struct BoundaryFaceData {
    amrex::GpuArray<GeneralPressureBoundary,6> type;
    amrex::GpuArray<Values,6> value;
    GeneralPressureTangentialStencil tangential;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real flux(Values const& p, Values const& q, Index right, int d, Grid const& grid,
          BoundaryFaceData const& boundary)
{
    auto left = right;
    --left[d];
    bool const low = !grid.periodic[d] && right[d] == grid.low[d];
    bool const high = !grid.periodic[d] && left[d] == grid.high[d];
    if (low || high) {
        int const side = 2*d + high;
        Real const outward = high ? 1 : -1;
        auto const g = boundary.value[side];
        Real const trace = g ? at(g,right) : 0;
        if (boundary.type[side] == GeneralPressureBoundary::Neumann) return outward*trace;
        auto const cell = high ? left : right;
        // Quadratic reconstruction from the face trace and first two interior
        // centers gives a second-order derivative at the boundary face.
        auto next = cell;
        next[d] -= static_cast<int>(outward);
        Real value = outward*at(q,right,d)*grid.inverse_h[d]*
            (8*trace - 9*at(p,cell) + at(p,next))/3;
        for (int t = 0; t < 3; ++t) {
            if (t != d && g) value += at(q,right,t)*tangent(g,right,t,grid);
        }
        return value;
    }

    bool near_wall = false;
    for (int t = 0; t < 3; ++t) {
        if (t != d && !grid.periodic[t] &&
            (right[t] == grid.low[t] || right[t] == grid.high[t])) near_wall = true;
    }
    if (!near_wall) {
        return metric_face_gradient_value(p,q,right[0],right[1],right[2],d,0,grid.inverse_h);
    }

    Real value = at(q,right,d)*(at(p,right)-at(p,left))*grid.inverse_h[d];
    for (int t = 0; t < 3; ++t) {
        if (t == d) continue;
        Real derivative;
        bool const low_tangent = !grid.periodic[t] && right[t] == grid.low[t];
        bool const high_tangent = !grid.periodic[t] && right[t] == grid.high[t];
        if (boundary.tangential == GeneralPressureTangentialStencil::VWiS &&
            (low_tangent || high_tangent)) {
            int const direction = low_tangent ? 1 : -1;
            auto next_left = left;
            auto next_right = right;
            next_left[t] += direction;
            next_right[t] += direction;
            derivative = 0.5*direction*grid.inverse_h[t]*
                ((at(p,next_right)-at(p,right)) + (at(p,next_left)-at(p,left)));
        } else {
            derivative = 0.5*(tangent(p,right,t,grid)+tangent(p,left,t,grid));
        }
        value += at(q,right,t)*derivative;
    }
    return value;
}

BoundaryFaceData face_data(amrex::MFIter const& mfi, Grid const& grid,
                           GeneralPressureBoundaryData const& boundary)
{
    BoundaryFaceData sides{};
    sides.tangential = boundary.tangential;
    for (int side = 0; side < 6; ++side) {
        sides.type[side] = boundary.type[side];
        if (!grid.periodic[side/2] && boundary.value[side]) {
            sides.value[side] = boundary.value[side]->const_array(mfi);
        }
    }
    return sides;
}

void apply(amrex::MultiFab const& p, Coefficients const& q, amrex::Geometry const& geometry,
           GeneralPressureBoundaryData const& boundary, amrex::MultiFab& result)
{
    if (geometry.isAllPeriodic()) {
        apply_general_pressure_operator(p,q,geometry,result);
        return;
    }

    auto const grid = grid_data(geometry);
    for (amrex::MFIter mfi(result,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const values = p.const_array(mfi);
        auto const out = result.array(mfi);
        amrex::GpuArray<Values,3> const coeffs{
            q[0]->const_array(mfi),q[1]->const_array(mfi),q[2]->const_array(mfi)};
        auto const sides = face_data(mfi,grid,boundary);
        amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            Index const cell{i,j,k};
            Real value = 0;
            for (int d = 0; d < 3; ++d) {
                auto high = cell;
                ++high[d];
                value += flux(values,coeffs[d],cell,d,grid,sides) -
                         flux(values,coeffs[d],high,d,grid,sides);
            }
            out(i,j,k) = value;
        });
    }
}

struct PressureMoment {
    vwis_pressure::Twofold mean;
    Real absolute_mean;
    bool finite;
};

PressureMoment pressure_moment(amrex::MultiFab const& high, amrex::MultiFab const& low,
                               amrex::MultiFab const& volume)
{
    using namespace amrex;
    ReduceOps<ReduceOpSum,ReduceOpSum,ReduceOpSum,ReduceOpSum,ReduceOpMax> reduce;
    ReduceData<Real,Real,Real,Real,int> data(reduce);
    using Tuple = decltype(data)::Type;
    for (MFIter mfi(high,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const h = high.const_array(mfi), l = low.const_array(mfi), v = volume.const_array(mfi);
        reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept -> Tuple {
            const Real p = h(i,j,k), tail = l(i,j,k), w = v(i,j,k);
            const Real product = p*w;
            const bool finite = Math::isfinite(product) && Math::isfinite(tail);
            if (!finite) return {0,0,0,0,1};
            return {product,std::fma(p,w,-product)+tail*w,w,std::abs(product),0};
        });
    }
    const auto total = data.value();
    Real sums[]{amrex::get<0>(total),amrex::get<1>(total),amrex::get<2>(total),amrex::get<3>(total)};
    int bad = amrex::get<4>(total);
    ParallelDescriptor::ReduceIntMax(bad);
    ParallelDescriptor::ReduceRealSum(sums,4);
    const bool finite = !bad && sums[2] > 0 && std::isfinite(sums[2]) &&
        std::isfinite(sums[0]) && std::isfinite(sums[1]) && std::isfinite(sums[3]);
    if (!finite) return {{0,0},0,false};
    return {vwis_pressure::two_sum(sums[0]/sums[2],sums[1]/sums[2]),sums[3]/sums[2],true};
}

bool normalize_increment(amrex::MultiFab const& base, amrex::MultiFab const& refinement,
                         amrex::MultiFab const& volume, amrex::MultiFab& high, amrex::MultiFab& low)
{
    using namespace amrex;
    for (MFIter mfi(high,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const h = high.array(mfi), l = low.array(mfi);
        auto const b = base.const_array(mfi), c = refinement.const_array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            const auto split = vwis_pressure::two_sum(b(i,j,k),c(i,j,k));
            h(i,j,k) = split.high;
            l(i,j,k) = split.low;
        });
    }
    // Fix the volume datum on the expansion. Store the change in the low
    // component as needed so this operation does not quantize the increment.
    for (int pass = 0; pass < 2; ++pass) {
        const auto volume_moment = pressure_moment(high,low,volume);
        if (!volume_moment.finite) return false;
        const auto mean = volume_moment.mean;
        for (MFIter mfi(high,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const h = high.array(mfi), l = low.array(mfi);
            ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                const auto shifted = vwis_pressure::two_sum(h(i,j,k),-mean.high);
                const Real low_shifted = vwis_pressure::rounded_add(l(i,j,k),-mean.low);
                const auto normalized =
                    vwis_pressure::two_sum(shifted.high,vwis_pressure::rounded_add(shifted.low,low_shifted));
                h(i,j,k) = normalized.high;
                l(i,j,k) = normalized.low;
            });
        }
    }
    const auto volume_moment = pressure_moment(high,low,volume);
    return volume_moment.finite &&
        std::abs(volume_moment.mean.high+volume_moment.mean.low) <=
            64*std::numeric_limits<Real>::epsilon()*volume_moment.absolute_mean;
}

void compensated_gradient(amrex::MultiFab& high, amrex::MultiFab& low,
                          Coefficients const& coefficients, amrex::Geometry const& geometry,
                          GeneralPressureBoundaryData const& boundary,
                          amrex::Array<amrex::MultiFab,3>& gradient)
{
    using namespace amrex;
    const auto period = geometry.periodicity();
    high.FillBoundary(period);
    low.FillBoundary(period);
    const auto grid = grid_data(geometry);
    auto homogeneous = boundary;
    homogeneous.value.fill(nullptr);
    for (int d = 0; d < 3; ++d) {
        auto const& q = *coefficients[d];
        gradient[d].define(q.boxArray(),q.DistributionMap(),1,0);
        for (MFIter mfi(gradient[d],TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const h = high.const_array(mfi), l = low.const_array(mfi);
            auto const coeff = q.const_array(mfi);
            auto const out = gradient[d].array(mfi);
            auto const affine = face_data(mfi,grid,boundary), zero = face_data(mfi,grid,homogeneous);
            ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                Index const face{i,j,k};
                out(i,j,k) = flux(h,coeff,face,d,grid,affine)+flux(l,coeff,face,d,grid,zero);
            });
        }
        gradient[d].OverrideSync(period);
    }
}

Real compensated_residual(amrex::Array<amrex::MultiFab,3> const& gradient,
                          amrex::MultiFab const& rhs)
{
    using namespace amrex;
    ReduceOps<ReduceOpSum> reduce;
    ReduceData<Real> data(reduce);
    using Tuple = decltype(data)::Type;
    for (MFIter mfi(rhs,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const b = rhs.const_array(mfi);
        GpuArray<Values,3> const g{gradient[0].const_array(mfi),gradient[1].const_array(mfi),
                                   gradient[2].const_array(mfi)};
        reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept -> Tuple {
            Real value = 0;
            for (int d = 0; d < 3; ++d) {
                Index right{i,j,k};
                ++right[d];
                value += g[d](i,j,k)-at(g[d],right);
            }
            const Real residual = value-b(i,j,k);
            return {residual*residual};
        });
    }
    Real squared = amrex::get<0>(data.value());
    ParallelDescriptor::ReduceRealSum(squared);
    return std::sqrt(squared);
}

void inverse_diagonal(Coefficients const& coeffs, amrex::Geometry const& geometry,
                      GeneralPressureBoundaryData const& boundary, amrex::MultiFab& inverse)
{
    auto const grid = grid_data(geometry);
    for (amrex::MFIter mfi(inverse,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const out = inverse.array(mfi);
        amrex::GpuArray<Values,3> const metrics{
            coeffs[0]->const_array(mfi),coeffs[1]->const_array(mfi),coeffs[2]->const_array(mfi)};
        amrex::GpuArray<GeneralPressureBoundary,6> types{};
        for (int s = 0; s < 6; ++s) types[s] = boundary.type[s];
        amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            Index const cell{i,j,k};
            Real diagonal = 0;
            for (int d = 0; d < 3; ++d) {
                for (int side = 0; side < 2; ++side) {
                    auto face = cell;
                    face[d] += side;
                    bool const wall = !grid.periodic[d] &&
                        cell[d] == (side ? grid.high[d] : grid.low[d]);
                    Real const factor = !wall ? 1 :
                        (types[2*d+side] == GeneralPressureBoundary::Dirichlet ? 3 : 0);
                    diagonal += factor*at(metrics[d],face,d)*grid.inverse_h[d];
                }
            }
            out(i,j,k) = (diagonal > 0 && std::isfinite(diagonal)) ? 1/diagonal : 0;
        });
    }
    if (!(inverse.min(0) > 0) || inverse.contains_inf(0,1,0)) {
        throw std::invalid_argument("general pressure requires a positive finite geometric diagonal");
    }
}

std::array<bool,6> dirichlet_sides(amrex::Geometry const& geometry,
                                  GeneralPressureBoundaryData const& boundary)
{
    std::array<bool,6> dirichlet{};
    for (int side = 0; side < 6; ++side) {
        dirichlet[side] = !geometry.isPeriodic(side/2) &&
                          boundary.type[side] == GeneralPressureBoundary::Dirichlet;
    }
    return dirichlet;
}

void fill_normal_weights(amrex::MultiFab& weights, Coefficients const& coefficients,
                         amrex::GpuArray<Real,3> const& inverse_h)
{
    for (amrex::MFIter mfi(weights,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const out = weights.array(mfi);
        amrex::GpuArray<Values,3> const metrics{
            coefficients[0]->const_array(mfi),coefficients[1]->const_array(mfi),
            coefficients[2]->const_array(mfi)};
        amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            Index const cell{i,j,k};
            for (int d = 0; d < 3; ++d) {
                auto high = cell;
                ++high[d];
                out(i,j,k,2*d) = at(metrics[d],cell,d)*inverse_h[d];
                out(i,j,k,2*d+1) = at(metrics[d],high,d)*inverse_h[d];
            }
        });
    }
}

// Minimize the normal-stencil residual over a constant shift of a short
// segment. Moving nearby pressures together cancels internal normal faces.
// The full mapped operator audits each rounded candidate separately.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real segment_pressure_shift(Index first, int length, int direction, Grid const& grid,
                            Values const& weights, Values const& residual)
{
    Real column_dot_residual = 0;
    Real column_norm_squared = 0;
    for (int member = 0; member < length; ++member) {
        auto cell = first;
        cell[direction] += member;
        Real outside_diagonal = 0;
        for (int d = 0; d < 3; ++d) {
            // A singleton periodic axis has no normal derivative. For
            // shorter periodic wraps the column norm is only a model.
            if (grid.periodic[d] && grid.low[d] == grid.high[d]) continue;
            for (int side = 0; side < 2; ++side) {
                if (d == direction && (side ? member < length-1 : member > 0)) continue;
                int const physical_end = side ? grid.high[d] : grid.low[d];
                if (!grid.periodic[d] && cell[d] == physical_end) continue;
                auto neighbor = cell;
                neighbor[d] += side ? 1 : -1;
                Real const weight = at(weights,cell,2*d+side);
                outside_diagonal += weight;
                column_dot_residual -= weight*at(residual,neighbor);
                column_norm_squared += weight*weight;
            }
        }
        column_dot_residual += outside_diagonal*at(residual,cell);
        column_norm_squared += outside_diagonal*outside_diagonal;
    }
    return column_norm_squared > 0 && std::isfinite(column_norm_squared) ?
        -column_dot_residual/column_norm_squared : Real(0);
}

class PressureRoundingSearch {
public:
    PressureRoundingSearch(amrex::MultiFab const& layout, Coefficients const& coefficients,
                           amrex::Geometry const& geometry)
        : m_grid(grid_data(geometry))
    {
        Real strongest = 0;
        for (int d = 0; d < 3; ++d) {
            if (geometry.Domain().length(d) == 1) continue;
            Real const normal_scale = coefficients[d]->norm0(d)*m_grid.inverse_h[d];
            if (normal_scale > strongest) {
                m_direction = d;
                strongest = normal_scale;
            }
        }
        // Never shift an entire line, including a one-cell periodic axis.
        constexpr int maximum_segment = 8;
        m_max_length = std::min(maximum_segment,geometry.Domain().length(m_direction)-1);
        if (m_max_length <= 0) return;
        amrex::IntVect residual_halos(1);
        residual_halos[m_direction] = m_max_length;
        amrex::IntVect weight_halos(0);
        weight_halos[m_direction] = m_max_length-1;
        m_weights.define(layout.boxArray(),layout.DistributionMap(),6,weight_halos);
        m_residual.define(layout.boxArray(),layout.DistributionMap(),1,residual_halos);
        fill_normal_weights(m_weights,coefficients,m_grid.inverse_h);
        m_weights.FillBoundary(geometry.periodicity());
    }

    int maximum_length() const noexcept { return m_max_length; }

    Real rounding_scale(amrex::MultiFab const& pressure) const
    {
        // Estimate the residual scale of one pressure rounding under the
        // normal operator. It only selects the numerical recovery path.
        amrex::ReduceOps<amrex::ReduceOpSum> reduce;
        amrex::ReduceData<Real> data(reduce);
        using Tuple = decltype(data)::Type;
        auto const grid = m_grid;
        constexpr Real eps = std::numeric_limits<Real>::epsilon();
        for (amrex::MFIter mfi(pressure,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const p = pressure.const_array(mfi);
            auto const w = m_weights.const_array(mfi);
            reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
                Index const cell{i,j,k};
                Real diagonal = 0;
                for (int d = 0; d < 3; ++d) {
                    if (grid.periodic[d] && grid.low[d] == grid.high[d]) continue;
                    if (grid.periodic[d] || cell[d] > grid.low[d]) diagonal += at(w,cell,2*d);
                    if (grid.periodic[d] || cell[d] < grid.high[d]) diagonal += at(w,cell,2*d+1);
                }
                Real const roundoff = eps*std::abs(at(p,cell))*diagonal;
                return {roundoff*roundoff};
            });
        }
        Real squared = amrex::get<0>(data.value());
        amrex::ParallelDescriptor::ReduceRealSum(squared);
        return std::sqrt(squared);
    }

    void propose(amrex::MultiFab const& pressure, amrex::MultiFab const& true_residual,
                 amrex::Geometry const& geometry, int length, int color, Real scale,
                 amrex::MultiFab& candidate)
    {
        amrex::MultiFab::Copy(m_residual,true_residual,0,0,1,0);
        m_residual.FillBoundary(geometry.periodicity());
        auto const grid = m_grid;
        int const direction = m_direction;
        for (amrex::MFIter mfi(candidate,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const src = pressure.const_array(mfi);
            auto const dst = candidate.array(mfi);
            auto const weights = m_weights.const_array(mfi);
            auto const residual = m_residual.const_array(mfi);
            amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                Index const cell{i,j,k};
                Real const original = at(src,cell);
                // Two untouched planes separate strong stencils except
                // across a periodic seam. The full audit also includes
                // lateral couplings.
                int const offset = cell[direction]-grid.low[direction]-color;
                int const member = offset >= 0 ? offset%(length+2) : length;
                if (member >= length) {
                    dst(i,j,k) = original;
                    return;
                }
                auto first = cell;
                first[direction] -= member;
                int const count = amrex::min(length,grid.high[direction]-first[direction]+1);
                Real const shift = segment_pressure_shift(first,count,direction,grid,weights,residual);
                dst(i,j,k) = original+scale*shift;
            });
        }
    }

private:
    Grid m_grid;
    int m_direction = 0;
    int m_max_length = 0;
    amrex::MultiFab m_weights, m_residual;
};

#ifdef AVWIS_HAVE_NORMAL_LDLT
class NormalPressurePreconditioner {
public:
    NormalPressurePreconditioner(
        amrex::MultiFab const& layout, Coefficients const& coefficients,
        amrex::Geometry const& geometry, std::array<bool,6> const& dirichlet, bool singular)
        : root_(amrex::ParallelDescriptor::IOProcessorNumber()),
          cells_(geometry.Domain().numPts()),
          global_(amrex::BoxArray(geometry.Domain()),
                  amrex::DistributionMapping(amrex::Vector<int>{root_}),6,0,
                  amrex::MFInfo().SetArena(amrex::The_Device_Arena()))
    {
        amrex::MultiFab weights(layout.boxArray(),layout.DistributionMap(),6,0);
        fill_normal_weights(weights,coefficients,geometry.InvCellSizeArray());
        // Gather valid cells only. ParallelCopy accounts for the distributed
        // layout and leaves one contiguous FAB on the factorization rank.
        global_.ParallelCopy(weights,0,0,6);
        if (amrex::ParallelDescriptor::IOProcessor()) {
            try {
                std::vector<Real> host_weights(6*cells_);
                auto const* data = global_[0].dataPtr();
                amrex::Gpu::copy(amrex::Gpu::deviceToHost,data,data+host_weights.size(),
                                 host_weights.begin());

                std::array<int,3> lengths{};
                std::array<bool,3> periodic{};
                for (int d = 0; d < 3; ++d) {
                    lengths[d] = geometry.Domain().length(d);
                    periodic[d] = geometry.isPeriodic(d);
                }
                host_search_.resize(cells_);
                factor_ = std::make_unique<GeneralPressureNormalFactor>(
                    lengths,periodic,dirichlet,singular,host_weights);
                ready_ = factor_->valid();
            } catch (std::exception const&) {
                ready_ = 0;
            }
        }
        amrex::ParallelDescriptor::Bcast(&ready_,1,root_);
    }

    bool ready() const { return ready_ != 0; }

    bool apply(amrex::MultiFab& dest, amrex::MultiFab const& src)
    {
        global_.ParallelCopy(src,0,0,1);
        int success = 0;
        if (amrex::ParallelDescriptor::IOProcessor()) {
            try {
                auto* data = global_[0].dataPtr();
                amrex::Gpu::copy(amrex::Gpu::deviceToHost,data,data+cells_,host_search_.begin());
                success = factor_->solve(host_search_);
                if (success) {
                    amrex::Gpu::copy(amrex::Gpu::hostToDevice,host_search_.begin(),
                                     host_search_.end(),data);
                }
            } catch (std::exception const&) {
                success = 0;
            }
        }
        amrex::ParallelDescriptor::Bcast(&success,1,root_);
        if (!success) return false;
        dest.ParallelCopy(global_,0,0,1);
        return true;
    }

private:
    int root_;
    amrex::Long cells_;
    amrex::MultiFab global_;
    std::vector<Real> host_search_;
    std::unique_ptr<GeneralPressureNormalFactor> factor_;
    int ready_ = 0;
};
#endif

class PreparedPressurePreconditioner {
public:
    PreparedPressurePreconditioner(
        amrex::MultiFab const& layout, Coefficients const& coefficients,
        amrex::Geometry const& geometry, GeneralPressureBoundaryData const& boundary,
        GeneralPressurePreconditioner kind, bool singular, bool retain)
        : kind_(kind), geometry_(geometry), cells_(layout.boxArray()),
          distribution_(layout.DistributionMap()), dirichlet_(dirichlet_sides(geometry,boundary))
    {
        switch (kind_) {
        case GeneralPressurePreconditioner::Diagonal:
            diagonal_.define(cells_,distribution_,1,0);
            inverse_diagonal(coefficients,geometry,boundary,diagonal_);
            break;
#ifdef AVWIS_HAVE_NORMAL_LDLT
        case GeneralPressurePreconditioner::NormalLDLT:
            normal_ = std::make_unique<NormalPressurePreconditioner>(
                layout,coefficients,geometry,dirichlet_,singular);
            ready_ = normal_->ready();
            break;
#endif
#ifdef AVWIS_HAVE_BOOMERAMG
        case GeneralPressurePreconditioner::BoomerAMG: {
            amrex::MultiFab weights(cells_,distribution_,6,0);
            fill_normal_weights(weights,coefficients,geometry.InvCellSizeArray());
            boomer_ = std::make_unique<GeneralPressureBoomerAMG>(
                weights,geometry,dirichlet_,singular);
            ready_ = boomer_->ready();
            break;
        }
#endif
        case GeneralPressurePreconditioner::GeometricMG: {
            amrex::MultiFab weights(cells_,distribution_,6,0);
            fill_normal_weights(weights,coefficients,geometry.InvCellSizeArray());
            geometric_ = std::make_unique<GeneralPressureMG>(weights,geometry,dirichlet_,singular);
            ready_ = geometric_->ready();
            break;
        }
        default:
            throw std::logic_error("unavailable general pressure preconditioner");
        }
        if (ready_ && retain) {
            for (int d = 0; d < 3; ++d) {
                snapshots_[d].define(coefficients[d]->boxArray(),distribution_,3,0);
                amrex::MultiFab::Copy(snapshots_[d],*coefficients[d],0,0,3,0);
            }
        }
    }

    bool ready() const { return ready_; }

    bool matches(amrex::MultiFab const& layout, Coefficients const& coefficients,
                 amrex::Geometry const& geometry, GeneralPressureBoundaryData const& boundary,
                 GeneralPressurePreconditioner kind) const
    {
        if (kind_ != kind || cells_ != layout.boxArray() ||
            distribution_ != layout.DistributionMap() ||
            geometry_.Domain() != geometry.Domain() || geometry_.Coord() != geometry.Coord() ||
            dirichlet_ != dirichlet_sides(geometry,boundary)) {
            return false;
        }
        for (int d = 0; d < 3; ++d) {
            if (geometry_.isPeriodic(d) != geometry.isPeriodic(d) ||
                geometry_.ProbLo(d) != geometry.ProbLo(d) ||
                geometry_.ProbHi(d) != geometry.ProbHi(d) ||
                geometry_.InvCellSize(d) != geometry.InvCellSize(d)) {
                return false;
            }
        }
        // Check every valid coefficient, including duplicated storage at a
        // box interface. Identity of a MultiFab does not track in-place writes.
        amrex::ReduceOps<amrex::ReduceOpMax> reduce;
        amrex::ReduceData<int> data(reduce);
        using Tuple = typename decltype(data)::Type;
        for (int d = 0; d < 3; ++d) {
            for (amrex::MFIter mfi(snapshots_[d],amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                auto const saved = snapshots_[d].const_array(mfi);
                auto const current = coefficients[d]->const_array(mfi);
                reduce.eval(mfi.tilebox(),data,
                    [=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
                        return {saved(i,j,k,0) != current(i,j,k,0) ||
                                saved(i,j,k,1) != current(i,j,k,1) ||
                                saved(i,j,k,2) != current(i,j,k,2)};
                    });
            }
        }
        int changed = amrex::get<0>(data.value());
        amrex::ParallelDescriptor::ReduceIntMax(changed);
        return changed <= 0;
    }

    bool apply(amrex::MultiFab& dest, amrex::MultiFab const& source)
    {
#ifdef AVWIS_HAVE_NORMAL_LDLT
        if (normal_) return normal_->apply(dest,source);
#endif
#ifdef AVWIS_HAVE_BOOMERAMG
        if (boomer_) return boomer_->apply(dest,source);
#endif
        if (geometric_) return geometric_->apply(dest,source);
        amrex::MultiFab::Copy(dest,source,0,0,1,0);
        amrex::MultiFab::Multiply(dest,diagonal_,0,0,1,0);
        return true;
    }

private:
    GeneralPressurePreconditioner kind_;
    amrex::Geometry geometry_;
    amrex::BoxArray cells_;
    amrex::DistributionMapping distribution_;
    std::array<bool,6> dirichlet_;
    amrex::Array<amrex::MultiFab,3> snapshots_;
    amrex::MultiFab diagonal_;
#ifdef AVWIS_HAVE_NORMAL_LDLT
    std::unique_ptr<NormalPressurePreconditioner> normal_;
#endif
#ifdef AVWIS_HAVE_BOOMERAMG
    std::unique_ptr<GeneralPressureBoomerAMG> boomer_;
#endif
    std::unique_ptr<GeneralPressureMG> geometric_;
    bool ready_ = true;
};

Real dot(amrex::MultiFab const& a, amrex::MultiFab const& b)
{
    return amrex::MultiFab::Dot(a,0,b,0,1,0);
}

bool usable(Real value)
{
    return std::isfinite(value) && value != 0;
}
}

struct GeneralPressureWorkspace::Impl {
    std::unique_ptr<PreparedPressurePreconditioner> preconditioner;
};

GeneralPressureWorkspace::GeneralPressureWorkspace() = default;
GeneralPressureWorkspace::~GeneralPressureWorkspace() = default;

void apply_general_pressure_boundary_operator(
    amrex::MultiFab const& pressure, Coefficients const& coefficients,
    amrex::Geometry const& geometry, GeneralPressureBoundaryData const& boundary,
    amrex::MultiFab& integrated_result)
{
    validate(pressure,coefficients,geometry,boundary);
    require_scalar_layout(pressure,integrated_result);
    if (pressure.nGrowVect().min() < 2) {
        throw std::invalid_argument("general pressure boundary action requires two pressure halos");
    }
    int alias = &pressure == &integrated_result;
    for (amrex::MFIter mfi(integrated_result); mfi.isValid(); ++mfi) {
        if (pressure[mfi].dataPtr() == integrated_result[mfi].dataPtr()) alias = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(alias);
    if (alias) throw std::invalid_argument("general pressure boundary action rejects aliased fields");
    apply(pressure,coefficients,geometry,boundary,integrated_result);
}

GeneralPressureSolveResult solve_general_pressure(
    amrex::MultiFab const& integrated_rhs, amrex::MultiFab const& cell_volume,
    Coefficients const& coefficients, amrex::Geometry const& geometry,
    GeneralPressureBoundaryData const& boundary, GeneralPressureSolveOptions const& options,
    amrex::MultiFab& pressure, GeneralPressureWorkspace* workspace,
    VWiSPressureCompensation* compensation)
{
    validate(pressure,coefficients,geometry,boundary);
    require_scalar_layout(integrated_rhs,pressure);
    require_scalar_layout(cell_volume,pressure);
    if (options.max_iterations < 0 || !std::isfinite(options.relative_tolerance) ||
        !std::isfinite(options.absolute_tolerance) || options.relative_tolerance < 0 || options.relative_tolerance >= 1 ||
        options.absolute_tolerance < 0 || !(cell_volume.min(0) > 0) ||
        cell_volume.contains_nan(0,1,0) || cell_volume.contains_inf(0,1,0) ||
        integrated_rhs.contains_nan(0,1,0) || integrated_rhs.contains_inf(0,1,0)) {
        throw std::invalid_argument("general pressure solve has invalid volume, RHS or stopping limits");
    }

    if (compensation && (compensation->low.isDefined() ||
        std::any_of(compensation->gradient.begin(),compensation->gradient.end(),
                    [](amrex::MultiFab const& face) { return face.isDefined(); }))) {
        throw std::invalid_argument("VWiS pressure compensation output must be empty");
    }

    switch (options.preconditioner) {
    case GeneralPressurePreconditioner::Diagonal:
    case GeneralPressurePreconditioner::GeometricMG:
        break;
    case GeneralPressurePreconditioner::NormalLDLT:
#ifdef AVWIS_HAVE_NORMAL_LDLT
        if (geometry.Domain().numPts() > 100000) {
            throw std::invalid_argument("normal_ldlt pressure preconditioner supports at most 100,000 cells");
        }
        break;
#else
        throw std::invalid_argument("normal_ldlt pressure preconditioner requires an Eigen3 build");
#endif
    case GeneralPressurePreconditioner::BoomerAMG:
#ifdef AVWIS_HAVE_BOOMERAMG
        break;
#else
        throw std::invalid_argument("boomer_amg pressure preconditioner requires a hypre build");
#endif
    default:
        throw std::invalid_argument("unknown general pressure preconditioner");
    }

    int aliases = 0;
    for (amrex::MFIter mfi(pressure); mfi.isValid(); ++mfi) {
        auto const* data = pressure[mfi].dataPtr();
        if (data == integrated_rhs[mfi].dataPtr() || data == cell_volume[mfi].dataPtr()) aliases = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(aliases);
    if (aliases) throw std::invalid_argument("pressure destination must not alias RHS or volume");
    if (workspace && !workspace->impl_) {
        workspace->impl_ = std::make_unique<GeneralPressureWorkspace::Impl>();
    }
    std::unique_ptr<PreparedPressurePreconditioner> temporary;
    auto& prepared = workspace ? workspace->impl_->preconditioner : temporary;
    auto const check_start = amrex::second();
    bool const reusable = prepared &&
        prepared->matches(pressure,coefficients,geometry,boundary,options.preconditioner);
    auto const check_seconds = workspace ? amrex::second()-check_start : 0;
    if (!reusable) {
        for (int d = 0; d < 3; ++d) {
            if (!(coefficients[d]->min(d) > 0) || coefficients[d]->contains_nan(0,3,0) ||
                coefficients[d]->contains_inf(0,3,0)) {
                throw std::invalid_argument("pressure metrics require finite values and positive normal coefficients");
            }
        }
    }

    auto const& cells = pressure.boxArray();
    auto const& dm = pressure.DistributionMap();
    amrex::MultiFab x(cells,dm,1,2), z(cells,dm,1,2), y(cells,dm,1,2);
    amrex::MultiFab b(cells,dm,1,0), r(cells,dm,1,0), r0(cells,dm,1,0);
    amrex::MultiFab p(cells,dm,1,0), v(cells,dm,1,0), t(cells,dm,1,0);
    auto const copy = [](amrex::MultiFab& dest, amrex::MultiFab const& src) {
        amrex::MultiFab::Copy(dest,src,0,0,1,0);
    };
    auto const axpy = [](amrex::MultiFab& dest, Real scale, amrex::MultiFab const& src) {
        amrex::MultiFab::Saxpy(dest,scale,src,0,0,1,0);
    };
    auto homogeneous = boundary;
    homogeneous.value.fill(nullptr);
    auto const action = [&](amrex::MultiFab& argument, amrex::MultiFab& result) {
        argument.FillBoundary(geometry.periodicity());
        apply(argument,coefficients,geometry,homogeneous,result);
    };

    x.setVal(0);
    apply(x,coefficients,geometry,boundary,t);
    copy(b,integrated_rhs);
    axpy(b,-1,t);

    GeneralPressureSolveResult report;
    bool const singular = !has_datum(geometry,boundary);
    report.integrated_compatibility_defect = b.sum(0);
    if (singular) report.outward_boundary_flux = -t.sum(0);
    Real const initial_residual = b.norm2(0);
    Real const tolerance = std::max(options.absolute_tolerance,options.relative_tolerance*initial_residual);
    report.residual_l2 = initial_residual;
    if (!std::isfinite(initial_residual)) {
        report.status = GeneralPressureSolveResult::Status::Breakdown;
        return report;
    }
    Real const compatibility_scale = integrated_rhs.norm1(0) + t.norm1(0);
    if (singular && std::abs(report.integrated_compatibility_defect) >
                        64*std::numeric_limits<Real>::epsilon()*compatibility_scale) {
        report.status = GeneralPressureSolveResult::Status::Incompatible;
        return report;
    }

    amrex::MultiFab refinement, refinement_base;
    Real refinement_base_residual = 0;
    bool refinement_pending = false;
    std::unique_ptr<PressureRoundingSearch> rounding_search;
    auto const compute_true_residual = [&]() {
        x.FillBoundary(geometry.periodicity());
        apply(x,coefficients,geometry,boundary,t);
        axpy(t,-1,integrated_rhs);
        report.residual_l2 = t.norm2(0);
    };
    auto const publish = [&]() {
        if (refinement_pending) {
            axpy(x,1,refinement);
            refinement_pending = false;
        }
        if (singular) {
            Real const mean = dot(x,cell_volume)/cell_volume.sum(0);
            x.plus(-mean,0,1,0);
        }
        // Recheck against the affine operator after fixing the datum.
        compute_true_residual();
        if (report.residual_l2 > tolerance || !std::isfinite(report.residual_l2)) return false;
        copy(pressure,x);
        report.status = GeneralPressureSolveResult::Status::Converged;
        return true;
    };

    if (initial_residual <= tolerance && publish()) return report;
    if (options.max_iterations == 0) return report;
    report.preconditioner_setup_seconds = check_seconds;
    if (reusable) {
        ++report.preconditioner_reuses;
    } else {
        auto const build_start = amrex::second();
        auto updated = std::make_unique<PreparedPressurePreconditioner>(
            pressure,coefficients,geometry,boundary,options.preconditioner,singular,workspace != nullptr);
        amrex::Gpu::streamSynchronize();
        report.preconditioner_setup_seconds += amrex::second()-build_start;
        ++report.preconditioner_builds;
        if (!updated->ready()) {
            report.status = GeneralPressureSolveResult::Status::Breakdown;
            return report;
        }
        prepared = std::move(updated);
    }
    auto const precondition = [&](amrex::MultiFab& dest, amrex::MultiFab const& src) {
        return prepared->apply(dest,src);
    };
    copy(r,b);
    Real rho_old = 1, alpha = 1, omega = 1;
    auto const reset_recurrence = [&]() {
        copy(r0,r);
        p.setVal(0);
        v.setVal(0);
        rho_old = alpha = omega = 1;
    };
    reset_recurrence();
    constexpr int max_residual_restarts = 4;
    int residual_restarts = 0;
    auto const restart_from_true_residual = [&]() {
        if (!std::isfinite(report.residual_l2) || refinement.isDefined()) return false;
        if (residual_restarts == max_residual_restarts) {
            if (!singular || boundary.tangential != GeneralPressureTangentialStencil::VWiS) return false;
            auto search = std::make_unique<PressureRoundingSearch>(x,coefficients,geometry);
            if (search->maximum_length() == 0) return false;
            Real const roundoff = search->rounding_scale(x);
            if (!std::isfinite(roundoff) || report.residual_l2 > roundoff) return false;
            rounding_search = std::move(search);
            refinement.define(cells,dm,1,0);
            refinement.setVal(0);
            refinement_pending = true;
            refinement_base.define(cells,dm,1,0);
            copy(refinement_base,x);
            refinement_base_residual = report.residual_l2;
        }
        // t is the affine residual A_g(x)-rhs from the failed audit.
        // Integrated residuals have an unweighted constant left nullspace.
        // Project the new search residual only, after the original RHS has
        // passed compatibility. Acceptance still uses its untouched affine residual.
        copy(r,t);
        r.mult(-1,0,1,0);
        if (singular) r.plus(-r.sum(0)/static_cast<Real>(geometry.Domain().numPts()),0,1,0);
        reset_recurrence();
        ++residual_restarts;
        return true;
    };
    for (int iteration = 0; iteration < options.max_iterations; ++iteration) {
        report.iterations = iteration + 1;
        if (refinement_pending) ++report.refinement_iterations;
        Real const rho = dot(r0,r);
        if (!usable(rho)) break;
        Real const beta = (rho/rho_old)*(alpha/omega);
        axpy(p,-omega,v);
        p.mult(beta,0,1,0);
        axpy(p,1,r);
        if (!precondition(z,p)) break;
        action(z,v);
        Real const denominator = dot(r0,v);
        if (!usable(denominator)) break;
        alpha = rho/denominator;
        // Accumulate the last correction from zero before adding it to the
        // much larger pressure. The published field still uses one Real.
        auto& iterate = refinement.isDefined() ? refinement : x;
        Real const recurrence_tolerance = refinement.isDefined() ? Real(0.01)*tolerance : tolerance;
        axpy(iterate,alpha,z);
        axpy(r,-alpha,v);
        if (r.norm2(0) <= recurrence_tolerance) {
            if (publish()) return report;
            if (report.iterations == options.max_iterations) return report;
            if (restart_from_true_residual()) continue;
            break;
        }
        if (!precondition(y,r)) break;
        action(y,t);
        Real const t_squared = dot(t,t);
        if (!usable(t_squared)) break;
        omega = dot(t,r)/t_squared;
        if (!usable(omega)) break;
        axpy(iterate,omega,y);
        axpy(r,-omega,t);
        if (r.norm2(0) <= recurrence_tolerance) {
            if (publish()) return report;
            if (report.iterations == options.max_iterations) return report;
            if (restart_from_true_residual()) continue;
            break;
        }
        rho_old = rho;
        if (report.iterations == options.max_iterations) {
            if (refinement.isDefined()) publish();
            else compute_true_residual();
            return report;
        }
    }
    if (rounding_search) {
        // A refinement may have stopped before its recursive residual
        // reached the inner tolerance. Reapply the true operator anyway.
        if (publish()) return report;
        if (!std::isfinite(report.residual_l2) || report.residual_l2 > refinement_base_residual) {
            copy(x,refinement_base);
            compute_true_residual();
        }

        constexpr int max_rounding_sweeps = 6;
        // When nearest rounding stalls, changing the continuous step
        // slightly can select a different discrete pressure increment.
        constexpr amrex::Array<Real,3> step_scales{1,1.25,0.75};
        std::size_t scale = 0;
        for (int sweep = 0; sweep < max_rounding_sweeps; ++sweep) {
            bool improved = false;
            for (int length = 1; length <= rounding_search->maximum_length(); ++length) {
                for (int color = 0; color < length+2; ++color) {
                    if (report.iterations == options.max_iterations) return report;
                    ++report.iterations;
                    ++report.rounding_trials;
                    rounding_search->propose(x,t,geometry,length,color,step_scales[scale],z);
                    z.FillBoundary(geometry.periodicity());
                    apply(z,coefficients,geometry,boundary,v);
                    axpy(v,-1,integrated_rhs);
                    Real const candidate_residual = v.norm2(0);
                    if (candidate_residual < report.residual_l2) {
                        std::swap(x,z);
                        std::swap(t,v);
                        report.residual_l2 = candidate_residual;
                        improved = true;
                        if (candidate_residual <= tolerance && publish()) return report;
                    }
                }
            }
            if (!improved && ++scale == step_scales.size()) break;
        }
        if (report.iterations == options.max_iterations) return report;
    } else {
        compute_true_residual();
    }
    if (compensation && singular && boundary.tangential == GeneralPressureTangentialStencil::VWiS &&
        std::isfinite(report.residual_l2) && report.residual_l2 > tolerance && refinement.isDefined() &&
        report.iterations < options.max_iterations) {
        // Preserve both components of the last refinement, before combining
        // them lost the small correction in the single-field path.
        ++report.iterations;
        VWiSPressureCompensation candidate;
        amrex::MultiFab high(cells,dm,1,2);
        candidate.low.define(cells,dm,1,2);
        if (normalize_increment(refinement_base,refinement,cell_volume,high,candidate.low)) {
            compensated_gradient(high,candidate.low,coefficients,geometry,boundary,candidate.gradient);
            const Real residual = compensated_residual(candidate.gradient,integrated_rhs);
            if (std::isfinite(residual) && residual <= tolerance) {
                report.compensated_increment = true;
                report.single_residual_l2 = report.residual_l2;
                report.residual_limit = tolerance;
                report.residual_l2 = residual;
                report.status = GeneralPressureSolveResult::Status::Converged;
                copy(pressure,high);
                *compensation = std::move(candidate);
                return report;
            }
        }
    }
    if (report.iterations == options.max_iterations) return report;
    report.status = GeneralPressureSolveResult::Status::Breakdown;
    return report;
}

void apply_compensated_vwis_increment(
    amrex::MultiFab const& high, VWiSPressureCompensation const& compensation,
    Coefficients const& predicted, Real impulse, amrex::Geometry const& geometry,
    amrex::Array<amrex::MultiFab*,3> const& corrected, amrex::MultiFab& pressure)
{
    using namespace amrex;
    if (!std::isfinite(impulse) || impulse <= 0 || !compensation.low.isDefined() || !high.isDefined() ||
        high.boxArray().minimalBox() != geometry.Domain() || high.nComp() != 1 ||
        &pressure == &high || &pressure == &compensation.low || &high == &compensation.low) {
        throw std::invalid_argument("invalid compensated VWiS pressure increment");
    }
    require_scalar_layout(pressure,high);
    require_scalar_layout(compensation.low,high);
    for (int d = 0; d < 3; ++d) {
        auto const faces = convert(high.boxArray(),IntVect::TheDimensionVector(d));
        auto const& gradient = compensation.gradient[d];
        if (!predicted[d] || !corrected[d] || !gradient.isDefined() || gradient.nComp() != 1 ||
            gradient.boxArray() != faces || gradient.DistributionMap() != high.DistributionMap() ||
            predicted[d] == &gradient || corrected[d] == &gradient) {
            throw std::invalid_argument("invalid compensated VWiS pressure face layout");
        }
        require_scalar_layout(*corrected[d],gradient);
        require_scalar_layout(*predicted[d],gradient);
    }
    for (int d = 0; d < 3; ++d) {
        for (MFIter mfi(*corrected[d],TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const in = predicted[d]->const_array(mfi), g = compensation.gradient[d].const_array(mfi);
            auto const out = corrected[d]->array(mfi);
            ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                out(i,j,k) = in(i,j,k)-impulse*g(i,j,k);
            });
        }
        corrected[d]->OverrideSync(geometry.periodicity());
    }
    for (MFIter mfi(pressure,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const p = pressure.array(mfi);
        auto const hi = high.const_array(mfi), lo = compensation.low.const_array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            p(i,j,k) = vwis_pressure::rounded_sum(p(i,j,k),hi(i,j,k),lo(i,j,k));
        });
    }
}

void set_general_pressure_neumann_flux(
    amrex::MultiFab const& predicted, amrex::MultiFab const& target,
    amrex::Geometry const& geometry, int direction, bool high,
    Real dt, amrex::MultiFab& neumann)
{
    require_scalar_layout(predicted,neumann);
    require_scalar_layout(target,neumann);
    if (direction < 0 || direction >= 3 || geometry.isPeriodic(direction) ||
        !std::isfinite(dt) || dt <= 0 ||
        predicted.ixType() != amrex::IndexType(amrex::IntVect::TheDimensionVector(direction))) {
        throw std::invalid_argument("Neumann flux requires a physical face and positive finite dt");
    }
    int const face = high ? geometry.Domain().bigEnd(direction)+1 :
        geometry.Domain().smallEnd(direction);
    Real const scale = (high ? 1 : -1)/dt;
    for (amrex::MFIter mfi(neumann,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const old = predicted.const_array(mfi);
        auto const goal = target.const_array(mfi);
        auto const out = neumann.array(mfi);
        auto const box = mfi.tilebox();
        if (face < box.smallEnd(direction) || face > box.bigEnd(direction)) continue;
        auto plane = box;
        plane.setRange(direction,face,1);
        amrex::ParallelFor(plane,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            out(i,j,k) = scale*(old(i,j,k)-goal(i,j,k));
        });
    }
}

void correct_general_pressure_flux(
    amrex::MultiFab const& pressure, Coefficients const& coefficients,
    amrex::Geometry const& geometry, GeneralPressureBoundaryData const& boundary,
    Coefficients const& predicted, Real dt, amrex::Array<amrex::MultiFab*,3> const& corrected)
{
    validate(pressure,coefficients,geometry,boundary);
    if (!std::isfinite(dt) || dt <= 0 || pressure.nGrowVect().min() < 2) {
        throw std::invalid_argument("pressure flux correction requires positive dt and two pressure halos");
    }
    for (int d = 0; d < 3; ++d) {
        if (!predicted[d] || !corrected[d] || corrected[d]->boxArray() != coefficients[d]->boxArray() ||
            corrected[d]->DistributionMap() != pressure.DistributionMap()) {
            throw std::invalid_argument("pressure correction face layout mismatch");
        }
        require_scalar_layout(*predicted[d],*corrected[d]);
    }
    auto const grid = grid_data(geometry);
    for (int d = 0; d < 3; ++d) {
        for (amrex::MFIter mfi(*corrected[d],amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const p = pressure.const_array(mfi);
            auto const q = coefficients[d]->const_array(mfi);
            auto const old = predicted[d]->const_array(mfi);
            auto const out = corrected[d]->array(mfi);
            auto const sides = face_data(mfi,grid,boundary);
            amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                out(i,j,k) = old(i,j,k)-dt*flux(p,q,{i,j,k},d,grid,sides);
            });
        }
        corrected[d]->OverrideSync(geometry.periodicity());
    }
}
