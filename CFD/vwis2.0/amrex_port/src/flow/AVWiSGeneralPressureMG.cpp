#include "AVWiSGeneralPressureMG.H"

#include <AMReX_BoxList.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace {
using amrex::Box;
using amrex::BoxArray;
using amrex::DistributionMapping;
using amrex::IntVect;
using amrex::MultiFab;
using amrex::Real;

constexpr int diagonal = 6;
constexpr int stencil_size = 7;
// Edges omitted by a block smoother contribute at most twice their
// diagonal terms. Damping below one keeps the mirrored smoothing positive.
constexpr Real relaxation = Real(0.8);
constexpr Real line_threshold = Real(0.8);
constexpr Real multiple_line_relaxation = Real(0.9);

struct Grid {
    IntVect lengths;
    IntVect periodic;
    amrex::GpuArray<bool,6> dirichlet;

    amrex::Periodicity periodicity() const
    {
        return amrex::Periodicity(periodic*lengths);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool physical(IntVect const& cell, int d, int side) const noexcept
    {
        return !periodic[d] && cell[d] == (side ? lengths[d]-1 : 0);
    }
};

struct Line {
    int direction;
    bool redistributed;
    MultiFab factors;
    MultiFab work;

    Line(int axis, bool redistribute, BoxArray const& boxes, DistributionMapping const& ranks)
        : direction(axis), redistributed(redistribute), factors(boxes,ranks,2,0)
    {
        if (redistributed) work.define(boxes,ranks,1,0);
    }
};

struct Level {
    Grid grid;
    Box domain;
    bool finest;
    MultiFab stencil;
    MultiFab rhs;
    MultiFab solution;
    MultiFab residual;
    std::vector<std::unique_ptr<Line>> lines;
    IntVect ratio{1};
    MultiFab transfer;

    Level(Grid shape, BoxArray const& boxes, DistributionMapping const& ranks, bool first = false)
        : grid(shape), domain(IntVect(0),shape.lengths-IntVect(1)), finest(first),
          stencil(boxes,ranks,stencil_size,0), rhs(boxes,ranks,1,0),
          solution(boxes,ranks,1,1), residual(boxes,ranks,1,1)
    {}

    bool coarsenable() const
    {
        if (domain.numPts() == 1) return false;
        // A single aggregate cannot be redistributed without concentrating
        // the entire finest grid on one owner. Keep such tiny layouts local.
        return !finest || domain.longside() > 2 || stencil.boxArray().size() == 1 ||
               amrex::ParallelDescriptor::NProcs() == 1;
    }
};

void copy_shifted(MultiFab& target, MultiFab const& input, IntVect const& offset, int ncomp)
{
    auto const dst = target.arrays();
    auto const src = input.const_arrays();
    amrex::ParallelFor(target,IntVect(0),ncomp,
        [=] AMREX_GPU_DEVICE(int box,int i,int j,int k,int n) noexcept {
            IntVect const cell(i,j,k);
            dst[box](cell,n) = src[box](cell+offset,n);
        });
}

void assemble(Level& level, MultiFab const& weights, IntVect const& origin,
              amrex::GpuArray<bool,6> const& dirichlet)
{
    MultiFab raw(level.stencil.boxArray(),level.stencil.DistributionMap(),6,1);
    copy_shifted(raw,weights,origin,6);
    raw.FillBoundary(level.grid.periodicity());
    auto const grid = level.grid;
    auto const src = raw.const_arrays();
    auto const dst = level.stencil.arrays();
    amrex::ParallelFor(level.stencil,
        [=] AMREX_GPU_DEVICE(int box,int i,int j,int k) noexcept {
            IntVect const cell(i,j,k);
            for (int d = 0; d < 3; ++d) {
                for (int side = 0; side < 2; ++side) {
                    int const f = 2*d+side;
                    Real w = 0;
                    if (grid.physical(cell,d,side)) {
                        // Match the homogeneous Dirichlet diagonal of the
                        // general centered normal-pressure approximation.
                        if (dirichlet[f]) {
                            Real const a = src[box](cell,f);
                            w = a > 0 ? 3*a : Real(-1);
                        }
                    } else if (grid.lengths[d] > 1) {
                        auto neighbor = cell;
                        neighbor[d] += side ? 1 : -1;
                        // Give both cells exactly the same edge, including a
                        // periodic seam or two distinct edges to one neighbor.
                        Real const a = src[box](cell,f);
                        Real const b = src[box](neighbor,2*d+1-side);
                        w = (a > 0 && b > 0 && std::isfinite(a) && std::isfinite(b))
                            ? Real(0.5)*a+Real(0.5)*b : Real(-1);
                    }
                    dst[box](cell,f) = w;
                }
            }
        });
    // The temporary halo must outlive its last reader.
    amrex::Gpu::streamSynchronize();
}

Box fine_children(Box const& coarse, IntVect const& ratio, Box const& domain)
{
    return amrex::refine(coarse,ratio) & domain;
}

bool can_coarsen_in_place(Level const& fine, IntVect const& ratio)
{
    auto const& boxes = fine.stencil.boxArray();
    for (int b = 0; b < boxes.size(); ++b) {
        auto const box = boxes[b];
        for (int d = 0; d < 3; ++d) {
            if (box.smallEnd(d)%ratio[d] != 0 ||
                (box.bigEnd(d) != fine.domain.bigEnd(d) && (box.bigEnd(d)+1)%ratio[d] != 0)) {
                return false;
            }
        }
    }
    return true;
}

BoxArray split_boxes(Box const& domain, IntVect limit, int pencil_axis, bool finest)
{
    BoxArray boxes(domain);
    boxes.maxSize(limit);
    int const owners = finest ? amrex::ParallelDescriptor::NProcs() : 1;
    // A line must fit in one FAB. Split longer transverse dimensions first
    // when the natural box size leaves too few pieces to distribute.
    while (boxes.size() < owners) {
        int axis = -1;
        IntVect const lengths = amrex::min(limit,domain.length());
        for (int d = 0; d < 3; ++d) {
            if (d != pencil_axis && lengths[d] > 1 &&
                (axis < 0 || lengths[d] > lengths[axis])) axis = d;
        }
        if (axis < 0) break;
        limit[axis] = lengths[axis]/2;
        boxes.maxSize(limit);
    }
    return boxes;
}

std::unique_ptr<Level> make_coarse(Level& fine)
{
    auto const lengths = fine.grid.lengths;
    for (int d = 0; d < 3; ++d) {
        fine.ratio[d] = lengths[d] > 1 ? 2 : 1;
    }
    auto const ratio = fine.ratio;
    Grid const grid{(lengths+ratio-IntVect(1))/ratio,fine.grid.periodic,fine.grid.dirichlet};
    Box const domain(IntVect(0),grid.lengths-IntVect(1));
    auto const aligned = can_coarsen_in_place(fine,ratio);
    BoxArray const boxes = aligned ? amrex::coarsen(fine.stencil.boxArray(),ratio)
                                   : split_boxes(domain,IntVect(8),-1,fine.finest);
    auto const ranks = aligned ? fine.stencil.DistributionMap() : DistributionMapping(boxes);
    auto coarse = std::make_unique<Level>(grid,boxes,ranks);

    // Keep each aggregate on a single FAB for adjoint restriction and
    // prolongation. Only nonaligned input layouts need a staging layout.
    MultiFab redistributed;
    if (!aligned) {
        amrex::BoxList children;
        for (int b = 0; b < boxes.size(); ++b) {
            children.push_back(fine_children(boxes[b],ratio,fine.domain));
        }
        BoxArray const child_boxes(std::move(children));
        fine.transfer.define(child_boxes,ranks,1,1);
        redistributed.define(child_boxes,ranks,6,0);
        redistributed.ParallelCopy(fine.stencil,0,0,6);
    }
    auto const src = aligned ? fine.stencil.const_arrays() : redistributed.const_arrays();
    auto const dst = coarse->stencil.arrays();
    amrex::ParallelFor(coarse->stencil,
        [=] AMREX_GPU_DEVICE(int box,int i,int j,int k) noexcept {
            IntVect const cell(i,j,k);
            IntVect const first = cell*ratio;
            IntVect const last = amrex::min(first+ratio,lengths);
            for (int d = 0; d < 3; ++d) {
                for (int side = 0; side < 2; ++side) {
                    IntVect face_start = first, face_end = last;
                    if (side) {
                        face_start[d] = last[d]-1;
                    } else {
                        face_end[d] = first[d]+1;
                    }
                    int const f = 2*d+side;
                    Real total = 0;
                    for (int z = face_start[2]; z < face_end[2]; ++z) {
                        for (int y = face_start[1]; y < face_end[1]; ++y) {
                            for (int x = face_start[0]; x < face_end[0]; ++x) {
                                total += src[box](x,y,z,f);
                            }
                        }
                    }

                    // Summing fine face conductances over a coarse face accounts
                    // for its area. Scale by the center separation of the two
                    // aggregates, or the distance to a Dirichlet boundary.
                    int const span = last[d]-first[d];
                    if (grid.physical(cell,d,side)) {
                        total /= span;
                    } else if (grid.lengths[d] > 1) {
                        int neighbor = cell[d]+(side ? 1 : -1);
                        if (neighbor < 0) neighbor += grid.lengths[d];
                        if (neighbor == grid.lengths[d]) neighbor = 0;
                        int const other_span = amrex::min(ratio[d],lengths[d]-neighbor*ratio[d]);
                        total *= Real(2)/(span+other_span);
                    } else {
                        total = 0;
                    }
                    dst[box](cell,f) = total;
                }
            }
        });
    if (!aligned) amrex::Gpu::streamSynchronize();
    return coarse;
}

void make_line(Level& level, int axis)
{
    auto const grid = level.grid;
    bool redistribute = false;
    auto const& level_boxes = level.stencil.boxArray();
    for (int b = 0; b < level_boxes.size(); ++b) {
        if (level_boxes[b].length(axis) != grid.lengths[axis]) {
            redistribute = true;
            break;
        }
    }
    IntVect tile(16);
    tile[axis] = grid.lengths[axis];
    BoxArray const boxes = redistribute ? split_boxes(level.domain,tile,axis,level.finest)
                                        : level_boxes;
    auto const ranks = redistribute ? DistributionMapping(boxes) : level.stencil.DistributionMap();
    auto line = std::make_unique<Line>(axis,redistribute,boxes,ranks);
    MultiFab staged;
    if (redistribute) {
        staged.define(boxes,ranks,6,0);
        staged.ParallelCopy(level.stencil,0,0,6);
    }
    int const length = grid.lengths[axis];
    for (amrex::MFIter mfi(line->factors); mfi.isValid(); ++mfi) {
        auto const src = redistribute ? staged.const_array(mfi) : level.stencil.const_array(mfi);
        auto const dst = line->factors.array(mfi);
        auto starts = mfi.validbox();
        starts.setBig(axis,0);
        amrex::ParallelFor(starts,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            IntVect cell(i,j,k);
            Real previous_reaction_fraction = 0;
            for (int n = 0; n < length; ++n) {
                cell[axis] = n;
                Real reaction = 0;
                for (int d = 0; d < 3; ++d) {
                    if (d != axis || n == 0) reaction += src(cell,2*d);
                    if (d != axis || n == length-1) reaction += src(cell,2*d+1);
                }
                if (n > 0) reaction += src(cell,2*axis)*previous_reaction_fraction;
                Real const next = n < length-1 ? src(cell,2*axis+1) : 0;
                Real const pivot = reaction+next;
                // This elimination writes the pivot as a sum of positive
                // terms, retaining a weak transverse reaction beside strong
                // line conductance. Seam edges stay in the block diagonal.
                previous_reaction_fraction = reaction/pivot;
                dst(cell,0) = 1/pivot;
                dst(cell,1) = next/pivot;
            }
        });
    }
    level.lines.push_back(std::move(line));
}

bool finish_stencil(Level& level, bool singular)
{
    auto const grid = level.grid;
    bool const null_cell = singular && level.domain.numPts() == 1;
    amrex::ReduceOps<amrex::ReduceOpMax,amrex::ReduceOpMax,amrex::ReduceOpMax,
                     amrex::ReduceOpMax> reduce;
    amrex::ReduceData<int,Real,Real,Real> data(reduce);
    using Tuple = typename decltype(data)::Type;
    for (amrex::MFIter mfi(level.stencil,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const w = level.stencil.array(mfi);
        reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
            IntVect const cell(i,j,k);
            Real sum = 0;
            amrex::GpuArray<Real,3> lines{};
            int invalid = 0;
            for (int d = 0; d < 3; ++d) {
                for (int side = 0; side < 2; ++side) {
                    Real const edge = w(cell,2*d+side);
                    if (edge < 0 || !std::isfinite(edge)) invalid = 1;
                    sum += edge;
                    if (!grid.physical(cell,d,side)) lines[d] += edge;
                }
            }
            Real const inverse = sum > 0 ? 1/sum : 0;
            if (!null_cell && (!(inverse > 0) || !std::isfinite(inverse))) invalid = 1;
            w(cell,diagonal) = inverse;
            return {invalid,lines[0]*inverse,lines[1]*inverse,lines[2]*inverse};
        });
    }
    auto const result = data.value();
    int invalid = amrex::get<0>(result);
    amrex::ParallelDescriptor::ReduceIntMax(invalid);
    if (invalid) return false;

    int const active = (grid.lengths[0] > 1)+(grid.lengths[1] > 1)+(grid.lengths[2] > 1);
    if (active > 1 && level.coarsenable()) {
        Real strength[3]{amrex::get<1>(result),amrex::get<2>(result),amrex::get<3>(result)};
        amrex::ParallelDescriptor::ReduceRealMax(strength,3);
        std::array<int,3> axes{0,1,2};
        std::stable_sort(axes.begin(),axes.end(),[&](int a,int b) {
            return strength[a] > strength[b];
        });
        for (int d : axes) {
            if (strength[d] > line_threshold) make_line(level,d);
        }
    }
    return true;
}

void compute_residual(Level& level)
{
    auto const grid = level.grid;
    level.solution.FillBoundary(grid.periodicity(),true);
    auto const x = level.solution.const_arrays();
    auto const b = level.rhs.const_arrays();
    auto const w = level.stencil.const_arrays();
    auto const r = level.residual.arrays();
    amrex::ParallelFor(level.residual,[=] AMREX_GPU_DEVICE(int box,int i,int j,int k) noexcept {
        IntVect const cell(i,j,k);
        Real const center = x[box](cell);
        Real value = 0;
        for (int d = 0; d < 3; ++d) {
            for (int side = 0; side < 2; ++side) {
                Real const weight = w[box](cell,2*d+side);
                if (weight == 0) continue;
                Real difference = center;
                if (!grid.physical(cell,d,side)) {
                    auto neighbor = cell;
                    neighbor[d] += side ? 1 : -1;
                    difference -= x[box](neighbor);
                }
                value += weight*difference;
            }
        }
        r[box](cell) = b[box](cell)-value;
    });
}

void smooth_point(Level& level, bool initial = false)
{
    if (!initial) compute_residual(level);
    auto const w = level.stencil.const_arrays();
    auto const r = initial ? level.rhs.const_arrays() : level.residual.const_arrays();
    auto const x = level.solution.arrays();
    amrex::ParallelFor(level.solution,[=] AMREX_GPU_DEVICE(int box,int i,int j,int k) noexcept {
        Real const correction = relaxation*w[box](i,j,k,diagonal)*r[box](i,j,k);
        if (initial) x[box](i,j,k) = correction;
        else x[box](i,j,k) += correction;
    });
}

void smooth_line(Level& level, Line& line, Real damping, bool initial = false)
{
    auto& step = line.redistributed ? line.work : level.residual;
    if (initial) {
        if (line.redistributed) step.ParallelCopy(level.rhs,0,0,1);
        else MultiFab::Copy(step,level.rhs,0,0,1,0);
    } else {
        compute_residual(level);
        if (line.redistributed) step.ParallelCopy(level.residual,0,0,1);
    }
    int const axis = line.direction;
    int const length = level.grid.lengths[axis];
    for (amrex::MFIter mfi(step); mfi.isValid(); ++mfi) {
        auto const values = step.array(mfi);
        auto const lu = line.factors.const_array(mfi);
        auto starts = mfi.validbox();
        starts.setBig(axis,0);
        amrex::ParallelFor(starts,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            IntVect cell(i,j,k);
            Real previous_rhs = 0;
            for (int n = 0; n < length; ++n) {
                cell[axis] = n;
                Real const rhs = values(cell)+previous_rhs;
                values(cell) = rhs*lu(cell,0);
                previous_rhs = rhs*lu(cell,1);
            }
            Real next = 0;
            for (int n = length-1; n >= 0; --n) {
                cell[axis] = n;
                next = values(cell)+lu(cell,1)*next;
                values(cell) = next;
            }
        });
    }
    if (line.redistributed) level.residual.ParallelCopy(step,0,0,1);
    if (initial) {
        auto const x = level.solution.arrays();
        auto const r = level.residual.const_arrays();
        amrex::ParallelFor(level.solution,
            [=] AMREX_GPU_DEVICE(int box,int i,int j,int k) noexcept {
                x[box](i,j,k) = damping*r[box](i,j,k);
            });
    } else {
        MultiFab::Saxpy(level.solution,damping,level.residual,0,0,1,0);
    }
}

struct AxisInterpolation {
    int first;
    int second;
    Real first_weight;
    Real second_weight;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
AxisInterpolation interpolation(int f, int d, Grid const& fine, Grid const& coarse,
                                IntVect const& ratio) noexcept
{
    int const c = f/ratio[d];
    if (coarse.lengths[d] == 1 || ratio[d] == 1 || 2*c+1 == fine.lengths[d]) {
        return {c,c,1,0};
    }
    int const side = f%2;
    int const neighbor = c+(side ? 1 : -1);
    if (!fine.periodic[d] && (neighbor < 0 || neighbor == coarse.lengths[d])) {
        return {c,c,fine.dirichlet[2*d+side] ? Real(0.5) : Real(1),0};
    }
    int wrapped = neighbor;
    if (wrapped < 0) wrapped += coarse.lengths[d];
    if (wrapped == coarse.lengths[d]) wrapped = 0;
    int const neighbor_span = amrex::min(2,fine.lengths[d]-2*wrapped);
    Real const second_weight = Real(1)/(2+neighbor_span);
    return {c,neighbor,1-second_weight,second_weight};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real restriction_weight(int c, int f, int d, Grid const& fine, Grid const& coarse,
                        IntVect const& ratio) noexcept
{
    if (f < 0) f += fine.lengths[d];
    if (f == fine.lengths[d]) f = 0;
    auto const interp = interpolation(f,d,fine,coarse,ratio);
    if (interp.first == c) return interp.first_weight;
    int second = interp.second;
    if (second < 0) second += coarse.lengths[d];
    if (second == coarse.lengths[d]) second = 0;
    return second == c ? interp.second_weight : Real(0);
}

void restrict_residual(Level& fine, Level& coarse)
{
    compute_residual(fine);
    auto& source = fine.transfer.isDefined() ? fine.transfer : fine.residual;
    if (&source != &fine.residual) source.ParallelCopy(fine.residual,0,0,1);
    // A coarse cell receives the transpose of the same tensor interpolation
    // used for prolongation; each axis reaches at most one fine-cell halo.
    source.FillBoundary(fine.grid.periodicity());
    auto const src = source.const_arrays();
    auto const dst = coarse.rhs.arrays();
    auto const ratio = fine.ratio;
    auto const fine_grid = fine.grid;
    auto const coarse_grid = coarse.grid;
    amrex::ParallelFor(coarse.rhs,[=] AMREX_GPU_DEVICE(int box,int i,int j,int k) noexcept {
        IntVect const cell(i,j,k);
        IntVect first = cell*ratio;
        IntVect last = amrex::min(first+ratio,fine_grid.lengths);
        for (int d = 0; d < 3; ++d) {
            if (coarse_grid.lengths[d] == 1 || ratio[d] == 1) continue;
            if (first[d] > 0 || fine_grid.periodic[d]) --first[d];
            if (last[d] < fine_grid.lengths[d] || fine_grid.periodic[d]) ++last[d];
        }
        amrex::GpuArray<amrex::GpuArray<Real,4>,3> weights{};
        for (int d = 0; d < 3; ++d) {
            for (int f = first[d]; f < last[d]; ++f) {
                weights[d][f-first[d]] = restriction_weight(cell[d],f,d,fine_grid,coarse_grid,ratio);
            }
        }
        Real sum = 0;
        for (int z = first[2]; z < last[2]; ++z) {
            for (int y = first[1]; y < last[1]; ++y) {
                for (int x = first[0]; x < last[0]; ++x) {
                    Real const weight = weights[0][x-first[0]]*weights[1][y-first[1]]*
                                        weights[2][z-first[2]];
                    sum += weight*src[box](x,y,z);
                }
            }
        }
        dst[box](cell) = sum;
    });
}

void prolong_correction(Level& fine, Level& coarse)
{
    bool const staged = fine.transfer.isDefined();
    auto& target = staged ? fine.transfer : fine.solution;
    coarse.solution.FillBoundary(coarse.grid.periodicity());
    auto const dst = target.arrays();
    auto const src = coarse.solution.const_arrays();
    auto const ratio = fine.ratio;
    auto const fine_grid = fine.grid;
    auto const coarse_grid = coarse.grid;
    amrex::ParallelFor(target,[=] AMREX_GPU_DEVICE(int box,int i,int j,int k) noexcept {
        auto const ix = interpolation(i,0,fine_grid,coarse_grid,ratio);
        auto const iy = interpolation(j,1,fine_grid,coarse_grid,ratio);
        auto const iz = interpolation(k,2,fine_grid,coarse_grid,ratio);
        amrex::GpuArray<int,2> const x{ix.first,ix.second};
        amrex::GpuArray<int,2> const y{iy.first,iy.second};
        amrex::GpuArray<int,2> const z{iz.first,iz.second};
        amrex::GpuArray<Real,2> const wx{ix.first_weight,ix.second_weight};
        amrex::GpuArray<Real,2> const wy{iy.first_weight,iy.second_weight};
        amrex::GpuArray<Real,2> const wz{iz.first_weight,iz.second_weight};
        Real correction = 0;
        for (int c = 0; c < 2; ++c) {
            for (int b = 0; b < 2; ++b) {
                for (int a = 0; a < 2; ++a) {
                    correction += wx[a]*wy[b]*wz[c]*src[box](x[a],y[b],z[c]);
                }
            }
        }
        if (staged) {
            dst[box](i,j,k) = correction;
        } else {
            dst[box](i,j,k) += correction;
        }
    });
    if (staged) {
        fine.residual.ParallelCopy(target,0,0,1);
        MultiFab::Add(fine.solution,fine.residual,0,0,1,0);
    }
}

void solve_bottom(Level& level)
{
    auto const dst = level.solution.arrays();
    auto const b = level.rhs.const_arrays();
    auto const w = level.stencil.const_arrays();
    amrex::ParallelFor(level.solution,
        [=] AMREX_GPU_DEVICE(int box,int i,int j,int k) noexcept {
            dst[box](i,j,k) = b[box](i,j,k)*w[box](i,j,k,diagonal);
        });
}

} // namespace

struct GeneralPressureMG::Impl {
    BoxArray external_boxes;
    DistributionMapping external_ranks;
    IntVect origin;
    bool singular;
    bool ready = false;
    std::vector<std::unique_ptr<Level>> hierarchy;

    Impl(MultiFab const& weights, amrex::Geometry const& geometry,
         std::array<bool,6> const& dirichlet, bool nullspace)
        : external_boxes(weights.boxArray()), external_ranks(weights.DistributionMap()),
          origin(geometry.Domain().smallEnd()), singular(nullspace)
    {
        auto const& domain = geometry.Domain();
        if (weights.nComp() != 6 || !external_boxes.ixType().cellCentered() ||
            !external_boxes.isDisjoint() || external_boxes.minimalBox() != domain ||
            external_boxes.numPts() != domain.numPts()) return;

        Grid grid{domain.length(),IntVect(0),{}};
        amrex::GpuArray<bool,6> sides{};
        bool has_dirichlet = false;
        for (int d = 0; d < 3; ++d) {
            grid.periodic[d] = geometry.isPeriodic(d);
            for (int side = 0; side < 2; ++side) {
                int const f = 2*d+side;
                sides[f] = !grid.periodic[d] && dirichlet[f];
                has_dirichlet = has_dirichlet || sides[f];
            }
        }
        if (has_dirichlet == singular) return;
        grid.dirichlet = sides;
        auto boxes = external_boxes;
        boxes.shift(-origin);
        hierarchy.push_back(std::make_unique<Level>(grid,boxes,external_ranks,true));
        assemble(*hierarchy.front(),weights,origin,sides);
        while (true) {
            auto& level = *hierarchy.back();
            if (!finish_stencil(level,singular)) return;
            if (!level.coarsenable()) break;
            hierarchy.push_back(make_coarse(level));
        }
        ready = true;
    }

    void cycle(std::size_t index)
    {
        auto& level = *hierarchy[index];
        if (index+1 == hierarchy.size()) {
            solve_bottom(level);
            return;
        }

        // Revisit the selected directions when dominance changes across a
        // level. Mirror the entire sequence after the coarse correction.
        bool const multiple_directions = level.lines.size() > 1;
        int const sweeps = multiple_directions ? 2 : 1;
        Real const damping = multiple_directions ? multiple_line_relaxation : relaxation;
        if (level.lines.empty()) {
            smooth_point(level,true);
        } else {
            bool first = true;
            for (int sweep = 0; sweep < sweeps; ++sweep) {
                for (auto& line : level.lines) {
                    smooth_line(level,*line,damping,first);
                    first = false;
                }
            }
        }
        auto& coarse = *hierarchy[index+1];
        restrict_residual(level,coarse);
        cycle(index+1);
        prolong_correction(level,coarse);
        if (level.lines.empty()) {
            smooth_point(level);
        } else {
            for (int sweep = 0; sweep < sweeps; ++sweep) {
                for (auto line = level.lines.rbegin(); line != level.lines.rend(); ++line) {
                    smooth_line(level,**line,damping);
                }
            }
        }
    }

    bool matches(MultiFab const& field) const
    {
        return field.nComp() == 1 && field.boxArray() == external_boxes &&
               field.DistributionMap() == external_ranks;
    }
};

GeneralPressureMG::GeneralPressureMG(amrex::MultiFab const& weights, amrex::Geometry const& geometry,
                                     std::array<bool,6> const& dirichlet, bool singular)
    : impl_(std::make_unique<Impl>(weights,geometry,dirichlet,singular))
{}

GeneralPressureMG::~GeneralPressureMG() = default;

bool GeneralPressureMG::ready() const { return impl_->ready; }

int GeneralPressureMG::levels() const { return ready() ? static_cast<int>(impl_->hierarchy.size()) : 0; }

bool GeneralPressureMG::apply(amrex::MultiFab& dest, amrex::MultiFab const& source)
{
    if (!ready() || !impl_->matches(dest) || !impl_->matches(source)) return false;

    auto& fine = *impl_->hierarchy.front();
    copy_shifted(fine.rhs,source,impl_->origin,1);
    auto const count = static_cast<Real>(fine.domain.numPts());
    if (impl_->singular) fine.rhs.plus(-fine.rhs.sum(0)/count,0,1,0);
    impl_->cycle(0);
    if (impl_->singular) fine.solution.plus(-fine.solution.sum(0)/count,0,1,0);
    copy_shifted(dest,fine.solution,-impl_->origin,1);
    // Return completed before the caller consumes dest or releases the input.
    amrex::Gpu::streamSynchronize();
    return true;
}
