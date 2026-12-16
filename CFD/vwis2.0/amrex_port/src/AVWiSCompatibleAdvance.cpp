#include "AVWiSCompatibleAdvance.H"
#include "AVWiSGeneralPressureMG.H"

#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

#if defined(AVWIS_HAVE_NORMAL_LDLT) && !defined(AMREX_USE_GPU)
#include <Eigen/SparseCholesky>
#define AVWIS_COMPATIBLE_LDLT
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace amrex;
using Vector3 = GpuArray<Real,3>;
using Index = GpuArray<int,3>;
using Field = Array4<Real const>;
using FaceFields = Array<MultiFab,3>;
using Areas = GpuArray<Field,3>;
using PressureStatus = GeneralPressureSolveResult::Status;
using AdvanceStatus = GeneralAdvanceResult::Status;

enum AuditComponent {
    MomentumResidual = 0, KineticResidual = 3, MomentumRate = 4, WallForce = 7,
    KineticRate = 10, Dissipation = 11, ConvectivePower = 12, PressurePower = 13,
    ViscousPower = 14, MidpointDivergence = 15, AuditComponents = 16
};

struct Mesh {
    Index lo, hi, periodic;
    Vector3 left_weight;

    AMREX_GPU_HOST_DEVICE bool wall(Index const& face, int d) const noexcept
    {
        return !periodic[d] && (face[d] == lo[d] || face[d] == hi[d]+1);
    }
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real value(Field const& f, Index const& i, int c = 0) noexcept
{
    return f(i[0], i[1], i[2], c);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Vector3 vector_at(Field const& f, Index const& i) noexcept
{
    return {value(f,i,0), value(f,i,1), value(f,i,2)};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real dot(Vector3 const& u, Vector3 const& v) noexcept
{
    return u[0]*v[0] + u[1]*v[1] + u[2]*v[2];
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Vector3 trace(Vector3 const& left, Vector3 const& right, Real a) noexcept
{
    Real const b = 1-a;
    return {a*left[0]+b*right[0], a*left[1]+b*right[1], a*left[2]+b*right[2]};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Vector3 wall_trace(Vector3 const& u, Vector3 const& s, bool slip) noexcept
{
    if (!slip) return {};
    Real const normal = dot(u,s)/dot(s,s);
    return {u[0]-normal*s[0], u[1]-normal*s[1], u[2]-normal*s[2]};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Vector3 stress_times_area(Field const& stress, Index const& cell, Vector3 const& s) noexcept
{
    Vector3 traction{};
    for (int c=0; c<3; ++c)
        traction[c] = value(stress,cell,3*c)*s[0] + value(stress,cell,3*c+1)*s[1]
                    + value(stress,cell,3*c+2)*s[2];
    return traction;
}

// A velocity cell contributes to D^T p through each adjacent interior face.
// Its coefficient for that face's neighbor is -sign * weight * area.
struct GradientRow {
    Vector3 diagonal{};
    GpuArray<Vector3,6> neighbor{};
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
GradientRow gradient_row(Index const& cell, Mesh const& mesh, Areas const& area) noexcept
{
    GradientRow row{};
    for (int d=0; d<3; ++d) {
        Real const a = mesh.left_weight[d];
        Index high = cell;
        ++high[d];
        if (!mesh.wall(cell,d)) {
            auto const s = vector_at(area[d],cell);
            for (int c=0; c<3; ++c) {
                row.neighbor[2*d][c] = (1-a)*s[c];
                row.diagonal[c] -= row.neighbor[2*d][c];
            }
        }
        if (!mesh.wall(high,d)) {
            auto const s = vector_at(area[d],high);
            for (int c=0; c<3; ++c) {
                row.neighbor[2*d+1][c] = -a*s[c];
                row.diagonal[c] -= row.neighbor[2*d+1][c];
            }
        }
    }
    return row;
}

Areas face_arrays(FaceFields const& areas, MFIter const& mfi)
{
    return {areas[0].const_array(mfi), areas[1].const_array(mfi), areas[2].const_array(mfi)};
}

// A principal line of D V^{-1} D^T includes two neighbors in each direction.
// It retains the cancellation between adjacent face traces that gives the
// compatible Schur operator a second, near-checkerboard low-frequency branch.
struct CompatiblePressureLine {
    enum RowComponent {
        Center=0, Low=3, High=6, InverseVolume=9, SchurDiagonal=10, RowComponents=11
    };
    enum FactorComponent { InversePivot=0, FirstLower=1, SecondLower=2, FactorComponents=3 };

    int axis;
    MultiFab factor, work;

    CompatiblePressureLine(int direction, Geometry const& geometry,
                           MultiFab const& inverse_volume, MultiFab const& diagonal,
                           FaceFields const& area, Mesh mesh)
        : axis(direction)
    {
        setup(geometry,inverse_volume,diagonal,area,mesh);
    }

    void setup(Geometry const& geometry, MultiFab const& inverse_volume,
               MultiFab const& diagonal, FaceFields const& area, Mesh mesh)
    {
        int const direction = axis;
        auto const domain = geometry.Domain();
        auto const& cells = diagonal.boxArray();
        auto boxes = cells;
        auto ranks = diagonal.DistributionMap();
        bool redistribute = false;
        for (int b=0; b<cells.size(); ++b) {
            if (cells[b].length(axis)!=domain.length(axis)) {
                redistribute = true;
                break;
            }
        }
        if (redistribute) {
            IntVect tile(8);
            tile[axis] = domain.length(axis);
            boxes = BoxArray(domain);
            boxes.maxSize(tile);
            // Preserve complete lines while providing a transverse tile for
            // every rank when the number of distinct lines permits it.
            while (boxes.size()<ParallelDescriptor::NProcs()) {
                int split_axis = -1;
                IntVect const lengths = min(tile,domain.length());
                for (int d=0; d<3; ++d)
                    if (d!=axis && lengths[d]>1 && (split_axis<0 || lengths[d]>lengths[split_axis]))
                        split_axis = d;
                if (split_axis<0) break;
                tile[split_axis] = lengths[split_axis]/2;
                boxes.maxSize(tile);
            }
            ranks = DistributionMapping(boxes);
        }
        factor.define(boxes,ranks,FactorComponents,0);
        work.define(boxes,ranks,1,0);

        // Pack the center, lower, and upper coefficients of D^T together
        // with the inverse volume and exact pressure diagonal.
        MultiFab cell_rows(cells,diagonal.DistributionMap(),RowComponents,0);
        for (MFIter mfi(cell_rows,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const sf = face_arrays(area,mfi);
            auto const iv = inverse_volume.const_array(mfi);
            auto const diag = diagonal.const_array(mfi);
            auto const dst = cell_rows.array(mfi);
            ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                Index const cell{i,j,k};
                auto const row = gradient_row(cell,mesh,sf);
                for (int c=0; c<3; ++c) {
                    dst(i,j,k,Center+c) = row.diagonal[c];
                    dst(i,j,k,Low+c) = row.neighbor[2*direction][c];
                    dst(i,j,k,High+c) = row.neighbor[2*direction+1][c];
                }
                dst(i,j,k,InverseVolume) = iv(i,j,k);
                dst(i,j,k,SchurDiagonal) = diag(i,j,k);
            });
        }

        MultiFab line_rows;
        if (redistribute) {
            line_rows.define(boxes,ranks,RowComponents,0);
            line_rows.ParallelCopy(cell_rows);
        }
        int const lower = domain.smallEnd(axis), upper = domain.bigEnd(axis);
        constexpr Real shift = 64*std::numeric_limits<Real>::epsilon();
        for (MFIter mfi(factor); mfi.isValid(); ++mfi) {
            auto const rows = redistribute ? line_rows.const_array(mfi) : cell_rows.const_array(mfi);
            auto const out = factor.array(mfi);
            auto starts = mfi.validbox();
            starts.setBig(axis,lower);
            ParallelFor(starts,[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                Index cell{i,j,k};
                Real previous_factor=0, first_entry=0, second_entry=0;
                Real previous_pivot=1, second_previous_pivot=1;
                for (int n=lower; n<=upper; ++n) {
                    cell[direction] = n;
                    Real const far = second_entry/second_previous_pivot;
                    Real const near = (first_entry-second_entry*previous_factor)/previous_pivot;
                    Real const diagonal_entry = (1+shift)*value(rows,cell,SchurDiagonal);
                    Real const pivot = diagonal_entry-near*near*previous_pivot-far*far*second_previous_pivot;
                    out(cell[0],cell[1],cell[2],InversePivot) =
                        pivot>0 ? 1/pivot : std::numeric_limits<Real>::infinity();
                    out(cell[0],cell[1],cell[2],FirstLower) = near;
                    out(cell[0],cell[1],cell[2],SecondLower) = far;
                    Real next_entry=0, next_second_entry=0;
                    if (n<upper) {
                        auto next = cell;
                        ++next[direction];
                        Real const inv_v = value(rows,cell,InverseVolume);
                        Real const next_inv_v = value(rows,next,InverseVolume);
                        for (int c=0; c<3; ++c) {
                            Real const high = value(rows,cell,High+c);
                            // The adjacent pair shares two velocity rows.
                            next_entry += high*value(rows,cell,Center+c)*inv_v +
                                          value(rows,next,Low+c)*value(rows,next,Center+c)*next_inv_v;
                            // The pair two cells apart shares this velocity row.
                            next_second_entry += high*value(rows,cell,Low+c)*inv_v;
                        }
                    }
                    previous_factor = near;
                    first_entry = next_entry;
                    second_entry = next_second_entry;
                    second_previous_pivot = previous_pivot;
                    previous_pivot = pivot;
                }
            });
        }
        Gpu::streamSynchronize();
    }

    void add_correction(MultiFab& destination, MultiFab const& source)
    {
        work.ParallelCopy(source);
        int const direction = axis;
        for (MFIter mfi(work); mfi.isValid(); ++mfi) {
            auto const x = work.array(mfi);
            auto const f = factor.const_array(mfi);
            auto starts = mfi.validbox();
            int const lower = starts.smallEnd(axis), upper = starts.bigEnd(axis);
            starts.setBig(axis,lower);
            ParallelFor(starts,[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                Index cell{i,j,k};
                Real previous=0, second_previous=0;
                for (int n=lower; n<=upper; ++n) {
                    cell[direction] = n;
                    Real& y = x(cell[0],cell[1],cell[2]);
                    y -= value(f,cell,FirstLower)*previous+value(f,cell,SecondLower)*second_previous;
                    second_previous = previous;
                    previous = y;
                }
                Real next=0, second_next=0, next_factor=0, second_next_factor=0, next_far=0;
                for (int n=upper; n>=lower; --n) {
                    cell[direction] = n;
                    Real& y = x(cell[0],cell[1],cell[2]);
                    y = y*value(f,cell,InversePivot)-next_factor*next-second_next_factor*second_next;
                    second_next = next;
                    next = y;
                    next_factor = value(f,cell,FirstLower);
                    second_next_factor = next_far;
                    next_far = value(f,cell,SecondLower);
                }
            });
        }
        destination.ParallelAdd(work);
    }
};

struct CompatiblePressureMG {
    GeneralPressureMG cycle;
    std::vector<std::unique_ptr<CompatiblePressureLine>> lines;
    Real ncells;
    bool line_setup_valid = true;

    CompatiblePressureMG(MultiFab const& weights, Geometry const& geometry,
                         MultiFab const& inverse_volume, MultiFab const& diagonal,
                         FaceFields const& area, Mesh mesh)
        : cycle(weights,geometry,std::array<bool,6>{},true),
          ncells(static_cast<Real>(geometry.Domain().numPts()))
    {
        setup_lines(weights,geometry,inverse_volume,diagonal,area,mesh);
    }

    void setup_lines(MultiFab const& weights, Geometry const& geometry,
                     MultiFab const& inverse_volume, MultiFab const& diagonal,
                     FaceFields const& area, Mesh mesh)
    {
        if (!cycle.ready() || geometry.isAllPeriodic()) return;

        ReduceOps<ReduceOpMax,ReduceOpMax,ReduceOpMax> reduce;
        ReduceData<Real,Real,Real> data(reduce);
        using Tuple = typename decltype(data)::Type;
        for (MFIter mfi(weights,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const w = weights.const_array(mfi);
            reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept -> Tuple {
                Real const x=w(i,j,k,0)+w(i,j,k,1);
                Real const y=w(i,j,k,2)+w(i,j,k,3);
                Real const z=w(i,j,k,4)+w(i,j,k,5);
                Real const total=x+y+z;
                return {x/total,y/total,z/total};
            });
        }
        auto const maximum = data.value();
        Real strength[]{amrex::get<0>(maximum),amrex::get<1>(maximum),amrex::get<2>(maximum)};
        ParallelDescriptor::ReduceRealMax(strength,3);
        for (int d=0; d<3; ++d) {
            if (!geometry.isPeriodic(d) && strength[d]>Real(0.8)) {
                auto line = std::make_unique<CompatiblePressureLine>(
                    d,geometry,inverse_volume,diagonal,area,mesh);
                if (!line->factor.is_finite(0,CompatiblePressureLine::FactorComponents,0)) {
                    line_setup_valid = false;
                    return;
                }
                lines.push_back(std::move(line));
            }
        }
    }

    bool ready() const { return cycle.ready() && line_setup_valid; }

    bool apply(MultiFab& destination, MultiFab const& source)
    {
        if (!cycle.apply(destination,source)) return false;
        // Each line adds the inverse of a positive principal block. Project
        // their sum back onto the same constant-free space as the V-cycle.
        for (auto& line : lines) line->add_correction(destination,source);
        if (!lines.empty()) destination.plus(-destination.sum(0)/ncells,0,1,0);
        return true;
    }
};

Real max_component_norm(MultiFab const& field)
{
    auto const norms = field.norm0(Vector<int>{0,1,2},0);
    return std::max({norms[0], norms[1], norms[2]});
}

bool aliases(MultiFab const& a, MultiFab const& b)
{
    if (a.boxArray()!=b.boxArray() || a.DistributionMap()!=b.DistributionMap()) return false;
    for (MFIter mfi(a); mfi.isValid(); ++mfi)
        for (int i=0; i<a.nComp(); ++i)
            for (int j=0; j<b.nComp(); ++j)
                if (a[mfi].dataPtr(i)==b[mfi].dataPtr(j)) return true;
    return false;
}

void validate(GeneralAdvanceState const& state, GeneralAdvanceGeometry const& grid,
              GeneralVelocityBoundaryData const& boundary, GeneralAdvanceOptions const& options)
{
    if (options.les.model != LESModel::None) {
        throw std::invalid_argument("LES requires face-authoritative momentum advance");
    }
    auto const& boxes = state.velocity.boxArray();
    auto const& dm = state.velocity.DistributionMap();
    auto const& domain = grid.geometry.Domain();
    auto const same_cells = [&](MultiFab const& f, int n) {
        return f.boxArray() == boxes && f.DistributionMap() == dm && f.nComp() == n;
    };
    if (!boxes.ixType().cellCentered() || !boxes.isDisjoint() || boxes.minimalBox() != domain ||
        boxes.numPts() != domain.numPts() || state.velocity.nComp() != 3 ||
        !same_cells(state.pressure,1) || !same_cells(grid.cell_volume,1))
        throw std::invalid_argument("compatible advance requires a complete matching cell layout");
    auto const ghosts = state.velocity.nGrowVect();
    if (ghosts.min()==0 && ghosts.max()>0)
        throw std::invalid_argument("compatible velocity halo widths must be zero or positive on every axis");
    int overlap = aliases(state.velocity,state.pressure) || aliases(state.velocity,grid.cell_volume) ||
                  aliases(state.pressure,grid.cell_volume);
    for (int d=0; d<3; ++d) {
        if (domain.length(d)<3)
            throw std::invalid_argument("compatible advance requires at least three cells per axis");
        auto const faces = convert(boxes,IntVect::TheDimensionVector(d));
        auto const compatible = [&](MultiFab const* f, int n) {
            return f && f->boxArray() == faces && f->DistributionMap() == dm && f->nComp() == n;
        };
        if (!compatible(grid.face_area[d],3) || !compatible(state.flux[d],1))
            throw std::invalid_argument("compatible advance requires matching face layouts");
        overlap |= aliases(*state.flux[d],*grid.face_area[d]) ||
                   (grid.face_coefficients[d] && aliases(*state.flux[d],*grid.face_coefficients[d]));
        if (grid.geometry.isPeriodic(d)) continue;
        for (int side=2*d; side<=2*d+1; ++side) {
            auto const type = boundary.type[side];
            if (boundary.velocity[side] ||
                (type != GeneralVelocityBoundary::SlipWall && type != GeneralVelocityBoundary::NoSlipWall))
                throw std::invalid_argument("compatible advance requires stationary slip or no-slip walls");
        }
        for (int t=0; t<3; ++t) {
            if ((t==d && ghosts[t]>domain.length(d)) ||
                (t!=d && ghosts[t]>grid.face_area[d]->nGrowVect()[t]))
                throw std::invalid_argument("compatible advance has incompatible velocity and metric halos");
        }
    }
    ParallelDescriptor::ReduceIntMax(overlap);
    if (overlap) throw std::invalid_argument("compatible advance destinations must have distinct storage");
    if (grid.vwis_face_metrics)
        throw std::invalid_argument("compatible advance requires conservative metric areas and volumes");
    if (!std::isfinite(options.divergence_tolerance) || options.divergence_tolerance<=0 ||
        options.pressure.max_iterations<=0 ||
        !std::isfinite(options.pressure.relative_tolerance) || options.pressure.relative_tolerance<0 ||
        !std::isfinite(options.pressure.absolute_tolerance) || options.pressure.absolute_tolerance<0 ||
        options.energy_constraint)
        throw std::invalid_argument("invalid compatible pressure or conservation controls");
    switch (options.pressure.preconditioner) {
    case GeneralPressurePreconditioner::Diagonal:
    case GeneralPressurePreconditioner::GeometricMG:
        break;
    case GeneralPressurePreconditioner::NormalLDLT:
#ifdef AVWIS_COMPATIBLE_LDLT
        if (ParallelDescriptor::NProcs()!=1 || domain.numPts()>100000)
            throw std::invalid_argument("compatible normal_ldlt requires one CPU rank and at most 100000 cells");
        break;
#else
        throw std::invalid_argument("compatible normal_ldlt requires a CPU build with Eigen3");
#endif
    default:
        throw std::invalid_argument("compatible pressure supports diagonal, normal_ldlt, or geometric_mg");
    }
}

class CompatibleStorage {
public:
    void bind(GeneralAdvanceState const& state, GeneralAdvanceGeometry const& grid);
    void make_flux(MultiFab& velocity);
    void divergence(MultiFab& velocity, MultiFab& result) const;
    void pressure_gradient(MultiFab& pressure);
    void schur(MultiFab& pressure, MultiFab& result);
    GeneralPressureSolveResult solve(Geometry const& geometry, GeneralAdvanceOptions const& options);
    void project(MultiFab& velocity, Geometry const& geometry, GeneralAdvanceOptions const& options,
                 GeneralAdvanceResult& result);
    void check_velocity(MultiFab& velocity, GeneralAdvanceResult& result);
    void publish_velocity(GeneralAdvanceState& state, GeneralAdvanceGeometry const& grid,
                          GeneralVelocityBoundaryData const& boundary);

    Mesh mesh{};
    Box domain;
    Array<MultiFab const*,3> source_areas{};
    MultiFab const* source_volume = nullptr;
    Periodicity periodicity;
    FaceFields area, endpoint_flux;
    MultiFab inverse_volume, diagonal;
    MultiFab next_velocity, previous_iterate, midpoint, gradient, stress;
    MultiFab pressure, impulse, rhs, residual, conditioned, direction, action, audit;
    Real total_volume = 0;
    Real ncells = 0;

    void prepare_diagonal();
    std::unique_ptr<CompatiblePressureMG> prepare_geometric_mg(Geometry const& geometry) const;

private:
    std::unique_ptr<CompatiblePressureMG> geometric_mg;
    void precondition(MultiFab& destination, MultiFab const& source,
                      GeneralPressurePreconditioner kind);
#ifdef AVWIS_COMPATIBLE_LDLT
    using Factor = Eigen::SimplicialLDLT<Eigen::SparseMatrix<Real>>;
    std::unique_ptr<Factor> factor;
    int cell_number(Index const& i) const;
    bool prepare_factor();
#endif
};

void CompatibleStorage::bind(GeneralAdvanceState const& state, GeneralAdvanceGeometry const& grid)
{
    auto const& ba = state.velocity.boxArray();
    auto const& dm = state.velocity.DistributionMap();
    auto const ghosts = state.velocity.nGrowVect();
    if (source_volume) {
        if (source_volume != &grid.cell_volume || source_areas != grid.face_area ||
            domain != grid.geometry.Domain() || !(periodicity == grid.geometry.periodicity()) ||
            next_velocity.boxArray() != ba || next_velocity.DistributionMap() != dm ||
            next_velocity.nGrowVect() != max(ghosts,IntVect(1)))
            throw std::invalid_argument("compatible workspace is bound to another grid or layout");
        return;
    }
    static_assert(AMREX_SPACEDIM==3, "compatible advance requires three dimensions");
    domain = grid.geometry.Domain();
    periodicity = grid.geometry.periodicity();
    ncells = static_cast<Real>(domain.numPts());
    IntVect const velocity_ghosts = max(ghosts,IntVect(1));
    next_velocity.define(ba,dm,3,velocity_ghosts);
    previous_iterate.define(ba,dm,3,0);
    midpoint.define(ba,dm,3,1);
    gradient.define(ba,dm,3,1);
    stress.define(ba,dm,9,1);
    pressure.define(ba,dm,1,1);
    impulse.define(ba,dm,1,1);
    rhs.define(ba,dm,1,0);
    residual.define(ba,dm,1,0);
    conditioned.define(ba,dm,1,0);
    direction.define(ba,dm,1,1);
    action.define(ba,dm,1,0);
    audit.define(ba,dm,AuditComponents,0);
    inverse_volume.define(ba,dm,1,1);
    diagonal.define(ba,dm,1,0);
    if (!grid.cell_volume.is_finite(0,1,0) || grid.cell_volume.min(0)<=0)
        throw std::invalid_argument("invalid compatible cell volume");
    total_volume = grid.cell_volume.sum(0);
    if (!std::isfinite(total_volume) || total_volume<=0)
        throw std::invalid_argument("invalid compatible total volume");
    MultiFab::Copy(inverse_volume,grid.cell_volume,0,0,1,0);
    inverse_volume.invert(1,0,1,0);
    inverse_volume.FillBoundary(periodicity);
    for (int d=0; d<3; ++d) {
        mesh.lo[d] = domain.smallEnd(d);
        mesh.hi[d] = domain.bigEnd(d);
        mesh.periodic[d] = grid.geometry.isPeriodic(d);
        // A dimensionless O(h) bias lifts the even-grid pressure checkerboard
        // while retaining a second-order face approximation on smooth maps.
        mesh.left_weight[d] = Real(0.5)+Real(0.25)/domain.length(d);
        auto const& sf = *grid.face_area[d];
        area[d].define(sf.boxArray(),dm,3,0);
        endpoint_flux[d].define(sf.boxArray(),dm,1,0);
        MultiFab::Copy(area[d],sf,0,0,3,0);
        area[d].OverrideSync(periodicity);
        if (!area[d].is_finite(0,3,0))
            throw std::invalid_argument("nonfinite compatible face area");
    }
    prepare_diagonal();
    source_areas = grid.face_area;
    source_volume = &grid.cell_volume;
}

void CompatibleStorage::prepare_diagonal()
{
    auto const geometry = mesh;
    for (MFIter mfi(diagonal,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const inv_v = inverse_volume.const_array(mfi);
        auto const sf = face_arrays(area,mfi);
        auto const diag = diagonal.array(mfi);
        auto const valid = audit.array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            Index const cell{i,j,k};
            auto const row = gradient_row(cell,geometry,sf);
            Real entry = dot(row.diagonal,row.diagonal)*value(inv_v,cell);
            Real area_sum = 0;
            Vector3 closure{};
            bool positive = true;
            for (int d=0; d<3; ++d) {
                Index low = cell, high = cell;
                --low[d];
                ++high[d];
                auto const lower = vector_at(sf[d],cell);
                auto const upper = vector_at(sf[d],high);
                Real const lower_norm2 = dot(lower,lower), upper_norm2 = dot(upper,upper);
                positive = positive && lower_norm2>0 && upper_norm2>0;
                area_sum += std::sqrt(lower_norm2)+std::sqrt(upper_norm2);
                for (int c=0; c<3; ++c) closure[c] += upper[c]-lower[c];
                Real const a = geometry.left_weight[d], b = 1-a;
                if (!geometry.wall(cell,d)) entry += a*a*lower_norm2*value(inv_v,low);
                if (!geometry.wall(high,d)) entry += b*b*upper_norm2*value(inv_v,high);
            }
            diag(i,j,k) = entry;
            Real const relative_closure = std::sqrt(dot(closure,closure))/area_sum;
            valid(i,j,k) = positive && relative_closure<=1e-12 ? 0 : 1;
        });
    }
    if (audit.norm0(0)!=0)
        throw std::invalid_argument("compatible face areas must be nonzero and satisfy physical closure");
    if (!diagonal.is_finite(0,1,0) || diagonal.min(0)<=0)
        throw std::invalid_argument("invalid compatible Schur diagonal");
}

void CompatibleStorage::make_flux(MultiFab& velocity)
{
    velocity.FillBoundary(periodicity);
    auto const geometry = mesh;
    for (int d=0; d<3; ++d) {
        for (MFIter mfi(endpoint_flux[d]); mfi.isValid(); ++mfi) {
            auto const u = velocity.const_array(mfi);
            auto const s = area[d].const_array(mfi);
            auto const f = endpoint_flux[d].array(mfi);
            ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                Index const face{i,j,k};
                if (geometry.wall(face,d)) {
                    f(i,j,k) = 0;
                } else {
                    Index left = face;
                    --left[d];
                    f(i,j,k) = dot(vector_at(s,face),
                        trace(vector_at(u,left),vector_at(u,face),geometry.left_weight[d]));
                }
            });
        }
        endpoint_flux[d].OverrideSync(periodicity);
    }
}

void CompatibleStorage::divergence(MultiFab& velocity, MultiFab& result) const
{
    velocity.FillBoundary(periodicity);
    auto const geometry = mesh;
    for (MFIter mfi(result,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const sf = face_arrays(area,mfi);
        auto const u = velocity.const_array(mfi);
        auto const out = result.array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            Index const cell{i,j,k};
            auto const center = vector_at(u,cell);
            Real net = 0;
            for (int d=0; d<3; ++d) {
                Index low = cell, high = cell;
                --low[d];
                ++high[d];
                Real const a = geometry.left_weight[d];
                Real const upper = geometry.wall(high,d) ? 0 :
                    dot(vector_at(sf[d],high),trace(center,vector_at(u,high),a));
                Real const lower = geometry.wall(cell,d) ? 0 :
                    dot(vector_at(sf[d],cell),trace(vector_at(u,low),center,a));
                net += upper-lower;
            }
            out(i,j,k) = net;
        });
    }
}

void CompatibleStorage::pressure_gradient(MultiFab& multiplier)
{
    multiplier.FillBoundary(periodicity);
    auto const geometry = mesh;
    for (MFIter mfi(gradient,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const sf = face_arrays(area,mfi);
        auto const p = multiplier.const_array(mfi);
        auto const out = gradient.array(mfi);
        auto const inv_v = inverse_volume.const_array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            Index const cell{i,j,k};
            auto const row = gradient_row(cell,geometry,sf);
            Real const pc = value(p,cell);
            Vector3 g{};
            for (int d=0; d<3; ++d) {
                Index low = cell, high = cell;
                --low[d];
                ++high[d];
                Real const dl = geometry.wall(cell,d) ? 0 : value(p,low)-pc;
                Real const dh = geometry.wall(high,d) ? 0 : value(p,high)-pc;
                for (int c=0; c<3; ++c)
                    g[c] += row.neighbor[2*d][c]*dl + row.neighbor[2*d+1][c]*dh;
            }
            for (int c=0; c<3; ++c) out(i,j,k,c) = g[c]*value(inv_v,cell);
        });
    }
}

void CompatibleStorage::schur(MultiFab& p, MultiFab& result)
{
    pressure_gradient(p);
    divergence(gradient,result);
}

std::unique_ptr<CompatiblePressureMG>
CompatibleStorage::prepare_geometric_mg(Geometry const& geometry) const
{
    MultiFab weights(inverse_volume.boxArray(),inverse_volume.DistributionMap(),6,0,
                     MFInfo().SetArena(The_Device_Arena()));
    auto const stencil = mesh;
    for (MFIter mfi(weights,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const inv_v = inverse_volume.const_array(mfi);
        auto const sf = face_arrays(area,mfi);
        auto const out = weights.array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            Index const cell{i,j,k};
            for (int d=0; d<3; ++d) {
                Real const a = stencil.left_weight[d], b = 1-a;
                for (int side=0; side<2; ++side) {
                    Index face = cell;
                    face[d] += side;
                    Real weight = 0;
                    if (!stencil.wall(face,d)) {
                        Index left = face;
                        --left[d];
                        auto const s = vector_at(sf[d],face);
                        // Keep the face diagonal of the trace mass matrix.
                        // Both adjacent cells evaluate it in the same orientation.
                        weight = dot(s,s)*(a*a*value(inv_v,left)+b*b*value(inv_v,face));
                    }
                    out(i,j,k,2*d+side) = weight;
                }
            }
        });
    }
    auto cycle = std::make_unique<CompatiblePressureMG>(
        weights,geometry,inverse_volume,diagonal,area,mesh);
    Gpu::streamSynchronize();
    return cycle;
}

#ifdef AVWIS_COMPATIBLE_LDLT
int CompatibleStorage::cell_number(Index const& i) const
{
    return (i[2]-mesh.lo[2])*domain.length(1)*domain.length(0) +
           (i[1]-mesh.lo[1])*domain.length(0) + (i[0]-mesh.lo[0]);
}

bool CompatibleStorage::prepare_factor()
{
    auto const n = static_cast<int>(ncells);
    Gpu::streamSynchronize();
    std::vector<Eigen::Triplet<Real>> entries;
    entries.reserve(static_cast<std::size_t>(25)*n);
    // Pin a single cell while factoring the symmetric Schur complement.
    // The iterate and residual are tested against the full, unpinned operator.
    entries.emplace_back(0,0,1);
    for (MFIter mfi(inverse_volume); mfi.isValid(); ++mfi) {
        auto const sf = face_arrays(area,mfi);
        auto const inv_v = inverse_volume.const_array(mfi);
        auto const box = mfi.validbox();
        for (int k=box.smallEnd(2); k<=box.bigEnd(2); ++k) {
            for (int j=box.smallEnd(1); j<=box.bigEnd(1); ++j) {
                for (int i=box.smallEnd(0); i<=box.bigEnd(0); ++i) {
                    Index const cell{i,j,k};
                    auto const row = gradient_row(cell,mesh,sf);
                    Array<int,7> position{cell_number(cell),-1,-1,-1,-1,-1,-1};
                    Array<Vector3,7> coefficient{row.diagonal};
                    for (int d=0; d<3; ++d) {
                        Index high = cell;
                        ++high[d];
                        if (!mesh.wall(cell,d)) {
                            Index low = cell;
                            low[d] = cell[d]==mesh.lo[d] ? mesh.hi[d] : cell[d]-1;
                            position[2*d+1] = cell_number(low);
                            coefficient[2*d+1] = row.neighbor[2*d];
                        }
                        if (!mesh.wall(high,d)) {
                            high[d] = high[d]>mesh.hi[d] ? mesh.lo[d] : high[d];
                            position[2*d+2] = cell_number(high);
                            coefficient[2*d+2] = row.neighbor[2*d+1];
                        }
                    }
                    for (int r=0; r<7; ++r) {
                        if (position[r]<=0) continue;
                        for (int c=0; c<7; ++c) {
                            if (position[c]<=0 || position[r]<position[c]) continue;
                            Real const entry = dot(coefficient[r],coefficient[c])*value(inv_v,cell);
                            if (entry!=0) entries.emplace_back(position[r],position[c],entry);
                        }
                    }
                }
            }
        }
    }
    Eigen::SparseMatrix<Real> matrix(n,n);
    matrix.setFromTriplets(entries.begin(),entries.end());
    auto candidate = std::make_unique<Factor>();
    candidate->compute(matrix);
    if (candidate->info()!=Eigen::Success || candidate->vectorD().minCoeff()<=0) return false;
    factor = std::move(candidate);
    return true;
}
#endif

void CompatibleStorage::precondition(MultiFab& destination, MultiFab const& source,
                                      GeneralPressurePreconditioner kind)
{
#ifdef AVWIS_COMPATIBLE_LDLT
    if (kind == GeneralPressurePreconditioner::NormalLDLT) {
        using Dense = Eigen::Matrix<Real,Eigen::Dynamic,1>;
        Dense b(static_cast<int>(ncells));
        Gpu::streamSynchronize();
        for (MFIter mfi(source); mfi.isValid(); ++mfi) {
            auto const a = source.const_array(mfi);
            auto const box = mfi.validbox();
            for (int k=box.smallEnd(2); k<=box.bigEnd(2); ++k)
                for (int j=box.smallEnd(1); j<=box.bigEnd(1); ++j)
                    for (int i=box.smallEnd(0); i<=box.bigEnd(0); ++i)
                        b[cell_number({i,j,k})] = a(i,j,k);
        }
        b[0] = 0;
        Dense const x = factor->solve(b);
        for (MFIter mfi(destination); mfi.isValid(); ++mfi) {
            auto const a = destination.array(mfi);
            auto const box = mfi.validbox();
            for (int k=box.smallEnd(2); k<=box.bigEnd(2); ++k)
                for (int j=box.smallEnd(1); j<=box.bigEnd(1); ++j)
                    for (int i=box.smallEnd(0); i<=box.bigEnd(0); ++i)
                        a(i,j,k) = x[cell_number({i,j,k})];
        }
    } else
#endif
    {
        amrex::ignore_unused(kind);
        MultiFab::Copy(destination,source,0,0,1,0);
        MultiFab::Divide(destination,diagonal,0,0,1,0);
    }
    destination.plus(-destination.sum(0)/ncells,0,1,0);
}

GeneralPressureSolveResult CompatibleStorage::solve(Geometry const& geometry,
                                                    GeneralAdvanceOptions const& options)
{
    GeneralPressureSolveResult result;
    auto const kind = options.pressure.preconditioner;
    bool const use_mg = kind == GeneralPressurePreconditioner::GeometricMG;
    if (use_mg && !options.reuse_pressure_preconditioner) geometric_mg.reset();
    Real const rhs_norm = rhs.norm2();
    Real const threshold = std::max(options.pressure.absolute_tolerance,
                                    options.pressure.relative_tolerance*rhs_norm);
    result.integrated_compatibility_defect = rhs.sum(0);
    if (!std::isfinite(rhs_norm) || !std::isfinite(result.integrated_compatibility_defect)) {
        result.status = PressureStatus::Breakdown;
        return result;
    }

    auto const true_residual = [&] {
        schur(impulse,action);
        MultiFab::Copy(residual,rhs,0,0,1,0);
        MultiFab::Subtract(residual,action,0,0,1,0);
    };
    auto const converged = [&] {
        result.residual_l2 = residual.norm2();
        if (!(result.residual_l2 <= threshold)) return false;
        MultiFab::Copy(conditioned,residual,0,0,1,0);
        MultiFab::Multiply(conditioned,inverse_volume,0,0,1,0);
        return conditioned.norm0() <= options.divergence_tolerance*Real(0.5);
    };
    true_residual();
    if (converged()) {
        result.status = PressureStatus::Converged;
        return result;
    }

#ifdef AVWIS_COMPATIBLE_LDLT
    if (kind == GeneralPressurePreconditioner::NormalLDLT) {
        if (!options.reuse_pressure_preconditioner) factor.reset();
        if (factor) {
            result.preconditioner_reuses = 1;
        } else {
            auto const start = std::chrono::steady_clock::now();
            if (!prepare_factor()) {
                result.status = PressureStatus::Breakdown;
                return result;
            }
            result.preconditioner_builds = 1;
            result.preconditioner_setup_seconds =
                std::chrono::duration<Real>(std::chrono::steady_clock::now()-start).count();
        }
    }
#endif

    std::unique_ptr<CompatiblePressureMG> transient_mg;
    auto& cycle = options.reuse_pressure_preconditioner ? geometric_mg : transient_mg;
    if (use_mg) {
        if (cycle) {
            result.preconditioner_reuses = 1;
        } else {
            auto const start = std::chrono::steady_clock::now();
            auto candidate = prepare_geometric_mg(geometry);
            if (!candidate->ready()) {
                result.status = PressureStatus::Breakdown;
                return result;
            }
            cycle = std::move(candidate);
            result.preconditioner_builds = 1;
            result.preconditioner_setup_seconds =
                std::chrono::duration<Real>(std::chrono::steady_clock::now()-start).count();
        }
    }

    Real rho_old = 0;
    bool restart = true;
    for (int iter=0; iter<options.pressure.max_iterations; ++iter) {
        // Integrated residuals are orthogonal to constants. Remove the sum
        // from the Krylov direction only and test the original residual.
        residual.plus(-residual.sum(0)/ncells,0,1,0);
        if (use_mg) {
            if (!cycle->apply(conditioned,residual)) {
                result.status = PressureStatus::Breakdown;
                break;
            }
        } else {
            precondition(conditioned,residual,kind);
        }
        Real const rho = MultiFab::Dot(residual,0,conditioned,0,1,0);
        if (!std::isfinite(rho) || rho<=0) {
            result.status = PressureStatus::Breakdown;
            break;
        }
        if (restart) {
            MultiFab::Copy(direction,conditioned,0,0,1,0);
        } else {
            direction.mult(rho/rho_old,0,1,0);
            MultiFab::Add(direction,conditioned,0,0,1,0);
        }
        schur(direction,action);
        Real const denominator = MultiFab::Dot(direction,0,action,0,1,0);
        if (!std::isfinite(denominator) || denominator<=0) {
            result.status = PressureStatus::Breakdown;
            break;
        }
        Real const alpha = rho/denominator;
        MultiFab::Saxpy(impulse,alpha,direction,0,0,1,0);
        MultiFab::Saxpy(residual,-alpha,action,0,0,1,0);
        result.iterations = iter+1;
        restart = false;
        if (converged() || result.iterations%100==0) {
            true_residual();
            if (converged()) {
                result.status = PressureStatus::Converged;
                return result;
            }
            restart = true;
        }
        rho_old = rho;
    }
    true_residual();
    if (converged()) result.status = PressureStatus::Converged;
    return result;
}

void CompatibleStorage::project(MultiFab& velocity, Geometry const& geometry,
                                GeneralAdvanceOptions const& options, GeneralAdvanceResult& result)
{
    divergence(velocity,rhs);
    auto pressure_solve = solve(geometry,options);
    ++result.pressure_solves;
    pressure_solve.iterations += result.pressure.iterations;
    result.pressure = pressure_solve;
    result.pressure_preconditioner_builds += result.pressure.preconditioner_builds;
    result.pressure_preconditioner_reuses += result.pressure.preconditioner_reuses;
    result.pressure_preconditioner_setup_seconds += result.pressure.preconditioner_setup_seconds;
    if (result.pressure.status != PressureStatus::Converged) {
        result.status = AdvanceStatus::PressureFailure;
        return;
    }
    pressure_gradient(impulse);
    MultiFab::Subtract(velocity,gradient,0,0,3,0);
}

void CompatibleStorage::check_velocity(MultiFab& velocity, GeneralAdvanceResult& result)
{
    make_flux(velocity);
    for (MFIter mfi(action,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const flux = face_arrays(endpoint_flux,mfi);
        auto const inv_v = inverse_volume.const_array(mfi);
        auto const out = action.array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            Real net = 0;
            Index const cell{i,j,k};
            for (int d=0; d<3; ++d) {
                Index high = cell;
                ++high[d];
                net += value(flux[d],high)-value(flux[d],cell);
            }
            out(i,j,k) = net*value(inv_v,cell);
        });
    }
    result.max_divergence = action.norm0();
    if (!action.is_finite(0,1,0)) result.max_divergence = std::numeric_limits<Real>::infinity();
}

void CompatibleStorage::publish_velocity(GeneralAdvanceState& state, GeneralAdvanceGeometry const& grid,
                                          GeneralVelocityBoundaryData const& boundary)
{
    auto const ghosts = state.velocity.nGrowVect();
    if (ghosts.max()>0)
        fill_general_velocity_boundary(next_velocity,grid.face_area,grid.geometry,boundary,
            {&endpoint_flux[0],&endpoint_flux[1],&endpoint_flux[2]});
    MultiFab::Copy(state.velocity,next_velocity,0,0,3,ghosts);
    for (int d=0; d<3; ++d) MultiFab::Copy(*state.flux[d],endpoint_flux[d],0,0,1,0);
}

GpuArray<bool,6> wall_slip(GeneralVelocityBoundaryData const& bc)
{
    GpuArray<bool,6> slip{};
    for (int n=0; n<6; ++n) slip[n] = bc.type[n] == GeneralVelocityBoundary::SlipWall;
    return slip;
}

void midpoint_stress(CompatibleStorage& work, Real viscosity, GpuArray<bool,6> const& slip)
{
    auto const mesh = work.mesh;
    for (MFIter mfi(work.stress,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const sf = face_arrays(work.area,mfi);
        auto const u = work.midpoint.const_array(mfi);
        auto const v = work.inverse_volume.const_array(mfi);
        auto const tau = work.stress.array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            Index const cell{i,j,k};
            auto const center = vector_at(u,cell);
            GpuArray<Real,9> g{};
            for (int d=0; d<3; ++d) {
                Real const a = mesh.left_weight[d];
                Index low = cell, high = cell;
                --low[d];
                ++high[d];
                auto const lower = vector_at(sf[d],cell);
                auto const upper = vector_at(sf[d],high);
                auto const u_lo = mesh.wall(cell,d) ? wall_trace(center,lower,slip[2*d]) :
                                  trace(vector_at(u,low),center,a);
                auto const u_hi = mesh.wall(high,d) ? wall_trace(center,upper,slip[2*d+1]) :
                                  trace(center,vector_at(u,high),a);
                for (int c=0; c<3; ++c)
                    for (int r=0; r<3; ++r) g[3*c+r] += u_hi[c]*upper[r]-u_lo[c]*lower[r];
            }
            for (int c=0; c<3; ++c)
                for (int r=0; r<3; ++r)
                    tau(i,j,k,3*c+r) = (g[3*c+r]+g[3*r+c])*(viscosity*value(v,cell));
        });
    }
    work.stress.FillBoundary(work.periodicity);
}

void momentum_predictor(CompatibleStorage& work, MultiFab const& old_velocity, Real dt,
                        Real viscosity, GpuArray<bool,6> const& slip)
{
    auto const mesh = work.mesh;
    bool const viscous = viscosity>0;
    for (MFIter mfi(work.next_velocity,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const sf = face_arrays(work.area,mfi);
        auto const mid = work.midpoint.const_array(mfi);
        auto const old = old_velocity.const_array(mfi);
        auto const tau = work.stress.const_array(mfi);
        auto const inv_v = work.inverse_volume.const_array(mfi);
        auto const u = work.next_velocity.array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            Index const cell{i,j,k};
            auto const center = vector_at(mid,cell);
            Vector3 force{};
            for (int d=0; d<3; ++d) {
                Real const a = mesh.left_weight[d];
                for (int side=0; side<2; ++side) {
                    Index neighbor = cell, face = cell;
                    int const sign = 2*side-1;
                    neighbor[d] += sign;
                    face[d] += side;
                    auto const s = vector_at(sf[d],face);
                    if (mesh.wall(face,d)) {
                        if (viscous) {
                            auto const t = wall_trace(stress_times_area(tau,cell,s),s,slip[2*d+side]);
                            for (int c=0; c<3; ++c) force[c] -= sign*t[c];
                        }
                        continue;
                    }
                    auto const other = vector_at(mid,neighbor);
                    auto const u_face = side ? trace(center,other,a) : trace(other,center,a);
                    Real const mass_flux = dot(s,u_face);
                    for (int c=0; c<3; ++c)
                        force[c] -= sign*mass_flux*Real(0.5)*(center[c]+other[c]);
                    if (viscous) {
                        // -G^T V tau gives the stress-difference contribution
                        // from this face to the velocity cell.
                        auto const current = stress_times_area(tau,cell,s);
                        auto const adjacent = stress_times_area(tau,neighbor,s);
                        Real const weight = side ? a : 1-a;
                        for (int c=0; c<3; ++c)
                            force[c] += sign*weight*(adjacent[c]-current[c]);
                    }
                }
            }
            for (int c=0; c<3; ++c)
                u(i,j,k,c) = value(old,cell,c) + dt*value(inv_v,cell)*force[c];
        });
    }
}

Real endpoint_mismatch(CompatibleStorage const& work, GeneralAdvanceState const& state,
                       Real& max_wall_flux)
{
    ReduceOps<ReduceOpMax,ReduceOpMax> reduce;
    ReduceData<Real,Real> data(reduce);
    using Tuple = decltype(data)::Type;
    auto const mesh = work.mesh;
    for (int d=0; d<3; ++d) {
        auto const& flux = *state.flux[d];
        if (!flux.is_finite(0,1,0)) return std::numeric_limits<Real>::infinity();
        for (MFIter mfi(flux,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const saved = flux.const_array(mfi);
            auto const authoritative = work.endpoint_flux[d].const_array(mfi);
            reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept -> Tuple {
                auto const f = saved(i,j,k);
                return {std::abs(f-authoritative(i,j,k)), mesh.wall({i,j,k},d) ? std::abs(f) : 0};
            });
        }
    }
    auto const local = data.value();
    Real values[2]{amrex::get<0>(local), amrex::get<1>(local)};
    ParallelDescriptor::ReduceRealMax(values,2);
    max_wall_flux = values[1];
    return values[0];
}

GeneralAdvanceResult check_state(CompatibleStorage& work, GeneralAdvanceState const& state,
                                 GeneralAdvanceOptions const& options, Real& mismatch)
{
    GeneralAdvanceResult result;
    result.status = AdvanceStatus::InvalidInitialState;
    result.pressure_time = state.pressure_time;
    if (!state.velocity.is_finite(0,3,0) || !state.pressure.is_finite(0,1,0)) return result;
    MultiFab::Copy(work.next_velocity,state.velocity,0,0,3,0);
    work.check_velocity(work.next_velocity,result);
    mismatch = endpoint_mismatch(work,state,result.max_boundary_flux_error);
    Real flux_scale = 0;
    for (auto const& face : work.endpoint_flux) flux_scale = std::max(flux_scale,face.norm0());
    if (result.max_divergence <= options.divergence_tolerance &&
        result.max_boundary_flux_error == 0 &&
        mismatch <= 64*std::numeric_limits<Real>::epsilon()*flux_scale) {
        result.converged = true;
        result.status = AdvanceStatus::Converged;
    }
    return result;
}

CompatibleAdvanceDiagnostics audit_step(CompatibleStorage& work, MultiFab const& old_velocity,
                                        GeneralAdvanceOptions const& options,
                                        GpuArray<bool,6> const& slip, GeneralAdvanceResult& result)
{
    auto const mesh = work.mesh;
    auto const viscosity = options.viscosity;
    auto const dt = options.dt;
    work.pressure.FillBoundary(work.periodicity);
    for (MFIter mfi(work.audit,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const sf = face_arrays(work.area,mfi);
        auto const old = old_velocity.const_array(mfi);
        auto const next = work.next_velocity.const_array(mfi);
        auto const u = work.midpoint.const_array(mfi);
        auto const p = work.pressure.const_array(mfi);
        auto const stress = work.stress.const_array(mfi);
        auto const v = work.source_volume->const_array(mfi);
        auto const out = work.audit.array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            Index const cell{i,j,k};
            auto const mid = vector_at(u,cell);
            auto const pc = value(p,cell);
            Real const volume = value(v,cell);
            Vector3 convective{}, pressure{}, viscous{}, walls{};
            Real energy_flux = 0, net_mass_flux = 0, dissipation = 0;
            for (int d=0; d<3; ++d) {
                Real const a = mesh.left_weight[d], b = 1-a;
                for (int side=0; side<2; ++side) {
                    Index face = cell;
                    face[d] += side;
                    auto const s = vector_at(sf[d],face);
                    int const sign = 2*side-1;
                    if (mesh.wall(face,d)) {
                        Vector3 t{};
                        if (viscosity>0) {
                            t = stress_times_area(stress,cell,s);
                            auto const q = wall_trace(t,s,slip[2*d+side]);
                            for (int c=0; c<3; ++c) t[c] -= q[c];
                        }
                        for (int c=0; c<3; ++c) {
                            pressure[c] -= sign*pc*s[c];
                            viscous[c] += sign*t[c];
                            walls[c] += sign*(t[c]-pc*s[c]);
                        }
                        continue;
                    }
                    Index left = face;
                    --left[d];
                    auto const u_l = vector_at(u,left), u_r = vector_at(u,face);
                    Real const p_l = value(p,left), p_r = value(p,face);
                    Real const f = dot(s,trace(u_l,u_r,a));
                    Real const p_face = b*p_l + a*p_r;
                    auto const pressure_energy = a*p_r*dot(s,u_l) + b*p_l*dot(s,u_r);
                    energy_flux += sign*(f*Real(0.5)*dot(u_l,u_r)+pressure_energy);
                    net_mass_flux += sign*f;
                    for (int c=0; c<3; ++c) {
                        convective[c] -= sign*f*Real(0.5)*(u_l[c]+u_r[c]);
                        pressure[c] -= sign*p_face*s[c];
                    }
                    if (viscosity>0) {
                        auto const t_l = stress_times_area(stress,left,s);
                        auto const t_r = stress_times_area(stress,face,s);
                        for (int c=0; c<3; ++c) viscous[c] += sign*(b*t_l[c]+a*t_r[c]);
                        energy_flux -= sign*(b*dot(u_r,t_l)+a*dot(u_l,t_r));
                    }
                }
            }
            if (viscosity>0) {
                for (int n=0; n<9; ++n) {
                    Real const tau = value(stress,cell,n);
                    dissipation += (tau/viscosity)*tau;
                }
                dissipation *= Real(0.5)*volume;
            }
            Vector3 rate{};
            for (int c=0; c<3; ++c) {
                rate[c] = (value(next,cell,c)-value(old,cell,c))*(volume/dt);
                out(i,j,k,MomentumResidual+c) =
                    (rate[c]-convective[c]-pressure[c]-viscous[c])/volume;
                out(i,j,k,MomentumRate+c) = rate[c];
                out(i,j,k,WallForce+c) = walls[c];
            }
            Real const kinetic = dot(mid,rate);
            out(i,j,k,KineticResidual) = (kinetic+energy_flux+dissipation)/volume;
            out(i,j,k,KineticRate) = kinetic;
            out(i,j,k,Dissipation) = dissipation;
            out(i,j,k,ConvectivePower) = dot(mid,convective);
            out(i,j,k,PressurePower) = dot(mid,pressure);
            out(i,j,k,ViscousPower) = dot(mid,viscous);
            out(i,j,k,MidpointDivergence) = net_mass_flux/volume;
        });
    }
    CompatibleAdvanceDiagnostics diagnostics;
    if (!work.audit.is_finite(0,AuditComponents,0)) {
        diagnostics.max_momentum_residual = std::numeric_limits<Real>::infinity();
        diagnostics.max_kinetic_residual = diagnostics.max_momentum_residual;
        return diagnostics;
    }
    auto const residuals = work.audit.norm0(Vector<int>{0,1,2,3,MidpointDivergence});
    diagnostics.max_momentum_residual = std::max({residuals[0],residuals[1],residuals[2]});
    diagnostics.max_kinetic_residual = residuals[3];
    result.max_divergence = std::max(result.max_divergence,residuals[4]);
    Array<Real,ViscousPower-MomentumRate+1> sums{};
    for (int c=MomentumRate; c<=ViscousPower; ++c)
        sums[c-MomentumRate] = work.audit.sum(c,true);
    ParallelDescriptor::ReduceRealSum(sums.data(),static_cast<int>(sums.size()));
    diagnostics.kinetic_energy_rate = sums[KineticRate-MomentumRate];
    diagnostics.viscous_dissipation = sums[Dissipation-MomentumRate];
    for (int c=0; c<3; ++c) {
        diagnostics.momentum_rate[c] = sums[c];
        diagnostics.wall_force[c] = sums[WallForce+c-MomentumRate];
    }
    auto& energy = result.energy;
    energy.kinetic_energy_rate = diagnostics.kinetic_energy_rate;
    energy.viscous_dissipation = diagnostics.viscous_dissipation;
    energy.convective_power = sums[ConvectivePower-MomentumRate];
    energy.pressure_power = sums[PressurePower-MomentumRate];
    energy.viscous_power = sums[ViscousPower-MomentumRate];
    energy.budget_residual = energy.kinetic_energy_rate-energy.convective_power-
                             energy.pressure_power-energy.viscous_power;
    return diagnostics;
}
} // namespace

struct CompatibleAdvanceWorkspace::Impl : CompatibleStorage {};

CompatibleAdvanceWorkspace::CompatibleAdvanceWorkspace() : impl_(std::make_unique<Impl>()) {}
CompatibleAdvanceWorkspace::~CompatibleAdvanceWorkspace() = default;

GeneralAdvanceResult project_compatible_flow(
    GeneralAdvanceState& state, GeneralAdvanceGeometry const& grid,
    GeneralVelocityBoundaryData const& boundary, GeneralAdvanceOptions const& options,
    CompatibleAdvanceWorkspace& workspace)
{
    validate(state,grid,boundary,options);
    auto& work = *workspace.impl_;
    work.bind(state,grid);
    GeneralAdvanceResult result;
    result.pressure_time = state.pressure_time;
    if (!state.velocity.is_finite(0,3,0)) {
        result.status = AdvanceStatus::InvalidInitialState;
        return result;
    }
    MultiFab::Copy(work.next_velocity,state.velocity,0,0,3,0);
    work.impulse.setVal(0,0,1,0);
    work.project(work.next_velocity,grid.geometry,options,result);
    if (result.status == AdvanceStatus::PressureFailure) return result;
    work.check_velocity(work.next_velocity,result);
    if (result.max_divergence > options.divergence_tolerance) {
        result.status = AdvanceStatus::PressureFailure;
        return result;
    }
    work.publish_velocity(state,grid,boundary);
    result.converged = true;
    result.status = AdvanceStatus::Converged;
    return result;
}

GeneralAdvanceResult check_compatible_flow(
    GeneralAdvanceState const& state, GeneralAdvanceGeometry const& grid,
    GeneralVelocityBoundaryData const& boundary, GeneralAdvanceOptions const& options,
    CompatibleAdvanceWorkspace& workspace)
{
    validate(state,grid,boundary,options);
    auto& work = *workspace.impl_;
    work.bind(state,grid);
    Real mismatch = 0;
    return check_state(work,state,options,mismatch);
}

GeneralAdvanceResult advance_compatible_flow(
    GeneralAdvanceState& state, GeneralAdvanceGeometry const& grid,
    GeneralVelocityBoundaryData const& boundary, GeneralAdvanceOptions const& options,
    CompatibleAdvanceWorkspace& workspace, CompatibleAdvanceDiagnostics* diagnostics)
{
    validate(state,grid,boundary,options);
    auto const nonnegative = [](Real x) { return std::isfinite(x) && x>=0; };
    Real const next_time = state.time+options.dt;
    if (!std::isfinite(options.dt) || options.dt<=0 || !nonnegative(options.viscosity) ||
        options.max_iterations<0 ||
        options.max_iterations>std::numeric_limits<int>::max()/options.pressure.max_iterations ||
        !nonnegative(options.absolute_tolerance) ||
        !nonnegative(options.relative_tolerance) || options.relative_tolerance>=1 ||
        !nonnegative(state.time) || !nonnegative(state.pressure_time) ||
        !std::isfinite(next_time) || next_time<=state.time ||
        state.step<0 || state.step==std::numeric_limits<int>::max())
        throw std::invalid_argument("invalid compatible midpoint options or time metadata");

    auto& work = *workspace.impl_;
    work.bind(state,grid);
    Real flux_mismatch = 0;
    auto result = check_state(work,state,options,flux_mismatch);
    result.pressure_time = state.time+Real(0.5)*options.dt;
    if (!result.converged) return result;
    result.converged = false;
    result.status = AdvanceStatus::IterationLimit;
    auto const slip = wall_slip(boundary);
    auto const form_midpoint = [&] {
        MultiFab::LinComb(work.midpoint,.5,state.velocity,0,.5,work.next_velocity,0,0,3,0);
        work.midpoint.FillBoundary(work.periodicity);
        if (options.viscosity>0) midpoint_stress(work,options.viscosity,slip);
    };
    work.impulse.setVal(0,0,1,0);
    Real const old_scale = max_component_norm(state.velocity);
    for (int iter=0; iter<options.max_iterations; ++iter) {
        result.iterations = iter+1;
        MultiFab::Copy(work.previous_iterate,work.next_velocity,0,0,3,0);
        form_midpoint();
        momentum_predictor(work,state.velocity,options.dt,options.viscosity,slip);
        work.project(work.next_velocity,grid.geometry,options,result);
        if (result.status == AdvanceStatus::PressureFailure) return result;
        MultiFab::Subtract(work.previous_iterate,work.next_velocity,0,0,3,0);
        result.fixed_point_error = max_component_norm(work.previous_iterate);
        Real const scale = std::max(old_scale,max_component_norm(work.next_velocity));
        Real const tolerance = options.absolute_tolerance+options.relative_tolerance*scale;
        if (!(result.fixed_point_error<=tolerance) || !work.next_velocity.is_finite(0,3,0)) continue;

        work.check_velocity(work.next_velocity,result);
        if (result.max_divergence > options.divergence_tolerance) continue;
        MultiFab::Copy(work.pressure,work.impulse,0,0,1,0);
        work.pressure.mult(-1/options.dt,0,1,0);
        Real const pressure_mean = MultiFab::Dot(work.pressure,0,grid.cell_volume,0,1,0)/work.total_volume;
        work.pressure.plus(-pressure_mean,0,1,0);
        form_midpoint();
        auto budget = audit_step(work,state.velocity,options,slip,result);
        result.momentum_defect = budget.max_momentum_residual;
        Real const pscale = work.pressure.norm0();
        Real const kinetic_tolerance = 3*scale*tolerance/options.dt +
            (pscale+Real(1.5)*scale*scale)*result.max_divergence;
        constexpr Real roundoff = 128*std::numeric_limits<Real>::epsilon();
        if (!(result.momentum_defect*options.dt <= tolerance+roundoff*scale) ||
            !(budget.max_kinetic_residual <= kinetic_tolerance+roundoff*
              (pscale+scale*scale)*std::max(Real(1),scale)/options.dt) ||
            result.max_divergence > options.divergence_tolerance)
            continue;

        work.publish_velocity(state,grid,boundary);
        MultiFab::Copy(state.pressure,work.pressure,0,0,1,0);
        state.time = next_time;
        ++state.step;
        state.pressure_time = result.pressure_time;
        budget.max_flux_mismatch = flux_mismatch;
        if (diagnostics) *diagnostics = budget;
        result.status = AdvanceStatus::Converged;
        result.converged = true;
        return result;
    }
    return result;
}
