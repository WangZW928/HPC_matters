#include "AVWiSGeneralMomentum.H"
#include "AVWiSMetricData.H"

#include <AMReX_Gpu.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
using namespace amrex;
using PhysicalVector = GpuArray<Real,3>;
using Index = GpuArray<int,3>;
using Field = Array4<Real const>;
using Fields = GpuArray<Field,3>;

struct Grid {
    Index lo, hi, periodic;
    PhysicalVector h;
    GpuArray<GeneralVelocityBoundary,6> type;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Index shift(Index index, int d, int delta)
{
    index[d] += delta;
    return index;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real value(Field const& f, Index const& i, int c = 0)
{
    return f(i[0], i[1], i[2], c);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
PhysicalVector load(Field const& f, Index const& i)
{
    return {value(f,i,0),value(f,i,1),value(f,i,2)};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
PhysicalVector cross(PhysicalVector const& a, PhysicalVector const& b)
{
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real dot(PhysicalVector const& a, PhysicalVector const& b)
{
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
PhysicalVector cell_area(Field const& area, Index const& i, int d)
{
    auto const high = shift(i,d,1);
    return {0.5*(value(area,i,0)+value(area,high,0)),
            0.5*(value(area,i,1)+value(area,high,1)),
            0.5*(value(area,i,2)+value(area,high,2))};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int exterior_side(Grid const& grid, Index const& face, int d)
{
    if (grid.periodic[d]) return -1;
    if (face[d] == grid.lo[d]) return 2*d;
    return face[d] == grid.hi[d]+1 ? 2*d+1 : -1;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
PhysicalVector center_derivative(Field const& u, Index const& i, int d, Grid const& grid)
{
    auto const lo = load(u,shift(i,d,-1)), hi = load(u,shift(i,d,1));
    PhysicalVector result{};
    for (int c = 0; c < 3; ++c) result[c] = (hi[c]-lo[c])/(2*grid.h[d]);
    return result;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
PhysicalVector traction(Field const& u, Fields const& area, Field const& q, Field const& volume,
                Grid const& grid, Index const& right, int d, int side, Field const& vwis_metric)
{
    auto const left = shift(right,d,-1);
    auto const face_area = load(area[d],right);
    auto const coeff = load(q,right);
    const Real area_squared = dot(face_area,face_area);
    auto const left_u = load(u,left), right_u = load(u,right);
    const bool low = side >= 0 && side%2 == 0;
    const bool high = side >= 0 && side%2 == 1;
    // Use the interior dual metric at a physical boundary, never metric ghosts
    // extrapolated outside the physical mesh.
    auto const metric_left = low ? right : left;
    auto const metric_right = high ? left : right;
    const Real dual_volume = 0.5*(value(volume,metric_left)+value(volume,metric_right));

    PhysicalVector result{};
    constexpr int area_component = VWiSFaceMetrics::area_component;
    const PhysicalVector vwis_area = vwis_metric ? PhysicalVector{
        value(vwis_metric,right,area_component),value(vwis_metric,right,area_component+1),
        value(vwis_metric,right,area_component+2)} : face_area;
    for (int m = 0; m < 3; ++m) {
        PhysicalVector derivative{};
        PhysicalVector cofactor{};
        if (m == d) {
            cofactor = face_area;
            for (int c = 0; c < 3; ++c) derivative[c] = (right_u[c]-left_u[c])/grid.h[d];
            // Fit the prescribed midpoint and two interior centers in the
            // logical normal direction. This gives a second-order wall slope.
            if (!vwis_metric && side >= 0 && grid.hi[d] > grid.lo[d] &&
                (grid.type[side] == GeneralVelocityBoundary::NoSlipWall ||
                 grid.type[side] == GeneralVelocityBoundary::Inlet)) {
                auto const inner = low ? right_u : left_u;
                auto const next = load(u,shift(low ? right : left,d,low ? 1 : -1));
                for (int c = 0; c < 3; ++c) {
                    const Real boundary_value = 0.5*(left_u[c]+right_u[c]);
                    derivative[c] = (low ? 1 : -1) *
                        (9*inner[c]-next[c]-8*boundary_value)/(3*grid.h[d]);
                }
            }
        } else {
            const auto left_derivative = center_derivative(u,left,m,grid);
            const auto right_derivative = center_derivative(u,right,m,grid);
            const auto left_area = cell_area(area[m],metric_left,m);
            const auto right_area = cell_area(area[m],metric_right,m);
            for (int c = 0; c < 3; ++c) {
                derivative[c] = 0.5*(left_derivative[c]+right_derivative[c]);
                cofactor[c] = 0.5*(left_area[c]+right_area[c]);
            }
        }
        if (vwis_metric) {
            const PhysicalVector gradient{value(vwis_metric,right,3*m),value(vwis_metric,right,3*m+1),
                                          value(vwis_metric,right,3*m+2)};
            const Real normal_gradient = dot(vwis_area,gradient);
            const Real normal_derivative = dot(vwis_area,derivative);
            for (int c = 0; c < 3; ++c) {
                result[c] += normal_gradient*derivative[c]+gradient[c]*normal_derivative;
            }
            continue;
        }
        // Retain the cofactor's tangential gradient and the face metric's
        // normal contraction. Both coincide for a uniform affine grid.
        const Real scale = grid.h[m]/dual_volume;
        const Real correction = (coeff[m]-scale*dot(face_area,cofactor))/area_squared;
        for (int c = 0; c < 3; ++c) {
            const Real physical_gradient = scale*cofactor[c]+correction*face_area[c];
            result[c] += coeff[m]*derivative[c] + physical_gradient*dot(face_area,derivative);
        }
    }
    if (side >= 0 && grid.type[side] == GeneralVelocityBoundary::SlipWall) {
        const Real normal_stress = dot(face_area,result)/area_squared;
        for (int c = 0; c < 3; ++c) result[c] = normal_stress*face_area[c];
    }
    return result;
}

void bind_workspace(GeneralMomentumWorkspace& work, MultiFab const& cells)
{
    auto const& boxes = cells.boxArray();
    auto const& dm = cells.DistributionMap();
    if (work.acceleration.isDefined() && work.acceleration.boxArray() == boxes &&
        work.acceleration.DistributionMap() == dm) return;
    work.acceleration = MultiFab(boxes,dm,3,1);
    for (int d = 0; d < 3; ++d) {
        work.momentum_flux[d] = MultiFab(convert(boxes,IntVect::TheDimensionVector(d)),dm,3,0);
    }
}
template<bool ApplyLES, bool RecordLES>
void compute_face_fluxes(
    Grid const& grid, Periodicity const& period,
    Array<MultiFab const*,3> const& flux, Array<MultiFab const*,3> const& face_area,
    Array<MultiFab const*,3> const& face_coefficients, MultiFab const& cell_volume,
    MultiFab const& velocity, Array<MultiFab*,3> const& target_flux,
    GeneralMomentumWorkspace& work, VWiSFaceMetrics const* vwis_face_metrics,
    Real viscosity, LESWorkspace* les, MultiFab const* eddy_viscosity = nullptr)
{
    const bool vwis_stencil = vwis_face_metrics != nullptr;
    const bool zero_wall_traction = ApplyLES && les->options.wall_treatment == LESWallTreatment::MixingLength;
    for (int d = 0; d < 3; ++d) {
        for (MFIter mfi(work.momentum_flux[d]); mfi.isValid(); ++mfi) {
            const auto result = work.momentum_flux[d].array(mfi);
            const auto u = velocity.const_array(mfi), volume = cell_volume.const_array(mfi);
            const auto f = flux[d]->const_array(mfi), q = face_coefficients[d]->const_array(mfi);
            const auto target = target_flux[d]->const_array(mfi);
            const auto vwis_metric = vwis_stencil ? vwis_face_metrics->traction[d].const_array(mfi) : Field{};
            Field eddy{};
            Array4<Real> sgs_flux{};
            if constexpr (ApplyLES) eddy = eddy_viscosity->const_array(mfi);
            if constexpr (RecordLES) sgs_flux = les->diagnostics.traction[d].array(mfi);
            Fields area{};
            for (int m = 0; m < 3; ++m) area[m] = face_area[m]->const_array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                Index const right{i,j,k};
                auto const left = shift(right,d,-1);
                auto const left_u = load(u,left), right_u = load(u,right);
                const int side = exterior_side(grid,right,d);
                const bool prescribed = side >= 0 && grid.type[side] != GeneralVelocityBoundary::Outflow;
                const Real flow = prescribed ? value(target,right) : value(f,right);
                const bool omit_wall_sgs = zero_wall_traction && side >= 0 &&
                    grid.type[side] == GeneralVelocityBoundary::NoSlipWall;
                Real nut = 0;
                if (ApplyLES && !omit_wall_sgs) {
                    // The boundary face uses the adjacent interior cell.
                    if (side < 0) nut = 0.5*value(eddy,left)+0.5*value(eddy,right);
                    else nut = value(eddy,side%2 == 0 ? right : left);
                }
                PhysicalVector stress{};
                if (viscosity > 0 || nut > 0) stress = traction(u,area,q,volume,grid,right,d,side,vwis_metric);
                for (int c = 0; c < 3; ++c) {
                    result(i,j,k,c) = -0.5*flow*(left_u[c]+right_u[c])+viscosity*stress[c];
                    if (ApplyLES) {
                        const Real turbulent = omit_wall_sgs ? 0 : nut*stress[c];
                        result(i,j,k,c) += turbulent;
                        if (RecordLES) sgs_flux(i,j,k,c) = turbulent;
                    }
                }
            });
        }
        work.momentum_flux[d].OverrideSync(period);
        if constexpr (RecordLES) les->diagnostics.traction[d].OverrideSync(period);
    }
}
}

void reconstruct_general_cell_velocity(
    amrex::Array<amrex::MultiFab const*,3> const& flux,
    amrex::Array<amrex::MultiFab const*,3> const& face_area,
    amrex::MultiFab& velocity)
{
    using namespace amrex;
    constexpr Real invalid = std::numeric_limits<Real>::quiet_NaN();
    for (MFIter mfi(velocity); mfi.isValid(); ++mfi) {
        const auto u = velocity.array(mfi);
        Fields area{}, face{};
        for (int d = 0; d < 3; ++d) {
            area[d] = face_area[d]->const_array(mfi);
            face[d] = flux[d]->const_array(mfi);
        }
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Index const index{i,j,k};
            const auto a = cell_area(area[0],index,0);
            const auto b = cell_area(area[1],index,1);
            const auto c = cell_area(area[2],index,2);
            const auto ab = cross(a,b), bc = cross(b,c), ca = cross(c,a);
            const Real determinant = dot(a,bc);
            const Real scale = std::sqrt(dot(a,a)*dot(b,b)*dot(c,c));
            const bool usable = determinant > 64*std::numeric_limits<Real>::epsilon()*scale;
            PhysicalVector mean{};
            for (int d = 0; d < 3; ++d)
                mean[d] = 0.5*(value(face[d],index)+value(face[d],shift(index,d,1)));
            for (int n = 0; n < 3; ++n) {
                u(i,j,k,n) = usable ?
                    (mean[0]*bc[n]+mean[1]*ca[n]+mean[2]*ab[n])/determinant : invalid;
            }
        });
    }
    if (!velocity.is_finite(0,3,0))
        throw std::runtime_error("general momentum face reconstruction is nonfinite or singular");
}

amrex::Real general_viscous_dissipation(
    amrex::MultiFab const& midpoint, amrex::MultiFab const& volume,
    amrex::Array<amrex::MultiFab const*,3> const& face_area, amrex::Real viscosity)
{
    using namespace amrex;
    if (viscosity == 0) return 0;

    ReduceOps<ReduceOpSum> reduce;
    ReduceData<Real> data(reduce);
    using Tuple = decltype(data)::Type;
    for (MFIter mfi(midpoint,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const u = midpoint.const_array(mfi);
        auto const v = volume.const_array(mfi);
        Fields area{};
        for (int d = 0; d < 3; ++d) area[d] = face_area[d]->const_array(mfi);
        reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
            Index const index{i,j,k};
            auto const center = load(u,index);
            Real gradient[3][3]{};
            // Green--Gauss gradient of the face-centered velocity. Subtract
            // the constant center value using metric area closure.
            for (int d = 0; d < 3; ++d) {
                auto const high = shift(index,d,1);
                auto const s_hi = load(area[d],high), s_lo = load(area[d],index);
                auto const u_hi = load(u,high), u_lo = load(u,shift(index,d,-1));
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        gradient[a][b] += (u_hi[a]-center[a])*s_hi[b]-(u_lo[a]-center[a])*s_lo[b];
                    }
                }
            }
            Real squared_strain = 0;
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    Real const strain = 0.25*(gradient[a][b]+gradient[b][a])/v(i,j,k);
                    squared_strain += strain*strain;
                }
            }
            return {2*viscosity*v(i,j,k)*squared_strain};
        });
    }
    Real dissipation = amrex::get<0>(data.value());
    ParallelDescriptor::ReduceRealSum(dissipation);
    return dissipation;
}

void compute_general_momentum(
    amrex::Array<amrex::MultiFab const*,3> const& flux,
    amrex::Array<amrex::MultiFab const*,3> const& face_area,
    amrex::Array<amrex::MultiFab const*,3> const& face_coefficients,
    amrex::MultiFab const& cell_volume, amrex::Geometry const& geometry,
    GeneralVelocityBoundaryData const& boundary, amrex::Real viscosity,
    amrex::MultiFab& velocity, amrex::Array<amrex::MultiFab*,3> const& target_flux,
    amrex::Array<amrex::MultiFab*,3> const& rate, GeneralMomentumWorkspace* workspace,
    VWiSFaceMetrics const* vwis_face_metrics,
    VWiSMomentumBoundaryData const* vwis_boundary, LESWorkspace* les,
    bool evaluate_les_at_old_state)
{
    using namespace amrex;
    auto const& cells = velocity.boxArray();
    auto const& dm = velocity.DistributionMap();
    auto const& domain = geometry.Domain();
    if (!std::isfinite(viscosity) || viscosity < 0 || velocity.nComp() != 3 ||
        velocity.nGrowVect().min() < 2 || cell_volume.nComp() != 1 ||
        cell_volume.nGrowVect().min() < 1 || cell_volume.boxArray() != cells ||
        cell_volume.DistributionMap() != dm || !cells.ixType().cellCentered() ||
        !cells.isDisjoint() || cells.minimalBox() != domain || cells.numPts() != domain.numPts()) {
        throw std::invalid_argument("invalid general momentum cell fields or viscosity");
    }
    const auto spacing = geometry.CellSizeArray();
    Grid grid{};
    grid.h = {spacing[0],spacing[1],spacing[2]};
    for (int d = 0; d < 3; ++d) {
        grid.lo[d] = domain.smallEnd(d);
        grid.hi[d] = domain.bigEnd(d);
        grid.periodic[d] = geometry.isPeriodic(d);
        grid.type[2*d] = boundary.type[2*d];
        grid.type[2*d+1] = boundary.type[2*d+1];
        auto const faces = convert(cells,IntVect::TheDimensionVector(d));
        auto const matches = [&](MultiFab const* f, int ncomp) {
            return f && f->boxArray() == faces && f->DistributionMap() == dm && f->nComp() == ncomp;
        };
        if (!matches(flux[d],1) || !matches(face_area[d],3) ||
            face_area[d]->nGrowVect().min() < 1 || !matches(face_coefficients[d],3) ||
            !matches(target_flux[d],1) || !matches(rate[d],1) ||
            flux[d] == rate[d] || flux[d] == target_flux[d] || rate[d] == target_flux[d]) {
            throw std::invalid_argument("invalid general momentum face fields");
        }
        if (vwis_face_metrics && !matches(&vwis_face_metrics->traction[d],VWiSFaceMetrics::traction_components)) {
            throw std::invalid_argument("VWiS traction requires matching momentum face layouts");
        }
    }

    const bool vwis_stencil = vwis_face_metrics != nullptr;
    const bool use_les = les && les->options.model != LESModel::None;
    if ((evaluate_les_at_old_state && !use_les) ||
        (use_les && les->frozen == evaluate_les_at_old_state)) {
        throw std::invalid_argument("LES momentum requires one old-state evaluation before trials");
    }
    const bool implicit_les = use_les && les->options.time_treatment == LESTimeTreatment::Implicit;
    auto const* eddy = use_les ? &les->diagnostics.eddy_viscosity : nullptr;
    if (use_les && !evaluate_les_at_old_state) {
        auto const& reference = eddy->isDefined() ? *eddy : les->trial.eddy_viscosity;
        if (reference.boxArray() != cells || reference.DistributionMap() != dm) {
            throw std::invalid_argument("LES trials require the old-state layout");
        }
    }
    GeneralMomentumWorkspace local_work;
    auto& work = workspace ? *workspace : local_work;
    bind_workspace(work,velocity);
    auto const& period = geometry.periodicity();
    constexpr Real invalid = std::numeric_limits<Real>::quiet_NaN();
    reconstruct_general_cell_velocity(flux,face_area,velocity);
    fill_general_velocity_boundary(velocity,face_area,geometry,boundary,target_flux,vwis_boundary);

    auto const* jacobian = vwis_stencil ? &vwis_face_metrics->cell_jacobian_volume : nullptr;
    if (evaluate_les_at_old_state) {
        if (les->options.wall_treatment == LESWallTreatment::MixingLength) {
            bool has_no_slip_wall = false;
            for (int d = 0; d < 3; ++d) {
                has_no_slip_wall |= !geometry.isPeriodic(d) &&
                    (boundary.type[2*d] == GeneralVelocityBoundary::NoSlipWall ||
                     boundary.type[2*d+1] == GeneralVelocityBoundary::NoSlipWall);
            }
            if (!has_no_slip_wall) throw std::invalid_argument("LES mixing length requires a physical no-slip wall");
        }
        if (les->native_type4_outlet && boundary.type[5] != GeneralVelocityBoundary::Outflow) {
            throw std::invalid_argument("LES type-4 averaging requires a high K outflow");
        }
        freeze_les_model(velocity,face_area,cell_volume,geometry,jacobian,*les);
        for (int d = 0; d < 3; ++d) {
            les->diagnostics.traction[d].define(work.momentum_flux[d].boxArray(),dm,3,0);
        }
    } else if (implicit_les) {
        update_les_trial(velocity,face_area,cell_volume,geometry,jacobian,*les);
        eddy = &les->trial.eddy_viscosity;
    }

    if (!use_les) {
        compute_face_fluxes<false,false>(grid,period,flux,face_area,face_coefficients,cell_volume,
            velocity,target_flux,work,vwis_face_metrics,viscosity,nullptr);
    } else if (evaluate_les_at_old_state) {
        compute_face_fluxes<true,true>(grid,period,flux,face_area,face_coefficients,cell_volume,
            velocity,target_flux,work,vwis_face_metrics,viscosity,les,eddy);
        measure_les_work(velocity,geometry,boundary,*les);
    } else {
        compute_face_fluxes<true,false>(grid,period,flux,face_area,face_coefficients,cell_volume,
            velocity,target_flux,work,vwis_face_metrics,viscosity,les,eddy);
    }

    for (MFIter mfi(work.acceleration); mfi.isValid(); ++mfi) {
        const auto acceleration = work.acceleration.array(mfi);
        const auto volume = cell_volume.const_array(mfi);
        Fields momentum{};
        for (int d = 0; d < 3; ++d) momentum[d] = work.momentum_flux[d].const_array(mfi);
        ParallelFor(mfi.validbox(), 3, [=] AMREX_GPU_DEVICE (int i, int j, int k, int c) noexcept {
            Index const index{i,j,k};
            Real sum = 0;
            for (int d = 0; d < 3; ++d) {
                sum += value(momentum[d],shift(index,d,1),c)-value(momentum[d],index,c);
            }
            const Real v = value(volume,index);
            acceleration(i,j,k,c) = v > 0 ? (vwis_stencil ? sum : sum/v) : invalid;
        });
    }
    work.acceleration.FillBoundary(period);

    for (int d = 0; d < 3; ++d) {
        for (MFIter mfi(*rate[d]); mfi.isValid(); ++mfi) {
            const auto result = rate[d]->array(mfi);
            const auto a = work.acceleration.const_array(mfi), area = face_area[d]->const_array(mfi);
            const auto vwis_metric = vwis_stencil ? vwis_face_metrics->traction[d].const_array(mfi) : Field{};
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                Index const right{i,j,k};
                const int side = exterior_side(grid,right,d);
                if (side >= 0 && grid.type[side] != GeneralVelocityBoundary::Outflow) {
                    result(i,j,k) = 0;
                    return;
                }
                auto const left = shift(right,d,-1);
                auto const low_cell = side >= 0 && side%2 == 0 ? right : left;
                auto const high_cell = side >= 0 && side%2 == 1 ? left : right;
                auto const a0 = load(a,low_cell);
                auto const a1 = load(a,high_cell);
                if (vwis_metric) {
                    // RHSSolver::Solve interpolates cell-integrated net forces
                    // projected onto the cell area before dividing by the dual volume.
                    const auto c0 = cell_area(area,low_cell,d);
                    const auto c1 = cell_area(area,high_cell,d);
                    const Real inverse_dual_volume =
                        value(vwis_metric,right,VWiSFaceMetrics::inverse_dual_volume_component);
                    result(i,j,k) = 0.5*inverse_dual_volume*(dot(c0,a0)+dot(c1,a1));
                } else {
                    const auto s = load(area,right);
                    result(i,j,k) = 0.5*(dot(s,a0)+dot(s,a1));
                }
            });
        }
        rate[d]->OverrideSync(period);
        if (!rate[d]->is_finite(0,1,0))
            throw std::runtime_error("general momentum integrated face rate is nonfinite");
    }
}
