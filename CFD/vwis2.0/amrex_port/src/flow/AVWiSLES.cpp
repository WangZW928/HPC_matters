#include "AVWiSLES.H"
#include "AVWiSLESClosure.H"

#include <AMReX_Gpu.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Math.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using namespace amrex;
using Index = GpuArray<int,3>;
using Vector3 = GpuArray<Real,3>;
using Matrix = GpuArray<Vector3,3>;
using Strain = GpuArray<Real,6>;
using Field = Array4<Real const>;
using Fields = GpuArray<Field,3>;

constexpr int magnitude_component = 6;
constexpr Real invalid = std::numeric_limits<Real>::quiet_NaN();

struct Domain {
    Index lo, hi, periodic;
};

Domain bounds(Geometry const& geometry)
{
    Domain domain{};
    for (int d = 0; d < 3; ++d) {
        domain.lo[d] = geometry.Domain().smallEnd(d);
        domain.hi[d] = geometry.Domain().bigEnd(d);
        domain.periodic[d] = geometry.isPeriodic(d);
    }
    return domain;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Index shift(Index index, int axis, int delta)
{
    index[axis] += delta;
    return index;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real value(Field const& f, Index const& index, int component = 0)
{
    return f(index[0],index[1],index[2],component);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Vector3 load(Field const& f, Index const& index)
{
    return {value(f,index,0),value(f,index,1),value(f,index,2)};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real dot(Vector3 const& a, Vector3 const& b)
{
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Vector3 cross(Vector3 const& a, Vector3 const& b)
{
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Matrix center_cofactors(Fields const& area, Index const& index)
{
    Matrix result{};
    for (int d = 0; d < 3; ++d) {
        auto const low = load(area[d],index);
        auto const high = load(area[d],shift(index,d,1));
        for (int c = 0; c < 3; ++c) result[d][c] = 0.5*(low[c]+high[c]);
    }
    return result;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Index physical_donor(Index index, Domain const& domain)
{
    for (int d = 0; d < 3; ++d) {
        if (!domain.periodic[d]) index[d] = amrex::min(amrex::max(index[d],domain.lo[d]),domain.hi[d]);
    }
    return index;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real strain_magnitude(Strain const& s)
{
    return std::sqrt(2*(s[0]*s[0]+s[3]*s[3]+s[5]*s[5]+2*(s[1]*s[1]+s[2]*s[2]+s[4]*s[4])));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int symmetric_component(int row, int col)
{
    // Upper triangular order xx, xy, xz, yy, yz, zz.
    const int a = amrex::min(row,col), b = amrex::max(row,col);
    return a*(5-a)/2+b;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Strain center_strain(Field const& u, Matrix const& cofactors, Real jacobian,
                     Index const& index, Domain const& domain)
{
    Matrix gradient{};
    for (int d = 0; d < 3; ++d) {
        // Each difference is per logical cell. The integrated cofactor divided
        // by physical volume incorporates the corresponding logical spacing.
        const int left = (domain.periodic[d] || index[d] > domain.lo[d]) ? 1 : 0;
        const int right = (domain.periodic[d] || index[d] < domain.hi[d]) ? 1 : 0;
        if (left+right == 0) continue;
        auto const low = load(u,shift(index,d,-left)), high = load(u,shift(index,d,right));
        const Real reciprocal = 1/(jacobian*(left+right));
        for (int a = 0; a < 3; ++a) {
            const Real derivative = (high[a]-low[a])*reciprocal;
            for (int b = 0; b < 3; ++b) gradient[a][b] += derivative*cofactors[d][b];
        }
    }
    return {gradient[0][0],0.5*(gradient[0][1]+gradient[1][0]),
            0.5*(gradient[0][2]+gradient[2][0]),gradient[1][1],
            0.5*(gradient[1][2]+gradient[2][1]),gradient[2][2]};
}

void build_strain(MultiFab const& velocity, MultiFab const& jacobian,
                  Array<MultiFab const*,3> const& face_area, Geometry const& geometry, MultiFab& strain)
{
    auto const domain = bounds(geometry);
    const bool magnitude_only = strain.nComp() == 1;
    for (MFIter mfi(strain,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const u = velocity.const_array(mfi), v = jacobian.const_array(mfi);
        auto const s = strain.array(mfi);
        Fields area{};
        for (int d = 0; d < 3; ++d) area[d] = face_area[d]->const_array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            Index const index{i,j,k};
            const Real volume = v(i,j,k);
            const bool valid = volume > 0 && Math::isfinite(volume);
            const auto cell_strain = valid ? center_strain(u,center_cofactors(area,index),volume,index,domain)
                                           : Strain{};
            const Real magnitude = valid ? strain_magnitude(cell_strain) : invalid;
            if (magnitude_only) {
                s(i,j,k) = magnitude;
            } else {
                for (int n = 0; n < 6; ++n) s(i,j,k,n) = cell_strain[n];
                s(i,j,k,magnitude_component) = magnitude;
            }
        });
    }
    if (strain.nGrow() > 0) {
        // The first test filter uses actual physical velocity ghosts and zero
        // physical strain ghosts. Fill the same-level and periodic images afterwards.
        strain.setBndry(0);
        strain.FillBoundary(geometry.periodicity());
    }
}

// Volume and contravariant velocities for the first Germano filter.
// Nonperiodic metric ghosts use the nearest interior metric, and velocities
// retain their boundary closure even at mixed periodic/physical corners.
void build_filter_data(MultiFab const& velocity, MultiFab const& jacobian,
                       Array<MultiFab const*,3> const& face_area, Geometry const& geometry,
                       MultiFab& filter_data)
{
    auto const domain = bounds(geometry);
    MultiFab::Copy(filter_data,jacobian,0,0,1,0);
    filter_data.FillBoundary(0,1,geometry.periodicity());
    for (MFIter mfi(filter_data); mfi.isValid(); ++mfi) {
        auto const u = velocity.const_array(mfi);
        auto const filter = filter_data.array(mfi);
        Fields area{};
        for (int d = 0; d < 3; ++d) area[d] = face_area[d]->const_array(mfi);
        ParallelFor(amrex::grow(mfi.validbox(),1),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            Index const index{i,j,k};
            auto const donor = physical_donor(index,domain);
            if (donor[0] != i || donor[1] != j || donor[2] != k) {
                filter(i,j,k) = filter(donor[0],donor[1],donor[2]);
            }
            auto const cofactor = center_cofactors(area,donor);
            auto const cart = load(u,index);
            for (int d = 0; d < 3; ++d) filter(i,j,k,d+1) = dot(cofactor[d],cart);
        });
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real simpson_weight(int i, int j, int k)
{
    return (i == 0 ? 4 : 1)*(j == 0 ? 4 : 1)*(k == 0 ? 4 : 1);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
GpuArray<Real,2> germano(Field const& velocity, Field const& filter, Field const& strain,
                         Matrix const& cofactor, Index const& index, bool ik)
{
    const Real volume = value(filter,index);
    if (!(volume > 0) || !Math::isfinite(volume)) return {invalid,invalid};
    Matrix inverse_columns{cross(cofactor[1],cofactor[2]),cross(cofactor[2],cofactor[0]),
                           cross(cofactor[0],cofactor[1])};
    const Real determinant = dot(cofactor[0],inverse_columns[0]);
    const Real scale = std::sqrt(dot(cofactor[0],cofactor[0])*dot(cofactor[1],cofactor[1])*
                                 dot(cofactor[2],cofactor[2]));
    if (!Math::isfinite(determinant) ||
        !(determinant > 64*std::numeric_limits<Real>::epsilon()*scale)) return {invalid,invalid};
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) inverse_columns[a][b] /= determinant;
    }

    Vector3 u_hat{}, U_hat{};
    Matrix Uu_hat{};
    Strain S_hat{}, SS_hat{};
    Real test_volume = 0;
    const Real normalization = ik ? 144 : 216; // weight at j=0 already includes a factor four
    for (int k = -1; k <= 1; ++k) {
        for (int j = ik ? 0 : -1; j <= (ik ? 0 : 1); ++j) {
            for (int i = -1; i <= 1; ++i) {
                Index const neighbor{index[0]+i,index[1]+j,index[2]+k};
                const Real w = simpson_weight(i,j,k);
                const auto u = load(velocity,neighbor);
                const Real magnitude = value(strain,neighbor,magnitude_component);
                if (!Math::isfinite(magnitude)) return {invalid,invalid};
                for (int a = 0; a < 3; ++a) {
                    const Real U = value(filter,neighbor,a+1);
                    u_hat[a] += w*u[a];
                    U_hat[a] += w*U;
                    for (int b = 0; b < 3; ++b) Uu_hat[a][b] += w*(U*u[b]);
                }
                for (int n = 0; n < 6; ++n) {
                    const Real S = value(strain,neighbor,n);
                    S_hat[n] += w*S;
                    SS_hat[n] += w*(magnitude*S);
                }
                if (!ik) {
                    const Real volume_weight = (i == 0 ? 1 : 0.5)*(j == 0 ? 1 : 0.5)*(k == 0 ? 1 : 0.5);
                    const Real neighbor_volume = value(filter,neighbor);
                    if (!(neighbor_volume > 0) || !Math::isfinite(neighbor_volume)) return {invalid,invalid};
                    test_volume += volume_weight*neighbor_volume;
                }
            }
        }
    }

    if (!ik && !Math::isfinite(test_volume)) return {invalid,invalid};
    const Real delta = std::cbrt(volume);
    const Real test_delta = ik ? std::cbrt(Real(5))*delta : std::cbrt(test_volume);
    for (int n = 0; n < 6; ++n) S_hat[n] /= normalization;
    const Real filtered_magnitude = strain_magnitude(S_hat);

    // L carries one contravariant and one Cartesian index. Project the
    // second index of M_cart onto the center cofactors and contract with
    // G = (A^-1)^T A^-1, as in VWiS LESModel.C.
    Matrix L{}, M{};
    for (int a = 0; a < 3; ++a) {
        Vector3 M_cart{};
        for (int b = 0; b < 3; ++b) {
            const int n = symmetric_component(a,b);
            M_cart[b] = -test_delta*test_delta*filtered_magnitude*S_hat[n]
                        + delta*delta*(SS_hat[n]/normalization);
            L[b][a] = Uu_hat[b][a]/normalization-(U_hat[b]/normalization)*(u_hat[a]/normalization);
        }
        for (int q = 0; q < 3; ++q) M[a][q] = dot(M_cart,cofactor[q]);
    }
    Real lm = 0, mm = 0;
    for (int q = 0; q < 3; ++q) {
        for (int b = 0; b < 3; ++b) {
            const Real g = dot(inverse_columns[b],inverse_columns[q]);
            for (int a = 0; a < 3; ++a) {
                lm += L[b][a]*M[a][q]*g;
                mm += M[a][b]*M[a][q]*g;
            }
        }
    }
    return {lm,mm};
}

void build_germano(MultiFab const& velocity, MultiFab const& filter, MultiFab const& strain,
                   Array<MultiFab const*,3> const& face_area, bool ik, MultiFab& lm, MultiFab& mm)
{
    for (MFIter mfi(lm,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const u = velocity.const_array(mfi), f = filter.const_array(mfi), s = strain.const_array(mfi);
        auto const l = lm.array(mfi), m = mm.array(mfi);
        Fields area{};
        for (int d = 0; d < 3; ++d) area[d] = face_area[d]->const_array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            Index const index{i,j,k};
            const auto pair = germano(u,f,s,center_cofactors(area,index),index,ik);
            l(i,j,k) = pair[0];
            m(i,j,k) = pair[1];
        });
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real dynamic_coefficient(Real lm, Real mm, Real epsilon, Real upper)
{
    const Real denominator = mm+epsilon;
    if (!Math::isfinite(lm) || !Math::isfinite(denominator) || !(denominator > 0)) return invalid;
    return amrex::min(amrex::max((0.5*lm)/denominator,Real(0)),upper);
}

void local_coefficients(MultiFab const& filter, Geometry const& geometry, LESWorkspace const& workspace,
                        MultiFab& lm_field, MultiFab& mm_field, MultiFab& coefficient)
{
    const auto domain = bounds(geometry);
    const bool type4 = workspace.native_type4_outlet;
    const bool ik = workspace.options.filter == LESFilter::IK;
    const Real epsilon = workspace.options.epsilon, upper = workspace.options.max_cs2;
    for (auto* contraction : {&lm_field,&mm_field}) {
        contraction->setBndry(0);
        contraction->FillBoundary(geometry.periodicity());
    }
    for (MFIter mfi(coefficient,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const lm = lm_field.const_array(mfi), mm = mm_field.const_array(mfi);
        auto const f = filter.const_array(mfi);
        auto const cs = coefficient.array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            Real numerator = 0, denominator = 0, weights = 0;
            if (type4) {
                numerator = (lm(i,j,k-1)+4*lm(i,j,k)+lm(i,j,k+1))/6;
                denominator = (mm(i,j,k-1)+4*mm(i,j,k)+mm(i,j,k+1))/6;
                weights = 1;
            } else {
                for (int r = -1; r <= 1; ++r) {
                    for (int q = ik ? 0 : -1; q <= (ik ? 0 : 1); ++q) {
                        for (int p = -1; p <= 1; ++p) {
                            Index const neighbor{i+p,j+q,k+r};
                            Real w = simpson_weight(p,q,r);
                            if (!ik) {
                                auto const donor = physical_donor(neighbor,domain);
                                if (donor[0] != neighbor[0] || donor[1] != neighbor[1] ||
                                    donor[2] != neighbor[2]) continue;
                                w *= value(f,neighbor);
                            }
                            numerator += w*value(lm,neighbor);
                            denominator += w*value(mm,neighbor);
                            weights += w;
                        }
                    }
                }
            }
            cs(i,j,k) = dynamic_coefficient(numerator/weights,denominator/weights,epsilon,upper);
        });
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int section_index(Index const& cell, Index const& origin, Index const& stride)
{
    return (cell[0]-origin[0])*stride[0]+(cell[1]-origin[1])*stride[1]+(cell[2]-origin[2])*stride[2];
}

void homogeneous_coefficients(Geometry const& geometry, LESWorkspace const& workspace,
                              MultiFab const& lm_field, MultiFab const& mm_field, MultiFab& coefficient,
                              Gpu::DeviceVector<Real>& totals, std::vector<Real>& host)
{
    const auto average = workspace.options.average;
    const Index collapsed{average == LESAverage::I || average == LESAverage::IK,
                          average == LESAverage::J,
                          average == LESAverage::K || average == LESAverage::IK};
    const auto domain = bounds(geometry);
    Index origin = domain.lo, stride{};
    Long sections = 1;
    for (int d = 0; d < 3; ++d) {
        if (collapsed[d]) origin[d] = 0;
        else {
            stride[d] = static_cast<int>(sections);
            sections *= geometry.Domain().length(d);
            if (sections > std::numeric_limits<int>::max()/3) {
                throw std::invalid_argument("LES homogeneous averaging section count exceeds MPI capacity");
            }
        }
    }

    // One contribution per section per box. Each thread reads the portion of
    // its line or plane in that box and emits its sums and count once.
    totals.assign(3*sections,Real(0));
    auto* const sums = totals.data();
    for (MFIter mfi(lm_field); mfi.isValid(); ++mfi) {
        auto const lm = lm_field.const_array(mfi), mm = mm_field.const_array(mfi);
        const auto box = mfi.validbox();
        auto retained = box;
        Index lengths{};
        for (int d = 0; d < 3; ++d) {
            lengths[d] = collapsed[d] ? box.length(d) : 1;
            if (collapsed[d]) retained.setBig(d,box.smallEnd(d));
        }
        const Real count = Real(lengths[0])*lengths[1]*lengths[2];
        ParallelFor(retained,[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            Real sum_lm = 0, sum_mm = 0;
            for (int c = 0; c < lengths[2]; ++c) {
                for (int b = 0; b < lengths[1]; ++b) {
                    for (int a = 0; a < lengths[0]; ++a) {
                        sum_lm += lm(i+a,j+b,k+c);
                        sum_mm += mm(i+a,j+b,k+c);
                    }
                }
            }
            const int section = 3*section_index(Index{i,j,k},origin,stride);
            Gpu::Atomic::AddNoRet(sums+section,sum_lm);
            Gpu::Atomic::AddNoRet(sums+section+1,sum_mm);
            Gpu::Atomic::AddNoRet(sums+section+2,count);
        });
    }

    // Only the retained line/plane summaries cross the device/host and MPI boundaries.
    // Ranks with no boxes still participate with all-zero contributions.
    if (ParallelDescriptor::NProcs() > 1) {
        host.resize(totals.size());
        Gpu::copy(Gpu::deviceToHost,totals.begin(),totals.end(),host.begin());
        ParallelDescriptor::ReduceRealSum(host.data(),static_cast<int>(host.size()));
        Gpu::copy(Gpu::hostToDevice,host.begin(),host.end(),totals.begin());
    }
    const Real epsilon = workspace.options.epsilon, upper = workspace.options.max_cs2;
    for (MFIter mfi(coefficient,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const cs = coefficient.array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            const int section = 3*section_index(Index{i,j,k},origin,stride);
            const Real count = sums[section+2];
            cs(i,j,k) = dynamic_coefficient(sums[section]/count,sums[section+1]/count,epsilon,upper);
        });
    }
}

void dynamic_cs2(MultiFab const& velocity, MultiFab const& jacobian,
                 Array<MultiFab const*,3> const& face_area, Geometry const& geometry,
                 MultiFab const& strain, LESWorkspace const& workspace,
                 MultiFab& filter, MultiFab& lm, MultiFab& mm, MultiFab& coefficient,
                 Gpu::DeviceVector<Real>& totals, std::vector<Real>& host)
{
    const bool local = workspace.options.average == LESAverage::Local;
    if (!filter.isDefined()) {
        const int halos = local ? 1 : 0;
        auto const& boxes = velocity.boxArray();
        auto const& dm = velocity.DistributionMap();
        lm.define(boxes,dm,1,halos);
        mm.define(boxes,dm,1,halos);
        filter.define(boxes,dm,4,1);
    }
    build_filter_data(velocity,jacobian,face_area,geometry,filter);
    build_germano(velocity,filter,strain,face_area,workspace.options.filter == LESFilter::IK,lm,mm);
    if (local) local_coefficients(filter,geometry,workspace,lm,mm,coefficient);
    else homogeneous_coefficients(geometry,workspace,lm,mm,coefficient,totals,host);
}

void complete_model(MultiFab const& strain, MultiFab const& jacobian, MultiFab const& physical_volume,
                    Geometry const& geometry, LESWorkspace& workspace)
{
    auto& fields = workspace.diagnostics;
    const bool limit_wall = workspace.options.wall_treatment == LESWallTreatment::MixingLength;
    ReduceOps<ReduceOpMin,ReduceOpMax,ReduceOpMin,ReduceOpMax,ReduceOpSum,ReduceOpMax> reduce;
    ReduceData<Real,Real,Real,Real,Real,int> data(reduce);
    using Tuple = decltype(data)::Type;
    for (MFIter mfi(strain,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const c = fields.cs2.const_array(mfi), s = strain.const_array(mfi);
        auto const v = jacobian.const_array(mfi), physical = physical_volume.const_array(mfi);
        auto const nut = fields.eddy_viscosity.array(mfi), magnitude = fields.strain_magnitude.array(mfi);
        auto const stress = fields.stress.array(mfi);
        Field const wall = limit_wall ? workspace.wall_distance->const_array(mfi) : Field{};
        reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept -> Tuple {
            const Real coefficient = c(i,j,k);
            const Real jacobian_volume = v(i,j,k);
            const bool usable_jacobian = jacobian_volume > 0 && Math::isfinite(jacobian_volume);
            const Real delta = usable_jacobian ? std::cbrt(jacobian_volume) : 0;
            const Real abs_s = s(i,j,k,magnitude_component);
            const Real volume = physical(i,j,k);
            const Real distance = limit_wall ? wall(i,j,k) : 0;
            const bool valid_distance = distance >= 0 && Math::isfinite(distance);
            const Real eddy = limit_wall ? wall_limited_eddy_viscosity(coefficient,jacobian_volume,abs_s,distance)
                                         : coefficient*delta*delta*abs_s;
            const Real dissipation = volume*eddy*abs_s*abs_s;
            bool valid = usable_jacobian && volume > 0 && Math::isfinite(volume) && Math::isfinite(coefficient) &&
                         Math::isfinite(eddy) && Math::isfinite(dissipation);
            nut(i,j,k) = eddy;
            magnitude(i,j,k) = abs_s;
            for (int n = 0; n < 6; ++n) {
                const Real tau = eddy*(2*s(i,j,k,n));
                stress(i,j,k,n) = tau;
                valid = valid && Math::isfinite(tau);
            }
            return {coefficient,coefficient,eddy,eddy,dissipation,
                    valid_distance ? (valid ? 0 : 1) : 2};
        });
    }
    const auto result = data.value();
    Real minima[2]{amrex::get<0>(result),amrex::get<2>(result)};
    Real maxima[2]{amrex::get<1>(result),amrex::get<3>(result)};
    Real dissipation = amrex::get<4>(result);
    int bad = amrex::get<5>(result);
    ParallelDescriptor::ReduceIntMax(bad);
    ParallelDescriptor::ReduceRealMin(minima,2);
    ParallelDescriptor::ReduceRealMax(maxima,2);
    ParallelDescriptor::ReduceRealSum(dissipation);
    if (bad == 2) {
        throw std::invalid_argument("LES wall distance must be finite and nonnegative");
    }
    if (bad != 0 || !std::isfinite(dissipation)) {
        throw std::runtime_error("LES model is nonfinite or its cell geometry is singular");
    }
    workspace.statistics.cs2_min = minima[0];
    workspace.statistics.cs2_max = maxima[0];
    workspace.statistics.eddy_viscosity_min = minima[1];
    workspace.statistics.eddy_viscosity_max = maxima[1];
    workspace.statistics.modeled_dissipation = dissipation;
    fields.eddy_viscosity.FillBoundary(geometry.periodicity());
}
} // namespace

void validate_les_options(LESOptions const& options, amrex::Geometry const* geometry)
{
    switch (options.model) {
    case LESModel::None: case LESModel::Smagorinsky: case LESModel::Dynamic: break;
    default: throw std::invalid_argument("invalid LES model");
    }
    switch (options.filter) {
    case LESFilter::Full: case LESFilter::IK: break;
    default: throw std::invalid_argument("invalid LES test filter");
    }
    switch (options.average) {
    case LESAverage::Local: case LESAverage::I: case LESAverage::J: case LESAverage::K: case LESAverage::IK: break;
    default: throw std::invalid_argument("invalid LES averaging");
    }
    switch (options.time_treatment) {
    case LESTimeTreatment::Frozen: case LESTimeTreatment::Implicit: break;
    default: throw std::invalid_argument("invalid LES time treatment");
    }
    switch (options.wall_treatment) {
    case LESWallTreatment::None: case LESWallTreatment::MixingLength: break;
    default: throw std::invalid_argument("invalid LES wall treatment");
    }
    if (options.model == LESModel::None &&
        (options.time_treatment != LESTimeTreatment::Frozen || options.wall_treatment != LESWallTreatment::None)) {
        throw std::invalid_argument("LES time and wall treatments require an enabled LES model");
    }
    if (options.model != LESModel::Dynamic &&
        (options.filter != LESFilter::Full || options.average != LESAverage::Local)) {
        throw std::invalid_argument("LES filter and averaging options require the dynamic model");
    }
    if (!std::isfinite(options.cs2) || options.cs2 < 0 ||
        !std::isfinite(options.max_cs2) || options.max_cs2 < 0 ||
        !std::isfinite(options.epsilon) || options.epsilon <= 0) {
        throw std::invalid_argument("LES requires finite nonnegative coefficients and a positive epsilon");
    }
    LESOptions const defaults{};
    if (options.model != LESModel::Smagorinsky && options.cs2 != defaults.cs2) {
        throw std::invalid_argument("les_cs2 requires the Smagorinsky model");
    }
    if (options.model != LESModel::Dynamic &&
        (options.max_cs2 != defaults.max_cs2 || options.epsilon != defaults.epsilon)) {
        throw std::invalid_argument("les_max_cs2 or les_epsilon requires the dynamic model");
    }
    if (geometry && options.model != LESModel::None && !geometry->Domain().ok()) {
        throw std::invalid_argument("LES requires a nonempty three-dimensional domain");
    }
}

void LESWorkspace::release_snapshot()
{
    diagnostics.cs2.clear();
    diagnostics.strain_magnitude.clear();
    diagnostics.stress.clear();
    diagnostics.lm.clear();
    diagnostics.mm.clear();
    if (options.time_treatment == LESTimeTreatment::Implicit && diagnostics.eddy_viscosity.isDefined()) {
        if (trial.eddy_viscosity.isDefined()) diagnostics.eddy_viscosity.clear();
        else trial.eddy_viscosity = std::move(diagnostics.eddy_viscosity);
    }
    for (auto& traction : diagnostics.traction) traction.clear();
}

void freeze_les_model(MultiFab const& velocity, Array<MultiFab const*,3> const& face_area,
                      MultiFab const& physical_volume, Geometry const& geometry,
                      MultiFab const* native_jacobian_volume, LESWorkspace& workspace)
{
    using namespace amrex;
    validate_les_options(workspace.options,&geometry);
    if (workspace.options.model == LESModel::None || workspace.frozen) {
        throw std::invalid_argument("LES freezing requires an enabled workspace for the current old state");
    }
    if (workspace.native_type4_outlet && (!native_jacobian_volume || geometry.isPeriodic(2))) {
        throw std::invalid_argument("LES type-4 averaging requires a nonperiodic native K outlet");
    }
    const auto& boxes = velocity.boxArray();
    const auto& dm = velocity.DistributionMap();
    auto const& jacobian = native_jacobian_volume ? *native_jacobian_volume : physical_volume;
    auto const& domain = geometry.Domain();
    auto matching_volume = [&](MultiFab const& volume) {
        return volume.nComp() == 1 && volume.boxArray() == boxes && volume.DistributionMap() == dm;
    };
    if (velocity.nComp() != 3 || velocity.nGrowVect().min() < 1 || !boxes.ixType().cellCentered() ||
        !boxes.isDisjoint() || boxes.minimalBox() != domain || boxes.numPts() != domain.numPts() ||
        !matching_volume(physical_volume) || !matching_volume(jacobian)) {
        throw std::invalid_argument("invalid LES velocity or cell volume layout");
    }
    if (workspace.options.wall_treatment == LESWallTreatment::MixingLength &&
        (!workspace.wall_distance || !matching_volume(*workspace.wall_distance))) {
        throw std::invalid_argument("LES mixing length requires matching physical cell wall distances");
    }
    for (int d = 0; d < 3; ++d) {
        auto const* area = face_area[d];
        if (!area || area->nComp() != 3 || area->nGrowVect().min() < 1 ||
            area->boxArray() != convert(boxes,IntVect::TheDimensionVector(d)) || area->DistributionMap() != dm) {
            throw std::invalid_argument("invalid LES face area layout");
        }
    }
    auto& fields = workspace.diagnostics;
    fields.cs2.define(boxes,dm,1,0);
    fields.eddy_viscosity.define(boxes,dm,1,1);
    fields.strain_magnitude.define(boxes,dm,1,0);
    fields.stress.define(boxes,dm,6,0);
    const bool dynamic = workspace.options.model == LESModel::Dynamic;
    MultiFab strain(boxes,dm,7,dynamic ? 1 : 0);
    build_strain(velocity,jacobian,face_area,geometry,strain);
    if (dynamic) {
        MultiFab filter;
        Gpu::DeviceVector<Real> totals;
        std::vector<Real> host;
        dynamic_cs2(velocity,jacobian,face_area,geometry,strain,workspace,filter,
                    fields.lm,fields.mm,fields.cs2,totals,host);
    } else {
        fields.cs2.setVal(workspace.options.cs2);
    }
    complete_model(strain,jacobian,physical_volume,geometry,workspace);
    workspace.frozen = true;
}

void update_les_trial(MultiFab const& velocity, Array<MultiFab const*,3> const& face_area,
                      MultiFab const& physical_volume, Geometry const& geometry,
                      MultiFab const* native_jacobian_volume, LESWorkspace& workspace)
{
    if (!workspace.frozen || workspace.options.time_treatment != LESTimeTreatment::Implicit) {
        throw std::invalid_argument("LES trial update requires an initialized implicit workspace");
    }
    auto& trial = workspace.trial;
    const bool dynamic = workspace.options.model == LESModel::Dynamic;
    if (!trial.strain.isDefined()) {
        auto const& boxes = velocity.boxArray();
        auto const& dm = velocity.DistributionMap();
        trial.strain.define(boxes,dm,dynamic ? 7 : 1,dynamic ? 1 : 0);
        if (!trial.eddy_viscosity.isDefined()) trial.eddy_viscosity.define(boxes,dm,1,1);
        if (dynamic) trial.cs2.define(boxes,dm,1,0);
    }
    auto const& jacobian = native_jacobian_volume ? *native_jacobian_volume : physical_volume;
    build_strain(velocity,jacobian,face_area,geometry,trial.strain);
    if (dynamic) {
        dynamic_cs2(velocity,jacobian,face_area,geometry,trial.strain,workspace,trial.filter,
                    trial.lm,trial.mm,trial.cs2,trial.section_totals,trial.host_totals);
    }

    const bool limit_wall = workspace.options.wall_treatment == LESWallTreatment::MixingLength;
    const Real constant_cs2 = workspace.options.cs2;
    ReduceOps<ReduceOpMax> reduce;
    ReduceData<int> data(reduce);
    using Tuple = decltype(data)::Type;
    for (MFIter mfi(trial.strain,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const strain = trial.strain.const_array(mfi);
        auto const volume = jacobian.const_array(mfi);
        Field const wall = limit_wall ? workspace.wall_distance->const_array(mfi) : Field{};
        Field const cs2 = dynamic ? trial.cs2.const_array(mfi) : Field{};
        auto const nut = trial.eddy_viscosity.array(mfi);
        reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept -> Tuple {
            const Real coefficient = dynamic ? cs2(i,j,k) : constant_cs2;
            const Real abs_s = strain(i,j,k,dynamic ? magnitude_component : 0);
            const Real cell_volume = volume(i,j,k);
            Real eddy;
            if (limit_wall) {
                eddy = wall_limited_eddy_viscosity(coefficient,cell_volume,abs_s,wall(i,j,k));
            } else {
                const Real delta = std::cbrt(cell_volume);
                eddy = coefficient*delta*delta*abs_s;
            }
            nut(i,j,k) = eddy;
            return {Math::isfinite(eddy) ? 0 : 1};
        });
    }
    int bad = amrex::get<0>(data.value());
    ParallelDescriptor::ReduceIntMax(bad);
    if (bad != 0) throw NonfiniteLESTrial("LES trial closure is nonfinite");
    trial.eddy_viscosity.FillBoundary(geometry.periodicity());
}

void measure_les_work(amrex::MultiFab const& velocity, amrex::Geometry const& geometry,
                      GeneralVelocityBoundaryData const& boundary, LESWorkspace& workspace)
{
    using namespace amrex;
    auto const& boxes = velocity.boxArray();
    auto const& dm = velocity.DistributionMap();
    auto const& eddy = workspace.diagnostics.eddy_viscosity;
    if (!workspace.frozen || !eddy.isDefined() || eddy.boxArray() != boxes || eddy.DistributionMap() != dm ||
        velocity.nComp() != 3 || velocity.nGrowVect().min() < 1 || boxes.minimalBox() != geometry.Domain()) {
        throw std::invalid_argument("LES work requires a frozen model and matching old velocity");
    }
    for (int d = 0; d < 3; ++d) {
        auto const& face = workspace.diagnostics.traction[d];
        if (!face.isDefined() || face.nComp() != 3 || face.DistributionMap() != dm ||
            face.boxArray() != convert(boxes,IntVect::TheDimensionVector(d))) {
            throw std::invalid_argument("LES work requires matching old-state traction");
        }
    }
    auto const domain = bounds(geometry);
    GpuArray<GeneralVelocityBoundary,6> type{};
    for (int s = 0; s < 6; ++s) type[s] = boundary.type[s];
    ReduceOps<ReduceOpSum,ReduceOpSum,ReduceOpSum,ReduceOpSum> reduce;
    ReduceData<Real,Real,Real,Real> data(reduce);
    using Tuple = decltype(data)::Type;
    for (MFIter mfi(velocity,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const u = velocity.const_array(mfi);
        Fields traction{};
        for (int d = 0; d < 3; ++d) traction[d] = workspace.diagnostics.traction[d].const_array(mfi);
        reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept -> Tuple {
            Index const index{i,j,k};
            auto const center = load(u,index);
            Real cell_work = 0, boundary_work = 0, interior_work = 0, outlet_work = 0;
            for (int d = 0; d < 3; ++d) {
                auto const high_index = shift(index,d,1);
                auto const low_index = shift(index,d,-1);
                auto const high = load(traction[d],high_index), low = load(traction[d],index);
                cell_work += dot(center,high)-dot(center,low);
                // The high face owns the interior jump, including one copy of
                // each periodic seam. Include both physical exterior sides.
                for (int side = 0; side < 2; ++side) {
                    const bool exterior = !domain.periodic[d] &&
                        (side == 0 ? index[d] == domain.lo[d] : index[d] == domain.hi[d]);
                    if (!exterior && side == 0) continue;
                    auto const neighbor = load(u,side == 0 ? low_index : high_index);
                    auto const force = side == 0 ? low : high;
                    Vector3 jump{}, face_velocity{};
                    for (int c = 0; c < 3; ++c) {
                        jump[c] = center[c]-neighbor[c];
                        face_velocity[c] = 0.5*(center[c]+neighbor[c]);
                    }
                    if (exterior) {
                        const Real sign = side == 0 ? -1 : 1;
                        const Real power = sign*dot(face_velocity,force);
                        boundary_work += power;
                        interior_work += sign*0.5*dot(jump,force);
                        if (type[2*d+side] == GeneralVelocityBoundary::Outflow) outlet_work += power;
                    } else {
                        interior_work += dot(jump,force);
                    }
                }
            }
            return {cell_work,boundary_work,interior_work,outlet_work};
        });
    }
    const auto result = data.value();
    Real totals[4]{amrex::get<0>(result),amrex::get<1>(result),amrex::get<2>(result),amrex::get<3>(result)};
    ParallelDescriptor::ReduceRealSum(totals,4);
    auto& stats = workspace.statistics;
    stats.discrete_work = totals[0];
    stats.boundary_work = totals[1];
    stats.interior_work = totals[2];
    stats.outlet_work = totals[3];
    stats.work_residual = stats.discrete_work-(stats.boundary_work+stats.interior_work);
    if (!std::isfinite(totals[0]) || !std::isfinite(totals[1]) || !std::isfinite(totals[2]) ||
        !std::isfinite(totals[3]) || !std::isfinite(stats.work_residual)) {
        throw std::runtime_error("LES traction or discrete work is nonfinite");
    }
}
