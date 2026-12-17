#include "AVWiSGeneralMomentum.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_Print.H>
#include <AMReX_iMultiFab.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace amrex;
using Vec = GpuArray<Real,3>;
using Index = GpuArray<int,3>;
using Tensor = GpuArray<Vec,3>;
using Faces = Array<MultiFab,3>;

constexpr Real pi = 3.1415926535897932384626433832795;

void require(bool condition, char const* message)
{
    if (!condition) throw std::runtime_error(message);
}

void close(Real actual, Real expected, Real tolerance, char const* field)
{
    if (!(std::abs(actual-expected) <= tolerance)) {
        Print() << field << " actual " << actual << " expected " << expected
                << " tolerance " << tolerance << '\n';
        throw std::runtime_error(field);
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int flat(Index const& widths, int i, int j, int k)
{
    return (k*widths[1]+j)*widths[0]+i;
}

void compare(MultiFab const& actual, Index const& shape, std::vector<Real> const& expected,
             Real tolerance, char const* field)
{
    Gpu::DeviceVector<Real> device(expected.size());
    Gpu::copy(Gpu::hostToDevice,expected.begin(),expected.end(),device.begin());
    auto const* values = device.data();
    const int components = actual.nComp();
    MultiFab error(actual.boxArray(),actual.DistributionMap(),components,0);
    for (MFIter mfi(error); mfi.isValid(); ++mfi) {
        auto const src = actual.const_array(mfi);
        auto const dst = error.array(mfi);
        ParallelFor(mfi.validbox(),components,[=] AMREX_GPU_DEVICE (int i,int j,int k,int c) noexcept {
            dst(i,j,k,c) = src(i,j,k,c)-values[flat(shape,i,j,k)*components+c];
        });
    }
    require(error.is_finite(0,components,0),field);
    for (int c = 0; c < components; ++c) close(error.norm0(c),0,tolerance,field);
}

// Deliberately translate a nonuniform 3-D mesh. The coordinate magnitudes
// make regrouped four-point sums distinguishable from the native sequence
// without coming close to a singular physical cell.
class ReconstructionMapping final : public CoordinateMapping {
public:
    std::string id() const override { return "reconstruction-order-contract"; }

    void fill_nodes(MultiFab& nodes, LogicalGrid const& logical) const override
    {
        const auto box = logical.cell_domain;
        const Vec wave{2*pi/box.length(0),2*pi/box.length(1),2*pi/box.length(2)};
        for (MFIter mfi(nodes); mfi.isValid(); ++mfi) {
            auto const xyz = nodes.array(mfi);
            ParallelFor(mfi.fabbox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                xyz(i,j,k,0) = 3.21+0.173*i+0.013*std::sin(wave[1]*j+wave[2]*k);
                xyz(i,j,k,1) = -2.67+0.117*j+0.017*std::cos(wave[2]*k+wave[0]*i);
                xyz(i,j,k,2) = 2.37+0.239*k+0.023*std::sin(wave[0]*i+wave[1]*j);
            });
        }
    }
};

void check_native_areas()
{
    const Box domain(IntVect(0),IntVect(7,6,5));
    const RealBox physical({0,0,0},{1,1,1});
    for (int wraps : {0,1}) {
        const int periodic[3]{wraps,0,wraps};
        const Geometry geometry(domain,&physical,CoordSys::cartesian,periodic);
        const auto logical = LogicalGrid::from_cartesian_geometry(geometry);
        BoxArray boxes(domain);
        boxes.maxSize(3);
        const DistributionMapping dm(boxes);
        MetricData metric;
        metric.define(boxes,dm,2);
        const ReconstructionMapping mapping{};
        metric.build(mapping,logical,geometry);
        auto const native = build_vwis_reconstruction_areas(metric);
        // NVIDIA can fuse one multiplication with the cross-product sum.
        // The fixture distinguishes four-point regrouping even with that allowance.
        const Real product_rounding = Gpu::inLaunchRegion() ? 2*std::numeric_limits<Real>::epsilon() : 0;
        for (int d = 0; d < 3; ++d) {
            auto const& face = native[d];
            auto const& conservative = metric.face_area_vector_fc(d);
            require(face.nComp() == 3 && face.nGrowVect() == conservative.nGrowVect() &&
                    face.boxArray() == conservative.boxArray() && face.DistributionMap() == dm,
                    "native area layout and halo depth");
            MultiFab check(face.boxArray(),dm,3,face.nGrowVect());
            for (MFIter mfi(check); mfi.isValid(); ++mfi) {
                auto const xyz = metric.node_coordinates_nd().const_array(mfi);
                auto const actual = face.const_array(mfi);
                auto const physical_area = conservative.const_array(mfi);
                auto const err = check.array(mfi);
                ParallelFor(mfi.fabbox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                    Index const x{i,j,k};
                    const int a = (d+1)%3, b = (d+2)%3;
                    auto first_edge = x, second_edge = x, opposite = x;
                    ++first_edge[a];
                    ++second_edge[b];
                    ++opposite[a];
                    ++opposite[b];
                    Vec u{}, v{}, regrouped_u{}, regrouped_v{};
                    for (int c = 0; c < 3; ++c) {
                        const Real x00 = xyz(i,j,k,c);
                        const Real x10 = xyz(first_edge[0],first_edge[1],first_edge[2],c);
                        const Real x01 = xyz(second_edge[0],second_edge[1],second_edge[2],c);
                        const Real x11 = xyz(opposite[0],opposite[1],opposite[2],c);
                        u[c] = ((x11+x10-x01)-x00)*0.5;
                        v[c] = d == 0 ? ((x01+x11-x00)-x10)*0.5 : ((x11+x01-x10)-x00)*0.5;
                        regrouped_u[c] = ((x11+x10)-(x01+x00))*0.5;
                        regrouped_v[c] = ((x11+x01)-(x10+x00))*0.5;
                    }
                    Real error = 0, regrouped_error = 0, geometry_error = 0;
                    for (int c = 0; c < 3; ++c) {
                        const int l = (c+1)%3, r = (c+2)%3;
                        const volatile Real first = u[l]*v[r], last = u[r]*v[l];
                        const Real roundoff = product_rounding*(std::abs(first)+std::abs(last));
                        const Real observed = actual(i,j,k,c);
                        error = amrex::max(error,std::abs(observed-(first-last))-roundoff);
                        const Real alternative = regrouped_u[l]*regrouped_v[r]-regrouped_u[r]*regrouped_v[l];
                        regrouped_error = amrex::max(regrouped_error,std::abs(observed-alternative)-roundoff);
                        geometry_error = amrex::max(geometry_error,std::abs(observed-physical_area(i,j,k,c)));
                    }
                    err(i,j,k,0) = error;
                    err(i,j,k,1) = regrouped_error;
                    err(i,j,k,2) = geometry_error;
                });
            }
            if (!wraps) {
                close(check.norm0(0,face.nGrow()),0,0,"native four-point evaluation order");
                require(check.norm0(1,face.nGrow()) > 0,"fixture distinguishes four-point regrouping");
            }
            close(check.norm0(2,face.nGrow()),0,2.e-15,"native area agrees with area from two triangles");
        }
    }
}

struct WarpedGrid {
    static constexpr int count = 8*7*6;
    Index size{8,7,6};
    Index periodic{1,0,0};

    AMREX_GPU_HOST_DEVICE
    int wrap(int n, int d) const
    {
        return periodic[d] ? (n+size[d])%size[d] : n;
    }

    AMREX_GPU_HOST_DEVICE
    Real width(int n, int d) const
    {
        return (Real(0.09)+Real(0.04)*d)*(1+Real(0.23)*std::cos(2*pi*(n+Real(0.3))/size[d]));
    }

    AMREX_GPU_HOST_DEVICE
    Vec widths(Index const& x) const
    {
        return {width(x[0],0),width(x[1],1),width(x[2],2)};
    }

    AMREX_GPU_HOST_DEVICE
    Vec velocity(Index const& x) const
    {
        const Real a = 2*pi*(wrap(x[0],0)+Real(0.31))/size[0];
        const Real b = 2*pi*(wrap(x[1],1)+Real(0.16))/size[1];
        const Real c = 2*pi*(wrap(x[2],2)+Real(0.39))/size[2];
        return {Real(0.30)+Real(0.52)*std::cos(a+b)+Real(0.33)*std::sin(2*c-a),
                Real(-0.13)+Real(0.42)*std::cos(b-c)+Real(0.29)*std::sin(a+c),
                Real(0.21)+Real(0.41)*std::cos(a-b-c)+Real(0.62)*std::sin(b)};
    }

    AMREX_GPU_HOST_DEVICE
    Vec area(Index const& x, int d) const
    {
        auto const h = widths(x);
        const Real s = Real(0.37), t = Real(-0.23);
        // B has columns (1,0,t), (s,1,0), and (0,0,1).
        if (d == 0) return {h[1]*h[2],-s*h[1]*h[2],0};
        if (d == 1) return {0,h[0]*h[2],0};
        return {-t*h[0]*h[1],s*t*h[0]*h[1],h[0]*h[1]};
    }

    Index metrics_at(Index x) const
    {
        for (int d = 0; d < 3; ++d) {
            x[d] = periodic[d] ? wrap(x[d],d) : std::clamp(x[d],0,size[d]-1);
        }
        return x;
    }

    bool physical_ghost(Index const& x) const
    {
        for (int d = 0; d < 3; ++d) if (!periodic[d] && (x[d] < 0 || x[d] >= size[d])) return true;
        return false;
    }

    Real jacobian(Index const& x) const
    {
        auto const h = widths(metrics_at(x));
        return h[0]*h[1]*h[2];
    }
};

Real tensor_magnitude(Tensor const& tensor)
{
    Real squared = 0;
    for (auto const& row : tensor) {
        for (auto const value : row) squared += value*value;
    }
    return std::sqrt(2*squared);
}

Tensor analytic_strain(WarpedGrid const& grid, Index const& x)
{
    if (grid.physical_ghost(x)) return {};
    auto const h = grid.widths(grid.metrics_at(x));
    Tensor directional{};
    for (int d = 0; d < 3; ++d) {
        auto a = x, b = x;
        if (grid.periodic[d] || a[d] > 0) --a[d];
        if (grid.periodic[d] || b[d] < grid.size[d]-1) ++b[d];
        auto const lo = grid.velocity(a), hi = grid.velocity(b);
        for (int c = 0; c < 3; ++c) directional[c][d] = (hi[c]-lo[c])/((b[d]-a[d])*h[d]);
    }
    Tensor gradient{}, strain{};
    for (int c = 0; c < 3; ++c) {
        gradient[c][0] = directional[c][0]+Real(0.23)*directional[c][2];
        gradient[c][1] = directional[c][1]-Real(0.37)*gradient[c][0];
        gradient[c][2] = directional[c][2];
    }
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) strain[a][b] = 0.5*(gradient[a][b]+gradient[b][a]);
    }
    return strain;
}

Vec contravariant(WarpedGrid const& grid, Index const& x, Vec const& u)
{
    const auto h = grid.widths(grid.metrics_at(x));
    const Real v = h[0]*h[1]*h[2];
    return {(u[0]-Real(0.37)*u[1])*v/h[0],u[1]*v/h[1],
            (u[2]+Real(0.23)*(u[0]-Real(0.37)*u[1]))*v/h[2]};
}

GpuArray<Real,2> reference_germano(WarpedGrid const& grid, Index const& x, bool ik)
{
    constexpr Real simpson[] = {Real(1)/6,Real(2)/3,Real(1)/6};
    Vec mean_u{}, mean_U{};
    Tensor correlation{}, filtered_s{}, filtered_abs_s{};
    Real test_volume = 0;
    for (int k = 0; k < 3; ++k) {
        for (int j = 0; j < 3; ++j) {
            for (int i = 0; i < 3; ++i) {
                if (ik && j != 1) continue;
                Index const neighbor{x[0]+i-1,x[1]+j-1,x[2]+k-1};
                const Real weight = simpson[i]*simpson[k]*(ik ? 1 : simpson[j]);
                auto const u = grid.velocity(neighbor);
                auto const U = contravariant(grid,neighbor,u);
                auto const s = analytic_strain(grid,neighbor);
                const Real abs_s = tensor_magnitude(s);
                const Real volume_weight = Real(1)/(1 << ((i != 1)+(j != 1)+(k != 1)));
                test_volume += volume_weight*grid.jacobian(neighbor);
                for (int a = 0; a < 3; ++a) {
                    mean_U[a] += weight*U[a];
                    mean_u[a] += weight*u[a];
                    for (int b = 0; b < 3; ++b) {
                        correlation[a][b] += weight*U[a]*u[b];
                        filtered_s[a][b] += weight*s[a][b];
                        filtered_abs_s[a][b] += weight*s[a][b]*abs_s;
                    }
                }
            }
        }
    }
    const Real volume = grid.jacobian(x);
    const Real delta2 = std::pow(volume,Real(2)/3);
    const Real test_delta2 = std::pow(ik ? 5*volume : test_volume,Real(2)/3);
    const Real filtered_magnitude = tensor_magnitude(filtered_s);
    auto const h = grid.widths(x);
    Real lm = 0, mm = 0;
    for (int a = 0; a < 3; ++a) {
        Vec const leonard_scaled{
            (correlation[0][a]-mean_U[0]*mean_u[a])*h[0]/volume,
            (correlation[1][a]-mean_U[1]*mean_u[a])*h[1]/volume,
            (correlation[2][a]-mean_U[2]*mean_u[a])*h[2]/volume};
        // Multiplication by B in Cartesian space is equivalent to the
        // native contraction with the inverse-metric inner product.
        const Vec leonard{leonard_scaled[0]+Real(0.37)*leonard_scaled[1],
                          leonard_scaled[1],leonard_scaled[2]-Real(0.23)*leonard_scaled[0]};
        for (int b = 0; b < 3; ++b) {
            const Real m = delta2*filtered_abs_s[a][b]-test_delta2*filtered_magnitude*filtered_s[a][b];
            lm += leonard[b]*m;
            mm += m*m;
        }
    }
    return {lm,mm};
}

GpuArray<Real,2> reference_average(WarpedGrid const& grid, Index const& x, LESOptions const& options,
                                  bool type4, std::vector<Real> const& lm, std::vector<Real> const& mm)
{
    const bool local = options.average == LESAverage::Local;
    const bool ik = options.filter == LESFilter::IK;
    GpuArray<Real,2> sums{};
    Real total = 0;
    for (int k = 0; k < grid.size[2]; ++k) {
        for (int j = 0; j < grid.size[1]; ++j) {
            for (int i = 0; i < grid.size[0]; ++i) {
                Index const cell{i,j,k};
                Real w = 1;
                for (int d = 0; d < 3; ++d) {
                    int step = std::abs(cell[d]-x[d]);
                    if (grid.periodic[d]) step = std::min(step,grid.size[d]-step);
                    if (local) {
                        const bool average_axis = type4 ? d == 2 : (!ik || d != 1);
                        if (!average_axis && step != 0) w = 0;
                        if (average_axis) w *= step == 0 ? 4 : (step == 1 ? 1 : 0);
                    } else {
                        const bool average_axis =
                            (d == 0 && (options.average == LESAverage::I || options.average == LESAverage::IK)) ||
                            (d == 1 && options.average == LESAverage::J) ||
                            (d == 2 && (options.average == LESAverage::K || options.average == LESAverage::IK));
                        if (!average_axis && step != 0) w = 0;
                    }
                }
                if (local && !ik && !type4) w *= grid.jacobian(cell);
                const int entry = flat(grid.size,i,j,k);
                total += w;
                sums[0] += w*lm[entry];
                sums[1] += w*mm[entry];
            }
        }
    }
    if (local && (ik || type4)) total = type4 ? 6 : 36;
    return {sums[0]/total,sums[1]/total};
}

void check_dynamic(LESOptions const& options, Index const& periodic, bool type4, bool split)
{
    WarpedGrid grid;
    grid.periodic = periodic;
    const Box domain(IntVect(0),IntVect(grid.size[0]-1,grid.size[1]-1,grid.size[2]-1));
    const RealBox physical({0,0,0},{1,1,1});
    const Geometry geometry(domain,&physical,CoordSys::cartesian,periodic.data());
    BoxArray boxes(domain);
    if (split) boxes.maxSize(3);
    const DistributionMapping dm(boxes);
    MultiFab velocity(boxes,dm,3,1), volume(boxes,dm,1,0), jacobian(boxes,dm,1,0);
    for (MFIter mfi(velocity); mfi.isValid(); ++mfi) {
        auto const u = velocity.array(mfi), v = volume.array(mfi), jac = jacobian.array(mfi);
        ParallelFor(mfi.fabbox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            Index const index{i,j,k};
            const auto vel = grid.velocity(index);
            for (int c = 0; c < 3; ++c) u(i,j,k,c) = vel[c];
        });
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            const auto h = grid.widths(Index{i,j,k});
            jac(i,j,k) = h[0]*h[1]*h[2];
            v(i,j,k) = Real(1.2)*jac(i,j,k);
        });
    }
    Faces areas;
    Array<MultiFab const*,3> area{};
    for (int d = 0; d < 3; ++d) {
        areas[d].define(convert(boxes,IntVect::TheDimensionVector(d)),dm,3,1);
        area[d] = &areas[d];
        for (MFIter mfi(areas[d]); mfi.isValid(); ++mfi) {
            auto const surface = areas[d].array(mfi);
            ParallelFor(mfi.fabbox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                auto const a = grid.area(Index{i,j,k},d);
                for (int c = 0; c < 3; ++c) surface(i,j,k,c) = a[c];
            });
        }
    }

    LESWorkspace work(options);
    work.native_type4_outlet = type4;
    freeze_les_model(velocity,area,volume,geometry,&jacobian,work);

    std::vector<Real> lm(grid.count), mm(grid.count), magnitude(grid.count), cs2(grid.count), nut(grid.count);
    std::vector<Real> stress(6*grid.count);
    const bool ik = options.filter == LESFilter::IK;
    for (int k = 0; k < grid.size[2]; ++k) {
        for (int j = 0; j < grid.size[1]; ++j) {
            for (int i = 0; i < grid.size[0]; ++i) {
                auto const pair = reference_germano(grid,Index{i,j,k},ik);
                const int n = flat(grid.size,i,j,k);
                lm[n] = pair[0];
                mm[n] = pair[1];
            }
        }
    }
    Real modeled_dissipation = 0;
    for (int k = 0; k < grid.size[2]; ++k) {
        for (int j = 0; j < grid.size[1]; ++j) {
            for (int i = 0; i < grid.size[0]; ++i) {
                Index const cell{i,j,k};
                const int n = flat(grid.size,i,j,k);
                const auto averages = reference_average(grid,cell,options,type4,lm,mm);
                cs2[n] = std::clamp(0.5*averages[0]/(averages[1]+options.epsilon),Real(0),options.max_cs2);
                const auto s = analytic_strain(grid,cell);
                magnitude[n] = tensor_magnitude(s);
                const Real v = grid.jacobian(cell);
                nut[n] = cs2[n]*std::pow(v,Real(2)/3)*magnitude[n];
                modeled_dissipation += Real(1.2)*v*nut[n]*magnitude[n]*magnitude[n];
                int component = 0;
                for (int a = 0; a < 3; ++a) {
                    for (int b = a; b < 3; ++b) stress[6*n+component++] = 2*nut[n]*s[a][b];
                }
            }
        }
    }
    auto const& fields = work.diagnostics;
    compare(fields.lm,grid.size,lm,3.e-13,"curvilinear Germano LM");
    compare(fields.mm,grid.size,mm,5.e-12,"curvilinear Germano MM");
    compare(fields.cs2,grid.size,cs2,4.e-13,"dynamic averaged coefficient");
    compare(fields.strain_magnitude,grid.size,magnitude,3.e-13,"curvilinear strain");
    compare(fields.eddy_viscosity,grid.size,nut,5.e-13,"dynamic eddy viscosity");
    compare(fields.stress,grid.size,stress,3.e-12,"dynamic Cartesian stress");
    close(work.statistics.modeled_dissipation,modeled_dissipation,1.e-12,"dynamic modeled dissipation");
    require(work.statistics.cs2_max > 0 && work.statistics.eddy_viscosity_max > 0,
            "nonzero dynamic mode");
    if (options.max_cs2 < 1.e-4) close(work.statistics.cs2_max,options.max_cs2,0,"upper clipping");

    // Scaling velocity scales the Germano contractions by the fourth
    // power, with LM changing sign under velocity reversal.
    auto implicit_options = options;
    implicit_options.time_treatment = LESTimeTreatment::Implicit;
    LESWorkspace implicit(implicit_options);
    implicit.native_type4_outlet = type4;
    freeze_les_model(velocity,area,volume,geometry,&jacobian,implicit);
    auto trial_lm = lm, trial_mm = mm, trial_cs2 = cs2, trial_nut = nut;
    Real velocity_scale = 1;
    Real const old_work = implicit.statistics.modeled_dissipation;
    for (Real scale : {Real(0.16),Real(-2.75)}) {
        velocity.mult(scale,0,3,1);
        velocity_scale *= scale;
        const Real fourth = std::pow(velocity_scale,4);
        for (int c = 0; c < grid.count; ++c) {
            trial_lm[c] = lm[c]*std::copysign(fourth,velocity_scale);
            trial_mm[c] = mm[c]*fourth;
        }
        for (int k = 0; k < grid.size[2]; ++k) {
            for (int j = 0; j < grid.size[1]; ++j) {
                for (int i = 0; i < grid.size[0]; ++i) {
                    Index const cell{i,j,k};
                    const int n = flat(grid.size,i,j,k);
                    const auto averages = reference_average(grid,cell,options,type4,trial_lm,trial_mm);
                    trial_cs2[n] = std::clamp(0.5*averages[0]/(averages[1]+options.epsilon),
                                              Real(0),options.max_cs2);
                    trial_nut[n] = trial_cs2[n]*std::pow(grid.jacobian(cell),Real(2)/3)*
                        magnitude[n]*std::abs(velocity_scale);
                }
            }
        }
        update_les_trial(velocity,area,volume,geometry,&jacobian,implicit);
        compare(implicit.trial.cs2,grid.size,trial_cs2,4.e-13,"trial dynamic coefficient");
        compare(implicit.trial.eddy_viscosity,grid.size,trial_nut,5.e-13,"trial dynamic eddy viscosity");
    }
    compare(implicit.diagnostics.eddy_viscosity,grid.size,nut,5.e-13,"unchanged diagnostic eddy viscosity");
    close(implicit.statistics.modeled_dissipation,old_work,0,"unchanged old modeled dissipation");
}

void check_linear_model()
{
    constexpr int n = 5;
    const Box domain(IntVect(0),IntVect(n-1));
    const RealBox physical({0,0,0},{1,1.5,2});
    const int periodic[3]{0,0,0};
    const Geometry geometry(domain,&physical,CoordSys::cartesian,periodic);
    const auto h = geometry.CellSizeArray();
    const Real v = h[0]*h[1]*h[2];
    BoxArray boxes(domain);
    const DistributionMapping dm(boxes);
    MultiFab velocity(boxes,dm,3,1), volume(boxes,dm,1,0);
    volume.setVal(v);
    Faces areas;
    Array<MultiFab const*,3> area{};
    for (int d = 0; d < 3; ++d) {
        areas[d].define(convert(boxes,IntVect::TheDimensionVector(d)),dm,3,1);
        areas[d].setVal(0);
        areas[d].setVal(v/h[d],d,1,1);
        area[d] = &areas[d];
    }
    LESOptions options;
    options.model = LESModel::Smagorinsky;
    options.cs2 = 0.037;
    constexpr Real slope = 1.2;
    for (const bool rotation : {false,true}) {
        for (MFIter mfi(velocity); mfi.isValid(); ++mfi) {
            auto const u = velocity.array(mfi);
            ParallelFor(mfi.fabbox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                u(i,j,k,0) = slope*j*h[1];
                u(i,j,k,1) = rotation ? -slope*i*h[0] : 0;
                u(i,j,k,2) = 0;
            });
        }
        LESWorkspace work(options);
        freeze_les_model(velocity,area,volume,geometry,nullptr,work);
        const Real strain = rotation ? 0 : slope;
        const Real nut = options.cs2*std::pow(v,Real(2)/3)*strain;
        close(work.diagnostics.strain_magnitude.min(0),strain,1.e-14,"linear strain minimum");
        close(work.diagnostics.strain_magnitude.max(0),strain,1.e-14,"linear strain maximum");
        close(work.statistics.eddy_viscosity_min,nut,1.e-14,"linear eddy viscosity minimum");
        close(work.statistics.eddy_viscosity_max,nut,1.e-14,"linear eddy viscosity maximum");
        close(work.diagnostics.stress.min(1),nut*strain,1.e-14,"linear shear stress");
        close(work.statistics.modeled_dissipation,n*n*n*v*nut*strain*strain,1.e-13,
              "linear manufactured dissipation");
    }

    volume.setVal(-1);
    LESWorkspace invalid_volume(options);
    bool rejected = false;
    try {
        freeze_les_model(velocity,area,volume,geometry,nullptr,invalid_volume);
    } catch (std::runtime_error const&) {
        rejected = true;
    }
    require(rejected && !invalid_volume.frozen,"reject negative Jacobian before freezing");

    options.model = LESModel::Dynamic;
    options.cs2 = LESOptions{}.cs2;
    MultiFab bad_native(boxes,dm,1,0);
    bad_native.setVal(-1);
    volume.setVal(v);
    LESWorkspace invalid_native(options);
    rejected = false;
    try {
        freeze_les_model(velocity,area,volume,geometry,&bad_native,invalid_native);
    } catch (std::runtime_error const&) {
        rejected = true;
    }
    require(rejected && !invalid_native.frozen,"reject negative native Jacobian before the Germano contraction");

    areas[1].setVal(0);
    bad_native.setVal(v);
    LESWorkspace singular_basis(options);
    rejected = false;
    try {
        freeze_les_model(velocity,area,volume,geometry,&bad_native,singular_basis);
    } catch (std::runtime_error const&) {
        rejected = true;
    }
    require(rejected && !singular_basis.frozen,"reject singular inverse metric in the Germano contraction");

}

struct Fourier {
    static constexpr int n = 8;
    static constexpr Real theta = 2*pi/n;
    Vec h{}, area{};
    Vec amplitude{0.21,-0.19,0.33};
    Real volume = 0, scale = 0;

    Real viscosity(int i) const
    {
        const Real stretch = std::sin(theta)/h[0]*std::abs(std::cos(theta*i));
        return scale*stretch*std::sqrt(2*amplitude[0]*amplitude[0]+amplitude[1]*amplitude[1]+
                                       amplitude[2]*amplitude[2]);
    }

    Vec traction(int d, int i) const
    {
        if (d == 0) {
            const Real delta = 2*std::sin(theta/2)*std::cos(theta*(i-0.5))/h[0];
            const Real factor = 0.5*(viscosity(i-1)+viscosity(i))*area[0]*delta;
            return {factor*2*amplitude[0],factor*amplitude[1],factor*amplitude[2]};
        }
        const Real delta = std::sin(theta)*std::cos(theta*i)/h[0];
        return {viscosity(i)*area[d]*delta*amplitude[d],0,0};
    }

    Real acceleration(int direction, int i) const
    {
        Real a = (traction(0,i+1)[direction]-traction(0,i)[direction])/volume;
        if (direction == 0) a = 0.5*(a+(traction(0,i)[0]-traction(0,i-1)[0])/volume);
        return area[direction]*a;
    }
};

void check_frozen_momentum()
{
    Fourier wave;
    const Box domain(IntVect(0),IntVect(wave.n-1));
    const RealBox physical({0,0,0},{1,1.5,2});
    const int periodic[3]{1,1,1};
    const Geometry geometry(domain,&physical,CoordSys::cartesian,periodic);
    wave.h = geometry.CellSizeArray();
    wave.volume = wave.h[0]*wave.h[1]*wave.h[2];
    LESOptions options;
    options.model = LESModel::Smagorinsky;
    options.cs2 = 0.027;
    wave.scale = options.cs2*std::pow(wave.volume,Real(2)/3);
    BoxArray boxes(domain);
    boxes.maxSize(3);
    const DistributionMapping dm(boxes);
    MultiFab velocity(boxes,dm,3,2), volume(boxes,dm,1,1);
    volume.setVal(wave.volume);
    Faces flux, areas, coefficients, target, result, inviscid;
    Array<MultiFab const*,3> f{}, s{}, q{};
    Array<MultiFab*,3> prescribed{}, rate{}, advective{};
    for (int d = 0; d < 3; ++d) {
        wave.area[d] = wave.volume/wave.h[d];
        const auto faces = convert(boxes,IntVect::TheDimensionVector(d));
        areas[d].define(faces,dm,3,2);
        coefficients[d].define(faces,dm,3,0);
        flux[d].define(faces,dm,1,0);
        target[d].define(faces,dm,1,0);
        result[d].define(faces,dm,1,0);
        inviscid[d].define(faces,dm,1,0);
        areas[d].setVal(0);
        areas[d].setVal(wave.area[d],d,1,2);
        coefficients[d].setVal(0);
        coefficients[d].setVal(wave.area[d],d,1,0);
        for (MFIter mfi(flux[d]); mfi.isValid(); ++mfi) {
            auto const face = flux[d].array(mfi);
            const Real phase = d == 0 ? -wave.theta*0.5 : 0;
            const Real amplitude = wave.area[d]*wave.amplitude[d]/std::cos(phase);
            ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                face(i,j,k) = amplitude*std::sin(wave.theta*i+phase);
            });
        }
        flux[d].OverrideSync(geometry.periodicity());
        f[d] = &flux[d];
        s[d] = &areas[d];
        q[d] = &coefficients[d];
        prescribed[d] = &target[d];
        rate[d] = &result[d];
        advective[d] = &inviscid[d];
    }

    GeneralMomentumWorkspace scratch;
    LESWorkspace work(options);
    GeneralVelocityBoundaryData const boundary{};
    auto momentum = [&](Array<MultiFab*,3> const& output, LESWorkspace* les, bool old = false) {
        compute_general_momentum(f,s,q,volume,geometry,boundary,0,velocity,prescribed,output,&scratch,
                                 nullptr,nullptr,les,old);
    };

    bool rejected = false;
    try {
        momentum(rate,&work);
    } catch (std::invalid_argument const&) {
        rejected = true;
    }
    require(rejected,"LES trial must have frozen coefficients");
    momentum(rate,&work,true);
    require(work.statistics.discrete_work < -1.e-5 && work.statistics.modeled_dissipation > 1.e-5,
            "nonzero pure eddy-viscous dissipation");
    close(work.statistics.boundary_work,0,0,"periodic boundary work");
    close(work.statistics.work_residual,0,5.e-16,"conservative periodic work");
    for (int d = 0; d < 3; ++d) {
        Index shape{wave.n,wave.n,wave.n};
        ++shape[d];
        std::vector<Real> expected(3*shape[0]*shape[1]*shape[2]);
        for (int k = 0; k < shape[2]; ++k) {
            for (int j = 0; j < shape[1]; ++j) {
                for (int i = 0; i < shape[0]; ++i) {
                    auto const force = wave.traction(d,i);
                    for (int c = 0; c < 3; ++c) expected[3*flat(shape,i,j,k)+c] = force[c];
                }
            }
        }
        compare(work.diagnostics.traction[d],shape,expected,2.e-15,"SGS-only integrated traction");
    }

    auto check_rate = [&](Real multiplier) {
        momentum(advective,nullptr);
        for (int d = 0; d < 3; ++d) {
            MultiFab::Subtract(result[d],inviscid[d],0,0,1,0);
            Index shape{wave.n,wave.n,wave.n};
            ++shape[d];
            std::vector<Real> expected(shape[0]*shape[1]*shape[2]);
            Real maximum = 0;
            for (int k = 0; k < shape[2]; ++k) {
                for (int j = 0; j < shape[1]; ++j) {
                    for (int i = 0; i < shape[0]; ++i) {
                        const Real value = multiplier*wave.acceleration(d,i);
                        expected[flat(shape,i,j,k)] = value;
                        maximum = std::max(maximum,std::abs(value));
                    }
                }
            }
            require(maximum > 1.e-5,"nonzero SGS contribution to every momentum component");
            compare(result[d],shape,expected,6.e-15,"SGS-only integrated face rate");
        }
    };
    check_rate(1);

    const Real original_maximum = work.statistics.eddy_viscosity_max;
    work.release_snapshot();
    require(work.frozen && work.diagnostics.eddy_viscosity.isDefined() &&
            !work.diagnostics.traction[0].isDefined(),"retire old snapshot and preserve frozen coefficient");
    constexpr Real trial_scale = -1.7;
    for (auto& face : flux) face.mult(trial_scale);
    momentum(rate,&work);
    check_rate(trial_scale);
    close(work.statistics.eddy_viscosity_max,original_maximum,0,"trial does not republish statistics");

    rejected = false;
    try {
        measure_les_work(velocity,geometry,boundary,work);
    } catch (std::invalid_argument const&) {
        rejected = true;
    }
    require(rejected,"released traction cannot be audited");

    // Give horizontal and vertical velocity different phases so the outer
    // traction does nonzero work. The lower boundary has zero face velocity.
    const int open_periodic[3]{1,1,0};
    const Geometry open_geometry(domain,&physical,CoordSys::cartesian,open_periodic);
    GeneralVelocityBoundaryData open_boundary{};
    open_boundary.type[4] = GeneralVelocityBoundary::NoSlipWall;
    open_boundary.type[5] = GeneralVelocityBoundary::Outflow;
    LESWorkspace open(options);
    for (int d = 0; d < 3; ++d) {
        for (MFIter mfi(flux[d]); mfi.isValid(); ++mfi) {
            auto const face = flux[d].array(mfi);
            const Real phase = d == 0 ? -wave.theta*0.5 : 0;
            const Real amplitude = wave.area[d]*wave.amplitude[d]/std::cos(phase);
            ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                const Real x = wave.theta*i+phase;
                face(i,j,k) = amplitude*(d == 0 ? std::cos(x) : std::sin(x));
            });
        }
        flux[d].OverrideSync(open_geometry.periodicity());
    }
    compute_general_momentum(f,s,q,volume,open_geometry,open_boundary,0,velocity,prescribed,rate,&scratch,
                             nullptr,nullptr,&open,true);
    Real outlet_work = 0;
    for (int i = 0; i < wave.n; ++i) {
        const Real phase = wave.theta*i;
        const Real derivative = std::sin(wave.theta)/wave.h[0];
        const Real dx = -wave.amplitude[0]*std::sin(phase)*derivative;
        const Real dy = wave.amplitude[1]*std::cos(phase)*derivative;
        const Real dz = wave.amplitude[2]*std::cos(phase)*derivative;
        const Real nut = wave.scale*std::sqrt(2*dx*dx+dy*dy+dz*dz);
        outlet_work += wave.n*wave.amplitude[0]*std::cos(phase)*wave.area[2]*nut*dz;
    }
    require(outlet_work > 1.e-5,"nonzero analytical SGS outlet work");
    close(open.statistics.outlet_work,outlet_work,1.e-15,"analytical SGS outlet work");
    close(open.statistics.boundary_work,outlet_work,1.e-15,"stationary wall SGS work");
    close(open.statistics.work_residual,0,5.e-16,"open-boundary conservative work");

    MultiFab wall_distance(boxes,dm,1,0);
    const Real dz = wave.h[2];
    for (MFIter mfi(wall_distance); mfi.isValid(); ++mfi) {
        auto const distance = wall_distance.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            distance(i,j,k) = (k+0.5)*dz;
        });
    }
    auto limited_options = options;
    limited_options.cs2 = 0.25;
    LESWorkspace unlimited(limited_options);
    compute_general_momentum(f,s,q,volume,open_geometry,open_boundary,0,velocity,prescribed,rate,&scratch,
                             nullptr,nullptr,&unlimited,true);
    limited_options.wall_treatment = LESWallTreatment::MixingLength;
    LESWorkspace limited(limited_options,&wall_distance);
    compute_general_momentum(f,s,q,volume,open_geometry,open_boundary,0,velocity,prescribed,rate,&scratch,
                             nullptr,nullptr,&limited,true);
    MultiFab error(boxes,dm,2,0);
    const Real grid_length_squared = options.cs2*std::pow(wave.volume,Real(2)/3);
    const Real limited_grid_length_squared = grid_length_squared*limited_options.cs2/options.cs2;
    for (MFIter mfi(error); mfi.isValid(); ++mfi) {
        auto const err = error.array(mfi);
        auto const dist = wall_distance.const_array(mfi);
        auto const strain = unlimited.diagnostics.strain_magnitude.const_array(mfi);
        auto const nut = limited.diagnostics.eddy_viscosity.const_array(mfi);
        auto const old_nut = unlimited.diagnostics.eddy_viscosity.const_array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            const Real length = 0.41*dist(i,j,k);
            err(i,j,k,0) = nut(i,j,k)-amrex::min(limited_grid_length_squared,length*length)*strain(i,j,k);
            err(i,j,k,1) = old_nut(i,j,k)-nut(i,j,k);
        });
    }
    close(error.norm0(0),0,6.e-15,"physical wall mixing-length cap");
    require(error.max(1) > 1.e-3,"near-wall fixture activates the mixing-length cap");
    auto const& limited_traction = limited.diagnostics.traction[2];
    iMultiFab wall_faces(limited_traction.boxArray(),dm,1,0);
    for (MFIter mfi(wall_faces); mfi.isValid(); ++mfi) {
        auto const mask = wall_faces.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            mask(i,j,k) = k == 0;
        });
    }
    for (int c = 0; c < 3; ++c) {
        close(limited_traction.norm0(wall_faces,c),0,0,"zero SGS traction at a no-slip wall");
    }
    auto const& unlimited_traction = unlimited.diagnostics.traction[2];
    require(unlimited_traction.norm0(wall_faces,0) > 1.e-4,"unlimited fixture has nonzero wall traction");
    close(limited.statistics.outlet_work,unlimited.statistics.outlet_work,2.e-15,
          "inactive cap preserves outlet SGS work");
    close(limited.statistics.work_residual,0,2.e-15,"wall-limited discrete work identity");

    wall_distance.setVal(-1);
    LESWorkspace bad_distance(limited_options,&wall_distance);
    rejected = false;
    try {
        compute_general_momentum(f,s,q,volume,open_geometry,open_boundary,0,velocity,prescribed,rate,&scratch,
                                 nullptr,nullptr,&bad_distance,true);
    } catch (std::invalid_argument const&) {
        rejected = true;
    }
    require(rejected,"negative wall distance was accepted");

}

void check_dynamic_modes()
{
    LESOptions options;
    options.model = LESModel::Dynamic;
    check_dynamic(options,{1,1,1},false,true);
    check_dynamic(options,{1,0,0},true,true);
    check_dynamic(options,{1,0,0},false,false);
    options.filter = LESFilter::IK;
    check_dynamic(options,{1,0,0},false,true);
    options.max_cs2 = 1.e-6;
    check_dynamic(options,{1,0,0},true,false);
    options.max_cs2 = 0.5;
    for (auto average : {LESAverage::I,LESAverage::J,LESAverage::K,LESAverage::IK}) {
        options.average = average;
        check_dynamic(options,{1,0,0},false,true);
    }
    options.filter = LESFilter::Full;
    options.average = LESAverage::IK;
    check_dynamic(options,{1,0,0},false,false);
}
} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        check_native_areas();
        check_linear_model();
        check_frozen_momentum();
        check_dynamic_modes();
        amrex::Print() << "LES strain, conservative traction, frozen trials and Germano filters verified\n";
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
