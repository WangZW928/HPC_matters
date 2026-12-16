#include "AVWiSGeneralPressureSolve.H"
#include "AVWiSPressureTwofold.H"

#include <AMReX.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_Print.H>
#include <AMReX_ParmParse.H>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using amrex::Real;
constexpr Real wave = 6.2831853071795864769;
constexpr Real amplitude = 0.04;

struct Sample {
    Real p, jacobian;
    amrex::GpuArray<Real,3> derivative;
    Real adjugate[3][3];
};

AMREX_GPU_HOST_DEVICE
Sample sample(Real x, Real y, Real z)
{
    Real const a = wave*amplitude*std::cos(wave*y);
    Real const b = wave*amplitude*std::cos(wave*z);
    Real const c = wave*amplitude*std::cos(wave*x);
    Real const X = wave*(x+amplitude*std::sin(wave*y));
    Real const Y = wave*(y+amplitude*std::sin(wave*z));
    Real const Z = wave*(z+amplitude*std::sin(wave*x));
    Real const dx = wave*std::cos(X), dy = -0.7*wave*std::sin(Y), dz = 0.3*wave*std::cos(Z);
    return {std::sin(X)+0.7*std::cos(Y)+0.3*std::sin(Z),1+a*b*c,
        {dx+c*dz,a*dx+dy,b*dy+dz},{{1,-a,a*b},{b*c,1,-b},{-c,c*a,1}}};
}

void check(bool ok, char const* why)
{
    if (!ok) throw std::runtime_error(why);
}

bool converged(GeneralPressureSolveResult const& result)
{
    return result.status == GeneralPressureSolveResult::Status::Converged;
}

void fill_integrated_rhs(amrex::Array<amrex::MultiFab const*,3> const& face,
                         Real dt, amrex::MultiFab& rhs)
{
    for (amrex::MFIter mfi(rhs,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const out = rhs.array(mfi);
        auto const x = face[0]->const_array(mfi);
        auto const y = face[1]->const_array(mfi);
        auto const z = face[2]->const_array(mfi);
        amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            out(i,j,k) = -((x(i+1,j,k)-x(i,j,k))+(y(i,j+1,k)-y(i,j,k))+
                           (z(i,j,k+1)-z(i,j,k)))/dt;
        });
    }
}

Real run(int n, bool periodic, bool exercise_flux,
         GeneralPressurePreconditioner preconditioner)
{
    amrex::Box const domain({0,0,0},{n-1,n-1,n-1});
    amrex::RealBox const unit({0,0,0},{1,1,1});
    amrex::Array<int,3> const periods = periodic ? amrex::Array<int,3>{1,1,1} :
                                                  amrex::Array<int,3>{0,0,0};
    amrex::Geometry const geometry(domain,&unit,0,periods.data());
    auto const h = geometry.CellSizeArray();
    Real const logical_volume = h[0]*h[1]*h[2];
    amrex::BoxArray boxes(domain);
    boxes.maxSize(4);
    amrex::DistributionMapping const dm(boxes);
    amrex::MultiFab volume(boxes,dm,1,0), exact(boxes,dm,1,2), p(boxes,dm,1,2);
    amrex::MultiFab rhs(boxes,dm,1,0), residual(boxes,dm,1,0);
    for (amrex::MFIter mfi(exact,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const u = exact.array(mfi);
        auto const v = volume.array(mfi);
        auto const f = rhs.array(mfi);
        amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            auto const data = sample((i+0.5)*h[0],(j+0.5)*h[1],(k+0.5)*h[2]);
            u(i,j,k) = data.p;
            v(i,j,k) = logical_volume*data.jacobian;
            f(i,j,k) = v(i,j,k)*wave*wave*data.p;
        });
    }
    exact.FillBoundary(geometry.periodicity());

    GeneralPressureBoundaryData boundary;
    if (!periodic) boundary.type[0] = GeneralPressureBoundary::Dirichlet;
    amrex::Array<amrex::MultiFab,3> metric;
    amrex::Array<amrex::MultiFab,6> data;
    amrex::Array<amrex::MultiFab const*,3> coefficients{};
    for (int d = 0; d < 3; ++d) {
        auto const faces = amrex::convert(boxes,amrex::IntVect::TheDimensionVector(d));
        metric[d].define(faces,dm,3,0);
        coefficients[d] = &metric[d];
        for (int side = 0; side < 2; ++side) {
            data[2*d+side].define(faces,dm,1,2);
            if (!periodic) boundary.value[2*d+side] = &data[2*d+side];
        }
        for (amrex::MFIter mfi(metric[d],amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const q = metric[d].array(mfi);
            auto const low = data[2*d].array(mfi);
            auto const high = data[2*d+1].array(mfi);
            amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                auto const m = sample((i+(d != 0 ? 0.5 : 0))*h[0],
                                      (j+(d != 1 ? 0.5 : 0))*h[1],
                                      (k+(d != 2 ? 0.5 : 0))*h[2]);
                Real gradient = 0;
                for (int t = 0; t < 3; ++t) {
                    Real coefficient = 0;
                    for (int l = 0; l < 3; ++l) coefficient += m.adjugate[d][l]*m.adjugate[t][l];
                    coefficient *= logical_volume/(h[d]*m.jacobian);
                    q(i,j,k,t) = coefficient;
                    gradient += coefficient*m.derivative[t];
                }
                low(i,j,k) = d == 0 ? m.p : -gradient;
                high(i,j,k) = gradient;
            });
        }
        metric[d].OverrideSync(geometry.periodicity());
        data[2*d].FillBoundary(geometry.periodicity());
        data[2*d+1].FillBoundary(geometry.periodicity());
    }

    GeneralPressureSolveOptions const options{1200,1e-10,0,preconditioner};
    GeneralPressureWorkspace pressure_workspace;
    auto result = solve_general_pressure(rhs,volume,coefficients,geometry,boundary,options,p,
                                         exercise_flux ? &pressure_workspace : nullptr);
    amrex::Print() << "n=" << n << " periodic=" << periodic << " iterations=" << result.iterations
                   << " status=" << static_cast<int>(result.status)
                   << " residual=" << result.residual_l2 << '\n';
    check(converged(result),"manufactured pressure solve did not converge");

    amrex::MultiFab zero(boxes,dm,1,2);
    zero.setVal(0);
    apply_general_pressure_boundary_operator(zero,coefficients,geometry,boundary,residual);
    amrex::MultiFab::Subtract(residual,rhs,0,0,1,0);
    Real const effective_rhs_norm = residual.norm2(0);

    p.FillBoundary(geometry.periodicity());
    apply_general_pressure_boundary_operator(p,coefficients,geometry,boundary,residual);
    amrex::MultiFab::Subtract(residual,rhs,0,0,1,0);
    check(residual.norm2(0) <= 1e-10*effective_rhs_norm,
          "independent true pressure residual failed tolerance");
    amrex::MultiFab::Copy(residual,p,0,0,1,0);
    amrex::MultiFab::Subtract(residual,exact,0,0,1,0);
    if (periodic) {
        check(std::abs(amrex::MultiFab::Dot(p,0,volume,0,1,0)) < 1e-12,"periodic pressure gauge");
        residual.plus(-amrex::MultiFab::Dot(residual,0,volume,0,1,0)/volume.sum(0),0,1,0);
    }
    auto const error = residual.norm2(0)/std::sqrt(Real(domain.numPts()));

    if (!exercise_flux) return error;
    check(result.preconditioner_builds == 1 && result.preconditioner_reuses == 0,
          "first pressure solve did not build its workspace");
    amrex::MultiFab comparison_load(boxes,dm,1,0), cached(boxes,dm,1,2), uncached(boxes,dm,1,2);
    amrex::MultiFab::Copy(comparison_load,rhs,0,0,1,0);
    comparison_load.mult(0.75,0,1,0);
    auto check_workspace = [&](amrex::Geometry const& geom, int builds, int reuses) {
        cached.setVal(42);
        uncached.setVal(42);
        auto const warm = solve_general_pressure(comparison_load,volume,coefficients,geom,
                                                  boundary,options,cached,&pressure_workspace);
        auto const cold = solve_general_pressure(comparison_load,volume,coefficients,geom,
                                                  boundary,options,uncached);
        check(converged(warm) && converged(cold) && warm.preconditioner_builds == builds &&
              warm.preconditioner_reuses == reuses && cold.preconditioner_builds == 1 &&
              std::isfinite(warm.preconditioner_setup_seconds), "invalid pressure workspace setup");
        amrex::MultiFab::Subtract(cached,uncached,0,0,1,2);
        check(cached.norm0(0,2) < 1e-12,
              "workspace pressure or ghosts differ from the uncached solve");
    };

    check_workspace(geometry,0,1);
    // Both affine boundary values and the integrated load may vary with time.
    data[0].mult(0.9,0,1,2);
    check_workspace(geometry,0,1);
    data[0].mult(1/0.9,0,1,2);

    // An in-place update of a transverse metric must invalidate the prepared
    // operator even though the pointers and diagonal normal weights agree.
    amrex::MultiFab metric_before(metric[0].boxArray(),dm,3,0);
    amrex::MultiFab::Copy(metric_before,metric[0],0,0,3,0);
    metric[0].mult(1.25,1,1,0);
    check_workspace(geometry,1,0);
    amrex::MultiFab::Copy(metric[0],metric_before,0,0,3,0);
    check_workspace(geometry,1,0);

    if (preconditioner == GeneralPressurePreconditioner::GeometricMG) {
        metric[0].mult(1.25,0,1,0);
        check_workspace(geometry,1,0);
        amrex::MultiFab::Copy(metric[0],metric_before,0,0,3,0);
        check_workspace(geometry,1,0);
    }

    amrex::RealBox larger({0,0,0},{2,1,1});
    amrex::Geometry const stretched(domain,&larger,0,periods.data());
    check_workspace(stretched,1,0);
    check_workspace(geometry,1,0);

    amrex::BoxArray other_boxes(domain);
    amrex::DistributionMapping other_dm(other_boxes);
    amrex::MultiFab other_load(other_boxes,other_dm,1,0), other_volume(other_boxes,other_dm,1,0);
    amrex::MultiFab other_cached(other_boxes,other_dm,1,2);
    amrex::Array<amrex::MultiFab,3> other_metrics;
    amrex::Array<amrex::MultiFab,6> other_values;
    amrex::Array<amrex::MultiFab const*,3> other_coefficients{};
    auto other_boundary = boundary;
    other_load.ParallelCopy(comparison_load,0,0,1);
    other_volume.ParallelCopy(volume,0,0,1);
    for (int d = 0; d < 3; ++d) {
        auto const faces = amrex::convert(other_boxes,amrex::IntVect::TheDimensionVector(d));
        other_metrics[d].define(faces,other_dm,3,0);
        other_metrics[d].ParallelCopy(metric[d],0,0,3);
        other_coefficients[d] = &other_metrics[d];
        for (int s = 2*d; s < 2*d+2; ++s) {
            other_values[s].define(faces,other_dm,1,2);
            other_values[s].ParallelCopy(data[s],0,0,1);
            other_boundary.value[s] = &other_values[s];
        }
    }
    auto const relaid = solve_general_pressure(other_load,other_volume,other_coefficients,geometry,
                                                other_boundary,options,other_cached,&pressure_workspace);
    check(converged(relaid) && relaid.preconditioner_builds == 1 &&
          relaid.preconditioner_reuses == 0, "pressure box layout change did not rebuild");
    check_workspace(geometry,1,0);
    p.setVal(7);
    amrex::MultiFab destination_alias(p,amrex::make_alias,0,1);
    auto const rejects_alias = [&](amrex::MultiFab const& load, amrex::MultiFab const& volumes) {
        try {
            solve_general_pressure(load,volumes,coefficients,geometry,boundary,options,destination_alias);
        } catch (std::invalid_argument const&) {
            return p.min(0,2) == 7 && p.max(0,2) == 7;
        }
        return false;
    };
    check(rejects_alias(p,volume) && rejects_alias(rhs,p),"aliased pressure destination must remain intact");
    auto fail = solve_general_pressure(rhs,volume,coefficients,geometry,boundary,{0,1e-10,0,preconditioner},p);
    check(fail.status == GeneralPressureSolveResult::Status::IterationLimit &&
          p.min(0,2) == 7 && p.max(0,2) == 7,"failed solve changed destination");
    if (preconditioner == GeneralPressurePreconditioner::GeometricMG) {
        fail = solve_general_pressure(rhs,volume,coefficients,geometry,boundary,
                                      {1,1e-14,0,preconditioner},p,&pressure_workspace);
        check(fail.status == GeneralPressureSolveResult::Status::IterationLimit &&
              fail.iterations == 1 && fail.preconditioner_reuses == 1 &&
              p.min(0,2) == 7 && p.max(0,2) == 7,
              "pressure solve must roll back after an incomplete multigrid-preconditioned iteration");
        check_workspace(geometry,0,1);
    }

    // Change the low-x boundary to Neumann and derive the discrete projection
    // from a known pressure correction and a target with a prescribed z flow.
    boundary.type[0] = GeneralPressureBoundary::Neumann;
    boundary.value[0] = nullptr;
    constexpr Real dt = 0.1;
    Real const flow = 0.2*h[0]*h[1];
    amrex::Array<amrex::MultiFab,3> target, predicted, corrected;
    amrex::Array<amrex::MultiFab const*,3> target_view{}, predicted_view{}, corrected_view{};
    amrex::Array<amrex::MultiFab*,3> predicted_write{}, corrected_write{};
    for (int d = 0; d < 3; ++d) {
        auto const& faces = metric[d].boxArray();
        target[d].define(faces,dm,1,0);
        predicted[d].define(faces,dm,1,0);
        corrected[d].define(faces,dm,1,0);
        target[d].setVal(d == 2 ? -flow : 0);
        target_view[d] = &target[d];
        predicted_view[d] = &predicted[d];
        predicted_write[d] = &predicted[d];
        corrected_view[d] = &corrected[d];
        corrected_write[d] = &corrected[d];
    }
    correct_general_pressure_flux(exact,coefficients,geometry,boundary,target_view,dt,predicted_write);
    for (int d = 0; d < 3; ++d) {
        predicted[d].mult(-1,0,1,0);
        target[d].mult(-1,0,1,0);
        for (int side = 0; side < 2; ++side) {
            set_general_pressure_neumann_flux(predicted[d],target[d],geometry,d,side != 0,dt,data[2*d+side]);
            boundary.value[2*d+side] = &data[2*d+side];
        }
    }
    fill_integrated_rhs(predicted_view,dt,rhs);
    result = solve_general_pressure(rhs,volume,coefficients,geometry,boundary,options,p,&pressure_workspace);
    check(converged(result) && result.preconditioner_builds == 1 &&
          result.preconditioner_reuses == 0, "Neumann pressure type change did not rebuild");
    check(std::abs(amrex::MultiFab::Dot(p,0,volume,0,1,0)) < 1e-12,"Neumann pressure gauge");
    check(std::abs(result.integrated_compatibility_defect) < 1e-12,"Neumann compatibility defect");
    p.FillBoundary(geometry.periodicity());
    correct_general_pressure_flux(p,coefficients,geometry,boundary,predicted_view,dt,corrected_write);
    fill_integrated_rhs(corrected_view,dt,residual);
    check(residual.norm2(0) <= 2e-10*rhs.norm2(0),"corrected face net flux");
    for (int d = 0; d < 3; ++d) {
        amrex::MultiFab::Subtract(corrected[d],target[d],0,0,1,0);
        check(corrected[d].norm0(0) < 1e-10,"wall or specified inlet/outlet flux");
    }

    rhs.plus(0.01,0,1,0);
    p.setVal(7);
    fail = solve_general_pressure(rhs,volume,coefficients,geometry,boundary,options,p);
    check(fail.status == GeneralPressureSolveResult::Status::Incompatible &&
          std::abs(fail.integrated_compatibility_defect) > 0.01 &&
          p.min(0,2) == 7 && p.max(0,2) == 7,"incompatible pressure solve changed destination");
    return error;
}
constexpr int rounding_nx = 4;
constexpr int rounding_ny = 24;
constexpr int rounding_nz = 12;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real rounding_pressure_sample(int i,int j,int k) noexcept
{
    return 0.125*std::sin(wave*(k+0.5)/rounding_nz)+
           0.00017*std::cos(wave*(i+0.5)/rounding_nx)*std::cos(0.5*wave*(j+0.5)/rounding_ny);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real rounding_normal_weight(int j) noexcept
{
    return j == 1 || j == rounding_ny-1 ? 1536 : 512;
}

// The large wall-normal coefficients act on nearly equal pressures.
void check_compensated_projection(
    amrex::MultiFab const& high, VWiSPressureCompensation const& compensation,
    amrex::MultiFab const& volume, amrex::MultiFab const& rhs,
    amrex::Geometry const& geometry, Real tolerance)
{
    using namespace amrex;
    auto const& cells = high.boxArray();
    auto const& dm = high.DistributionMap();
    MultiFab residual(cells,dm,1,0);
    Array<MultiFab const*,3> gradient{};
    for (int d = 0; d < 3; ++d) gradient[d] = &compensation.gradient[d];
    fill_integrated_rhs(gradient,1,residual);
    MultiFab::Subtract(residual,rhs,0,0,1,0);
    check(residual.norm2(0) <= tolerance,"compensated gradient does not meet the original limit");
    const Real moment = MultiFab::Dot(high,0,volume,0,1,0)+MultiFab::Dot(compensation.low,0,volume,0,1,0);
    check(std::abs(moment/volume.sum(0)) < 1.e-15,"compensated pressure volume datum");

    for (MFIter mfi(residual,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto hi = high.const_array(mfi), lo = compensation.low.const_array(mfi);
        const auto error = residual.array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            error(i,j,k) = (hi(i,j,k)+lo(i,j,k))-hi(i,j,k);
        });
    }
    check(residual.norm0() == 0 && compensation.low.norm0() > 0,
          "compensated increment needs a nonzero, nonoverlapping low component");

    MultiFab pressure(cells,dm,1,1);
    pressure.setVal(0);
    Array<MultiFab,3> corrected;
    Array<MultiFab*,3> output{};
    Array<MultiFab const*,3> predicted{};
    for (int d = 0; d < 3; ++d) {
        corrected[d].define(gradient[d]->boxArray(),dm,1,0);
        corrected[d].setVal(0);
        output[d] = &corrected[d];
        predicted[d] = &corrected[d];
    }
    auto invalid_output = output;
    invalid_output[2] = nullptr;
    bool rejected = false;
    try {
        apply_compensated_vwis_increment(high,compensation,predicted,1,geometry,invalid_output,pressure);
    } catch (std::invalid_argument const&) {
        rejected = true;
    }
    check(rejected && pressure.norm0() == 0 &&
          corrected[0].norm0() == 0 && corrected[1].norm0() == 0,
          "invalid late face layout must be rejected before any pressure or flux is written");
    apply_compensated_vwis_increment(high,compensation,predicted,1,geometry,output,pressure);
    MultiFab::Subtract(pressure,high,0,0,1,0);
    check(pressure.norm0() == 0,"zero old pressure must receive the rounded normalized increment");
    for (int d = 0; d < 3; ++d) {
        MultiFab::Add(corrected[d],*gradient[d],0,0,1,0);
        check(corrected[d].norm0() == 0,"face correction did not use the audited gradient");
    }

    for (MFIter mfi(residual,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto error = residual.array(mfi);
        ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            const volatile Real half = 0.5*std::numeric_limits<Real>::epsilon();
            const Real sub = half*half;
            const Real above = vwis_pressure::rounded_sum(1,half,sub);
            const Real below = vwis_pressure::rounded_sum(1,half,-sub);
            const Real negative_above = vwis_pressure::rounded_sum(-1,-half,sub);
            const Real negative_below = vwis_pressure::rounded_sum(-1,-half,-sub);
            const auto split = vwis_pressure::two_sum(1,half);
            error(i,j,k) = (above == 1+2*half && below == 1 && negative_above == -1 &&
                            negative_below == -1-2*half && split.high == 1 && split.low == half) ? 0 : 1;
        });
    }
    check(residual.norm0() == 0,"pressure addition rounded the wrong side of the half-ULP tie");
}

// A small pressure storage error then dominates the final residual, even
// though most of the pressure variation is in the weak normal directions.
void check_anisotropic_rounding(bool empty_rank)
{
    amrex::Box const domain({0,0,0},{rounding_nx-1,rounding_ny-1,rounding_nz-1});
    amrex::RealBox const unit({0,0,0},{1,1,1});
    int const periods[3]{1,0,1};
    amrex::Geometry const geometry(domain,&unit,0,periods);
    amrex::BoxArray cells(domain);
    cells.maxSize(5);
    amrex::DistributionMapping const dm = empty_rank ?
        amrex::DistributionMapping(amrex::Vector<int>(cells.size(),0)) : amrex::DistributionMapping(cells);
    auto const h = geometry.CellSizeArray();
    amrex::MultiFab volume(cells,dm,1,0), pressure(cells,dm,1,2), rhs(cells,dm,1,0), residual(cells,dm,1,0);
    volume.setVal(h[0]*h[1]*h[2]);
    for (amrex::MFIter mfi(rhs); mfi.isValid(); ++mfi) {
        auto const f = rhs.array(mfi);
        amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            Real const p = rounding_pressure_sample(i,j,k);
            Real y = 0;
            if (j > 0) y += rounding_normal_weight(j)*(p-rounding_pressure_sample(i,j-1,k));
            if (j < rounding_ny-1) y += rounding_normal_weight(j+1)*(p-rounding_pressure_sample(i,j+1,k));
            // A balanced load prevents the exact discrete pressure from
            // being representable by the manufactured samples themselves.
            Real const balanced = j%2 == 0 ? 1e-7 : -1e-7;
            f(i,j,k) = (p-rounding_pressure_sample((i+rounding_nx-1)%rounding_nx,j,k))+
                       (p-rounding_pressure_sample((i+1)%rounding_nx,j,k))+
                       (p-rounding_pressure_sample(i,j,(k+rounding_nz-1)%rounding_nz))+
                       (p-rounding_pressure_sample(i,j,(k+1)%rounding_nz))+y+balanced;
        });
    }
    amrex::Array<amrex::MultiFab,3> metric;
    amrex::Array<amrex::MultiFab const*,3> coefficients;
    for (int d = 0; d < 3; ++d) {
        metric[d].define(amrex::convert(cells,amrex::IntVect::TheDimensionVector(d)),dm,3,0);
        coefficients[d] = &metric[d];
        metric[d].setVal(0);
        for (amrex::MFIter mfi(metric[d]); mfi.isValid(); ++mfi) {
            auto const q = metric[d].array(mfi);
            amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                q(i,j,k,d) = h[d]*(d == 1 ? rounding_normal_weight(j) : 1);
            });
        }
    }
    GeneralPressureBoundaryData bc;
    bc.tangential = GeneralPressureTangentialStencil::VWiS;
    bool recovery_accepted = false;
    bool recovery_rejected = false;
    bool compensated_accepted = false;
    GeneralPressureWorkspace workspace;
    // Compare acceptance and failure on the same anisotropic problem.
    // Sweeping its residual floor accommodates reduction and FMA rounding
    // across box layouts and CPU/GPU without altering any solver gate.
    for (Real tolerance : {Real(2e-13),Real(1.6e-13),Real(1.3e-13),
                           Real(1.1e-13),Real(8e-14),Real(5e-14)}) {
        GeneralPressureSolveOptions const options{500,0,tolerance,GeneralPressurePreconditioner::GeometricMG};
        pressure.setVal(7);
        auto const solved = solve_general_pressure(rhs,volume,coefficients,geometry,bc,options,pressure,&workspace);
        amrex::Print() << "anisotropic rounding tolerance=" << tolerance << " residual=" << solved.residual_l2
                       << " refine=" << solved.refinement_iterations << " trials=" << solved.rounding_trials << '\n';
        bool const used_recovery = solved.refinement_iterations > 0 && solved.rounding_trials > 0;
        check(solved.iterations <= options.max_iterations &&
              solved.refinement_iterations+solved.rounding_trials <= solved.iterations,
              "anisotropic pressure recovery exceeded its iteration budget");
        if (!converged(solved)) {
            check(pressure.min(0,2) == 7 && pressure.max(0,2) == 7,
                  "failed anisotropic pressure recovery changed output");
            recovery_rejected = recovery_rejected || used_recovery;
            if (used_recovery && !compensated_accepted && solved.iterations < options.max_iterations) {
                VWiSPressureCompensation compensated;
                auto const result =
                    solve_general_pressure(rhs,volume,coefficients,geometry,bc,options,pressure,&workspace,
                                           &compensated);
                amrex::Print() << "compensated pressure tolerance=" << tolerance
                               << " residual=" << result.residual_l2
                               << " accepted=" << result.compensated_increment << '\n';
                if (result.compensated_increment) {
                    check(converged(result) && result.single_residual_l2 > tolerance &&
                          result.residual_limit == tolerance && result.residual_l2 <= tolerance &&
                          result.iterations <= options.max_iterations,
                          "compensated result must use the original gate and remaining budget");
                    check_compensated_projection(pressure,compensated,volume,rhs,geometry,tolerance);
                    compensated_accepted = true;

                    auto budget = options;
                    budget.max_iterations = solved.iterations;
                    VWiSPressureCompensation withheld;
                    pressure.setVal(7);
                    auto const expired =
                        solve_general_pressure(rhs,volume,coefficients,geometry,bc,budget,pressure,&workspace,
                                               &withheld);
                    check(!converged(expired) && !expired.compensated_increment &&
                          expired.iterations == budget.max_iterations && !withheld.low.isDefined() &&
                          !withheld.gradient[0].isDefined() && pressure.min(0,2) == 7 && pressure.max(0,2) == 7,
                          "exhausted pressure budget must leave the destination and compensation empty");

                    amrex::MultiFab::Copy(residual,rhs,0,0,1,0);
                    residual.plus(0.01,0,1,0);
                    auto const incompatible =
                        solve_general_pressure(residual,volume,coefficients,geometry,bc,options,pressure,
                                               &workspace,&withheld);
                    check(incompatible.status == GeneralPressureSolveResult::Status::Incompatible &&
                          !withheld.low.isDefined() && pressure.min(0,2) == 7 && pressure.max(0,2) == 7,
                          "compensation must not make an incompatible original right-hand side acceptable");
                } else {
                    check(!converged(result) && !compensated.low.isDefined() &&
                          !compensated.gradient[0].isDefined() && pressure.min(0,2) == 7 && pressure.max(0,2) == 7,
                          "failed compensated solve changed its outputs");
                }
            }
            if (recovery_accepted && recovery_rejected && compensated_accepted) break;
            continue;
        }
        pressure.FillBoundary(geometry.periodicity());
        apply_general_pressure_boundary_operator(pressure,coefficients,geometry,bc,residual);
        amrex::MultiFab::Subtract(residual,rhs,0,0,1,0);
        check(residual.norm2(0) <= tolerance &&
              std::abs(amrex::MultiFab::Dot(pressure,0,volume,0,1,0)) < 1e-15,
              "accepted anisotropic pressure missed its true residual or gauge gate");
        recovery_accepted = recovery_accepted || used_recovery;
        if (recovery_accepted && recovery_rejected && compensated_accepted) break;
    }
    check(recovery_accepted && recovery_rejected && compensated_accepted,
          "anisotropic fixture missed scalar recovery, scalar failure, or compensated recovery");
}

}

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        amrex::ParmParse pp("avwis");
        std::string name = "diagonal";
        pp.query("pressure_preconditioner",name);
        check(name == "diagonal" || name == "normal_ldlt" || name == "boomer_amg" ||
              name == "geometric_mg",
              "unknown pressure preconditioner");
        auto preconditioner = GeneralPressurePreconditioner::Diagonal;
        if (name == "normal_ldlt") preconditioner = GeneralPressurePreconditioner::NormalLDLT;
        if (name == "boomer_amg") preconditioner = GeneralPressurePreconditioner::BoomerAMG;
        if (name == "geometric_mg") preconditioner = GeneralPressurePreconditioner::GeometricMG;
        if (preconditioner == GeneralPressurePreconditioner::GeometricMG) {
            bool empty_rank = false;
            pp.query("rounding_empty_rank",empty_rank);
            check_anisotropic_rounding(empty_rank);
        }
        Real const periodic = run(12,true,false,preconditioner);
        check(periodic < 0.05,"periodic pressure manufactured solution");
        Real const coarse = run(8,false,true,preconditioner);
        Real const medium = run(16,false,false,preconditioner);
        Real const fine = run(32,false,false,preconditioner);
        amrex::Print() << "mixed pressure MMS RMS " << coarse << ' ' << medium << ' ' << fine << '\n';
        check(coarse/medium > 3.2 && medium/fine > 3.2,"mixed pressure lacks second-order convergence");
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
