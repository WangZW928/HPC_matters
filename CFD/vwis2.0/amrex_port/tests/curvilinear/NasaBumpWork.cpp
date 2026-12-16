#include "NasaBumpWork.H"

#include "AVWiSGeneralMomentum.H"
#include "AVWiSMetricData.H"

#include <AMReX_Gpu.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_Reduce.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <ostream>
#include <stdexcept>

namespace bump_channel {
namespace {
using namespace amrex;
using Faces = Array<MultiFab,3>;
using FaceView = Array<MultiFab const*,3>;
using FaceWrite = Array<MultiFab*,3>;

FaceView read(Faces const& f)
{
    return {&f[0], &f[1], &f[2]};
}

FaceWrite write(Faces& f)
{
    return {&f[0], &f[1], &f[2]};
}

Faces face_storage(FaceView const& layout)
{
    Faces result;
    for (int d = 0; d < 3; ++d) {
        result[d].define(layout[d]->boxArray(), layout[d]->DistributionMap(), 1, 0);
    }
    return result;
}

Real face_max(FaceView const& faces)
{
    Real maximum = 0;
    for (auto const* f : faces) maximum = std::max(maximum,f->norm0(0));
    return maximum;
}

struct Power {
    Real value;
    Real absolute_sum;
};

Power evaluate_power(Faces const& rate, GeneralAdvanceGeometry const& grid,
                     MultiFab const& midpoint, MultiFab& cartesian_rate, Real scale = 1)
{
    reconstruct_general_cell_velocity(read(rate), grid.face_area, cartesian_rate);
    ReduceOps<ReduceOpSum,ReduceOpSum> reduce;
    ReduceData<Real,Real> data(reduce);
    using Tuple = decltype(data)::Type;
    for (MFIter mfi(midpoint, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const u = midpoint.const_array(mfi);
        auto const r = cartesian_rate.const_array(mfi);
        auto const vol = grid.cell_volume.const_array(mfi);
        reduce.eval(mfi.tilebox(), data, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> Tuple {
            Real const weight = scale*vol(i,j,k);
            Real const x = weight*u(i,j,k,0)*r(i,j,k,0);
            Real const y = weight*u(i,j,k,1)*r(i,j,k,1);
            Real const z = weight*u(i,j,k,2)*r(i,j,k,2);
            return {x+y+z, std::abs(x)+std::abs(y)+std::abs(z)};
        });
    }
    auto const values = data.value();
    Real sums[]{amrex::get<0>(values),amrex::get<1>(values)};
    ParallelDescriptor::ReduceRealSum(sums,2);
    if (!std::isfinite(sums[0]) || !std::isfinite(sums[1])) {
        throw std::runtime_error("non-finite sampled channel work");
    }
    return {sums[0],sums[1]};
}

// Restore the frozen predictor face while retaining the accepted type-4
// extrapolation/clipping/mass-repair impulse. Only high K receives that impulse.
void restore_outlet(Faces& predictor, Faces const& old, Faces& repair, Geometry const& geom, Real dt)
{
    int const high_k = geom.Domain().bigEnd(2)+1;
    for (MFIter mfi(predictor[2]); mfi.isValid(); ++mfi) {
        Box plane = mfi.validbox();
        if (plane.bigEnd(2) != high_k) continue;
        plane.setRange(2,high_k,1);
        auto const f = predictor[2].array(mfi);
        auto const before = old[2].const_array(mfi);
        auto const out = repair[2].array(mfi);
        ParallelFor(plane, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            out(i,j,k) = (f(i,j,k)-before(i,j,k))/dt;
            f(i,j,k) = before(i,j,k);
        });
    }
}
}

DiscreteWorkSample::DiscreteWorkSample(GeneralAdvanceState const& state,
                                       GeneralAdvanceGeometry const& grid,
                                       VWiSIncrementalHistory const* history)
{
    FaceView const flux{state.flux[0],state.flux[1],state.flux[2]};
    old_flux_ = face_storage(flux);
    for (int d = 0; d < 3; ++d) {
        MultiFab::Copy(old_flux_[d],*flux[d],0,0,1,0);
    }
    if (history && state.step > 0) {
        auto const& predecessor = history->previous_velocity;
        inlet_reference_.define(predecessor.boxArray(), predecessor.DistributionMap(), 3, 2);
        MultiFab::Copy(inlet_reference_,predecessor,0,0,3,0);
        inlet_reference_.FillBoundary(grid.geometry.periodicity());
    }
    zero_padded_restart_ = history && state.step == 0 && history->zero_padded_restart;
    zero_padded_outlet_corners_ = history && state.step == 0 && history->zero_padded_outlet_corners;
}

DiscreteWork DiscreteWorkSample::evaluate(
    GeneralAdvanceState const& state, GeneralAdvanceGeometry const& grid,
    GeneralVelocityBoundaryData const& velocity_bc, GeneralPressureBoundaryData pressure_bc,
    GeneralAdvanceOptions const& options, GeneralAdvanceResult const& result,
    VWiSIncrementalDiagnostics const* stages) const
{
    Real const dt = options.dt;
    auto const& geom = grid.geometry;
    auto const& boxes = state.velocity.boxArray();
    auto const& dm = state.velocity.DistributionMap();
    auto const old = read(old_flux_);
    FaceView const accepted{state.flux[0],state.flux[1],state.flux[2]};
    FaceView endpoint = accepted, coefficients{};
    Faces target = face_storage(old), pressure = face_storage(old), repair = face_storage(old);
    Faces convective = face_storage(old), viscous = face_storage(old);
    Faces increment = face_storage(old), defect = face_storage(old), predictor;
    for (int d = 0; d < 3; ++d) {
        coefficients[d] = &grid.vwis_face_metrics->pressure_coefficients[d];
        pressure[d].setVal(0);
        repair[d].setVal(0);
    }
    if (stages) {
        predictor = face_storage(old);
        for (int d = 0; d < 3; ++d) {
            MultiFab::Copy(predictor[d],stages->predictor_flux[d],0,0,1,0);
        }
        restore_outlet(predictor,old_flux_,repair,geom,dt);
        endpoint = read(predictor);
        pressure_bc = {};
        pressure_bc.tangential = GeneralPressureTangentialStencil::VWiS;
    }

    MultiFab old_velocity(boxes,dm,3,2), endpoint_velocity(boxes,dm,3,2);
    GeneralMomentumWorkspace momentum_workspace;
    auto const momentum = [&](FaceView const& f, Real nu, MultiFab& u, Faces& rate,
                              VWiSMomentumBoundaryData const* boundary) {
        compute_general_momentum(f,grid.face_area,coefficients,grid.cell_volume,geom,
            velocity_bc,nu,u,write(target),write(rate),&momentum_workspace,grid.vwis_face_metrics,boundary);
    };
    VWiSMomentumBoundaryData const old_boundary{
        inlet_reference_.isDefined() ? &inlet_reference_ : nullptr, zero_padded_restart_, zero_padded_outlet_corners_};
    momentum(old,0,old_velocity,convective,stages ? &old_boundary : nullptr);
    momentum(old,options.viscosity,old_velocity,viscous,stages ? &old_boundary : nullptr);
    VWiSMomentumBoundaryData const endpoint_boundary{&old_velocity};
    momentum(endpoint,0,endpoint_velocity,increment,stages ? &endpoint_boundary : nullptr);
    momentum(endpoint,options.viscosity,endpoint_velocity,defect,stages ? &endpoint_boundary : nullptr);

    Array<MultiFab,6> neumann;
    if (!stages) {
        for (int d = 0; d < 3; ++d) {
            if (geom.isPeriodic(d)) continue;
            for (int side = 0; side < 2; ++side) {
                int const index = 2*d+side;
                if (velocity_bc.type[index] == GeneralVelocityBoundary::Outflow) continue;
                neumann[index].define(old[d]->boxArray(),dm,1,0);
                // Both momentum endpoint rates vanish on prescribed normal
                // faces. The actual CN predictor preserves the incoming flux.
                set_general_pressure_neumann_flux(*old[d],target[d],geom,d,side != 0,dt,neumann[index]);
                pressure_bc.value[index] = &neumann[index];
            }
        }
    }
    if (stages && result.pressure.compensated_increment) {
        // CN uses the old pressure in its predictor and the compensated
        // increment in its projection. Both staged gradients are positive
        // in the logical normal and use homogeneous Neumann data.
        for (int d = 0; d < 3; ++d) {
            MultiFab::LinComb(pressure[d],-1,stages->old_pressure_gradient[d],0,
                              -1,stages->compensated_pressure_gradient[d],0,0,1,0);
        }
    } else {
        MultiFab p(boxes,dm,1,2);
        MultiFab::Copy(p,state.pressure,0,0,1,0);
        p.FillBoundary(geom.periodicity());
        // The ordinary incremental path uses the gradient of the published
        // P_old + phi to account for the total pressure impulse.
        correct_general_pressure_flux(p,coefficients,geom,pressure_bc,read(pressure),1,write(pressure));
    }

    int const outlet = geom.Domain().bigEnd(2)+1;
    for (int d = 0; d < 3; ++d) {
        bool const omit_outlet_momentum = stages && d == 2;
        for (MFIter mfi(convective[d]); mfi.isValid(); ++mfi) {
            auto const c = convective[d].array(mfi);
            auto const v = viscous[d].array(mfi);
            auto const change = increment[d].array(mfi);
            auto const remainder = defect[d].array(mfi);
            auto const old_f = old[d]->const_array(mfi);
            auto const new_f = accepted[d]->const_array(mfi);
            auto const g = pressure[d].const_array(mfi);
            auto const r = repair[d].const_array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (omit_outlet_momentum && k == outlet) {
                    // The native predictor pins the exterior K face. The
                    // operator still uses that old flux in adjacent-cell terms.
                    c(i,j,k) = 0;
                    v(i,j,k) = 0;
                } else {
                    Real const inviscid = 0.5*(c(i,j,k)+change(i,j,k));
                    v(i,j,k) = 0.5*(v(i,j,k)+remainder(i,j,k))-inviscid;
                    c(i,j,k) = inviscid;
                }
                Real const delta = new_f(i,j,k)-old_f(i,j,k);
                Real const rate = c(i,j,k)+v(i,j,k)+g(i,j,k)+r(i,j,k);
                change(i,j,k) = delta;
                remainder(i,j,k) = delta-dt*rate;
            });
        }
    }

    MultiFab midpoint(boxes,dm,3,0), cartesian_rate(boxes,dm,3,0);
    MultiFab::LinComb(midpoint,0.5,old_velocity,0,0.5,state.velocity,0,0,3,0);
    auto const kinetic_power = evaluate_power(increment,grid,midpoint,cartesian_rate,1/dt);
    auto const convection = evaluate_power(convective,grid,midpoint,cartesian_rate);
    auto const diffusion = evaluate_power(viscous,grid,midpoint,cartesian_rate);
    auto const pressure_power = evaluate_power(pressure,grid,midpoint,cartesian_rate);
    auto const repair_power = stages ? evaluate_power(repair,grid,midpoint,cartesian_rate) : Power{0,0};
    auto const defect_power = evaluate_power(defect,grid,midpoint,cartesian_rate,1/dt);

    constexpr Real eps = std::numeric_limits<Real>::epsilon();
    DiscreteWork work;
    work.kinetic_power = kinetic_power.value;
    work.convective_power = convection.value;
    work.viscous_power = diffusion.value;
    work.pressure_power = pressure_power.value;
    work.outlet_repair_power = repair_power.value;
    work.power_residual = work.kinetic_power-(work.convective_power+work.viscous_power+
                                               work.pressure_power+work.outlet_repair_power);
    work.face_defect_power = defect_power.value;
    work.face_defect_power_absolute_sum = defect_power.absolute_sum;
    work.face_equation_defect_linf = face_max(read(defect));
    work.face_roundoff_scale = face_max(old)+face_max(accepted)+dt*(face_max(read(convective))+
        face_max(read(viscous))+face_max(read(pressure))+face_max(read(repair)));
    work.face_equation_defect_limit = result.momentum_defect+64*eps*work.face_roundoff_scale;
    // Use componentwise absolute work to bound cancellation and the number of
    // cells to cover the reduction's worst-case accumulation depth.
    work.power_roundoff_scale = kinetic_power.absolute_sum+
        convection.absolute_sum+diffusion.absolute_sum+pressure_power.absolute_sum+
        repair_power.absolute_sum+defect_power.absolute_sum;
    work.power_roundoff_limit = 64*eps*static_cast<Real>(1+geom.Domain().numPts())*work.power_roundoff_scale;
    work.power_residual_limit = defect_power.absolute_sum+work.power_roundoff_limit;
    if (!(work.face_equation_defect_linf <= work.face_equation_defect_limit) ||
        !(std::abs(work.power_residual-work.face_defect_power) <= work.power_roundoff_limit) ||
        !(std::abs(work.power_residual) <= work.power_residual_limit) ||
        !std::isfinite(work.face_equation_defect_limit) || !std::isfinite(work.power_residual_limit)) {
        amrex::Print() << "channel work step " << state.step << " face defect="
                       << work.face_equation_defect_linf << " limit=" << work.face_equation_defect_limit
                       << " power residual=" << work.power_residual << " defect power=" << work.face_defect_power
                       << " roundoff=" << work.power_roundoff_limit << '\n';
        throw std::runtime_error("sampled channel work failed the discrete momentum balance");
    }
    return work;
}

void write_discrete_work(std::ostream& out, DiscreteWork const& work)
{
    out << "{\"kinetic_power\":" << work.kinetic_power << ",\"convective_power\":" << work.convective_power
        << ",\"viscous_power\":" << work.viscous_power << ",\"pressure_power\":" << work.pressure_power
        << ",\"outlet_repair_power\":" << work.outlet_repair_power
        << ",\"power_residual\":" << work.power_residual
        << ",\"face_defect_power\":" << work.face_defect_power
        << ",\"face_defect_power_absolute_sum\":" << work.face_defect_power_absolute_sum
        << ",\"face_equation_defect_linf\":" << work.face_equation_defect_linf
        << ",\"face_equation_defect_limit\":" << work.face_equation_defect_limit
        << ",\"face_roundoff_scale\":" << work.face_roundoff_scale
        << ",\"power_residual_limit\":" << work.power_residual_limit
        << ",\"power_roundoff_scale\":" << work.power_roundoff_scale
        << ",\"power_roundoff_limit\":" << work.power_roundoff_limit << '}';
}
}
