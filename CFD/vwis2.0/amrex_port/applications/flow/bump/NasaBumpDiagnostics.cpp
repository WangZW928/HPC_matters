#include "NasaBumpDiagnostics.H"
#include "NasaBumpWork.H"

#include <AMReX_GpuAtomic.H>
#include <AMReX_Math.H>
#include <AMReX_Reduce.H>

#include <cmath>
#include <ostream>
#include <stdexcept>

namespace bump_channel {
namespace {
using namespace amrex;

enum SumOffset {
    InletArea, OutletArea, InletPressureArea, OutletPressureArea, OutletBackflow,
    InvalidWallDistance, WallSums
};
enum WallOffset {
    Area, ForceX, ForceY, ForceZ, ShearX, ShearY, ShearZ, WallStride
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real area_magnitude(Array4<Real const> const& area, int i, int j, int k) noexcept
{
    Real const x = area(i,j,k,0);
    Real const y = area(i,j,k,1);
    Real const z = area(i,j,k,2);
    return std::sqrt(x*x+y*y+z*z);
}

// The NASA bump is extruded in I, so each J-wall quad is planar and its
// integrated area vector supplies the face area and outward unit normal.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void accumulate_wall(Real* sums, int i, int j, int k, bool upper, Real viscosity,
                     Array4<Real const> const& u, Array4<Real const> const& xyz,
                     Array4<Real const> const& center, Array4<Real const> const& area) noexcept
{
    int const face_j = upper ? j+1 : j;
    Real const face_area = area_magnitude(area,i,face_j,k);
    Real normal[3];
    Real distance = 0;
    for (int d = 0; d < 3; ++d) {
        normal[d] = (upper ? 1 : -1)*area(i,face_j,k,d)/face_area;
        Real const face_center = Real(0.25)*(xyz(i,face_j,k,d)+xyz(i+1,face_j,k,d)+
                                             xyz(i,face_j,k+1,d)+xyz(i+1,face_j,k+1,d));
        distance += (face_center-center(i,j,k,d))*normal[d];
    }
    if (!(distance > 0) || !Math::isfinite(distance)) {
        Gpu::Atomic::AddNoRet(sums+InvalidWallDistance, Real(1));
        return;
    }
    // At a stationary no-slip wall, approximate the velocity gradient by
    // g tensor n, using the one-sided outward normal secant g = -u_cc/d_n.
    // The fluid's viscous stress uses nu*(grad u + grad u^T) per unit density.
    Real const factor = -viscosity*face_area/distance;
    Real normal_velocity = 0;
    for (int d = 0; d < 3; ++d) normal_velocity += u(i,j,k,d)*normal[d];
    auto* const wall = sums + WallSums + (upper ? WallStride : 0);
    Gpu::Atomic::AddNoRet(wall+Area, face_area);
    for (int d = 0; d < 3; ++d) {
        Real const normal_component = normal_velocity*normal[d];
        Gpu::Atomic::AddNoRet(wall+ForceX+d, factor*(u(i,j,k,d)+normal_component));
        Gpu::Atomic::AddNoRet(wall+ShearX+d, factor*(u(i,j,k,d)-normal_component));
    }
}

template<class Values>
void write_array(std::ostream& out, Values const& values)
{
    out << '[';
    for (decltype(values.size()) d = 0; d < values.size(); ++d) {
        if (d) out << ',';
        out << values[d];
    }
    out << ']';
}
}

ChannelDiagnostics::ChannelDiagnostics(Box const& domain)
    : domain_(domain),
      device_sums_(std::size_t(WallSums+2*WallStride+domain.length(2)+1)),
      host_sums_(device_sums_.size())
{}

StepDiagnostics ChannelDiagnostics::measure(GeneralAdvanceState const& state, MetricData const& metric,
                                            Real viscosity, Real inlet_velocity)
{
    using Totals = ReduceOps<ReduceOpSum, ReduceOpMax, ReduceOpMax, ReduceOpMax, ReduceOpMax,
                             ReduceOpMin, ReduceOpMin, ReduceOpMin, ReduceOpMin,
                             ReduceOpMax, ReduceOpMax, ReduceOpMax, ReduceOpMax, ReduceOpMax>;
    Totals ops;
    ReduceData<Real,Real,Real,Real,Real,Real,Real,Real,Real,Real,Real,Real,Real,int> data(ops);
    using Tuple = decltype(data)::Type;
    auto* const sums = device_sums_.data();
    auto* const section = sums+WallSums+2*WallStride;
    Gpu::fillAsync(device_sums_.begin(), device_sums_.end(), [] AMREX_GPU_HOST_DEVICE (Real& value, Long) { value = 0; });
    Gpu::streamSynchronize();

    int const low_j = domain_.smallEnd(1);
    int const high_j = domain_.bigEnd(1);
    int const low_k = domain_.smallEnd(2);
    int const high_k = domain_.bigEnd(2);
    for (MFIter mfi(state.velocity); mfi.isValid(); ++mfi) {
        Box const box = mfi.validbox();
        auto const u = state.velocity.const_array(mfi);
        auto const p = state.pressure.const_array(mfi);
        auto const fi = state.flux[0]->const_array(mfi);
        auto const fj = state.flux[1]->const_array(mfi);
        auto const fk = state.flux[2]->const_array(mfi);
        auto const vol = metric.cell_volume_cc().const_array(mfi);
        auto const area_k = metric.face_area_vector_fc(2).const_array(mfi);
        auto const area_j = metric.face_area_vector_fc(1).const_array(mfi);
        auto const xyz = metric.node_coordinates_nd().const_array(mfi);
        auto const center = metric.cell_center_coordinates_cc().const_array(mfi);
        ops.eval(box, data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> Tuple {
            Real const ux = u(i,j,k,0), uy = u(i,j,k,1), uz = u(i,j,k,2);
            Real const speed_sq = ux*ux+uy*uy+uz*uz;
            Real const divergence = ((fi(i+1,j,k)-fi(i,j,k))+(fj(i,j+1,k)-fj(i,j,k))+
                                     (fk(i,j,k+1)-fk(i,j,k)))/vol(i,j,k);
            Real boundary_error = k == low_k ? std::abs(fk(i,j,k)-inlet_velocity*area_k(i,j,k,2)) : 0;
            Real trace_sq = 0;
            if (j == low_j || j == high_j) {
                bool const lower = j == low_j;
                boundary_error = amrex::max(boundary_error,std::abs(fj(i,lower ? j : j+1,k)));
                int const ghost_j = lower ? j-1 : j+1;
                for (int d = 0; d < 3; ++d) {
                    Real const trace = Real(0.5)*(u(i,j,k,d)+u(i,ghost_j,k,d));
                    trace_sq += trace*trace;
                }
            }
            Real const pressure = p(i,j,k);
            Real const energy = Real(0.5)*vol(i,j,k)*speed_sq;
            bool const finite = Math::isfinite(energy) && Math::isfinite(divergence) &&
                Math::isfinite(boundary_error) && Math::isfinite(trace_sq) && Math::isfinite(pressure);
            return {energy, speed_sq, std::abs(divergence), boundary_error, trace_sq,
                    pressure, ux, uy, uz, pressure, ux, uy, uz, finite ? 0 : 1};
        });
        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            // Each cell owns its low K face. Only the last plane of cells also
            // owns a high K face, so duplicated faces at box joins count once.
            Gpu::Atomic::AddNoRet(section+k-low_k, fk(i,j,k));
            if (k == low_k) {
                Real const area = area_magnitude(area_k,i,j,k);
                Gpu::Atomic::AddNoRet(sums+InletArea, area);
                Gpu::Atomic::AddNoRet(sums+InletPressureArea, area*p(i,j,k));
            }
            if (k == high_k) {
                Real const area = area_magnitude(area_k,i,j,k+1);
                Real const flux = fk(i,j,k+1);
                Gpu::Atomic::AddNoRet(section+k+1-low_k, flux);
                Gpu::Atomic::AddNoRet(sums+OutletArea, area);
                Gpu::Atomic::AddNoRet(sums+OutletPressureArea, area*p(i,j,k));
                Gpu::Atomic::AddNoRet(sums+OutletBackflow, amrex::min(Real(0),flux));
            }
            if (j == low_j || j == high_j) {
                accumulate_wall(sums,i,j,k,j == high_j,viscosity,u,xyz,center,area_j);
            }
        });
    }
    auto const value = data.value(ops);
    Gpu::copy(Gpu::deviceToHost, device_sums_.begin(), device_sums_.end(), host_sums_.begin());
    ParallelDescriptor::ReduceRealSum(host_sums_.data(), static_cast<int>(host_sums_.size()));

    int invalid = amrex::get<13>(value);
    ParallelDescriptor::ReduceIntMax(invalid);
    for (Real const sum : host_sums_) {
        if (!std::isfinite(sum)) throw std::runtime_error("non-finite integrated channel diagnostics");
    }
    if (invalid || host_sums_[InvalidWallDistance] || !(host_sums_[InletArea] > 0) ||
        !(host_sums_[OutletArea] > 0)) {
        throw std::runtime_error("invalid channel field or diagnostic geometry");
    }
    StepDiagnostics result;
    result.kinetic_energy = amrex::get<0>(value);
    ParallelDescriptor::ReduceRealSum(result.kinetic_energy);
    if (!std::isfinite(result.kinetic_energy)) throw std::runtime_error("non-finite channel kinetic energy");

    Real max_values[]{amrex::get<1>(value), amrex::get<2>(value), amrex::get<3>(value),
                      amrex::get<4>(value), amrex::get<9>(value), amrex::get<10>(value),
                      amrex::get<11>(value), amrex::get<12>(value)};
    Real min_values[]{amrex::get<5>(value), amrex::get<6>(value),
                      amrex::get<7>(value), amrex::get<8>(value)};
    ParallelDescriptor::ReduceRealMax(max_values, 8);
    ParallelDescriptor::ReduceRealMin(min_values, 4);
    result.max_speed = std::sqrt(max_values[0]);
    result.divergence = max_values[1];
    result.boundary_flux_error = max_values[2];
    result.wall_trace_linf = std::sqrt(max_values[3]);
    result.pressure_max = max_values[4];
    result.pressure_min = min_values[0];
    for (int d = 0; d < 3; ++d) {
        result.velocity_max[d] = max_values[5+d];
        result.velocity_min[d] = min_values[1+d];
    }
    result.section_flux.assign(host_sums_.begin()+WallSums+2*WallStride,host_sums_.end());
    result.inlet_pressure = host_sums_[InletPressureArea]/host_sums_[InletArea];
    result.outlet_pressure = host_sums_[OutletPressureArea]/host_sums_[OutletArea];
    result.outlet_backflow_flux = host_sums_[OutletBackflow];
    for (int s = 0; s < 2; ++s) {
        auto const* const wall = host_sums_.data()+WallSums+s*WallStride;
        result.wall[s].area = wall[Area];
        for (int d = 0; d < 3; ++d) {
            result.wall[s].viscous_force[d] = wall[ForceX+d];
            result.wall[s].shear_force[d] = wall[ShearX+d];
        }
    }
    return result;
}

void write_step(std::ostream& out, GeneralAdvanceState const& state,
                StepDiagnostics const& values, GeneralTimeMethod time_method, GeneralAdvanceResult const* update,
                VWiSIncrementalAdvanceResult const* incremental, Real dt, Real step_seconds,
                DiscreteWork const* work)
{
    auto const& solver = update ? *update : GeneralAdvanceResult{};
    Real const q_in = values.section_flux.front();
    Real const q_out = values.section_flux.back();
    Real section_error = 0;
    for (Real const flux : values.section_flux) {
        section_error = std::max(section_error,std::abs(flux-q_in));
    }
    Real const dp = values.inlet_pressure-values.outlet_pressure;
    for (Real const value : {state.time, state.pressure_time, values.inlet_pressure,
                            values.outlet_pressure, dp, q_out-q_in, section_error,
                            solver.pressure.residual_l2, solver.pressure.integrated_compatibility_defect,
                            solver.fixed_point_error, solver.momentum_defect,
                            solver.pressure_preconditioner_setup_seconds, step_seconds}) {
        if (!std::isfinite(value)) throw std::runtime_error("non-finite channel report scalar");
    }
    out << "{\"step\":" << state.step << ",\"velocity_time\":" << state.time
        << ",\"pressure_time\":";
    if (state.step == 0) out << "null";
    else out << state.pressure_time;
    out << ",\"pressure_status\":" << (update ? "\"converged\"" : "null")
        << ",\"divergence\":" << values.divergence
        << ",\"boundary_flux_error\":" << values.boundary_flux_error
        << ",\"wall_trace_linf\":" << values.wall_trace_linf
        << ",\"iterations\":" << solver.iterations
        << ",\"fixed_point_error\":" << solver.fixed_point_error
        << ",\"momentum_defect\":" << solver.momentum_defect
        << ",\"pressure_solves\":" << solver.pressure_solves
        << ",\"pressure_iterations\":" << solver.pressure.iterations
        << ",\"pressure_residual_l2\":" << solver.pressure.residual_l2
        << ",\"pressure_compatibility_defect\":" << solver.pressure.integrated_compatibility_defect
        << ",\"pressure_preconditioner_builds\":" << solver.pressure_preconditioner_builds
        << ",\"pressure_preconditioner_reuses\":" << solver.pressure_preconditioner_reuses
        << ",\"pressure_preconditioner_setup_seconds\":" << solver.pressure_preconditioner_setup_seconds
        << ",\"step_seconds\":" << step_seconds << ",\"kinetic_energy\":" << values.kinetic_energy
        << ",\"inlet_flux\":" << q_in << ",\"outlet_flux\":" << q_out
        << ",\"outlet_backflow_flux\":" << values.outlet_backflow_flux
        << ",\"mass_imbalance\":" << q_out-q_in << ",\"max_section_flux_error\":" << section_error
        << ",\"inlet_pressure\":" << values.inlet_pressure << ",\"outlet_pressure\":" << values.outlet_pressure
        << ",\"pressure_drop\":" << dp << ",\"pressure_min\":" << values.pressure_min
        << ",\"pressure_max\":" << values.pressure_max << ",\"max_speed\":" << values.max_speed
        << ",\"velocity_min\":";
    write_array(out, values.velocity_min);
    out << ",\"velocity_max\":";
    write_array(out, values.velocity_max);
    out << ",\"section_flux\":";
    write_array(out, values.section_flux);
    out << ",\"wall_area\":[" << values.wall[0].area << ',' << values.wall[1].area << ']'
        << ",\"wall_viscous_force\":[";
    write_array(out, values.wall[0].viscous_force);
    out << ',';
    write_array(out, values.wall[1].viscous_force);
    out << "],\"wall_shear_force\":[";
    write_array(out, values.wall[0].shear_force);
    out << ',';
    write_array(out, values.wall[1].shear_force);
    out << ']';
    if (update) write_time_diagnostics(out, time_method, solver);
    if (solver.les) {
        out << ",\"les\":{";
        write_les_statistics(out, *solver.les);
        out << '}';
    }
    if (incremental) {
        Real const residual = incremental->time_coefficient*incremental->momentum_defect/dt;
        if (!std::isfinite(incremental->outlet_area) ||
            !std::isfinite(incremental->outlet_velocity_correction) || !std::isfinite(residual)) {
            throw std::runtime_error("non-finite incremental channel report scalar");
        }
        out << ",\"outlet_area\":" << incremental->outlet_area
            << ",\"outlet_velocity_correction\":" << incremental->outlet_velocity_correction
            << ",\"predictor_momentum_residual_linf\":" << residual;
    }
    if (work) {
        out << ",\"work\":";
        write_discrete_work(out, *work);
    }
    out << '}';
}

void verify_analytic_initial_state(StepDiagnostics const& values, Real viscosity, int wall_normal_cells, amrex::Real inlet_velocity)
{
    auto const close = [](Real a, Real b) { return std::abs(a-b) <= 1e-12*std::max(Real(1),std::abs(b)); };
    bool expected = close(values.kinetic_energy, 0.5*inlet_velocity*inlet_velocity) &&
        close(values.max_speed, inlet_velocity) &&
        close(values.divergence, 0) && close(values.boundary_flux_error, 0) &&
        close(values.wall_trace_linf, 0) && close(values.inlet_pressure, 0) &&
        close(values.outlet_pressure, 0);
    for (Real flux : values.section_flux) expected = expected && close(flux, inlet_velocity);
    for (auto const& wall : values.wall) {
        expected = expected && close(wall.area, 1);
        for (int d = 0; d < 3; ++d) {
            Real const force = d == 2 ? -2*wall_normal_cells*viscosity*inlet_velocity : 0;
            expected = expected && close(wall.viscous_force[d], force) && close(wall.shear_force[d], force);
        }
    }
    if (!expected) throw std::runtime_error("analytic channel diagnostics do not match the imposed plug flow");
}
}
