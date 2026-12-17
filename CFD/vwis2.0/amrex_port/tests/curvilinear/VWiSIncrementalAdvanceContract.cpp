#include "AVWiSGeneralAdvance.H"
#include "AVWiSFaceNonlinear.H"
#include "AVWiSGeneralMomentum.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {
using namespace amrex;
constexpr int n = 8;
constexpr Real h = Real(1)/n;
constexpr Real taper = 0.25;

class TaperedChannel final : public CoordinateMapping {
public:
    void fill_nodes(MultiFab& nodes, LogicalGrid const& grid) const override
    {
        IdentityCoordinateMapping{}.fill_nodes(nodes,grid);
        for (MFIter mfi(nodes); mfi.isValid(); ++mfi) {
            auto const xyz = nodes.array(mfi);
            ParallelFor(mfi.fabbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                xyz(i,j,k,1) *= 1+taper*xyz(i,j,k,2);
            });
        }
    }
    std::string id() const override { return "tapered-channel"; }
};

void check(bool condition, char const* message)
{
    if (!condition) throw std::runtime_error(message);
}

MultiFab snapshot(MultiFab const& field)
{
    MultiFab result(field.boxArray(),field.DistributionMap(),field.nComp(),field.nGrowVect());
    MultiFab::Copy(result,field,0,0,field.nComp(),field.nGrowVect());
    return result;
}

Real difference(MultiFab const& a, MultiFab const& b)
{
    auto error = snapshot(a);
    MultiFab::Subtract(error,b,0,0,error.nComp(),error.nGrowVect());
    Real maximum = 0;
    for (int c = 0; c < error.nComp(); ++c) maximum = std::max(maximum,error.norm0(c,error.nGrow()));
    return maximum;
}

// Compare against the analytic area of the last cell. The taper makes it
// distinct from the exterior face area. The K flux of the reconstructed
// velocity through this area equals the mean of the two surrounding K fluxes.
void check_outlet(VWiSIncrementalAdvanceResult const& result,
                  VWiSIncrementalDiagnostics const& stages,
                  MultiFab const& old_flux, MultiFab const& flux, bool startup)
{
    constexpr Real cell_area = h*h*(1+taper*(1-h/2));
    check(std::abs(result.outlet_area-n*n*cell_area) < 1e-13,
          "type-4 correction did not use native last-cell areas");
    ReduceOps<ReduceOpMax,ReduceOpSum,ReduceOpMax> reduce;
    ReduceData<Real,Real,int> data(reduce);
    using Tuple = decltype(data)::Type;
    for (MFIter mfi(flux); mfi.isValid(); ++mfi) {
        auto plane = mfi.validbox();
        if (plane.bigEnd(2) != n) continue;
        plane.setRange(2,n,1);
        auto const old = old_flux.const_array(mfi);
        auto const final = flux.const_array(mfi);
        auto const raw = stages.outlet_flux_raw.const_array(mfi);
        auto const clipped = stages.outlet_flux_clipped.const_array(mfi);
        auto const predictor = stages.predictor_flux[2].const_array(mfi);
        Real const correction = result.outlet_velocity_correction*cell_area;
        reduce.eval(plane,data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
            Real const expected_raw = startup ? old(i,j,k) :
                0.5*(predictor(i,j,k-1)+old(i,j,k));
            Real const expected_clipped = startup ? expected_raw : amrex::max(Real(0),expected_raw);
            Real error = std::abs(raw(i,j,k)-expected_raw);
            error = amrex::max(error,std::abs(clipped(i,j,k)-expected_clipped));
            error = amrex::max(error,std::abs(predictor(i,j,k)-expected_clipped-correction));
            error = amrex::max(error,std::abs(predictor(i,j,k)-final(i,j,k)));
            return {error,final(i,j,k),expected_raw < 0 ? 1 : 0};
        });
    }
    auto const values = data.value();
    Real error = amrex::max(Real(0),amrex::get<0>(values));
    Real outlet_flux = amrex::get<1>(values);
    int has_backflow = amrex::max(0,amrex::get<2>(values));
    ParallelDescriptor::ReduceRealMax(error);
    ParallelDescriptor::ReduceRealSum(outlet_flux);
    ParallelDescriptor::ReduceIntMax(has_backflow);
    check(has_backflow != 0 && error < 1e-13 && std::abs(outlet_flux-result.inlet_flux) < 1e-13,
          "native outlet extrapolation, clipping, mass correction or Neumann flux is incorrect");
}

using Faces = avwis::nonlinear::Faces;
namespace nonlinear = avwis::nonlinear;

Array<MultiFab const*,3> view(Faces const& faces)
{
    return {&faces[0],&faces[1],&faces[2]};
}

Array<MultiFab*,3> edit(Faces& faces)
{
    return {&faces[0],&faces[1],&faces[2]};
}

void check_vwis_equation(VWiSIncrementalDiagnostics const& stages, Faces const& old,
                         Faces const* previous, MultiFab const& frozen_velocity,
                         GeneralAdvanceGeometry const& grid, GeneralVelocityBoundaryData const& boundary,
                         GeneralAdvanceOptions const& options, VWiSIncrementalAdvanceResult const& result,
                         MultiFab const* old_inlet_reference = nullptr)
{
    auto predictor = nonlinear::make_faces(old);
    nonlinear::assign(predictor,stages.predictor_flux);
    // The solver root uses the incoming high-K face. The published
    // predictor has already applied extrapolation, clipping and mass repair.
    for (MFIter mfi(predictor[2]); mfi.isValid(); ++mfi) {
        auto plane = mfi.validbox();
        if (plane.bigEnd(2) != n) continue;
        plane.setRange(2,n,1);
        auto const p = predictor[2].array(mfi);
        auto const f = old[2].const_array(mfi);
        ParallelFor(plane,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept { p(i,j,k) = f(i,j,k); });
    }
    auto rate = nonlinear::make_faces(old);
    auto target = nonlinear::make_faces(old);
    auto velocity = snapshot(frozen_velocity);
    GeneralMomentumWorkspace workspace;
    VWiSMomentumBoundaryData const native_bc{&frozen_velocity};
    auto const& coeff = grid.vwis_face_metrics->pressure_coefficients;
    auto const momentum = [&](Faces const& flux, Faces& out, LESWorkspace* les = nullptr, bool old = false) {
        compute_general_momentum(view(flux),grid.face_area,view(coeff),grid.cell_volume,
            grid.geometry,boundary,options.viscosity,velocity,edit(target),edit(out),&workspace,
            grid.vwis_face_metrics,&native_bc,les,old);
        return true;
    };
    const bool use_les = options.les.model != LESModel::None;
    if (use_les) {
        // Evaluate the closure at the accepted predictor using a fresh
        // workspace, then check that freezing the old LES changes the rate.
        LESWorkspace predictor_les(options.les);
        predictor_les.native_type4_outlet = true;
        momentum(predictor,rate,&predictor_les,true);
        auto frozen_options = options.les;
        frozen_options.time_treatment = LESTimeTreatment::Frozen;
        LESWorkspace frozen(frozen_options);
        frozen.native_type4_outlet = true;
        auto frozen_rate = nonlinear::make_faces(old);
        VWiSMomentumBoundaryData const old_bc{old_inlet_reference};
        compute_general_momentum(view(old),grid.face_area,view(coeff),grid.cell_volume,
            grid.geometry,boundary,options.viscosity,velocity,edit(target),edit(frozen_rate),&workspace,
            grid.vwis_face_metrics,&old_bc,&frozen,true);
        check(result.les && result.les->statistics.discrete_work == frozen.statistics.discrete_work,
              "dynamic SGS work does not describe the incoming closure");
        momentum(predictor,frozen_rate,&frozen);
        Real rate_change = 0;
        for (int d = 0; d < 3; ++d) rate_change = std::max(rate_change,difference(rate[d],frozen_rate[d]));
        check(rate_change > 1e-8,"dynamic predictor fixture does not distinguish updated and frozen SGS");
    } else {
        momentum(predictor,rate);
    }
    ReduceOps<ReduceOpSum> reduce;
    ReduceData<Real> data(reduce);
    using Tuple = decltype(data)::Type;
    bool const bdf2 = previous != nullptr;
    Real const dt = options.dt;
    for (int d = 0; d < 3; ++d) {
        for (MFIter mfi(grid.cell_volume); mfi.isValid(); ++mfi) {
            // One high face per cell. Exclude exterior J/K normals.
            // The high periodic I seam occurs exactly once.
            auto unique = mfi.validbox();
            unique.shift(d,1);
            if (d != 0 && unique.bigEnd(d) == n) unique.growHi(d,-1);
            auto const x = predictor[d].const_array(mfi);
            auto const old_flux = old[d].const_array(mfi);
            auto const older_flux = bdf2 ? (*previous)[d].const_array(mfi) : Array4<Real const>{};
            auto const old_rate = stages.old_momentum_rate[d].const_array(mfi);
            auto const new_rate = rate[d].const_array(mfi);
            auto const dp = stages.old_pressure_gradient[d].const_array(mfi);
            reduce.eval(unique,data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
                Real const old_value = old_flux(i,j,k);
                Real const residual = bdf2 ?
                    x(i,j,k)-(4*old_value-older_flux(i,j,k))/3-
                        (dt/1.5)*(new_rate(i,j,k)-dp(i,j,k)) :
                    x(i,j,k)-old_value-dt*(0.5*(old_rate(i,j,k)+new_rate(i,j,k))-dp(i,j,k));
                return {residual*residual};
            });
        }
    }
    Real residual = amrex::get<0>(data.value());
    ParallelDescriptor::ReduceRealSum(residual);
    check(std::abs(std::sqrt(residual)-result.final_residual_l2) < 2e-15,
          "independently evaluated native face residual disagrees with its report");

    if (bdf2 || use_les) return;
    auto direction = nonlinear::make_faces(old);
    for (int d = 0; d < 3; ++d) {
        for (MFIter mfi(direction[d]); mfi.isValid(); ++mfi) {
            auto const q = direction[d].array(mfi);
            ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                int const normal = d == 1 ? j : k;
                q(i,j,k) = d != 0 && (normal == 0 || normal == n) ? 0 :
                    Real(0.001)*(1+(i % n)+2*j+3*k+d);
            });
        }
        direction[d].OverrideSync(grid.geometry.periodicity());
    }
    auto sample = nonlinear::make_faces(old);
    auto plus = nonlinear::make_faces(old);
    auto jv = nonlinear::make_faces(old);
    // Suppress every fixed normal face in the momentum derivative.
    auto const free_momentum = [&](Faces const& x, Faces& r) {
        momentum(x,r);
        for (int d = 1; d < 3; ++d) {
            for (MFIter mfi(r[d]); mfi.isValid(); ++mfi) {
                auto const a = r[d].array(mfi);
                ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                    int const normal = d == 1 ? j : k;
                    if (normal == 0 || normal == n) a(i,j,k) = 0;
                });
            }
        }
        return true;
    };
    Real const impulse = 0.5*dt;
    check(nonlinear::centered_jacobian(predictor,direction,0.75,impulse,
                                     free_momentum,sample,plus,jv),"centered native Jv failed");

    // Independent one-sided quadratic stencil of G(x)=x-impulse*R(x).
    auto residual_at = [&](Real alpha, Faces& rhs) {
        nonlinear::assign(sample,predictor);
        nonlinear::axpy(sample,alpha,direction);
        free_momentum(sample,rate);
        nonlinear::assign(rhs,sample);
        nonlinear::axpy(rhs,-impulse,rate);
    };
    auto reference = nonlinear::make_faces(old);
    Real const e = 0.0625;
    residual_at(0,reference);
    for (auto& f : reference) f.mult(-3,0,1,0);
    residual_at(e,plus);
    nonlinear::axpy(reference,4,plus);
    residual_at(2*e,plus);
    nonlinear::axpy(reference,-1,plus);
    for (auto& f : reference) f.mult(0.5/e,0,1,0);
    for (int d = 0; d < 3; ++d) {
        check(difference(jv[d],reference[d]) < 3e-15,"native Jv disagrees with one-sided residual stencil");
    }
}

void check_outlet_corner_halos(MultiFab const& velocity, bool zero_corners)
{
    ReduceOps<ReduceOpMax,ReduceOpMax> reduce;
    ReduceData<Real,Real> data(reduce);
    using Tuple = decltype(data)::Type;
    for (MFIter mfi(velocity); mfi.isValid(); ++mfi) {
        if (mfi.validbox().bigEnd(2) != n-1) continue;
        for (int side = 0; side < 2; ++side) {
            auto edge = mfi.validbox();
            int const wall_j = side ? n-1 : 0;
            if (wall_j < edge.smallEnd(1) || wall_j > edge.bigEnd(1)) continue;
            edge.setRange(1,wall_j,1);
            edge.setRange(2,n-1,1);
            int const ghost_j = side ? n : -1;
            auto const u = velocity.const_array(mfi);
            reduce.eval(edge,data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
                Real error = 0;
                Real donor_norm = 0;
                for (int c = 0; c < 3; ++c) {
                    Real const donor = u(i,j,k,c);
                    Real const expected_corner = zero_corners ? 0 : -donor;
                    error = amrex::max(error,std::abs(u(i,ghost_j,k+1,c)-expected_corner));
                    error = amrex::max(error,std::abs(u(i,j,k+1,c)-donor));
                    error = amrex::max(error,std::abs(u(i,ghost_j,k,c)+donor));
                    donor_norm = amrex::max(donor_norm,std::abs(donor));
                }
                return {error,donor_norm};
            });
        }
    }
    auto const local = data.value();
    Real maxima[]{amrex::max(Real(0),amrex::get<0>(local)),amrex::max(Real(0),amrex::get<1>(local))};
    ParallelDescriptor::ReduceRealMax(maxima,2);
    check(maxima[0] == 0 && maxima[1] > 0,
          "native outflow seed changed the individual wall/outflow ghosts or used the wrong corner value");
}

void check_outlet_corner_rhs(VWiSIncrementalDiagnostics const& stages, Faces const& incoming_flux,
                             MultiFab const& old_history, MultiFab const& velocity,
                             GeneralAdvanceGeometry const& grid, GeneralVelocityBoundaryData const& boundary,
                             GeneralAdvanceOptions const& options, bool startup)
{
    auto ordinary = nonlinear::make_faces(incoming_flux);
    auto padded = nonlinear::make_faces(incoming_flux);
    auto target = nonlinear::make_faces(incoming_flux);
    auto reconstructed = snapshot(velocity);
    MultiFab donor;
    if (!startup) {
        donor.define(velocity.boxArray(),velocity.DistributionMap(),3,2);
        MultiFab::Copy(donor,old_history,0,0,3,0);
        donor.FillBoundary(grid.geometry.periodicity());
    }
    GeneralMomentumWorkspace workspace;
    auto const& coeff = grid.vwis_face_metrics->pressure_coefficients;
    auto const momentum = [&](Faces& rate, VWiSMomentumBoundaryData const& native_bc) {
        compute_general_momentum(view(incoming_flux),grid.face_area,view(coeff),grid.cell_volume,
            grid.geometry,boundary,options.viscosity,reconstructed,edit(target),edit(rate),&workspace,
            grid.vwis_face_metrics,&native_bc);
    };
    momentum(ordinary,{startup ? nullptr : &donor});
    if (startup) momentum(padded,{nullptr,true});
    ReduceOps<ReduceOpMax,ReduceOpMax> reduce;
    ReduceData<Real,Real> data(reduce);
    using Tuple = decltype(data)::Type;
    for (int d = 0; d < 3; ++d) {
        for (MFIter mfi(stages.old_momentum_rate[d]); mfi.isValid(); ++mfi) {
            auto const actual = stages.old_momentum_rate[d].const_array(mfi);
            auto const physical = ordinary[d].const_array(mfi);
            auto const zero_padded = padded[d].const_array(mfi);
            reduce.eval(mfi.validbox(),data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
                if ((d == 1 && (j == 0 || j == n)) || (d == 2 && (k == 0 || k == n))) return {0,0};
                Real const normal = physical(i,j,k);
                // At the outlet the broad zero-padded closure agrees with
                // a corner-only seed. Elsewhere the physical inlet remains.
                Real const expected = startup && k >= n-2 ? zero_padded(i,j,k) : normal;
                return {std::abs(actual(i,j,k)-expected),std::abs(actual(i,j,k)-normal)};
            });
        }
    }
    auto const local = data.value();
    Real maxima[]{amrex::max(Real(0),amrex::get<0>(local)),amrex::max(Real(0),amrex::get<1>(local))};
    ParallelDescriptor::ReduceRealMax(maxima,2);
    check(maxima[0] == 0 && (startup ? maxima[1] > 1e-10 : maxima[1] == 0),
          "native corner seed must affect only the first old outlet RHS and leave the physical inlet intact");
}

void run(bool bdf2, bool empty_rank, bool seed_outlet_corners = false, bool implicit_dynamic = false)
{
    Box const domain({0,0,0},{n-1,n-1,n-1});
    RealBox const unit({0,0,0},{1,1,1});
    int const periodic[3]{1,0,0};
    Geometry const geometry(domain,&unit,CoordSys::cartesian,periodic);
    BoxArray cells(domain);
    cells.maxSize(4);
    DistributionMapping const dm = empty_rank ? DistributionMapping(Vector<int>(cells.size(),0)) :
        DistributionMapping(cells);
    MetricData metric;
    metric.define(cells,dm,2);
    metric.build(TaperedChannel{},LogicalGrid::from_cartesian_geometry(geometry),geometry);
    check(metric.validate().passed,"tapered channel metric validation failed");
    auto const metrics = build_vwis_face_metrics(metric);
    MultiFab velocity(cells,dm,3,2), pressure(cells,dm,1,1);
    velocity.setVal(0);
    pressure.setVal(2);
    for (MFIter mfi(pressure); mfi.isValid(); ++mfi) {
        auto const p = pressure.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            p(i,j,k) += 0.02*(j*j+k);
        });
    }
    Array<MultiFab,3> faces;
    GeneralAdvanceState state{{},velocity,pressure};
    GeneralAdvanceGeometry grid{geometry,metric.cell_volume_cc(),{},{},&metrics};
    for (int d = 0; d < 3; ++d) {
        faces[d].define(convert(cells,IntVect::TheDimensionVector(d)),dm,1,0);
        faces[d].setVal(0);
        state.flux[d] = &faces[d];
        grid.face_area[d] = &metric.face_area_vector_fc(d);
        grid.face_coefficients[d] = &metric.face_gradient_metric_fc(d);
    }
    MultiFab inlet(faces[2].boxArray(),dm,3,2);
    for (MFIter mfi(inlet); mfi.isValid(); ++mfi) {
        auto const f = faces[2].array(mfi);
        auto const u = inlet.array(mfi);
        ParallelFor(mfi.fabbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            Real const speed = j < n/4 ? -0.4 : 0.7;
            u(i,j,k,0) = 0;
            u(i,j,k,1) = taper*(j+0.5)*h*speed;
            u(i,j,k,2) = speed;
            if (f.contains(i,j,k)) f(i,j,k) = h*h*speed;
        });
    }
    faces[2].OverrideSync(geometry.periodicity());
    GeneralVelocityBoundaryData boundary;
    boundary.type[2] = boundary.type[3] = GeneralVelocityBoundary::NoSlipWall;
    boundary.type[4] = GeneralVelocityBoundary::Inlet;
    boundary.velocity[4] = &inlet;

    GeneralAdvanceOptions options;
    options.dt = 1e-4;
    options.viscosity = 0.01;
    options.pressure.relative_tolerance = 1e-12;
    options.pressure.absolute_tolerance = 1e-13;
    if (bdf2) {
        options.vwis_time_scheme = VWiSTimeScheme::BDF2;
        options.nonlinear_solver = GeneralNonlinearSolver::NewtonGMRES;
        options.krylov_restart = 4;
    }
    if (implicit_dynamic) {
        options.les.model = LESModel::Dynamic;
        options.les.time_treatment = LESTimeTreatment::Implicit;
    }
    VWiSIncrementalHistory history;
    history.zero_padded_outlet_corners = seed_outlet_corners;
    GeneralPressureWorkspace workspace;
    VWiSIncrementalDiagnostics stages;
    for (int nstep = 1; nstep <= 2; ++nstep) {
        bool const use_bdf2 = bdf2 && nstep > 1;
        auto const old_p = snapshot(pressure);
        auto const old_u = snapshot(velocity);
        Array<MultiFab,3> old_flux;
        for (int d = 0; d < 3; ++d) old_flux[d] = snapshot(faces[d]);
        auto const time = state.time;
        auto const pressure_time = state.pressure_time;
        MultiFab old_history, old_phi;
        Faces previous;
        if (nstep > 1) {
            old_history = snapshot(history.previous_velocity);
            old_phi = snapshot(stages.phi);
            // Model a previous accepted low component to exercise snapshot
            // rollback and its removal on the next ordinary projection.
            stages.phi_low.define(pressure.boxArray(),pressure.DistributionMap(),1,0);
            stages.phi_low.setVal(0.125);
            if (use_bdf2) {
                for (int d = 0; d < 3; ++d) previous[d] = snapshot(history.previous_flux[d]);
            }
        }
        if (bdf2 && !implicit_dynamic) {
            auto reject_nonlinear = options;
            reject_nonlinear.max_iterations = 1;
            auto const result = advance_vwis_incremental_flow(state,grid,boundary,reject_nonlinear,
                history,{},&workspace,&stages);
            check(result.status == GeneralAdvanceResult::Status::IterationLimit &&
                  result.linear_iterations > 0 && result.pressure_solves == 0 &&
                  result.final_residual_l2 < result.initial_residual_l2,
                  "constrained Newton iteration did not reject a partially solved predictor");
            auto reject_linear = options;
            reject_linear.max_linear_iterations = 1;
            reject_linear.viscosity = 1000;
            auto const linear_failure = advance_vwis_incremental_flow(state,grid,boundary,reject_linear,
                history,{},&workspace,&stages);
            check(linear_failure.status == GeneralAdvanceResult::Status::LinearFailure &&
                  linear_failure.linear_iterations == 1 && linear_failure.pressure_solves == 0,
                  "insufficient Krylov iterations did not report a linear solve failure");
            for (int control = 0; control < 3; ++control) {
                auto invalid = options;
                if (control == 0) invalid.krylov_restart = std::numeric_limits<int>::max();
                if (control == 1) invalid.dt = std::numeric_limits<Real>::quiet_NaN();
                if (control == 2) invalid.dt = std::numeric_limits<Real>::infinity();
                bool rejected = false;
                try {
                    advance_vwis_incremental_flow(state,grid,boundary,invalid,history,{},&workspace,&stages);
                } catch (std::invalid_argument const&) {
                    rejected = true;
                }
                check(rejected,"nonfinite dt or oversized Krylov dimension was accepted");
            }
            if (use_bdf2) {
                auto bad_dt = options;
                bad_dt.dt *= 2;
                bool rejected_history = false;
                try {
                    advance_vwis_incremental_flow(state,grid,boundary,bad_dt,history,{},&workspace,&stages);
                } catch (std::invalid_argument const&) {
                    rejected_history = true;
                }
                check(rejected_history,"BDF2 history accepted a different fixed time step");
            }
        }
        auto reject = options;
        reject.pressure.max_iterations = 0;
        auto const failed = advance_vwis_incremental_flow(state,grid,boundary,reject,
            history,{},&workspace,&stages);
        check(failed.status == GeneralAdvanceResult::Status::PressureFailure &&
              failed.pressure_solves == 1 && state.time == time &&
              state.pressure_time == pressure_time && state.step == nstep-1 &&
              difference(pressure,old_p) == 0 && difference(velocity,old_u) == 0,
              "failed pressure solve changed accepted fields or timestamps");
        for (int d = 0; d < 3; ++d) {
            check(difference(faces[d],old_flux[d]) == 0,"failed pressure solve changed accepted face flux");
        }
        bool const snapshots_preserved = nstep == 1 ?
            !history.previous_velocity.isDefined() && !stages.phi.isDefined() :
            difference(history.previous_velocity,old_history) == 0 && difference(stages.phi,old_phi) == 0;
        check(snapshots_preserved,"failed solve changed accepted history or diagnostics");
        check(nstep == 1 ? !stages.phi_low.isDefined() :
              stages.phi_low.isDefined() && stages.phi_low.min(0) == 0.125 && stages.phi_low.max(0) == 0.125,
              "failed solve changed the previous compensated pressure snapshot");
        if (bdf2) {
            for (int d = 0; d < 3; ++d) {
                check(use_bdf2 ? difference(history.previous_flux[d],previous[d]) == 0 :
                      !history.previous_flux[d].isDefined(),"failed solve changed BDF2 face history");
            }
            check(history.previous_step == state.step-1 &&
                  history.previous_dt == (use_bdf2 ? options.dt : 0) && history.previous_time == 0,
                  "failed solve changed BDF2 history metadata");
        }

        auto const result = advance_vwis_incremental_flow(state,grid,boundary,options,
            history,{},&workspace,&stages);
        check(result.converged && result.pressure_solves == 1 &&
              result.max_divergence < 1e-10 && result.max_boundary_flux_error == 0 &&
              state.time == time+options.dt &&
              state.pressure_time == time+(use_bdf2 ? options.dt : options.dt/2) &&
              result.time_coefficient == (use_bdf2 ? 1.5 : 1) && state.step == nstep,"incremental accepted endpoint or timestamps are incorrect");
        check(!result.pressure.compensated_increment && !stages.phi_low.isDefined(),
              "ordinary pressure projection retained a stale low component");
        check(result.pressure_preconditioner_builds == (nstep == 1) &&
              result.pressure_preconditioner_reuses == (nstep != 1),
              "incremental solve did not preserve pressure setup across time steps");
        check_outlet(result,stages,old_flux[2],faces[2],nstep == 1);
        if (seed_outlet_corners) {
            check_outlet_corner_halos(history.previous_velocity,nstep == 1);
            check_outlet_corner_halos(state.velocity,false);
            check_outlet_corner_rhs(stages,old_flux,old_history,state.velocity,grid,boundary,options,nstep == 1);
        }
        if (bdf2) {
            check(result.linear_iterations > 0 && result.final_residual_l2 <=
                  options.absolute_tolerance+options.relative_tolerance*result.initial_residual_l2,
                  "Newton did not meet the true unique-face residual tolerance");
            MultiFab old_reference;
            if (implicit_dynamic && old_history.isDefined()) {
                old_reference.define(cells,dm,3,2);
                MultiFab::Copy(old_reference,old_history,0,0,3,0);
                old_reference.FillBoundary(geometry.periodicity());
            }
            check_vwis_equation(stages,old_flux,use_bdf2 ? &previous : nullptr,history.previous_velocity,
                grid,boundary,options,result,old_reference.isDefined() ? &old_reference : nullptr);
            check(history.previous_step == nstep-1 && history.previous_time == time &&
                  history.previous_dt == options.dt,"BDF2 history metadata do not describe the accepted input");
            for (int d = 0; d < 3; ++d) {
                check(difference(history.previous_flux[d],old_flux[d]) == 0,
                      "BDF2 history differs from the previously accepted face flux");
            }
            if (nstep == 1) {
                Real const expected_cfl = h*(1+taper*h/2)/0.7;
                check(std::abs(result.cfl_dt-expected_cfl) < 1e-14 && result.min_spacing > 0,
                      "native CFL did not use the cell Jacobian and the high faces");
            }
        }
        auto expected = snapshot(old_p);
        MultiFab::Add(expected,stages.phi,0,0,1,0);
        check(difference(pressure,expected) == 0,"pressure did not accumulate phi or changed its halos");
        Real const weighted_phi = MultiFab::Dot(stages.phi,0,grid.cell_volume,0,1,0);
        Real const gauge_roundoff = 64*std::numeric_limits<Real>::epsilon()*
            stages.phi.norm0(0)*grid.cell_volume.sum(0);
        check(std::abs(weighted_phi) <= gauge_roundoff,"Neumann pressure correction did not preserve the pressure gauge");
        if (nstep == 1) {
            // The tapered map gives a nonzero cross coefficient at the
            // first J cell. Distinguish the native one-cell tangential
            // pressure difference on a K face from a quadratic closure.
            int const k = n/2;
            Box const sample({0,0,k},{0,0,k},stages.old_pressure_gradient[2].ixType().toIntVect());
            Real const dp = stages.old_pressure_gradient[2].sum_unique(sample);
            Real const expected_dp = 0.02*h*(1+taper*k*h-taper*0.5*h);
            check(std::abs(dp-expected_dp) < 1e-13,"native old pressure tangential stencil is incorrect");

            // Retain only valid cells as a checkpoint would.
            MultiFab saved(cells,dm,3,0);
            MultiFab::Copy(saved,history.previous_velocity,0,0,3,0);
            history.previous_velocity = std::move(saved);
        }
    }
    if (bdf2) {
        velocity.setVal(0);
        pressure.setVal(0);
        for (auto& f : faces) f.setVal(0);
        GeneralAdvanceState resting{state.flux,velocity,pressure};
        boundary.type[4] = GeneralVelocityBoundary::NoSlipWall;
        boundary.velocity[4] = nullptr;
        VWiSIncrementalHistory rest_history;
        auto const rest = advance_vwis_incremental_flow(resting,grid,boundary,options,rest_history);
        check(rest.converged && rest.cfl_dt == 1e7 && rest.final_residual_l2 == 0 &&
              rest.linear_iterations == 0 && rest.pressure_solves == 1,
              "zero-flow predictor and pressure correction must converge without a Krylov iteration");
    }
}
void check_failed_line_search(Faces const& layout, Periodicity const& period)
{
    // The strictly positive residual exp(x)+1 admits several accepted
    // Newton steps before reaching a flat region where none of the trial
    // damping factors decreases the true norm sufficiently.
    auto x = nonlinear::make_faces(layout);
    for (auto& f : x) f.setVal(1);
    nonlinear::FaceSpace const space(x,period);
    auto const apply = [](Faces const& state, Faces const* direction, Faces& out) {
        for (int d = 0; d < 3; ++d) {
            for (MFIter mfi(out[d]); mfi.isValid(); ++mfi) {
                auto const z = state[d].const_array(mfi);
                auto const v = direction ? (*direction)[d].const_array(mfi) : Array4<Real const>{};
                auto const result = out[d].array(mfi);
                ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                    Real const exponent = std::exp(z(i,j,k));
                    result(i,j,k) = v ? exponent*v(i,j,k) : exponent+1;
                });
            }
        }
        return true;
    };
    GeneralAdvanceOptions options;
    GeneralAdvanceResult report;
    bool const converged = nonlinear::newton_gmres(x,space,
        [&](Faces const& z, Faces& r) { return apply(z,nullptr,r); },
        [&](Faces const& v, Faces& r) { return apply(x,&v,r); },1,options,report);
    check(!converged && report.status == GeneralAdvanceResult::Status::LineSearchFailure &&
          report.linear_iterations > 1 && report.rejected_steps == nonlinear::max_line_search_trials &&
          report.final_residual_l2 < report.initial_residual_l2,
          "Newton line search incorrectly accepted a trial without sufficient decrease");
}

void check_outlet_cancellation(bool empty_rank)
{
    Box const domain({0,0,0},{n-1,n-1,n-1});
    RealBox const unit({0,0,0},{1,1,1});
    int const periodic[3]{1,0,0};
    Geometry const geometry(domain,&unit,CoordSys::cartesian,periodic);
    // The inlet and outlet totals are both near unity. The excess of a
    // single outlet face is visible in face precision but vanishes if the
    // two integrated totals are independently rounded before subtraction.
    Real const excess = std::ldexp(h*h,1-std::numeric_limits<Real>::digits);
    check(Real(1)+excess == Real(1) && h*h+excess > h*h,"invalid cancellation fixture");
    for (int box_size : {3,4}) {
        BoxArray cells(domain);
        cells.maxSize(box_size);
        DistributionMapping const dm = empty_rank ? DistributionMapping(Vector<int>(cells.size(),0)) :
            DistributionMapping(cells);
        MetricData metric;
        metric.define(cells,dm,2);
        metric.build(IdentityCoordinateMapping{},LogicalGrid::from_cartesian_geometry(geometry),geometry);
        auto const metrics = build_vwis_face_metrics(metric);
        MultiFab velocity(cells,dm,3,2), pressure(cells,dm,1,0);
        GeneralAdvanceGeometry grid{geometry,metric.cell_volume_cc(),{},{},&metrics};
        Faces faces;
        for (int d = 0; d < 3; ++d) {
            faces[d].define(convert(cells,IntVect::TheDimensionVector(d)),dm,1,0);
            grid.face_area[d] = &metric.face_area_vector_fc(d);
            grid.face_coefficients[d] = &metric.face_gradient_metric_fc(d);
        }
        MultiFab inlet(faces[2].boxArray(),dm,3,2);
        inlet.setVal(0);
        inlet.setVal(1,2,1,2);
        GeneralVelocityBoundaryData boundary;
        boundary.type[2] = boundary.type[3] = GeneralVelocityBoundary::NoSlipWall;
        boundary.type[4] = GeneralVelocityBoundary::Inlet;
        boundary.velocity[4] = &inlet;
        GeneralAdvanceOptions options;
        options.dt = 1e-4;
        options.nonlinear_solver = GeneralNonlinearSolver::NewtonGMRES;
        for (Real delta : {excess,-excess}) {
            velocity.setVal(0);
            pressure.setVal(0);
            faces[0].setVal(0);
            faces[1].setVal(0);
            for (MFIter mfi(faces[2]); mfi.isValid(); ++mfi) {
                auto const f = faces[2].array(mfi);
                ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                    f(i,j,k) = h*h+((i == 0 && j == 0 && k == n) ? delta : 0);
                });
            }
            VWiSIncrementalHistory history;
            GeneralAdvanceState state{edit(faces),velocity,pressure};
            auto const result = advance_vwis_incremental_flow(state,grid,boundary,options,history);
            check(result.converged && result.inlet_flux == 1 && result.outlet_area == 1 &&
                  result.outlet_velocity_correction == -delta,
                  "the signed type-4 repair lost a representable face imbalance across boxes or ranks");
        }
    }
}

void check_time_refinement(bool empty_rank)
{
    Box const domain({0,0,0},{n-1,n-1,n-1});
    RealBox const unit({0,0,0},{1,1,1});
    int const periodic[3]{1,1,1};
    Geometry const geometry(domain,&unit,CoordSys::cartesian,periodic);
    BoxArray cells(domain);
    cells.maxSize(4);
    DistributionMapping const dm = empty_rank ? DistributionMapping(Vector<int>(cells.size(),0)) :
        DistributionMapping(cells);
    MetricData metric;
    metric.define(cells,dm,2);
    metric.build(IdentityCoordinateMapping{},LogicalGrid::from_cartesian_geometry(geometry),geometry);
    auto const metrics = build_vwis_face_metrics(metric);
    GeneralAdvanceGeometry grid{geometry,metric.cell_volume_cc(),{},{},&metrics};
    GeneralVelocityBoundaryData boundary;
    MultiFab velocity(cells,dm,3,2), pressure(cells,dm,1,0);
    Faces faces, mode;
    for (int d = 0; d < 3; ++d) {
        auto const layout = convert(cells,IntVect::TheDimensionVector(d));
        faces[d].define(layout,dm,1,0);
        mode[d].define(layout,dm,1,0);
        mode[d].setVal(0);
        grid.face_area[d] = &metric.face_area_vector_fc(d);
        grid.face_coefficients[d] = &metric.face_gradient_metric_fc(d);
    }
    // Periodic unidirectional shear has no convection or pressure gradient.
    // The native Cartesian stencil acts on this mode as the centered
    // second difference in y. Compare to its exact semidiscrete decay.
    Real const pi = std::acos(Real(-1));
    for (MFIter mfi(mode[0]); mfi.isValid(); ++mfi) {
        auto const f = mode[0].array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            f(i,j,k) = h*h*std::sin(2*pi*(j+0.5)*h);
        });
    }
    check_failed_line_search(mode,geometry.periodicity());
    GeneralAdvanceOptions options;
    options.viscosity = 0.038;
    options.nonlinear_solver = GeneralNonlinearSolver::NewtonGMRES;
    options.relative_tolerance = 1e-12;
    options.absolute_tolerance = 1e-15;
    Real const spatial_eigenvalue = -4*options.viscosity*std::pow(std::sin(pi*h)/h,2);
    Real const final_time = 0.5;
    Real const exact_amplitude = std::exp(spatial_eigenvalue*final_time);
    auto exact = snapshot(mode[0]);
    exact.mult(exact_amplitude,0,1,0);
    MultiFab exact_velocity(cells,dm,3,2);
    exact_velocity.setVal(0);
    for (MFIter mfi(exact_velocity); mfi.isValid(); ++mfi) {
        auto const u = exact_velocity.array(mfi);
        ParallelFor(mfi.fabbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            u(i,j,k,0) = exact_amplitude*std::sin(2*pi*(j+0.5)*h);
        });
    }
    for (VWiSTimeScheme scheme : {VWiSTimeScheme::CrankNicolson,VWiSTimeScheme::BDF2}) {
        options.vwis_time_scheme = scheme;
        Real prior_error = 0;
        Real prior_velocity_error = 0;
        for (int steps : {8,16,32}) {
            options.dt = final_time/steps;
            velocity.setVal(0);
            pressure.setVal(0);
            nonlinear::assign(faces,mode);
            GeneralAdvanceState state{edit(faces),velocity,pressure};
            VWiSIncrementalHistory history;
            GeneralPressureWorkspace workspace;
            Real amplitude = 1;
            Real previous = 1;
            for (int step = 0; step < steps; ++step) {
                auto const result = advance_vwis_incremental_flow(state,grid,boundary,options,
                                                                  history,{},&workspace);
                check(result.converged && result.max_divergence < 1e-11,
                      "periodic shear refinement failed to advance");
                bool const bdf2 = scheme == VWiSTimeScheme::BDF2 && step > 0;
                Real const expected_time = options.dt*(step+1);
                Real const pressure_time = bdf2 ? expected_time : expected_time-0.5*options.dt;
                check(state.time == expected_time && state.pressure_time == pressure_time &&
                      result.pressure_time == pressure_time && pressure.norm0(0) < 1e-12,
                      "periodic shear has nonzero pressure or incorrect endpoint or pressure time");
                Real const z = options.dt*spatial_eigenvalue;
                Real const next = bdf2 ? (2*amplitude-0.5*previous)/(1.5-z) :
                                        (1+0.5*z)*amplitude/(1-0.5*z);
                previous = amplitude;
                amplitude = next;
            }
            Real const error = difference(faces[0],exact);
            Real const velocity_error = difference(velocity,exact_velocity);
            auto discrete = snapshot(mode[0]);
            discrete.mult(amplitude,0,1,0);
            check(state.time == final_time && difference(faces[0],discrete) < 3e-13 &&
                  faces[1].norm0(0) < 1e-14 && faces[2].norm0(0) < 1e-14,
                  "periodic shear disagrees with the analytic time recurrence");
            if (prior_error > 0) {
                Real const ratio = prior_error/error;
                Real const velocity_ratio = prior_velocity_error/velocity_error;
                check(ratio > 3.7 && ratio < 4.3 && velocity_ratio > 3.7 && velocity_ratio < 4.3,
                      "periodic shear did not show second-order flux and velocity convergence");
            }
            prior_error = error;
            prior_velocity_error = velocity_error;
        }
    }
}

void check_implicit_shear(bool empty_rank)
{
    Box const domain({0,0,0},{n-1,n-1,n-1});
    RealBox const unit({0,0,0},{1,1,1});
    int const periodic[3]{1,1,1};
    Geometry const geometry(domain,&unit,CoordSys::cartesian,periodic);
    BoxArray cells(domain);
    cells.maxSize(4);
    DistributionMapping const dm = empty_rank ? DistributionMapping(Vector<int>(cells.size(),0)) :
        DistributionMapping(cells);
    MetricData metric;
    metric.define(cells,dm,2);
    metric.build(IdentityCoordinateMapping{},LogicalGrid::from_cartesian_geometry(geometry),geometry);
    auto const metrics = build_vwis_face_metrics(metric);
    GeneralAdvanceGeometry grid{geometry,metric.cell_volume_cc(),{},{}};
    GeneralVelocityBoundaryData boundary;
    MultiFab velocity(cells,dm,3,2), pressure(cells,dm,1,0);
    Faces faces, mode;
    for (int d = 0; d < 3; ++d) {
        auto const layout = convert(cells,IntVect::TheDimensionVector(d));
        faces[d].define(layout,dm,1,0);
        mode[d].define(layout,dm,1,0);
        mode[d].setVal(0);
        grid.face_area[d] = &metric.face_area_vector_fc(d);
        grid.face_coefficients[d] = &metric.face_gradient_metric_fc(d);
    }
    // The repeating shear profile (+1,+1,-1,-1) has centered strain
    // magnitude A/h and second difference -2U/h². The SGS viscosity is
    // uniform in space and changes with the amplitude A(t).
    for (MFIter mfi(mode[0]); mfi.isValid(); ++mfi) {
        auto const f = mode[0].array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            f(i,j,k) = j%4 < 2 ? h*h : -h*h;
        });
    }
    GeneralAdvanceOptions options;
    options.viscosity = 0.012;
    options.les.model = LESModel::Smagorinsky;
    options.les.cs2 = 0.13;
    options.les.time_treatment = LESTimeTreatment::Implicit;
    options.relative_tolerance = 1e-12;
    options.absolute_tolerance = 1e-15;
    options.max_iterations = 60;
    Real const a = 2*options.viscosity/(h*h);
    Real const b = 2*options.les.cs2/h;
    Real const final_time = 0.25;
    Real const decay = std::exp(-a*final_time);
    auto exact = snapshot(mode[0]);
    exact.mult(a*decay/(a+b*(1-decay)));
    for (int method = 0; method < 3; ++method) {
        const bool coupled = method == 0;
        grid.vwis_face_metrics = coupled ? nullptr : &metrics;
        options.vwis_time_scheme = method == 2 ? VWiSTimeScheme::BDF2 : VWiSTimeScheme::CrankNicolson;
        options.nonlinear_solver = coupled ? GeneralNonlinearSolver::Picard : GeneralNonlinearSolver::NewtonGMRES;
        Real prior_error = 0;
        for (int steps : {4,8,16}) {
            options.dt = final_time/steps;
            velocity.setVal(0);
            pressure.setVal(0);
            nonlinear::assign(faces,mode);
            GeneralAdvanceState state{edit(faces),velocity,pressure};
            VWiSIncrementalHistory history;
            GeneralPressureWorkspace workspace;
            LESDiagnostics les;
            Real previous_amplitude = 1;
            for (int step = 0; step < steps; ++step) {
                const Real incoming = state.time;
                const Real amplitude = faces[0].norm0(0)/(h*h);
                GeneralAdvanceResult result;
                if (coupled) {
                    result = advance_general_flow(state,grid,boundary,{},options,{},&workspace,&les);
                } else {
                    result = advance_vwis_incremental_flow(state,grid,boundary,options,history,{},&workspace,nullptr,&les);
                }
                check(result.converged && result.les && result.les->time == incoming,
                      "implicit SGS shear did not advance or publish its incoming LES snapshot");
                const auto& statistics = result.les->statistics;
                const Real old_nut = options.les.cs2*h*amplitude;
                const Real dissipation = old_nut*(amplitude/h)*(amplitude/h);
                check(std::abs(statistics.eddy_viscosity_max-old_nut) < 3e-15 &&
                      std::abs(les.eddy_viscosity.min(0)-old_nut) < 3e-15 &&
                      std::abs(statistics.modeled_dissipation-dissipation) < 2e-13 &&
                      std::abs(statistics.discrete_work+dissipation*2) < 2e-13 &&
                      std::abs(statistics.work_residual) < 2e-13,
                      "implicit SGS changed the incoming diagnostic or work snapshot");

                const Real next = faces[0].norm0(0)/(h*h);
                const auto rate = [=](Real x) { return (-a-b*x)*x; };
                const bool bdf2 = method == 2 && step > 0;
                const Real residual = bdf2 ?
                    1.5*next-2*amplitude+0.5*previous_amplitude-options.dt*rate(next) :
                    next-amplitude-0.5*options.dt*(rate(amplitude)+rate(next));
                check(std::abs(residual) < 2e-12 && faces[1].norm0(0) < 1e-14 && faces[2].norm0(0) < 1e-14,
                      "trial momentum does not use the updated SGS viscosity");
                previous_amplitude = amplitude;
            }
            const Real error = difference(faces[0],exact);
            if (prior_error > 0) {
                check(prior_error/error > 3.25 && prior_error/error < 4.6,
                      "implicit SGS did not show second-order temporal convergence");
            }
            prior_error = error;

            // Finite divergence-free source drives a finite flux trial whose
            // squared strain overflows. Reject it before publishing anything.
            auto const old_velocity = snapshot(velocity);
            auto const old_pressure = snapshot(pressure);
            auto const old_nut = snapshot(les.eddy_viscosity);
            auto old_faces = nonlinear::make_faces(faces);
            nonlinear::assign(old_faces,faces);
            auto old_history = nonlinear::make_faces(faces);
            if (method == 2) nonlinear::assign(old_history,history.previous_flux);
            auto source = snapshot(mode[0]);
            source.mult(std::sqrt(std::numeric_limits<Real>::max())*1.e4);
            auto rejected = options;
            rejected.nonlinear_solver = GeneralNonlinearSolver::Picard;
            GeneralAdvanceResult failed;
            const Real pressure_time = state.pressure_time;
            if (coupled) {
                failed = advance_general_flow(state,grid,boundary,{},rejected,{&source,nullptr,nullptr},
                                              &workspace,&les);
            } else {
                failed = advance_vwis_incremental_flow(state,grid,boundary,rejected,history,
                    {&source,nullptr,nullptr},&workspace,nullptr,&les);
            }
            check(!failed.converged && !failed.les && failed.nonlinear_evaluations >= (coupled ? 1 : 2) &&
                  state.step == steps && state.time == final_time && state.pressure_time == pressure_time &&
                  difference(old_velocity,velocity) == 0 && difference(old_pressure,pressure) == 0 &&
                  difference(old_nut,les.eddy_viscosity) == 0,
                  "nonfinite SGS trial changed the accepted state or diagnostic snapshot");
            for (int d = 0; d < 3; ++d) {
                check(difference(old_faces[d],faces[d]) == 0,"rejected SGS trial changed face flux");
                if (method == 2) {
                    check(difference(old_history[d],history.previous_flux[d]) == 0,
                          "rejected SGS trial changed BDF2 face history");
                }
            }
            if (method == 2) {
                check(history.previous_step == steps-1 && history.previous_dt == options.dt &&
                      history.previous_time == state.time-options.dt,
                      "rejected SGS trial changed BDF2 history metadata");
            }
        }
    }
}

}

int main(int argc,char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        bool empty_rank = false;
        amrex::ParmParse{}.query("empty_rank",empty_rank);
        run(false,empty_rank);
        run(true,empty_rank);
        run(true,empty_rank,true);
        run(true,empty_rank,false,true);
        check_time_refinement(empty_rank);
        check_implicit_shear(empty_rank);
        check_outlet_cancellation(empty_rank);
        amrex::Print() << "VWiS incremental advance contract passed\n";
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
