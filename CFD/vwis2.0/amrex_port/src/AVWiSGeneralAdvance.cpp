#include "AVWiSGeneralAdvance.H"
#include "AVWiSFaceNonlinear.H"
#include "AVWiSGeneralMomentum.H"
#include "AVWiSMetricData.H"

#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace {
using amrex::Real;
using Faces = amrex::Array<amrex::MultiFab,3>;
using FaceView = amrex::Array<amrex::MultiFab const*,3>;
using FaceWrite = amrex::Array<amrex::MultiFab*,3>;
using Boundary = GeneralVelocityBoundary;
namespace nonlinear = avwis::nonlinear;

FaceView read(Faces const& faces)
{
    return {&faces[0],&faces[1],&faces[2]};
}

FaceWrite write(Faces& faces)
{
    return {&faces[0],&faces[1],&faces[2]};
}

void copy(amrex::MultiFab& dest, amrex::MultiFab const& src, int ghosts = 0)
{
    amrex::MultiFab::Copy(dest,src,0,0,dest.nComp(),ghosts);
}

bool finite(amrex::MultiFab const& field, int ghosts = 0)
{
    return !field.contains_nan(0,field.nComp(),ghosts) &&
           !field.contains_inf(0,field.nComp(),ghosts);
}

bool nonnegative(Real x)
{
    return std::isfinite(x) && x >= 0;
}

Real face_difference(Faces const& a, Faces const& b, Faces& scratch)
{
    Real maximum = 0;
    for (int d = 0; d < 3; ++d) {
        copy(scratch[d],a[d]);
        amrex::MultiFab::Subtract(scratch[d],b[d],0,0,1,0);
        maximum = std::max(maximum,scratch[d].norm0(0));
    }
    return maximum;
}

Real velocity_power(amrex::MultiFab const& velocity, amrex::MultiFab const& rate,
                    amrex::MultiFab const& volume)
{
    amrex::ReduceOps<amrex::ReduceOpSum> reduce;
    amrex::ReduceData<Real> data(reduce);
    using Tuple = decltype(data)::Type;
    for (amrex::MFIter mfi(volume,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const u = velocity.const_array(mfi);
        auto const r = rate.const_array(mfi);
        auto const v = volume.const_array(mfi);
        reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
            return {v(i,j,k)*(u(i,j,k,0)*r(i,j,k,0)+u(i,j,k,1)*r(i,j,k,1)+u(i,j,k,2)*r(i,j,k,2))};
        });
    }
    Real power = amrex::get<0>(data.value());
    amrex::ParallelDescriptor::ReduceRealSum(power);
    return power;
}

void mean_faces(Faces& mean, Faces const& a, Faces const& b)
{
    for (int d = 0; d < 3; ++d) {
        amrex::MultiFab::LinComb(mean[d],0.5,a[d],0,0.5,b[d],0,0,1,0);
    }
}

// Knuth TwoSum preserves subtraction and direction-sum remainders when
// nearly divergence-free integrated face fluxes cancel.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real sum_with_remainder(Real a, Real b, Real& remainder)
{
    Real const sum = a+b;
    Real const b_part = sum-a;
    remainder = (a-(sum-b_part))+(b-b_part);
    return sum;
}

void negative_net(Faces const& flux, Real divisor, amrex::MultiFab& result,
                  amrex::MultiFab const* volume)
{
    for (amrex::MFIter mfi(result,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const f = result.array(mfi);
        auto const x = flux[0].const_array(mfi);
        auto const y = flux[1].const_array(mfi);
        auto const z = flux[2].const_array(mfi);
        auto const v = volume ? volume->const_array(mfi) : amrex::Array4<Real const>{};
        amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            Real rx, ry, rz, rxy, rxyz;
            Real const dx = sum_with_remainder(x(i+1,j,k),-x(i,j,k),rx);
            Real const dy = sum_with_remainder(y(i,j+1,k),-y(i,j,k),ry);
            Real const dz = sum_with_remainder(z(i,j,k+1),-z(i,j,k),rz);
            Real const xy = sum_with_remainder(dx,dy,rxy);
            Real const net = sum_with_remainder(xy,dz,rxyz);
            f(i,j,k) = -(net+((rx+ry+rz)+(rxy+rxyz)))/(divisor*(v ? v(i,j,k) : 1));
        });
    }
}

Real boundary_error(Faces const& flux, Faces const& target, amrex::Geometry const& geometry,
                    GeneralVelocityBoundaryData const& boundary)
{
    amrex::ReduceOps<amrex::ReduceOpMax> reduce;
    amrex::ReduceData<Real> data(reduce);
    using Tuple = typename decltype(data)::Type;
    for (int d = 0; d < 3; ++d) {
        if (geometry.isPeriodic(d)) continue;
        for (int side = 0; side < 2; ++side) {
            if (boundary.type[2*d+side] == Boundary::Outflow) continue;
            int const face = side ? geometry.Domain().bigEnd(d)+1 : geometry.Domain().smallEnd(d);
            for (amrex::MFIter mfi(flux[d]); mfi.isValid(); ++mfi) {
                auto plane = mfi.validbox();
                if (face < plane.smallEnd(d) || face > plane.bigEnd(d)) continue;
                plane.setRange(d,face,1);
                auto const f = flux[d].const_array(mfi);
                auto const g = target[d].const_array(mfi);
                reduce.eval(plane,data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
                    return {std::abs(f(i,j,k)-g(i,j,k))};
                });
            }
        }
    }
    Real maximum = std::max(Real(0),amrex::get<0>(data.value()));
    amrex::ParallelDescriptor::ReduceRealMax(maximum);
    return maximum;
}

// Integrator::CalculateMinimumDt uses the positive logical face of each
// cell and the magnitude of the averaged bounding area vectors. Retain its
// cap at zero flow. This diagnostic never selects a new time step.
void diagnose_cfl(Faces const& old, GeneralAdvanceGeometry const& grid, GeneralAdvanceResult& report)
{
    constexpr Real cap = 1e7;
    auto const& volume = grid.vwis_face_metrics ?
        grid.vwis_face_metrics->cell_jacobian_volume : grid.cell_volume;
    if (!volume.isDefined() || volume.nComp() != 1 ||
        volume.boxArray() != grid.cell_volume.boxArray() ||
        volume.DistributionMap() != grid.cell_volume.DistributionMap() ||
        (grid.vwis_face_metrics && (!finite(volume) || !(volume.min(0) > 0)))) {
        throw std::invalid_argument("CFL diagnostic requires a positive finite cell Jacobian on the advance layout");
    }
    amrex::ReduceOps<amrex::ReduceOpMin,amrex::ReduceOpMin> reduce;
    amrex::ReduceData<Real,Real> data(reduce);
    using Tuple = decltype(data)::Type;
    for (amrex::MFIter mfi(volume,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const v = volume.const_array(mfi);
        amrex::GpuArray<amrex::Array4<Real const>,3> face{}, area{};
        for (int d = 0; d < 3; ++d) {
            face[d] = old[d].const_array(mfi);
            area[d] = grid.face_area[d]->const_array(mfi);
        }
        reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
            Real const cell_volume = v(i,j,k);
            Real cfl = cap;
            Real spacing = cap;
            for (int d = 0; d < 3; ++d) {
                int const ii = i+(d == 0), jj = j+(d == 1), kk = k+(d == 2);
                Real const flux = std::abs(face[d](ii,jj,kk));
                if (flux > cell_volume/cap) cfl = amrex::min(cfl,cell_volume/flux);
                Real squared_magnitude = 0;
                for (int c = 0; c < 3; ++c) {
                    Real const average = 0.5*(area[d](i,j,k,c)+area[d](ii,jj,kk,c));
                    squared_magnitude += average*average;
                }
                Real const magnitude = std::sqrt(squared_magnitude);
                if (magnitude > cell_volume/cap) spacing = amrex::min(spacing,cell_volume/magnitude);
            }
            return {cfl,spacing};
        });
    }
    auto const local = data.value();
    Real minima[2]{std::min(cap,amrex::get<0>(local)),std::min(cap,amrex::get<1>(local))};
    amrex::ParallelDescriptor::ReduceRealMin(minima,2);
    report.cfl_dt = minima[0];
    report.min_spacing = minima[1];
}

bool wall_is_stationary(amrex::MultiFab const& velocity, int d, int face)
{
    amrex::ReduceOps<amrex::ReduceOpMax> reduce;
    amrex::ReduceData<int> data(reduce);
    using Tuple = decltype(data)::Type;
    for (amrex::MFIter mfi(velocity); mfi.isValid(); ++mfi) {
        auto plane = mfi.validbox();
        if (face < plane.smallEnd(d) || face > plane.bigEnd(d)) continue;
        plane.setRange(d,face,1);
        auto const u = velocity.const_array(mfi);
        reduce.eval(plane,data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
            return {u(i,j,k,0) != 0 || u(i,j,k,1) != 0 || u(i,j,k,2) != 0};
        });
    }
    int moving = amrex::get<0>(data.value()) > 0;
    amrex::ParallelDescriptor::ReduceIntMax(moving);
    return moving == 0;
}

bool aliases(amrex::MultiFab const& a, amrex::MultiFab const& b)
{
    if (a.boxArray() != b.boxArray() || a.DistributionMap() != b.DistributionMap()) return false;
    int overlap = 0;
    for (amrex::MFIter mfi(a); mfi.isValid(); ++mfi) {
        for (int i = 0; i < a.nComp(); ++i) {
            for (int j = 0; j < b.nComp(); ++j) {
                if (a[mfi].dataPtr(i) == b[mfi].dataPtr(j)) overlap = 1;
            }
        }
    }
    amrex::ParallelDescriptor::ReduceIntMax(overlap);
    return overlap != 0;
}

void validate(GeneralAdvanceState const& state, GeneralAdvanceGeometry const& grid,
              GeneralVelocityBoundaryData const& velocity_boundary,
              GeneralPressureBoundaryData const& pressure_boundary,
              GeneralAdvanceOptions const& options, FaceView const& source,
              bool vwis_incremental = false)
{
    constexpr int max_count = std::numeric_limits<int>::max();
    if (!(options.dt > 0) || !std::isfinite(options.dt) || !std::isfinite(Real(1)/options.dt) ||
        !nonnegative(options.viscosity) || options.max_iterations < 0 ||
        options.max_iterations == max_count || !nonnegative(options.relative_tolerance) ||
        options.relative_tolerance >= 1 || !nonnegative(options.absolute_tolerance) ||
        !nonnegative(options.divergence_tolerance) || !std::isfinite(state.time) ||
        !std::isfinite(state.time+options.dt) || state.time+options.dt <= state.time ||
        state.step < 0 || state.step == max_count) {
        throw std::invalid_argument("invalid general advance options or time metadata");
    }
    validate_les_options(options.les, &grid.geometry);
    if (options.les.model != LESModel::None && (options.energy_constraint || options.audit_energy_budget)) {
        throw std::invalid_argument("LES is incompatible with the coupled energy constraint and power audit");
    }
    if (vwis_incremental && (!grid.vwis_face_metrics || options.energy_constraint ||
                             options.audit_energy_budget || !std::isfinite(state.pressure_time))) {
        throw std::invalid_argument("VWiS incremental advance requires VWiS metrics and finite pressure time");
    }
    bool const newton = options.nonlinear_solver == GeneralNonlinearSolver::NewtonGMRES;
    bool const anderson = options.nonlinear_solver == GeneralNonlinearSolver::Anderson;
    bool const invalid_krylov = options.krylov_restart <= 0 || options.krylov_restart == max_count;
    // Reserve report counter capacity for every Newton trial and linear
    // iteration. The GMRES basis also has one vector beyond its restart.
    int const iterations = std::max(1,options.max_iterations);
    bool const invalid_newton = !vwis_incremental || options.max_linear_iterations <= 0 ||
        options.max_linear_iterations > (max_count-1)/iterations ||
        nonlinear::max_line_search_trials > (max_count-1)/iterations;
    if ((!newton && !anderson && options.nonlinear_solver != GeneralNonlinearSolver::Picard) ||
        (newton && invalid_newton) || (anderson && (vwis_incremental || options.energy_constraint)) ||
        ((newton || anderson) && invalid_krylov)) {
        throw std::invalid_argument("nonlinear solver is incompatible with the advance or its controls");
    }
    if (options.vwis_time_scheme != VWiSTimeScheme::CrankNicolson &&
        (!vwis_incremental || options.vwis_time_scheme != VWiSTimeScheme::BDF2 ||
         !std::isfinite(Real(1.5)/options.dt))) {
        throw std::invalid_argument("BDF2 requires VWiS incremental advance");
    }
    auto const& cells = state.velocity.boxArray();
    auto const& dm = state.velocity.DistributionMap();
    auto const& domain = grid.geometry.Domain();
    auto const cell_layout = [&](amrex::MultiFab const& f, int components) {
        return f.nComp() == components && f.boxArray() == cells && f.DistributionMap() == dm;
    };
    if (state.velocity.nComp() != 3 || state.velocity.nGrowVect() != amrex::IntVect(2) ||
        !cells.ixType().cellCentered() || !cells.isDisjoint() || cells.minimalBox() != domain ||
        cells.numPts() != domain.numPts() || !cell_layout(state.pressure,1) ||
        !cell_layout(grid.cell_volume,1) || !finite(grid.cell_volume) ||
        !(grid.cell_volume.min(0) > 0) || aliases(state.velocity,state.pressure) ||
        aliases(state.velocity,grid.cell_volume) || aliases(state.pressure,grid.cell_volume)) {
        throw std::invalid_argument("general advance requires distinct matching full-domain cell fields and positive volumes");
    }
    bool const energy_budget = options.energy_constraint || options.audit_energy_budget;
    if (energy_budget && grid.vwis_face_metrics) {
        throw std::invalid_argument("energy accounting requires the standard face metrics");
    }
    for (int d = 0; d < 3; ++d) {
        if (energy_budget && source[d]) {
            throw std::invalid_argument("general energy budget requires no face acceleration source");
        }
        auto const faces = amrex::convert(cells,amrex::IntVect::TheDimensionVector(d));
        auto const face_layout = [&](amrex::MultiFab const* f, int ncomp) {
            return f && f->nComp() == ncomp && f->boxArray() == faces && f->DistributionMap() == dm;
        };
        auto const* f = state.flux[d];
        auto const* a = grid.face_area[d];
        auto const* q = grid.face_coefficients[d];
        if (!face_layout(f,1) || !face_layout(a,3) || !face_layout(q,3) ||
            (source[d] && (!face_layout(source[d],1) || !finite(*source[d]))) ||
            aliases(*f,*a) || aliases(*f,*q) || (source[d] && aliases(*f,*source[d]))) {
            throw std::invalid_argument("general advance requires compatible face layouts and distinct destination storage");
        }
        if (grid.geometry.isPeriodic(d)) continue;
        for (int side = 0; side < 2; ++side) {
            int const i = 2*d+side;
            auto const type = velocity_boundary.type[i];
            if (energy_budget) {
                auto const* wall = velocity_boundary.velocity[i];
                int const face = side ? domain.bigEnd(d)+1 : domain.smallEnd(d);
                if ((type != Boundary::SlipWall && type != Boundary::NoSlipWall) ||
                    (wall && (!face_layout(wall,3) || !wall_is_stationary(*wall,d,face)))) {
                    throw std::invalid_argument("general energy budget requires homogeneous stationary walls or periodic axes");
                }
            }
            bool const outlet = type == Boundary::Outflow;
            bool const dirichlet = pressure_boundary.type[i] == GeneralPressureBoundary::Dirichlet;
            if (vwis_incremental) {
                if (outlet && i != 5) {
                    throw std::invalid_argument("VWiS incremental outflow requires the type-4 high-K side");
                }
            } else if (outlet != dirichlet || (!outlet && pressure_boundary.value[i])) {
                throw std::invalid_argument("outflow needs pressure Dirichlet; prescribed velocity needs generated pressure Neumann data");
            }
            if ((velocity_boundary.velocity[i] && aliases(*f,*velocity_boundary.velocity[i])) ||
                (pressure_boundary.value[i] && aliases(*f,*pressure_boundary.value[i]))) {
                throw std::invalid_argument("flow state must not alias physical boundary data");
            }
        }
    }
}
}

GeneralAdvanceResult advance_general_flow(
    GeneralAdvanceState& state, GeneralAdvanceGeometry const& grid,
    GeneralVelocityBoundaryData const& velocity_boundary,
    GeneralPressureBoundaryData const& pressure_boundary,
    GeneralAdvanceOptions const& options, FaceView const& source,
    GeneralPressureWorkspace* pressure_workspace, LESDiagnostics* les_diagnostics)
{
    validate(state,grid,velocity_boundary,pressure_boundary,options,source);
    auto const& geometry = grid.geometry;
    auto const& cells = state.velocity.boxArray();
    auto const& dm = state.velocity.DistributionMap();
    Faces old, trial, candidate, base, predictor, old_rate, trial_rate, candidate_rate, target, scratch;
    amrex::Array<amrex::MultiFab,6> neumann;
    for (int d = 0; d < 3; ++d) {
        auto const& faces = state.flux[d]->boxArray();
        for (auto* group : {&old,&trial,&candidate,&base,&predictor,&old_rate,&trial_rate,
                            &candidate_rate,&target,&scratch}) {
            (*group)[d].define(faces,dm,1,0);
        }
        if (!geometry.isPeriodic(d)) {
            for (int side = 0; side < 2; ++side) {
                if (velocity_boundary.type[2*d+side] != Boundary::Outflow) {
                    neumann[2*d+side].define(faces,dm,1,0);
                }
            }
        }
    }
    amrex::MultiFab velocity(cells,dm,3,2), pressure(cells,dm,1,2), rhs(cells,dm,1,0);
    bool const energy_budget = options.energy_constraint || options.audit_energy_budget;
    amrex::MultiFab old_velocity, midpoint, reconstructed_rate;
    if (energy_budget) {
        old_velocity.define(cells,dm,3,2);
        midpoint.define(cells,dm,3,2);
        reconstructed_rate.define(cells,dm,3,0);
    }
    GeneralAdvanceResult report;
    report.pressure_time = state.time+0.5*options.dt;
    for (int d = 0; d < 3; ++d) {
        if (!finite(*state.flux[d])) {
            report.status = GeneralAdvanceResult::Status::InvalidInitialState;
            return report;
        }
        copy(old[d],*state.flux[d]);
        old[d].OverrideSync(geometry.periodicity());
        copy(scratch[d],old[d]);
        amrex::MultiFab::Subtract(scratch[d],*state.flux[d],0,0,1,0);
        if (scratch[d].norm0(0) != 0) {
            report.status = GeneralAdvanceResult::Status::InvalidInitialState;
            return report;
        }
        if (source[d]) {
            copy(scratch[d],*source[d]);
            scratch[d].OverrideSync(geometry.periodicity());
            amrex::MultiFab::Subtract(scratch[d],*source[d],0,0,1,0);
            if (scratch[d].norm0(0) != 0) {
                throw std::invalid_argument("general advance face source must be synchronized");
            }
        }
    }
    negative_net(old,1,rhs,&grid.cell_volume);
    report.max_divergence = rhs.norm0(0);
    if (!finite(rhs) || report.max_divergence > options.divergence_tolerance) {
        report.status = GeneralAdvanceResult::Status::InvalidInitialState;
        return report;
    }

    diagnose_cfl(old,grid,report);
    auto pressure_coefficients = grid.face_coefficients;
    if (grid.vwis_face_metrics) {
        for (int d = 0; d < 3; ++d) {
            pressure_coefficients[d] = &grid.vwis_face_metrics->pressure_coefficients[d];
        }
    }
    GeneralMomentumWorkspace workspace;
    std::optional<LESWorkspace> les;
    if (options.les.model != LESModel::None) les.emplace(options.les,grid.wall_distance);
    auto* les_work = les ? &*les : nullptr;
    auto const momentum = [&](Faces const& flux, Faces& rate, bool old_endpoint = false) {
        compute_general_momentum(read(flux),grid.face_area,pressure_coefficients,grid.cell_volume,
            geometry,velocity_boundary,options.viscosity,velocity,write(target),write(rate),&workspace,
            grid.vwis_face_metrics,nullptr,les_work,old_endpoint);
    };
    momentum(old,old_rate,les.has_value());
    const bool implicit_les = options.les.time_treatment == LESTimeTreatment::Implicit;
    auto const trial_momentum = [&](Faces const& flux, Faces& rate) {
        try {
            momentum(flux,rate);
        } catch (NonfiniteLESTrial const&) {
            return false;
        }
        if (!implicit_les) return true;
        int bad = 0;
        for (auto const& face : rate) bad |= !face.is_finite(true);
        amrex::ParallelDescriptor::ReduceIntMax(bad);
        return bad == 0;
    };
    report.max_boundary_flux_error = boundary_error(old,target,geometry,velocity_boundary);
    // The constraint direction must have homogeneous normal boundary flux.
    Real const initial_boundary_tolerance = options.energy_constraint ? 0 : options.absolute_tolerance;
    if (report.max_boundary_flux_error > initial_boundary_tolerance) {
        report.status = GeneralAdvanceResult::Status::InvalidInitialState;
        return report;
    }

    if (les && !les_diagnostics) les->release_snapshot();

    Real const dt = options.dt;
    Real old_velocity_squared = 0;
    if (energy_budget) {
        copy(old_velocity,velocity,2);
        old_velocity_squared = velocity_power(old_velocity,old_velocity,grid.cell_volume);
        if (!nonnegative(old_velocity_squared)) {
            report.status = GeneralAdvanceResult::Status::InvalidInitialState;
            return report;
        }
    }
    Real multiplier = 0;
    auto const predict = [&](int d, Faces const& endpoint, Faces const& endpoint_rate) {
        copy(predictor[d],base[d]);
        amrex::MultiFab::Saxpy(predictor[d],0.5*dt,endpoint_rate[d],0,0,1,0);
        if (options.energy_constraint) {
            Real const half_impulse = 0.5*dt*multiplier;
            amrex::MultiFab::Saxpy(predictor[d],half_impulse,old[d],0,0,1,0);
            amrex::MultiFab::Saxpy(predictor[d],half_impulse,endpoint[d],0,0,1,0);
        }
        predictor[d].OverrideSync(geometry.periodicity());
    };
    auto const power = [&](Faces const& rate) {
        reconstruct_general_cell_velocity(read(rate),grid.face_area,reconstructed_rate);
        return velocity_power(midpoint,reconstructed_rate,grid.cell_volume);
    };
    for (int d = 0; d < 3; ++d) {
        copy(trial[d],old[d]);
        copy(trial_rate[d],old_rate[d]);
        copy(base[d],old[d]);
        amrex::MultiFab::Saxpy(base[d],0.5*dt,old_rate[d],0,0,1,0);
        if (source[d]) amrex::MultiFab::Saxpy(base[d],dt,*source[d],0,0,1,0);
    }

    GeneralPressureWorkspace step_pressure_workspace;
    auto* pressure_work = pressure_workspace ? pressure_workspace : &step_pressure_workspace;
    if (!options.reuse_pressure_preconditioner) pressure_work = nullptr;
    nonlinear::FaceSpace const face_space(old,geometry.periodicity());
    std::unique_ptr<nonlinear::Anderson> anderson;
    if (options.nonlinear_solver == GeneralNonlinearSolver::Anderson) {
        anderson = std::make_unique<nonlinear::Anderson>(old,face_space,
            std::min(options.krylov_restart,std::max(1,options.max_iterations)));
    }
    for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
        report.iterations = iteration;
        ++report.nonlinear_evaluations;
        auto bc = pressure_boundary;
        for (int d = 0; d < 3; ++d) {
            predict(d,trial,trial_rate);
            if (geometry.isPeriodic(d)) continue;
            for (int side = 0; side < 2; ++side) {
                int const i = 2*d+side;
                if (velocity_boundary.type[i] == Boundary::Outflow) continue;
                set_general_pressure_neumann_flux(predictor[d],target[d],geometry,d,side != 0,dt,neumann[i]);
                bc.value[i] = &neumann[i];
            }
        }
        negative_net(predictor,dt,rhs,nullptr);
        if (!finite(rhs)) return report;
        ++report.pressure_solves;
        report.pressure = solve_general_pressure(rhs,grid.cell_volume,pressure_coefficients,
            geometry,bc,options.pressure,pressure,pressure_work);
        report.pressure_preconditioner_builds += report.pressure.preconditioner_builds;
        report.pressure_preconditioner_reuses += report.pressure.preconditioner_reuses;
        report.pressure_preconditioner_setup_seconds += report.pressure.preconditioner_setup_seconds;
        if (report.pressure.status != GeneralPressureSolveResult::Status::Converged) {
            report.status = GeneralAdvanceResult::Status::PressureFailure;
            return report;
        }

        pressure.FillBoundary(geometry.periodicity());
        correct_general_pressure_flux(pressure,pressure_coefficients,geometry,bc,read(predictor),dt,write(candidate));
        Real scale = 0;
        for (int d = 0; d < 3; ++d) {
            if (!finite(candidate[d])) return report;
            scale = std::max(scale,std::max(candidate[d].norm0(0),old[d].norm0(0)));
        }
        Real const tolerance = options.absolute_tolerance+options.relative_tolerance*scale;
        report.fixed_point_error = face_difference(candidate,trial,scratch);
        report.final_residual_l2 = face_space.norm(scratch);
        if (iteration == 1) report.initial_residual_l2 = report.final_residual_l2;
        if (!trial_momentum(candidate,candidate_rate)) return report;
        // The pressure correction used R(trial). Re-evaluate the momentum at
        // the corrected state to measure the actual CN equation defect.
        report.momentum_defect = 0.5*dt*face_difference(candidate_rate,trial_rate,scratch);
        negative_net(candidate,1,rhs,&grid.cell_volume);
        report.max_divergence = rhs.norm0(0);
        report.max_boundary_flux_error = boundary_error(candidate,target,geometry,velocity_boundary);
        bool accept = report.fixed_point_error <= tolerance && report.momentum_defect <= tolerance &&
            finite(rhs) && finite(velocity,2) && finite(pressure) &&
            report.max_divergence <= options.divergence_tolerance && report.max_boundary_flux_error <= tolerance;
        if (options.energy_constraint || (energy_budget && accept)) {
            auto& energy = report.energy;
            energy.multiplier = multiplier;
            amrex::MultiFab::LinComb(midpoint,0.5,old_velocity,0,0.5,velocity,0,0,3,2);
            for (int d = 0; d < 3; ++d) {
                copy(scratch[d],candidate[d]);
                amrex::MultiFab::Subtract(scratch[d],old[d],0,0,1,0);
            }
            // R is linear. Reconstruct the face increment before dividing
            // by dt, avoiding subtraction of two global energy integrals.
            energy.kinetic_energy_rate = power(scratch)/dt;
            energy.viscous_dissipation = general_viscous_dissipation(
                midpoint,grid.cell_volume,grid.face_area,options.viscosity);
            Real const residual = energy.kinetic_energy_rate+energy.viscous_dissipation;
            Real const new_velocity_squared = velocity_power(velocity,velocity,grid.cell_volume);
            if (!std::isfinite(residual) || !nonnegative(new_velocity_squared)) return report;
            // The midpoint balance can be enforced to the precision of
            // the endpoint fluxes, even when the physical rate is tiny.
            Real const roundoff = 32*std::numeric_limits<Real>::epsilon()*
                std::max(old_velocity_squared,new_velocity_squared)/dt;
            if (options.energy_constraint && std::abs(residual) > roundoff) {
                accept = false;
                // With the endpoint frozen, the predictor responds by
                // dt F^mid per unit lambda. Its energy rate derivative is
                // <R(F^new), V R(F^mid)>, using the latest midpoint as the
                // direction for the next coupled iteration.
                Real const slope = velocity_power(velocity,midpoint,grid.cell_volume);
                if (!(slope > 0) || !std::isfinite(slope)) return report;
                multiplier -= residual/slope;
                if (!std::isfinite(multiplier) || !std::isfinite(dt*multiplier)) return report;
            }
            if (accept) {
                // Audit the full augmented equation using the accepted
                // endpoint rate, pressure and multiplier.
                for (int d = 0; d < 3; ++d) predict(d,candidate,candidate_rate);
                correct_general_pressure_flux(pressure,grid.face_coefficients,geometry,bc,
                    read(predictor),dt,write(scratch));
                report.momentum_defect = face_difference(candidate,scratch,predictor);
                accept = report.momentum_defect <= tolerance;
            }
            if (accept) {
                for (auto& f : scratch) f.setVal(0);
                correct_general_pressure_flux(pressure,grid.face_coefficients,geometry,bc,
                    read(scratch),1,write(scratch));
                energy.pressure_power = power(scratch);
                energy.constraint_power = multiplier*velocity_power(midpoint,midpoint,grid.cell_volume);
                mean_faces(predictor,old_rate,candidate_rate);
                Real const momentum_power = power(predictor);
                energy.convective_power = momentum_power;
                if (options.viscosity > 0) {
                    // Recover the inviscid component with the same stencil
                    // and boundary closure as the endpoint momentum rates.
                    amrex::MultiFab reconstructed_rate_with_halos(cells,dm,3,2);
                    auto const inviscid = [&](Faces const& f, Faces& rate) {
                        compute_general_momentum(read(f),grid.face_area,grid.face_coefficients,grid.cell_volume,
                            geometry,velocity_boundary,0,reconstructed_rate_with_halos,write(target),write(rate),&workspace);
                    };
                    inviscid(old,predictor);
                    inviscid(candidate,scratch);
                    mean_faces(predictor,predictor,scratch);
                    energy.convective_power = power(predictor);
                }
                energy.viscous_power = momentum_power-energy.convective_power;
                energy.budget_residual = energy.kinetic_energy_rate-
                    (momentum_power+energy.pressure_power+energy.constraint_power);
                if (!std::isfinite(energy.budget_residual)) return report;
            }
        }
        if (accept) {
            for (int d = 0; d < 3; ++d) copy(*state.flux[d],candidate[d]);
            copy(state.velocity,velocity,2);
            copy(state.pressure,pressure);
            if (les) {
                report.les = GeneralLESStep{state.time,les->statistics};
                if (les_diagnostics) *les_diagnostics = std::move(les->diagnostics);
            }
            state.time += dt;
            ++state.step;
            state.pressure_time = report.pressure_time;
            report.status = GeneralAdvanceResult::Status::Converged;
            report.converged = true;
            return report;
        }
        if (anderson && iteration < options.max_iterations) {
            face_difference(candidate,trial,scratch);
            anderson->mix(candidate,scratch);
            if (!trial_momentum(candidate,candidate_rate)) return report;
        }
        for (int d = 0; d < 3; ++d) {
            std::swap(trial[d],candidate[d]);
            std::swap(trial_rate[d],candidate_rate[d]);
        }
    }
    return report;
}

namespace {

// RHSSolver and CalculatePressureGradient leave every physical normal face
// outside the native momentum equation. FormBcs fixes prescribed faces, and
// the high-K outlet remains frozen until the predictor has converged.
void hold_predictor_boundary(amrex::MultiFab& predictor, amrex::MultiFab const& target,
                             amrex::MultiFab const& old, int d, amrex::Geometry const& geometry,
                             GeneralVelocityBoundaryData const& boundary)
{
    if (geometry.isPeriodic(d)) return;
    auto const& domain = geometry.Domain();
    for (int side = 0; side < 2; ++side) {
        bool const outlet = boundary.type[2*d+side] == Boundary::Outflow;
        auto const& fixed = outlet ? old : target;
        int const face = side ? domain.bigEnd(d)+1 : domain.smallEnd(d);
        for (amrex::MFIter mfi(predictor,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto plane = mfi.tilebox();
            if (face < plane.smallEnd(d) || face > plane.bigEnd(d)) continue;
            plane.setRange(d,face,1);
            auto const out = predictor.array(mfi);
            auto const in = fixed.const_array(mfi);
            amrex::ParallelFor(plane,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                out(i,j,k) = in(i,j,k);
            });
        }
    }
}

// The native Picard iteration accepts the point at which the predictor
// map was evaluated. Its already reconstructed velocity feeds the outlet.
bool solve_vwis_picard(Faces& trial, Faces& next, Faces& scratch,
                       nonlinear::FaceSpace const& face_space, nonlinear::FaceOperator const& map,
                       Real old_scale, GeneralAdvanceOptions const& options, GeneralAdvanceResult& report)
{
    for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
        report.iterations = iteration;
        ++report.nonlinear_evaluations;
        if (!map(trial,next)) return false;
        Real scale = old_scale;
        for (auto const& face : next) scale = std::max(scale,face.norm0(0));
        report.momentum_defect = face_difference(next,trial,scratch);
        report.fixed_point_error = report.momentum_defect;
        report.final_residual_l2 = face_space.norm(scratch);
        if (iteration == 1) report.initial_residual_l2 = report.final_residual_l2;
        if (report.momentum_defect <= options.absolute_tolerance+options.relative_tolerance*scale) return true;
        std::swap(trial,next);
    }
    return false;
}

void validate_vwis_history(GeneralAdvanceState const& state, GeneralAdvanceOptions const& options,
                           VWiSIncrementalHistory const& history, bool bdf2)
{
    if (!bdf2) {
        if (history.previous_step != -1 || history.previous_dt != 0 || history.previous_time != 0) {
            throw std::invalid_argument("VWiS CN and BDF2 histories cannot be interchanged");
        }
        for (auto const& f : history.previous_flux) {
            if (f.isDefined()) throw std::invalid_argument("VWiS CN cannot use BDF2 face history");
        }
        return;
    }
    Real const expected_pressure_time = state.step == 1 ?
        history.previous_time+0.5*options.dt : state.time;
    if (history.previous_step != state.step-1 ||
        (state.step == 0 && (history.previous_dt != 0 || history.previous_time != 0)) ||
        (state.step > 0 && (history.previous_dt != options.dt ||
         !std::isfinite(history.previous_time) || history.previous_time+options.dt != state.time ||
         state.pressure_time != expected_pressure_time))) {
        throw std::invalid_argument("VWiS BDF2 history requires consecutive endpoints at fixed dt");
    }
    for (int d = 0; d < 3; ++d) {
        auto const& previous = history.previous_flux[d];
        if (state.step == 0) {
            if (previous.isDefined()) throw std::invalid_argument("VWiS BDF2 startup must have empty face history");
        } else if (!previous.isDefined() || previous.boxArray() != state.flux[d]->boxArray() ||
                   previous.DistributionMap() != state.flux[d]->DistributionMap() ||
                   previous.nComp() != 1 || previous.nGrowVect() != amrex::IntVect(0) ||
                   !finite(previous) || aliases(previous,*state.flux[d])) {
            throw std::invalid_argument("VWiS BDF2 requires a distinct, finite previous face endpoint");
        }
    }
}

// Only the box owning the boundary cell contributes each physical face.
template <class Visit>
void visit_prescribed_faces(Faces const& target, amrex::Geometry const& geometry,
                            bool outlet, Visit const& visit)
{
    auto const& domain = geometry.Domain();
    for (int d = 0; d < 3; ++d) {
        if (geometry.isPeriodic(d)) continue;
        for (int side = 0; side < 2; ++side) {
            if (outlet && d == 2 && side) continue;
            int const face = side ? domain.bigEnd(d)+1 : domain.smallEnd(d);
            Real const inward = side ? -1 : 1;
            for (amrex::MFIter mfi(target[d],amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                auto plane = mfi.tilebox();
                if (face < plane.smallEnd(d) || face > plane.bigEnd(d)) continue;
                plane.setRange(d,face,1);
                visit(plane,target[d].const_array(mfi),inward);
            }
        }
    }
}

template <class Op>
Real local_inflow_reduction(Faces const& target, amrex::Geometry const& geometry, bool outlet)
{
    amrex::ReduceOps<Op> reduce;
    amrex::ReduceData<Real> data(reduce);
    using Tuple = typename decltype(data)::Type;
    constexpr bool maximum = std::is_same_v<Op,amrex::ReduceOpMax>;
    visit_prescribed_faces(target,geometry,outlet,[&](amrex::Box const& plane,
                            amrex::Array4<Real const> const& f, Real inward) {
        reduce.eval(plane,data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
            Real const flux = f(i,j,k);
            if (maximum) {
                constexpr Real invalid = std::numeric_limits<Real>::infinity();
                return {std::isfinite(flux) ? std::abs(flux) : invalid};
            }
            return {inward*flux};
        });
    });
    return amrex::get<0>(data.value());
}

Real prescribed_inflow(Faces const& target, amrex::Geometry const& geometry, bool outlet)
{
    Real inflow = local_inflow_reduction<amrex::ReduceOpSum>(target,geometry,outlet);
    amrex::ParallelDescriptor::ReduceRealSum(inflow);
    return inflow;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::GpuArray<Real,3> vwis_outlet_cell_area(amrex::Array4<Real const> const& a, int i,int j,int k)
{
    // CurvGrid::FormMetrics stores Zet as the average of the two bounding
    // area vectors at the cell center.
    return {0.5*(a(i,j,k,0)+a(i,j,k-1,0)),
            0.5*(a(i,j,k,1)+a(i,j,k-1,1)),
            0.5*(a(i,j,k,2)+a(i,j,k-1,2))};
}

template <class Op>
amrex::Array<Real,2> clip_vwis_outlet(amrex::MultiFab& predictor, amrex::MultiFab const& velocity,
                                    amrex::MultiFab const& area, int outlet_k, bool extrapolate,
                                    amrex::MultiFab* raw, amrex::MultiFab* clipped)
{
    amrex::ReduceOps<Op,Op> reduce;
    amrex::ReduceData<Real,Real> data(reduce);
    using Tuple = typename decltype(data)::Type;
    constexpr bool maximum = std::is_same_v<Op,amrex::ReduceOpMax>;
    for (amrex::MFIter mfi(predictor,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto plane = mfi.tilebox();
        if (outlet_k < plane.smallEnd(2) || outlet_k > plane.bigEnd(2)) continue;
        plane.setRange(2,outlet_k,1);
        auto const f = predictor.array(mfi);
        auto const u = velocity.const_array(mfi);
        auto const a = area.const_array(mfi);
        auto const r = raw ? raw->array(mfi) : amrex::Array4<Real>{};
        auto const c = clipped ? clipped->array(mfi) : amrex::Array4<Real>{};
        reduce.eval(plane,data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
            auto const s = vwis_outlet_cell_area(a,i,j,k);
            // Integrator::Solve uses the last interior Cartesian velocity
            // on both sides of the outlet before clipping inward flow.
            Real const extrapolated = extrapolate ?
                u(i,j,k-1,0)*s[0]+u(i,j,k-1,1)*s[1]+u(i,j,k-1,2)*s[2] : f(i,j,k);
            Real const after_clip = extrapolate && extrapolated < 0 ? 0 : extrapolated;
            if (r) r(i,j,k) = extrapolated;
            if (c) c(i,j,k) = after_clip;
            f(i,j,k) = after_clip;
            Real const magnitude = std::sqrt(s[0]*s[0]+s[1]*s[1]+s[2]*s[2]);
            if (maximum) {
                constexpr Real invalid = std::numeric_limits<Real>::infinity();
                return {std::isfinite(after_clip) ? std::abs(after_clip) : invalid,
                        std::isfinite(magnitude) ? magnitude : invalid};
            }
            return {after_clip,magnitude};
        });
    }
    auto const totals = data.value();
    return {amrex::get<0>(totals),amrex::get<1>(totals)};
}

using FaceSumDigit = amrex::Long;
constexpr int face_sum_digits = 4;
using FaceSumParts = amrex::GpuArray<FaceSumDigit,face_sum_digits>;

// Use common binary units so that every local digit and its MPI sum
// are exact integers. Four 26-bit chunks give the small signed imbalance
// room for cancellation before conversion to Real.
struct BoundarySumScale {
    int exponent;
    int digit_bits;

    AMREX_GPU_HOST_DEVICE
    FaceSumParts partition(Real value) const noexcept
    {
        Real fraction = std::ldexp(value,-exponent);
        FaceSumParts bin{};
        for (int i = 0; i < face_sum_digits; ++i) {
            fraction = std::ldexp(fraction,digit_bits);
            bin[i] = static_cast<FaceSumDigit>(fraction);
            fraction -= static_cast<Real>(bin[i]);
        }
        return bin;
    }

    Real combine(FaceSumParts digits) const noexcept
    {
        FaceSumDigit const radix = FaceSumDigit(1) << digit_bits;
        for (int i = face_sum_digits-1; i > 0; --i) {
            digits[i-1] += digits[i]/radix;
            digits[i] %= radix;
        }
        // Determine the sign before borrowing, then give all digits that
        // sign so conversion cannot subtract nearly equal floating values.
        Real sign = 1;
        for (auto digit : digits) {
            if (digit != 0) {
                if (digit < 0) sign = -1;
                break;
            }
        }
        if (sign < 0) {
            for (auto& digit : digits) digit = -digit;
        }
        for (int i = face_sum_digits-1; i > 0; --i) {
            if (digits[i] < 0) {
                digits[i] += radix;
                --digits[i-1];
            }
        }
        Real sum = 0;
        for (int i = face_sum_digits-1; i >= 0; --i) {
            sum = std::ldexp(sum,-digit_bits)+static_cast<Real>(digits[i]);
        }
        return std::ldexp(sign*sum,exponent-digit_bits);
    }
};

bool precise_outlet_totals(amrex::MultiFab const& predictor, amrex::MultiFab const& area,
                           Faces const& target, amrex::Geometry const& geometry, int outlet_k,
                           amrex::Array<Real,2> maxima, VWiSIncrementalAdvanceResult& report,
                           Real& deficit)
{
    Real const inlet_max = local_inflow_reduction<amrex::ReduceOpMax>(target,geometry,true);
    maxima[0] = std::max(Real(0),std::max(maxima[0],inlet_max));
    maxima[1] = std::max(Real(0),maxima[1]);
    amrex::ParallelDescriptor::ReduceRealMax(maxima.data(),2);
    if (!nonnegative(maxima[0]) || !std::isfinite(maxima[1]) || !(maxima[1] > 0)) return false;

    auto const& domain = geometry.Domain();
    FaceSumDigit maximum_plane = 0;
    for (int d = 0; d < 3; ++d) {
        maximum_plane = std::max(maximum_plane,domain.numPts()/domain.length(d));
    }
    constexpr int sides_and_carry = 12; // Six physical sides and headroom for carry.
    FaceSumDigit const digit_limit = std::numeric_limits<FaceSumDigit>::max()/sides_and_carry/maximum_plane;
    int bits = std::min(26,std::numeric_limits<Real>::digits-1);
    while (bits > 0 && (FaceSumDigit(1) << bits) > digit_limit) --bits;
    if (bits == 0) return false;
    BoundarySumScale const flux_scale{maxima[0] > 0 ? std::ilogb(maxima[0])+1 : 0,bits};
    BoundarySumScale const area_scale{std::ilogb(maxima[1])+1,bits};

    using Sum = amrex::ReduceOpSum;
    using Digit = FaceSumDigit;
    amrex::ReduceOps<Sum,Sum,Sum,Sum, Sum,Sum,Sum,Sum, Sum,Sum,Sum,Sum> reduce;
    amrex::ReduceData<Digit,Digit,Digit,Digit, Digit,Digit,Digit,Digit, Digit,Digit,Digit,Digit> data(reduce);
    using Tuple = decltype(data)::Type;
    // Accumulate inflow and the signed deficit in the same binary units.
    // The second group receives actual incoming flux and negative outgoing
    // flux, avoiding the subtraction of two rounded totals near balance.
    visit_prescribed_faces(target,geometry,true,[&](amrex::Box const& plane,
                            amrex::Array4<Real const> const& f, Real inward) {
        reduce.eval(plane,data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
            auto const x = flux_scale.partition(inward*f(i,j,k));
            return {x[0],x[1],x[2],x[3], x[0],x[1],x[2],x[3], 0,0,0,0};
        });
    });
    for (amrex::MFIter mfi(predictor,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto plane = mfi.tilebox();
        if (outlet_k < plane.smallEnd(2) || outlet_k > plane.bigEnd(2)) continue;
        plane.setRange(2,outlet_k,1);
        auto const f = predictor.const_array(mfi);
        auto const a = area.const_array(mfi);
        reduce.eval(plane,data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
            auto const s = vwis_outlet_cell_area(a,i,j,k);
            auto const x = flux_scale.partition(-f(i,j,k));
            auto const w = area_scale.partition(std::sqrt(s[0]*s[0]+s[1]*s[1]+s[2]*s[2]));
            return {0,0,0,0, x[0],x[1],x[2],x[3], w[0],w[1],w[2],w[3]};
        });
    }
    auto const sums = data.value();
    using amrex::get;
    FaceSumDigit global[3*face_sum_digits]{
        get<0>(sums),get<1>(sums),get<2>(sums),get<3>(sums),
        get<4>(sums),get<5>(sums),get<6>(sums),get<7>(sums),
        get<8>(sums),get<9>(sums),get<10>(sums),get<11>(sums)};
    amrex::ParallelDescriptor::ReduceLongSum(global,3*face_sum_digits);
    report.inlet_flux = flux_scale.combine({global[0],global[1],global[2],global[3]});
    deficit = flux_scale.combine({global[4],global[5],global[6],global[7]});
    report.outlet_area = area_scale.combine({global[8],global[9],global[10],global[11]});
    return true;
}

bool repair_vwis_outlet(amrex::MultiFab& predictor, amrex::MultiFab const& velocity,
                       amrex::MultiFab const& area, Faces const& target, amrex::Geometry const& geometry,
                       bool extrapolate, bool reproducible, VWiSIncrementalAdvanceResult& report,
                       amrex::MultiFab* raw, amrex::MultiFab* clipped)
{
    int const outlet_k = geometry.Domain().bigEnd(2)+1;
    Real deficit = 0;
    if (reproducible) {
        auto const maxima = clip_vwis_outlet<amrex::ReduceOpMax>(predictor,velocity,area,outlet_k,
                                                                extrapolate,raw,clipped);
        if (!precise_outlet_totals(predictor,area,target,geometry,outlet_k,maxima,report,deficit)) return false;
    } else {
        auto global = clip_vwis_outlet<amrex::ReduceOpSum>(predictor,velocity,area,outlet_k,
                                                          extrapolate,raw,clipped);
        amrex::ParallelDescriptor::ReduceRealSum(global.data(),2);
        report.outlet_area = global[1];
        deficit = report.inlet_flux-global[0];
    }
    if (!std::isfinite(report.outlet_area) || !(report.outlet_area > 0)) return false;
    Real const correction = deficit/report.outlet_area;
    report.outlet_velocity_correction = correction;
    if (!std::isfinite(correction)) return false;
    // BcsUtility::FormBcs(ti,1) applies one Cartesian normal speed
    // correction to all outlet faces. It does not clip after the repair.
    for (amrex::MFIter mfi(predictor,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto plane = mfi.tilebox();
        if (outlet_k < plane.smallEnd(2) || outlet_k > plane.bigEnd(2)) continue;
        plane.setRange(2,outlet_k,1);
        auto const f = predictor.array(mfi);
        auto const a = area.const_array(mfi);
        amrex::ParallelFor(plane,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            auto const s = vwis_outlet_cell_area(a,i,j,k);
            f(i,j,k) += correction*std::sqrt(s[0]*s[0]+s[1]*s[1]+s[2]*s[2]);
        });
    }
    return true;
}
}

VWiSIncrementalAdvanceResult advance_vwis_incremental_flow(
    GeneralAdvanceState& state, GeneralAdvanceGeometry const& grid,
    GeneralVelocityBoundaryData const& velocity_boundary, GeneralAdvanceOptions const& options,
    VWiSIncrementalHistory& history, FaceView const& source, GeneralPressureWorkspace* pressure_workspace,
    VWiSIncrementalDiagnostics* diagnostics, LESDiagnostics* les_diagnostics)
{
    GeneralPressureBoundaryData pressure_boundary;
    pressure_boundary.tangential = GeneralPressureTangentialStencil::VWiS;
    validate(state,grid,velocity_boundary,pressure_boundary,options,source,true);
    auto const& geometry = grid.geometry;
    auto const& cells = state.velocity.boxArray();
    auto const& dm = state.velocity.DistributionMap();
    Real const dt = options.dt;
    bool const bdf2 = options.vwis_time_scheme == VWiSTimeScheme::BDF2;
    bool const use_bdf2 = bdf2 && state.step > 0;
    bool const newton = options.nonlinear_solver == GeneralNonlinearSolver::NewtonGMRES;
    validate_vwis_history(state,options,history,bdf2);
    VWiSIncrementalAdvanceResult report;
    report.time_coefficient = use_bdf2 ? Real(1.5) : Real(1);
    report.pressure_time = state.time+(use_bdf2 ? dt : 0.5*dt);
    Real const pressure_impulse = dt/report.time_coefficient;
    Real const new_rate_impulse = use_bdf2 ? pressure_impulse : 0.5*dt;
    bool const outlet = !geometry.isPeriodic(2) && velocity_boundary.type[5] == Boundary::Outflow;
    bool inlet = false;
    for (int d = 0; d < 3; ++d) {
        if (geometry.isPeriodic(d)) continue;
        inlet = inlet || velocity_boundary.type[2*d] == Boundary::Inlet ||
            velocity_boundary.type[2*d+1] == Boundary::Inlet;
    }
    amrex::MultiFab inlet_reference;
    if (inlet && state.step != 0) {
        auto const& previous = history.previous_velocity;
        if (!previous.isDefined() || previous.boxArray() != cells || previous.DistributionMap() != dm ||
            previous.nComp() != 3 || !finite(previous) || aliases(previous,state.velocity) ||
            aliases(previous,state.pressure) || aliases(previous,grid.cell_volume)) {
            throw std::invalid_argument("VWiS inlet continuation requires a distinct previous velocity endpoint");
        }
        inlet_reference.define(cells,dm,3,2);
        copy(inlet_reference,previous);
        inlet_reference.FillBoundary(geometry.periodicity());
    }
    Faces old, base, trial, next, rate, target, scratch;
    FaceView coefficients{};
    for (int d = 0; d < 3; ++d) {
        if (!finite(*state.flux[d])) {
            report.status = GeneralAdvanceResult::Status::InvalidInitialState;
            return report;
        }
        coefficients[d] = &grid.vwis_face_metrics->pressure_coefficients[d];
        auto const& faces = state.flux[d]->boxArray();
        for (auto* group : {&old,&base,&trial,&next,&rate,&target,&scratch}) {
            (*group)[d].define(faces,dm,1,0);
        }
        copy(old[d],*state.flux[d]);
        old[d].OverrideSync(geometry.periodicity());
        copy(scratch[d],old[d]);
        amrex::MultiFab::Subtract(scratch[d],*state.flux[d],0,0,1,0);
        if (scratch[d].norm0(0) != 0) {
            report.status = GeneralAdvanceResult::Status::InvalidInitialState;
            return report;
        }
        if (use_bdf2) {
            auto const& previous = history.previous_flux[d];
            copy(scratch[d],previous);
            scratch[d].OverrideSync(geometry.periodicity());
            amrex::MultiFab::Subtract(scratch[d],previous,0,0,1,0);
            if (scratch[d].norm0(0) != 0) {
                throw std::invalid_argument("VWiS BDF2 face history must be synchronized");
            }
        }
        if (source[d]) {
            copy(scratch[d],*source[d]);
            scratch[d].OverrideSync(geometry.periodicity());
            amrex::MultiFab::Subtract(scratch[d],*source[d],0,0,1,0);
            if (scratch[d].norm0(0) != 0) {
                throw std::invalid_argument("VWiS face source must be synchronized");
            }
        }
    }
    amrex::MultiFab velocity(cells,dm,3,2), old_pressure(cells,dm,1,2), phi(cells,dm,1,2);
    amrex::MultiFab rhs(cells,dm,1,0);
    negative_net(old,1,rhs,&grid.cell_volume);
    report.max_divergence = rhs.norm0(0);
    if (!finite(rhs) || !finite(state.pressure) || report.max_divergence > options.divergence_tolerance) {
        report.status = GeneralAdvanceResult::Status::InvalidInitialState;
        return report;
    }

    if (use_bdf2) {
        negative_net(history.previous_flux,1,rhs,&grid.cell_volume);
        if (!finite(rhs) || rhs.norm0(0) > options.divergence_tolerance) {
            throw std::invalid_argument("VWiS BDF2 face history must be divergence free");
        }
    }
    diagnose_cfl(old,grid,report);

    GeneralMomentumWorkspace work;
    std::optional<LESWorkspace> les;
    if (options.les.model != LESModel::None) {
        les.emplace(options.les,grid.wall_distance);
        les->native_type4_outlet = outlet;
    }
    auto* les_work = les ? &*les : nullptr;
    auto const momentum = [&](Faces const& flux, Faces& flux_rate,
                              VWiSMomentumBoundaryData const& boundary, bool old_endpoint = false) {
        compute_general_momentum(read(flux),grid.face_area,coefficients,grid.cell_volume,
            geometry,velocity_boundary,options.viscosity,velocity,write(target),write(flux_rate),&work,
            grid.vwis_face_metrics,&boundary,les_work,old_endpoint);
    };
    VWiSMomentumBoundaryData const old_boundary{
        inlet_reference.isDefined() ? &inlet_reference : nullptr,
        state.step == 0 && history.zero_padded_restart,
        state.step == 0 && history.zero_padded_outlet_corners};
    // BDF2 still needs the old endpoint for the inlet reference and diagnostic
    // snapshots. Its predictor equation only uses the trial momentum rate.
    momentum(old,rate,old_boundary,les.has_value());
    report.max_boundary_flux_error = boundary_error(old,target,geometry,velocity_boundary);
    if (report.max_boundary_flux_error > options.absolute_tolerance) {
        report.status = GeneralAdvanceResult::Status::InvalidInitialState;
        return report;
    }

    if (les && !les_diagnostics) les->release_snapshot();

    if (inlet) {
        if (!inlet_reference.isDefined()) inlet_reference.define(cells,dm,3,2);
        copy(inlet_reference,velocity,2);
    }
    VWiSMomentumBoundaryData const predictor_boundary{inlet ? &inlet_reference : nullptr};
    VWiSIncrementalDiagnostics snapshots;
    copy(old_pressure,state.pressure);
    old_pressure.FillBoundary(geometry.periodicity());
    // CN starts at F^n. BDF2 starts at F^n+(F^n-F^(n-1))/3, preserving
    // a bitwise steady endpoint before applying pressure and source.
    if (use_bdf2) {
        for (int d = 0; d < 3; ++d) {
            copy(next[d],old[d]);
            amrex::MultiFab::Subtract(next[d],history.previous_flux[d],0,0,1,0);
            next[d].mult(Real(1)/3,0,1,0);
            amrex::MultiFab::Add(next[d],old[d],0,0,1,0);
        }
    }
    correct_general_pressure_flux(old_pressure,coefficients,geometry,pressure_boundary,
        use_bdf2 ? read(next) : read(old),pressure_impulse,write(base));
    if (diagnostics) {
        for (int d = 0; d < 3; ++d) {
            snapshots.old_momentum_rate[d].define(rate[d].boxArray(),dm,1,0);
            snapshots.old_pressure_gradient[d].define(rate[d].boxArray(),dm,1,0);
            copy(snapshots.old_momentum_rate[d],rate[d]);
            scratch[d].setVal(0);
            hold_predictor_boundary(snapshots.old_momentum_rate[d],scratch[d],scratch[d],
                d,geometry,velocity_boundary);
        }
        correct_general_pressure_flux(old_pressure,coefficients,geometry,pressure_boundary,
            read(scratch),1,write(snapshots.old_pressure_gradient));
        for (auto& dp : snapshots.old_pressure_gradient) dp.mult(-1,0,1,0);
    }
    Real old_scale = 0;
    for (int d = 0; d < 3; ++d) {
        copy(trial[d],old[d]);
        old_scale = std::max(old_scale,old[d].norm0(0));
        if (!use_bdf2) amrex::MultiFab::Saxpy(base[d],0.5*dt,rate[d],0,0,1,0);
        if (source[d]) amrex::MultiFab::Saxpy(base[d],pressure_impulse,*source[d],0,0,1,0);
        hold_predictor_boundary(base[d],target[d],old[d],d,geometry,velocity_boundary);
        if (newton) hold_predictor_boundary(trial[d],target[d],old[d],d,geometry,velocity_boundary);
    }

    // Hold all exterior normal faces at their prescribed or incoming
    // values. The high-K clip and mass repair are applied after the root.
    const bool implicit_les = options.les.time_treatment == LESTimeTreatment::Implicit;
    auto const evaluate_momentum = [&](Faces const& x, Faces& r) {
        try {
            momentum(x,r,predictor_boundary);
            return true;
        } catch (NonfiniteLESTrial const&) {
            return false;
        } catch (std::runtime_error const&) {
            if (newton && !implicit_les) return false;
            throw;
        }
    };
    nonlinear::FaceOperator const map = [&](Faces const& x, Faces& mapped) {
        if (!evaluate_momentum(x,rate)) return false;
        for (int d = 0; d < 3; ++d) {
            copy(mapped[d],base[d]);
            amrex::MultiFab::Saxpy(mapped[d],new_rate_impulse,rate[d],0,0,1,0);
            hold_predictor_boundary(mapped[d],target[d],old[d],d,geometry,velocity_boundary);
        }
        return nonlinear::finite(mapped);
    };
    nonlinear::FaceSpace const face_space(old,geometry.periodicity());
    if (newton) {
        auto sample = nonlinear::make_faces(old);
        auto plus = nonlinear::make_faces(old);
        for (auto& f : scratch) f.setVal(0);
        Real const reference_flux = std::max(face_space.norm(old),face_space.norm(base));
        nonlinear::FaceOperator const free_momentum = [&](Faces const& x, Faces& r) {
            if (!evaluate_momentum(x,r)) return false;
            for (int d = 0; d < 3; ++d) {
                hold_predictor_boundary(r[d],scratch[d],scratch[d],d,geometry,velocity_boundary);
            }
            return true;
        };
        nonlinear::FaceOperator const residual = [&](Faces const& x, Faces& r) {
            if (!map(x,next)) return false;
            nonlinear::assign(r,x);
            nonlinear::axpy(r,-1,next);
            return nonlinear::finite(r);
        };
        nonlinear::FaceOperator const jacobian = [&](Faces const& direction, Faces& r) {
            Real const direction_norm = face_space.norm(direction);
            if (direction_norm == 0) {
                for (auto& f : r) f.setVal(0);
                return true;
            }
            // The frozen momentum operator is quadratic in flux, so its
            // central difference is exact for any perturbation. Implicit
            // SGS requires a local difference for the nonquadratic closure.
            Real const step_scale = implicit_les ? std::cbrt(std::numeric_limits<Real>::epsilon()) : Real(1);
            Real const perturbation = step_scale*(reference_flux > 0 ? reference_flux : Real(1))/direction_norm;
            return nonlinear::centered_jacobian(trial,direction,perturbation,new_rate_impulse,
                                               free_momentum,sample,plus,r);
        };
        if (!nonlinear::newton_gmres(trial,face_space,residual,jacobian,old_scale,options,report)) {
            return report;
        }
    } else if (!solve_vwis_picard(trial,next,scratch,face_space,map,old_scale,options,report)) {
        return report;
    }

    if (!outlet || !newton) report.inlet_flux = prescribed_inflow(target,geometry,outlet);
    if (outlet) {
        if (diagnostics) {
            snapshots.outlet_flux_raw.define(trial[2].boxArray(),dm,1,0);
            snapshots.outlet_flux_clipped.define(trial[2].boxArray(),dm,1,0);
        }
        if (!repair_vwis_outlet(trial[2],velocity,*grid.face_area[2],target,geometry,
                               state.step != 0,newton,report,
                               diagnostics ? &snapshots.outlet_flux_raw : nullptr,
                               diagnostics ? &snapshots.outlet_flux_clipped : nullptr)) return report;
    }

    negative_net(trial,pressure_impulse,rhs,nullptr);
    if (!finite(rhs)) return report;
    // Check mass compatibility in units of net flux divided by the
    // projection impulse, then project the roundoff constant from the RHS.
    // Native PoissonSolver::RemoveNullspace operates on the solution.
    Real const rhs_sum = rhs.sum(0);
    Real const balance_scale = rhs.norm1(0)+std::abs(report.inlet_flux)/pressure_impulse;
    if (std::abs(rhs_sum) > 64*std::numeric_limits<Real>::epsilon()*balance_scale) {
        report.status = GeneralAdvanceResult::Status::PressureFailure;
        report.pressure.status = GeneralPressureSolveResult::Status::Incompatible;
        report.pressure.integrated_compatibility_defect = rhs_sum;
        return report;
    }
    rhs.plus(-rhs_sum/static_cast<Real>(geometry.Domain().numPts()),0,1,0);

    VWiSPressureCompensation compensation;
    ++report.pressure_solves;
    report.pressure = solve_general_pressure(rhs,grid.cell_volume,coefficients,geometry,
        pressure_boundary,options.pressure,phi,options.reuse_pressure_preconditioner ? pressure_workspace : nullptr,
        &compensation);
    report.pressure.integrated_compatibility_defect = rhs_sum;
    report.pressure_preconditioner_builds = report.pressure.preconditioner_builds;
    report.pressure_preconditioner_reuses = report.pressure.preconditioner_reuses;
    report.pressure_preconditioner_setup_seconds = report.pressure.preconditioner_setup_seconds;
    if (report.pressure.status != GeneralPressureSolveResult::Status::Converged) {
        report.status = GeneralAdvanceResult::Status::PressureFailure;
        return report;
    }

    if (report.pressure.compensated_increment) {
        // Reuse the same audited gradient and round the sum into the
        // ordinary single-Real pressure stored at the accepted endpoint.
        apply_compensated_vwis_increment(phi,compensation,read(trial),pressure_impulse,geometry,
                                         write(next),old_pressure);
    } else {
        phi.FillBoundary(geometry.periodicity());
        correct_general_pressure_flux(phi,coefficients,geometry,pressure_boundary,
                                      read(trial),pressure_impulse,write(next));
        amrex::MultiFab::Add(old_pressure,phi,0,0,1,0);
    }
    negative_net(next,1,rhs,&grid.cell_volume);
    report.max_divergence = rhs.norm0(0);
    report.max_boundary_flux_error = boundary_error(next,target,geometry,velocity_boundary);
    if (!finite(rhs) || !finite(old_pressure) || report.max_divergence > options.divergence_tolerance ||
        report.max_boundary_flux_error > options.absolute_tolerance) return report;

    reconstruct_general_cell_velocity(read(next),grid.face_area,velocity);
    fill_general_velocity_boundary(velocity,grid.face_area,geometry,velocity_boundary,write(target),
                                   &predictor_boundary);
    if (!finite(velocity,2)) return report;

    for (int d = 0; d < 3; ++d) copy(*state.flux[d],next[d]);
    copy(state.velocity,velocity,2);
    copy(state.pressure,old_pressure);
    if (bdf2) {
        history.previous_flux = std::move(old);
        history.previous_step = state.step;
        history.previous_time = state.time;
        history.previous_dt = dt;
    }
    if (les) {
        report.les = GeneralLESStep{state.time,les->statistics};
        if (les_diagnostics) *les_diagnostics = std::move(les->diagnostics);
    }
    state.time += dt;
    ++state.step;
    state.pressure_time = report.pressure_time;
    if (inlet) history.previous_velocity = std::move(inlet_reference);
    if (diagnostics) {
        snapshots.phi = std::move(phi);
        if (report.pressure.compensated_increment) {
            snapshots.phi_low = std::move(compensation.low);
            snapshots.compensated_pressure_gradient = std::move(compensation.gradient);
        }
        snapshots.predictor_flux = std::move(trial);
        *diagnostics = std::move(snapshots);
    }
    report.status = GeneralAdvanceResult::Status::Converged;
    report.converged = true;
    return report;
}
