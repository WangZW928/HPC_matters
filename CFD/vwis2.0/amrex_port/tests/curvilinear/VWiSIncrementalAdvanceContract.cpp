#include "AVWiSGeneralAdvance.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_MFParallelFor.H>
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

void run()
{
    Box const domain({0,0,0},{n-1,n-1,n-1});
    RealBox const unit({0,0,0},{1,1,1});
    int const periodic[3]{1,0,0};
    Geometry const geometry(domain,&unit,CoordSys::cartesian,periodic);
    BoxArray cells(domain);
    cells.maxSize(4);
    DistributionMapping const dm(cells);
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
    VWiSIncrementalHistory history;
    GeneralPressureWorkspace workspace;
    VWiSIncrementalDiagnostics stages;
    for (int nstep = 1; nstep <= 2; ++nstep) {
        auto const old_p = snapshot(pressure);
        auto const old_u = snapshot(velocity);
        Array<MultiFab,3> old_flux;
        for (int d = 0; d < 3; ++d) old_flux[d] = snapshot(faces[d]);
        auto const time = state.time;
        auto const pressure_time = state.pressure_time;
        MultiFab old_history, old_phi;
        if (nstep > 1) {
            old_history = snapshot(history.previous_velocity);
            old_phi = snapshot(stages.phi);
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
        check(snapshots_preserved,"failed pressure solve changed accepted history or diagnostics");

        auto const result = advance_vwis_incremental_flow(state,grid,boundary,options,
            history,{},&workspace,&stages);
        check(result.converged && result.pressure_solves == 1 &&
              result.max_divergence < 1e-10 && result.max_boundary_flux_error == 0 &&
              state.time == time+options.dt && state.pressure_time == time+options.dt/2 &&
              state.step == nstep,"incremental accepted endpoint or timestamps are incorrect");
        check(result.pressure_preconditioner_builds == (nstep == 1) &&
              result.pressure_preconditioner_reuses == (nstep != 1),
              "incremental solve did not preserve pressure setup across time steps");
        check_outlet(result,stages,old_flux[2],faces[2],nstep == 1);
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
}
}

int main(int argc,char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        run();
        amrex::Print() << "VWiS incremental advance contract passed\n";
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
