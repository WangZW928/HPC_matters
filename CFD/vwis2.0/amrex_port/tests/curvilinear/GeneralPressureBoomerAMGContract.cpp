#include "AVWiSGeneralPressureSolve.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <cmath>
#include <iomanip>
#include <stdexcept>

namespace {
using namespace amrex;

constexpr int cells_per_axis = 48;
constexpr Real wave = 6.2831853071795864769;
constexpr Real relative_tolerance = 1e-10;

Real manufactured_pressure(Real x, Real y, Real z)
{
    return 0.8*std::sin(wave*(x+y)) + 0.4*std::cos(wave*(y-z)) +
           0.2*std::sin(wave*(z+2*x)) + 0.1*std::cos(2*wave*y);
}

void check(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

void run(bool mixed, bool empty_rank)
{
    constexpr int n = cells_per_axis;
    Box const domain({5,-4,7},{n+4,n-5,n+6});
    RealBox const unit({0,0,0},{1,1,1});
    Array<int,3> const periodic{mixed ? 0 : 1,1,1};
    Geometry const geometry(domain,&unit,CoordSys::cartesian,periodic.data());
    BoxArray boxes(domain);
    boxes.maxSize(16);
    DistributionMapping dm(boxes);
    int const ranks = ParallelDescriptor::NProcs();
    if (empty_rank) {
        auto owners = dm.ProcessorMap();
        for (auto& owner : owners) {
            if (owner == ranks-1) owner = 0;
        }
        dm = DistributionMapping(std::move(owners));
    }

    AnalyticOrthogonalMappingParameters mapping_parameters;
    mapping_parameters.stretch = {0.10,-0.08,0.05};
    MetricData metric;
    metric.define(boxes,dm,2);
    metric.build(AnalyticShearCoordinateMapping(mapping_parameters,0.23),
                 LogicalGrid::from_cartesian_geometry(geometry),geometry);
    auto const& volume = metric.cell_volume_cc();
    Array<MultiFab const*,3> const coefficients{
        &metric.face_gradient_metric_fc(0),&metric.face_gradient_metric_fc(1),
        &metric.face_gradient_metric_fc(2)};
    Real const cross_metric = coefficients[0]->norm0(1)/coefficients[0]->norm0(0);
    check(cross_metric > 0.15,"manufactured BoomerAMG mesh must be nonorthogonal");

    MultiFab exact(boxes,dm,1,2), pressure(boxes,dm,1,2);
    MultiFab rhs(boxes,dm,1,0), residual(boxes,dm,1,0);
    Long local_cells = 0;
    auto const h = geometry.CellSizeArray();
    auto const lo = domain.smallEnd();
    for (MFIter mfi(exact); mfi.isValid(); ++mfi) {
        local_cells += mfi.validbox().numPts();
        auto const p = exact.array(mfi);
        ParallelFor(mfi.validbox(),[=](int i,int j,int k) noexcept {
            p(i,j,k) = manufactured_pressure((i-lo[0]+0.5)*h[0],
                                             (j-lo[1]+0.5)*h[1],
                                             (k-lo[2]+0.5)*h[2]);
        });
    }

    Long minimum_local = local_cells;
    ParallelDescriptor::ReduceLongMin(minimum_local);
    int active_ranks = local_cells > 0;
    ParallelDescriptor::ReduceIntSum(active_ranks);
    check(active_ranks >= 2 && active_ranks == ranks-static_cast<int>(empty_rank) &&
          domain.numPts() > 100000,
          "manufactured BoomerAMG test requires multiple active ranks and more than 100,000 cells");

    GeneralPressureBoundaryData boundary;
    MultiFab low, high;
    if (mixed) {
        auto const faces = amrex::convert(boxes,IntVect::TheDimensionVector(0));
        low.define(faces,dm,1,2);
        high.define(faces,dm,1,0);
        for (MFIter mfi(low); mfi.isValid(); ++mfi) {
            auto const face_pressure = low.array(mfi);
            auto const outward_flux = high.array(mfi);
            ParallelFor(mfi.validbox(),[=](int i,int j,int k) noexcept {
                Real const y = (j-lo[1]+0.5)*h[1];
                Real const z = (k-lo[2]+0.5)*h[2];
                face_pressure(i,j,k) = manufactured_pressure(0,y,z);
                outward_flux(i,j,k) = h[1]*h[2]*std::cos(wave*(y-z));
            });
        }
        low.FillBoundary(geometry.periodicity());
        boundary.type[0] = GeneralPressureBoundary::Dirichlet;
        boundary.value[0] = &low;
        boundary.value[1] = &high;
    } else {
        exact.plus(-MultiFab::Dot(exact,0,volume,0,1,0)/volume.sum(0),0,1,0);
    }

    exact.FillBoundary(geometry.periodicity());
    apply_general_pressure_boundary_operator(exact,coefficients,geometry,boundary,rhs);
    pressure.setVal(0);
    apply_general_pressure_boundary_operator(pressure,coefficients,geometry,boundary,residual);
    MultiFab::Subtract(residual,rhs,0,0,1,0);
    Real const initial = residual.norm2(0);

    GeneralPressureSolveOptions const options{
        100,relative_tolerance,0,GeneralPressurePreconditioner::BoomerAMG};
    auto const result = solve_general_pressure(rhs,volume,coefficients,geometry,boundary,
                                               options,pressure);

    pressure.FillBoundary(geometry.periodicity());
    apply_general_pressure_boundary_operator(pressure,coefficients,geometry,boundary,residual);
    MultiFab::Subtract(residual,rhs,0,0,1,0);
    Real const relative_residual = residual.norm2(0)/initial;
    Real const gauge = MultiFab::Dot(pressure,0,volume,0,1,0)/volume.sum(0);

    MultiFab::Subtract(pressure,exact,0,0,1,0);
    Real const relative_error = pressure.norm2(0)/exact.norm2(0);
    Real const absolute_max_error = pressure.norm0(0);
    Print() << std::setprecision(12)
            << "boomer_amg cells=" << domain.numPts() << " ranks=" << ParallelDescriptor::NProcs()
            << " active_ranks=" << active_ranks << " min_rank_cells=" << minimum_local << " mixed=" << mixed
            << " cross_metric=" << cross_metric << " iterations=" << result.iterations
            << " status=" << static_cast<int>(result.status) << " residual=" << relative_residual
            << " pressure_l2=" << relative_error << " pressure_max=" << absolute_max_error
            << " gauge=" << gauge << '\n';
    check(result.status == GeneralPressureSolveResult::Status::Converged,
          "manufactured BoomerAMG pressure solve did not converge");
    check(relative_residual <= relative_tolerance && relative_error < 1e-8 &&
          absolute_max_error < 1e-7 && (mixed || std::abs(gauge) < 1e-12),
          "manufactured BoomerAMG pressure residual, error or gauge is too large");
}
}

int main(int argc, char* argv[])
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        bool empty_rank = false;
        amrex::ParmParse{}.query("empty_rank",empty_rank);
        run(false,empty_rank);
        run(true,empty_rank);
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
