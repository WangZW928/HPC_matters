#include "AVWiSGeneralPressureMG.H"
#include "AVWiSGeneralPressureSolve.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <array>
#include <cmath>
#include <iomanip>
#include <stdexcept>
#include <utility>

namespace {
using namespace amrex;

constexpr Real wave = 6.2831853071795864769;
constexpr Real relative_tolerance = 1e-10;

AMREX_GPU_HOST_DEVICE
Real manufactured_pressure(Real x, Real y, Real z)
{
    return 0.8*std::sin(wave*(x+y)) + 0.4*std::cos(wave*(y-z)) +
           0.2*std::sin(wave*(z+2*x)) + 0.1*std::cos(2*wave*y);
}

void check(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

DistributionMapping make_distribution(BoxArray const& boxes, bool empty_rank)
{
    int const active = ParallelDescriptor::NProcs()-static_cast<int>(empty_rank);
    Vector<int> owners(boxes.size());
    for (int b = 0; b < boxes.size(); ++b) owners[b] = b % active;
    return DistributionMapping(std::move(owners));
}

void run_manufactured(bool mixed, bool empty_rank)
{
    constexpr int n = 48;
    Box const domain({5,-4,7},{n+4,n-5,n+6});
    RealBox const unit({0,0,0},{1,1,1});
    Array<int,3> const periodic{mixed ? 0 : 1,1,1};
    Geometry const geometry(domain,&unit,CoordSys::cartesian,periodic.data());
    BoxArray boxes(domain);
    boxes.maxSize(mixed ? 15 : 16);
    auto const dm = make_distribution(boxes,empty_rank);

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
    check(cross_metric > 0.15,"manufactured MG mesh must be nonorthogonal");

    MultiFab exact(boxes,dm,1,2), pressure(boxes,dm,1,2);
    MultiFab rhs(boxes,dm,1,0), residual(boxes,dm,1,0);
    Long local_cells = 0;
    auto const h = geometry.CellSizeArray();
    auto const lo = domain.smallEnd();
    for (MFIter mfi(exact); mfi.isValid(); ++mfi) {
        local_cells += mfi.validbox().numPts();
        auto const p = exact.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            p(i,j,k) = manufactured_pressure((i-lo[0]+0.5)*h[0],
                                             (j-lo[1]+0.5)*h[1],
                                             (k-lo[2]+0.5)*h[2]);
        });
    }

    Long minimum_local = local_cells;
    ParallelDescriptor::ReduceLongMin(minimum_local);
    int active = local_cells > 0;
    ParallelDescriptor::ReduceIntSum(active);
    check(active == ParallelDescriptor::NProcs()-static_cast<int>(empty_rank) &&
          (minimum_local == 0) == empty_rank && domain.numPts() > 100000,
          "manufactured MG test has an unexpected distribution or cell count");

    GeneralPressureBoundaryData boundary;
    MultiFab low, high;
    if (mixed) {
        auto const faces = amrex::convert(boxes,IntVect::TheDimensionVector(0));
        low.define(faces,dm,1,2);
        high.define(faces,dm,1,0);
        for (MFIter mfi(low); mfi.isValid(); ++mfi) {
            auto const face_pressure = low.array(mfi);
            auto const outward_flux = high.array(mfi);
            ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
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
        100,relative_tolerance,0,GeneralPressurePreconditioner::GeometricMG};
    auto const result = solve_general_pressure(rhs,volume,coefficients,geometry,boundary,options,pressure);

    pressure.FillBoundary(geometry.periodicity());
    apply_general_pressure_boundary_operator(pressure,coefficients,geometry,boundary,residual);
    MultiFab::Subtract(residual,rhs,0,0,1,0);
    Real const relative_residual = residual.norm2(0)/initial;
    Real const gauge = MultiFab::Dot(pressure,0,volume,0,1,0)/volume.sum(0);

    MultiFab::Subtract(pressure,exact,0,0,1,0);
    Real const relative_error = pressure.norm2(0)/exact.norm2(0);
    Real const absolute_max_error = pressure.norm0(0);
    Print() << std::setprecision(12)
            << "geometric_mg cells=" << domain.numPts() << " ranks=" << ParallelDescriptor::NProcs()
            << " active_ranks=" << active << " min_rank_cells=" << minimum_local << " mixed=" << mixed
            << " cross_metric=" << cross_metric << " iterations=" << result.iterations
            << " status=" << static_cast<int>(result.status) << " residual=" << relative_residual
            << " pressure_l2=" << relative_error << " pressure_max=" << absolute_max_error
            << " gauge=" << gauge << '\n';
    check(result.status == GeneralPressureSolveResult::Status::Converged &&
          result.iterations > 0 && result.preconditioner_builds == 1,
          "manufactured pressure solve did not converge with geometric MG");
    check(relative_residual <= relative_tolerance && relative_error < 1e-8 &&
          absolute_max_error < 1e-7 && (mixed || std::abs(gauge) < 1e-12),
          "manufactured geometric MG pressure residual, error or gauge is too large");
}

Real dot(MultiFab const& left, MultiFab const& right)
{
    return MultiFab::Dot(left,0,right,0,1,0);
}

void run_cycle(bool singular, int span, bool empty_rank, bool varying_dominance = false)
{
    // The one-cell periodic span combines an elongated pencil with a
    // strong direction that crosses rank and box boundaries.
    IntVect const extent = span == 1 ? IntVect(39,5,1) : IntVect(19,17,2);
    IntVect const first(-11,3,-7);
    Box const domain(first,first+extent-IntVect(1));
    RealBox const unit({0,0,0},{1,1,1});
    Array<int,3> const periodic{singular ? 1 : 0,1,1};
    Geometry const geometry(domain,&unit,CoordSys::cartesian,periodic.data());
    BoxArray boxes(domain);
    boxes.maxSize(IntVect(7,6,span));
    auto const dm = make_distribution(boxes,empty_rank);
    std::array<bool,6> const dirichlet{!singular,false,false,false,false,false};

    MultiFab weights(boxes,dm,6,0), x(boxes,dm,1,0), y(boxes,dm,1,0);
    MultiFab mx(boxes,dm,1,0), my(boxes,dm,1,0);
    MultiFab combination(boxes,dm,1,0), m_combination(boxes,dm,1,0);
    auto const lo = domain.smallEnd();
    GpuArray<int,3> const lengths{domain.length(0),domain.length(1),domain.length(2)};
    for (MFIter mfi(x); mfi.isValid(); ++mfi) {
        auto const w = weights.array(mfi);
        auto const u = x.array(mfi);
        auto const v = y.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            GpuArray<Real,3> const strength{1000,3,1};
            for (int d = 0; d < 3; ++d) {
                for (int side = 0; side < 2; ++side) {
                    GpuArray<int,3> face{i-lo[0],j-lo[1],k-lo[2]};
                    face[d] += side;
                    if ((singular || d != 0) && face[d] == lengths[d]) face[d] = 0;
                    Real const px = (face[0]+0.5*(d != 0))/lengths[0];
                    Real const py = (face[1]+0.5*(d != 1))/lengths[1];
                    Real const pz = (face[2]+0.5*(d != 2))/lengths[2];
                    Real scale = strength[d];
                    if (varying_dominance) {
                        // This face-centered split gives each half of the
                        // grid a different strong direction and shares the
                        // same conductance between cells on a common face.
                        int const dominant = py < Real(0.5) ? 0 : 1;
                        scale = d == dominant ? Real(1e4) : Real(1);
                    }
                    w(i,j,k,2*d+side) = scale*(1+0.3*std::sin(wave*(px+py+pz)));
                }
            }
            Real const px = (i-lo[0]+0.5)/lengths[0];
            Real const py = (j-lo[1]+0.5)/lengths[1];
            Real const pz = (k-lo[2]+0.5)/lengths[2];
            Real const volume = 1+0.2*std::cos(wave*(px+py));
            u(i,j,k) = volume*(0.4+std::sin(wave*(2*px-py))+std::cos(wave*(py+pz)));
            v(i,j,k) = volume*(-0.7+std::cos(wave*(px+3*py))+std::sin(wave*(px+pz)));
        });
    }
    if (singular) {
        x.plus(-x.sum(0)/domain.numPts(),0,1,0);
        y.plus(-y.sum(0)/domain.numPts(),0,1,0);
    }
    GeneralPressureMG mg(weights,geometry,dirichlet,singular);
    check(mg.ready() && mg.levels() > 1,"cycle must build multiple geometric MG levels");
    // The cycle must start from zero and project the constant null mode.
    mx.setVal(5);
    my.setVal(-3);
    m_combination.setVal(8);
    constexpr Real a = -0.7, b = 1.8;
    MultiFab::LinComb(combination,a,x,0,b,y,0,0,1,0);
    check(mg.apply(mx,x) && mg.apply(my,y) && mg.apply(m_combination,combination),
          "geometric MG cycle failed");

    // Sources are integrated, so the bilinear form pairs them directly with
    // cell pressures. Arithmetic mean aligns the singular pressure gauge.
    Real const xx = dot(x,mx), yy = dot(y,my), xy = dot(x,my), yx = dot(y,mx);
    check(std::isfinite(xx) && std::isfinite(yy) && xx > 0 && yy > 0,
          "geometric MG cycle must be positive on nonconstant sources");
    Real const symmetry = std::abs(xy-yx)/std::sqrt(xx*yy);
    Real const output_norm = m_combination.norm2(0);
    if (singular) {
        check(std::abs(mx.sum(0)) <= 1e-12*mx.norm1(0) &&
              std::abs(my.sum(0)) <= 1e-12*my.norm1(0),
              "singular geometric MG correction must have zero mean");
    }
    MultiFab::Saxpy(m_combination,-a,mx,0,0,1,0);
    MultiFab::Saxpy(m_combination,-b,my,0,0,1,0);
    Real const linearity = m_combination.norm2(0)/output_norm;
    Print() << "geometric_mg levels=" << mg.levels() << " singular=" << singular
            << " periodic_span=" << span << " varying_dominance=" << varying_dominance
            << " symmetry_error=" << symmetry
            << " linearity_error=" << linearity << '\n';
    check(symmetry < 1e-11 && linearity < 1e-11,
          "geometric MG cycle must be self-adjoint and linear");
}

void run_tiny_cycle(bool empty_rank)
{
    IntVect const lo(-3,2,-7);
    Box const domain(lo,lo+IntVect(1));
    RealBox const unit({0,0,0},{1,1,1});
    Array<int,3> const periodic{1,1,1};
    Geometry const geometry(domain,&unit,CoordSys::cartesian,periodic.data());
    BoxArray boxes(domain);
    boxes.maxSize(1);
    auto const dm = make_distribution(boxes,empty_rank);
    std::array<bool,6> const dirichlet{};
    MultiFab weights(boxes,dm,6,0), source(boxes,dm,1,0), correction(boxes,dm,1,1);
    weights.setVal(1);
    for (MFIter mfi(source); mfi.isValid(); ++mfi) {
        auto const rhs = source.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
            rhs(i,j,k) = i == lo[0] ? 4 : 2;
        });
    }

    // A single coarse aggregate would place all eight fine FABs on one
    // owner. With distributed FABs, the finest level must stay distributed.
    bool const distributed = ParallelDescriptor::NProcs() > 1;
    GeneralPressureMG mg(weights,geometry,dirichlet,true);
    correction.setVal(7);
    check(boxes.size() == 8 && mg.ready() && mg.levels() == (distributed ? 1 : 2) &&
          mg.apply(correction,source),
          "geometric MG failed the eight-FAB fine grid with one possible coarse aggregate");
    check(std::abs(correction.sum(0)) < 1e-12,"tiny geometric MG correction has a nonzero gauge");
    // The projected source is the x checkerboard. Its eigenvalue is four:
    // both unit x-face edges connect a cell to the same opposite-sign cell.
    MultiFab residual(boxes,dm,1,0);
    MultiFab::LinComb(residual,1,source,0,-4,correction,0,0,1,0);
    residual.plus(-3,0,1,0);
    // The distributed bottom solve divides by the six unit face weights.
    Real const error_limit = distributed ? Real(1)/3+1e-12 : 0.25;
    check(residual.norm0(0) < error_limit,"geometric MG failed the tiny-grid checkerboard mode");

    correction.setVal(7);
    BoxArray const other_boxes(domain);
    DistributionMapping const other_dm(other_boxes);
    MultiFab other(other_boxes,other_dm,1,1);
    other.setVal(7);
    check(!mg.apply(correction,other) && correction.min(0,1) == 7 && correction.max(0,1) == 7,
          "geometric MG changed the destination after rejecting the source layout");
    check(!mg.apply(other,source) && other.min(0,1) == 7 && other.max(0,1) == 7,
          "geometric MG changed the destination after rejecting its layout");

    weights.setVal(-1,Box(lo,lo),0,1,0);
    GeneralPressureMG invalid(weights,geometry,dirichlet,true);
    check(!invalid.ready() && !invalid.apply(correction,source) &&
          correction.min(0,1) == 7 && correction.max(0,1) == 7,
          "geometric MG accepted invalid conductance or changed the destination");

    Box const single_cell(lo,lo);
    Array<int,3> const neumann{0,0,0};
    Geometry const single_geometry(single_cell,&unit,CoordSys::cartesian,neumann.data());
    BoxArray const single_box(single_cell);
    DistributionMapping const single_dm(single_box);
    MultiFab single_weights(single_box,single_dm,6,0);
    MultiFab single_source(single_box,single_dm,1,0), single_correction(single_box,single_dm,1,1);
    single_weights.setVal(0);
    single_source.setVal(3);
    single_correction.setVal(7);
    GeneralPressureMG ground(single_weights,single_geometry,dirichlet,true);
    check(ground.ready() && ground.levels() == 1 && ground.apply(single_correction,single_source) &&
          single_correction.norm0(0) == 0,
          "geometric MG failed to project the one-cell constant mode");
}
}

int main(int argc, char* argv[])
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        bool empty_rank = false;
        int expected_ranks = 1;
        amrex::ParmParse input;
        input.query("empty_rank",empty_rank);
        input.query("expected_ranks",expected_ranks);
        check(amrex::ParallelDescriptor::NProcs() == expected_ranks &&
              (!empty_rank || expected_ranks >= 3),
              "geometric MG test was launched with an unexpected MPI rank count");
#ifdef AMREX_USE_GPU
        int device_launch = amrex::Gpu::inLaunchRegion();
        amrex::ParallelDescriptor::ReduceIntMin(device_launch);
        check(device_launch == 1,"GPU build must launch geometric MG tests on the device");
#endif
        run_manufactured(false,empty_rank);
        run_manufactured(true,empty_rank);
        run_cycle(true,2,empty_rank);
        run_cycle(false,1,empty_rank);
        run_cycle(true,2,empty_rank,true);
        run_tiny_cycle(empty_rank);
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
