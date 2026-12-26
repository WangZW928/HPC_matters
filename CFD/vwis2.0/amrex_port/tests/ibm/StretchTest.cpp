#include "AVWiSIBAdvance.H"
#include "AVWiSIBInterpolation.H"
#include "MappedReference.H"

#include <array>

namespace {

using namespace mapped_test;
constexpr double step = 0.004;

void check_images(Exact const& exact)
{
    IntVect const c(7,5,0);
    ImageOffsets offsets;
    for (int n = -image_radius; n <= image_radius; ++n) {
        offsets[image_radius+n] = {h*n,exact.yc(c[1]+n)-exact.yc(c[1]),h*n};
    }
    BaseFab<int> donors(grow(Box(c,c),image_radius),1,The_Cpu_Arena());
    auto const mask = donors.array();
    for (BoxIterator bit(donors.box()); bit.ok(); ++bit) mask(bit()) = regular_cell;
    for (int sign : {-1,1}) {
        Vec const arm{0.37,sign*0.11,-0.05};
        auto const image = make_orthogonal_stencil(c,offsets,arm,{1,0,0},donors.const_array());
        check(image.method == ImageMethod::triangle,"missed stretched triangle");
        for (int d = 0; d < 3; ++d) {
            double value = 0;
            for (int n = 0; n < 3; ++n) {
                value += image.weights[n]*offsets[image_radius+image.donors[n][d]-c[d]][d];
            }
            check(std::abs(value-h*arm[d]/arm[0]) < 1.e-14,"stretched barycentric mismatch");
        }
    }
    for (BoxIterator bit(donors.box()); bit.ok(); ++bit) mask(bit()) = solid_cell;
    mask(c+IntVect(1,1,0)) = regular_cell;
    auto const image = make_orthogonal_stencil(c,offsets,{0,0.13,0},{0,1,0},donors.const_array());
    check(image.method == ImageMethod::nearest_fluid &&
          std::abs(image.sc-(0.13+exact.yc(6)-exact.yc(5))) < 1.e-14,
          "stretched nearest-fluid projection");
}

struct History {
    MultiFab u;
    Faces q;

    explicit History(Advance const& flow)
        : u(flow.velocity().boxArray(),flow.velocity().DistributionMap(),3,2)
    {
        MultiFab::Copy(u,flow.velocity(),0,0,3,2);
        for (int d = 0; d < 3; ++d) {
            auto const& input = flow.flux()[d];
            q[d].define(input.boxArray(),input.DistributionMap(),1,1);
            MultiFab::Copy(q[d],input,0,0,1,1);
        }
    }
};

double area(Exact const& exact, IntVect const& face, int d)
{
    return d == 1 ? h*h : h*exact.dy(face[1]);
}

double distance(Exact const& exact, IntVect const& face, int d)
{
    return d == 1 ? exact.yc(face[1])-exact.yc(face[1]-1) : h;
}

// Recover the provisional face from the public projected state and the
// pressure increment. Compare it with an independent host finite-volume sum.
double increment(Exact const& exact, IntVect const& cell, int n, FArrayBox const& velocity,
                 FArrayBox const* flux, double viscosity)
{
    double balance = 0;
    for (int d = 0; d < 3; ++d) {
        auto const axis = IntVect::TheDimensionVector(d);
        for (int side : {-1,1}) {
            auto const other = cell+side*axis;
            auto const face = side > 0 ? other : cell;
            double const outward = side*flux[d](face);
            double const upwind = outward > 0 ? velocity(cell,n) : velocity(other,n);
            balance += viscosity*area(exact,face,d)*(velocity(other,n)-velocity(cell,n))/
                       distance(exact,face,d)-outward*upwind;
        }
    }
    return step*balance/(h*h*exact.dy(cell[1]));
}

void verify(Advance const& flow, AdvanceReport const& report, Exact const& exact,
            AdvanceOptions const& options, History const* history)
{
    double div = 0, reconstruction = 0, face_error = 0, inlet_error = 0, face_signal = 0;
    int checked[3]{};
    for (MFIter mfi(flow.tags()); mfi.isValid(); ++mfi) {
        auto const tag = snapshot(flow.tags()[mfi]);
        auto const u = snapshot(flow.velocity()[mfi]);
        auto const p = snapshot(flow.pressure()[mfi]);
        FArrayBox const q[]{snapshot(flow.flux()[0][mfi]),snapshot(flow.flux()[1][mfi]),
                            snapshot(flow.flux()[2][mfi])};
        FArrayBox old_u, old_q[3];
        if (history) {
            old_u = snapshot(history->u[mfi]);
            for (int d = 0; d < 3; ++d) old_q[d] = snapshot(history->q[d][mfi]);
        }
        for (BoxIterator bit(mfi.validbox()); bit.ok(); ++bit) {
            auto const c = bit();
            double residual = 0;
            for (int d = 0; d < 3; ++d) {
                auto const axis = IntVect::TheDimensionVector(d);
                auto const high = c+axis;
                double const a = area(exact,c,d);
                residual += q[d](high)-q[d](c);
                double const expected = tag(c) == solid_cell ? 0 : 0.5*(q[d](c)+q[d](high))/a;
                reconstruction = std::max(reconstruction,std::abs(expected-u(c,d)));
                if (c[0] == 0 && d == 0) {
                    inlet_error = std::max(inlet_error,std::abs(q[d](c)-a*options.inlet_velocity));
                    inlet_error = std::max(inlet_error,std::abs(q[d](c-axis)+q[d](high)-2*q[d](c)));
                }
                auto const left = c-axis;
                if (left[0] < 1 || c[0] > 14 || left[1] < 1 || c[1] > 14) continue;
                double const star = q[d](c)+step*a*(p(c)-p(left))/distance(exact,c,d);
                if (!history) {
                    int const j = exact.stretch == 0 ? 5 : 4;
                    if (d != 0 || c[0] != 8 || (c[1] != j && c[1] != 15-j) || c[2] != 0) continue;
                    double const ratio = (-0.48-exact.yc(j))/(-0.48-exact.yc(j-1));
                    face_error = std::max(face_error,std::abs(star-a*options.inlet_velocity*ratio));
                } else {
                    if (tag(c) != regular_cell || tag(left) != regular_cell) continue;
                    double const l = increment(exact,left,d,old_u,old_q,options.viscosity);
                    double const r = increment(exact,c,d,old_u,old_q,options.viscosity);
                    double const wr = d == 1 ? 0.5*exact.dy(left[1])/distance(exact,c,d) : 0.5;
                    double const change = a*((1-wr)*l+wr*r);
                    face_error = std::max(face_error,std::abs(star-old_q[d](c)-change));
                    face_signal = std::max(face_signal,std::abs(change));
                }
                ++checked[d];
            }
            if (tag(c) != solid_cell) div = std::max(div,std::abs(residual)/(h*h*exact.dy(c[1])));
        }
    }
    ParallelDescriptor::ReduceIntSum(checked,3);
    ParallelDescriptor::ReduceRealMax(div);
    ParallelDescriptor::ReduceRealMax(reconstruction);
    ParallelDescriptor::ReduceRealMax(face_error);
    ParallelDescriptor::ReduceRealMax(face_signal);
    ParallelDescriptor::ReduceRealMax(inlet_error);
    Print() << "Stretched advance y=" << exact.stretch << " predictor=" << bool(history)
            << " traces=" << checked[0]+checked[1]+checked[2] << " signal=" << face_signal
            << " provisional_err=" << face_error << " velocity_err=" << reconstruction
            << " inlet_err=" << inlet_error << " div=" << div << '\n';
    check((!history && checked[0] == 2) ||
          (history && checked[0] && checked[1] && checked[2] && face_signal > 1.e-7),
          "insufficient manufactured face probes");
    check(face_error < 5.e-13 && reconstruction < 5.e-13 && inlet_error < 5.e-13,
          "stretched physical mirror, prediction, reconstruction or inlet halo mismatch");
    check(div < options.projection_tolerance && std::abs(div-report.projection.divergence) < 1.e-13 &&
          report.projection.wall_flux_error == 0 &&
          std::abs(report.projection.inlet_flux-options.inlet_velocity*8) < 1.e-12 &&
          std::abs(report.projection.inlet_flux-report.projection.outlet_flux) < 1.e-9,
          "stretched flow does not conserve volume");
}

double difference(MultiFab const& state, MultiFab const& reference)
{
    int const n = state.nComp();
    MultiFab delta(state.boxArray(),state.DistributionMap(),n,0);
    delta.ParallelCopy(reference,0,0,n);
    MultiFab::Subtract(delta,state,0,0,n,0);
    double error = 0;
    for (int d = 0; d < n; ++d) error = std::max(error,delta.norminf(d));
    return error;
}

void compare(Advance const& a, Advance const& b)
{
    double const velocity = difference(a.velocity(),b.velocity());
    double const pressure = difference(a.pressure(),b.pressure());
    double flux = 0;
    for (int d = 0; d < 3; ++d) flux = std::max(flux,difference(a.flux()[d],b.flux()[d]));
    Print() << "Flow comparison velocity=" << velocity << " p=" << pressure << " flux=" << flux << '\n';
    check(difference(a.tags(),b.tags()) == 0 && velocity < 2.e-9 &&
          pressure < 2.e-7 && flux < 1.e-10,"Cartesian or layout reference mismatch");
}

void run(double stretch, bool increments)
{
    Exact const exact{stretch};
    check_images(exact);
    Box const domain({0,0,0},{15,15,7});
    RealBox const logical_box({-2.,-2.,0.},{2.,2.,2.});
    Geometry const grid(domain,logical_box,CoordSys::cartesian,{0,0,1});
    auto const logical = LogicalGrid::from_cartesian_geometry(grid);
    BoxArray cells(domain), larger(domain);
    cells.maxSize(4);
    larger.maxSize(8);
    DistributionMapping const mapping(cells);
    MetricData metric, other;
    metric.define(cells,mapping);
    other.define(larger,DistributionMapping(larger));
    AnalyticOrthogonalMappingParameters params;
    params.stretch[1] = stretch;
    AnalyticOrthogonalCoordinateMapping const coordinates(params);
    metric.build(coordinates,logical,grid);
    other.build(coordinates,logical,grid);
    Surface mesh;
    append_box(mesh,0.48);
    SurfaceSearch const cube(std::move(mesh));
    AdvanceOptions options;
    options.inlet_velocity = 0.8;
    options.viscosity = 0.03;
    options.stationary_increment = increments;
    Advance flow(grid,metric,metric.epoch(),cube,options);
    auto reference = stretch == 0 ? std::make_unique<Advance>(grid,cells,mapping,cube,options)
                                  : std::make_unique<Advance>(grid,other,other.epoch(),cube,options);
    rejected([&] { flow.restart("unused",""); },"checkpoints are unsupported");
    auto const initial = flow.initialize(step);
    reference->initialize(step);
    verify(flow,initial,exact,options,nullptr);
    compare(flow,*reference);
    check(initial.solid == (stretch == 0 ? 64 : 96) && initial.forced > 0,"incorrect mapped body");
    rejected([&] { flow.body_loads({Vec{}},ShearScheme::LinearFit,LoadScheme::LegacyFaces); },
             "requires triangle loads");
    rejected([&] { flow.body_projected_areas(); },"projected areas are unsupported");
    rejected([&] { flow.checkpoint("unused","",""); },"checkpoints are unsupported");
    for (int iteration = 0; iteration < 2; ++iteration) {
        History const history(flow);
        flow.trial(step,{},{});
        flow.reject_trial();
        rejected([&] { flow.trial(step,{},{0.1,0,0}); },"stationary body");
        check(!flow.has_trial() && difference(flow.velocity(),history.u) == 0,
              "rejected trial changed accepted velocity");
        auto const report = flow.trial(step,{},{});
        flow.accept_trial();
        reference->advance(step,{},{});
        verify(flow,report,exact,options,&history);
        compare(flow,*reference);
    }
    flow.trial(step,{},{});
    metric.rebuild(coordinates,logical,grid);
    rejected([&] { flow.accept_trial(); },"current built metric epoch");
    flow.reject_trial();
    rejected([&] { flow.trial(step,{},{}); },"current built metric epoch");
    AdvanceOptions regular;
    regular.legacy_regular = true;
    rejected([&] { Advance bad(grid,metric,metric.epoch(),cube,regular); },"cannot use legacy_regular");
    options.wallfunction = true;
    rejected([&] { Advance bad(grid,metric,metric.epoch(),cube,options); },"wall profiles");
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        run(0,false);
        run(0.35,false);
        run(0.35,true);
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(status);
    amrex::Finalize();
    return status;
}
