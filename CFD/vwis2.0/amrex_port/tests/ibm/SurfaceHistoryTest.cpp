#include "AVWiSIBAdvance.H"
#include "AVWiSIBInterpolation.H"
#include "AVWiSIBSurfaceStats.H"
#include "MappedReference.H"

#include <vector>

namespace {

using namespace mapped_test;
constexpr double step = 0.004;

double difference(MultiFab const& a, MultiFab const& b)
{
    MultiFab delta(a.boxArray(),a.DistributionMap(),a.nComp(),0);
    MultiFab::Copy(delta,a,0,0,a.nComp(),0);
    MultiFab::Subtract(delta,b,0,0,a.nComp(),0);
    double error = 0;
    for (int d = 0; d < a.nComp(); ++d) error = std::max(error,delta.norminf(d));
    return error;
}

// Recover the forcing sites independently from the analytic box tags. Use
// the actual pressure given to load integration and snapshots of the last
// accepted reconstructed velocities, including across periodic/tile seams.
void verify(Advance const& flow, SurfaceSearch const& cube, AdvanceOptions const& options,
            int level, std::vector<MultiFab> const& history)
{
    Exact const exact{0};
    auto const& frame = flow.surface_frame();
    int const n = int(cube.surface().faces.size());
    int const steps = int(history.size());
    check(frame.history_steps == steps && int(frame.faces.size()) == n,"surface frame time or size");
    std::vector<Long> counts(n,0);
    std::vector<double> values(4*n,0);
    for (MFIter mfi(flow.pressure()); mfi.isValid(); ++mfi) {
        BaseFab<int> tags(grow(mfi.validbox(),image_radius),1,The_Cpu_Arena());
        for (BoxIterator bit(tags.box()); bit.ok(); ++bit) tags(bit()) = exact.tag(bit());
        auto const pressure = snapshot(flow.pressure()[mfi]);
        std::vector<FArrayBox> old;
        for (auto const& u : history) old.emplace_back(snapshot(u[mfi]));
        for (BoxIterator bit(mfi.validbox()); bit.ok(); ++bit) {
            auto const cell = bit();
            if (tags(cell) != forced_cell) continue;
            auto x = exact.center(cell);
            x[2] = std::remainder(x[2],2.);
            auto const hit = cube.nearest(x);
            for (int d = 0; d < 3; ++d) x[d] -= hit.point[d];
            auto const image = make_image_stencil(cell,{h,h,h},x,hit.normal,tags.const_array());
            if (image.method == ImageMethod::wall_value) continue;
            int const f = hit.face;
            ++counts[f];
            values[4*f] += image.sample(pressure.const_array(),0);
            if (level == 0 && hit.normal[0] == 0) {
                values[4*f+1] += options.inlet_velocity*options.viscosity/image.sc;
            }
            if (steps) {
                WallVector mean{};
                double uv = 0;
                for (auto const& u : old) {
                    for (int j = 0; j < 3; ++j) {
                        auto const donor = image.donors[j];
                        double const weight = image.weights[j]/steps;
                        for (int d = 0; d < 3; ++d) mean[d] += weight*u(donor,d);
                        uv += weight*u(donor,0)*u(donor,1);
                    }
                }
                WallVector normal{hit.normal[0],hit.normal[1],hit.normal[2]};
                auto const profile = wall_function_s(options.viscosity,options.roughness_size,
                                                      image.sc,image.sb,{},mean,normal);
                values[4*f+2] += profile.ustar*profile.ustar;
                values[4*f+3] += uv-mean[0]*mean[1];
            }
        }
    }
    ParallelDescriptor::ReduceLongSum(counts.data(),n);
    ParallelDescriptor::ReduceRealSum(values.data(),4*n);
    check(frame.count == counts,"surface counts mismatch");
    double error = 0;
    for (int f = 0; f < n; ++f) {
        if (counts[f] == 0) continue;
        auto const& a = frame.faces[f];
        auto measure = [&](double delta) { error = std::max(error,std::abs(delta)); };
        measure(a.pressure-values[4*f]/counts[f]);
        if (level == 0) {
            measure(a.shear-values[4*f+1]/counts[f]);
            measure(a.relative_velocity[0]-options.inlet_velocity);
        }
        measure(a.mean_shear-values[4*f+2]/counts[f]);
        measure(a.reynolds[0]-values[4*f+3]/counts[f]);
    }
    Print() << "Surface level=" << level << " history=" << steps << " max_error=" << error << '\n';
    check(error < 2.e-11,"wrong pressure, shear or Reynolds time level");
}

void run()
{
    Box const domain({0,0,0},{15,15,7});
    RealBox const physical({-2.,-2.,0.},{2.,2.,2.});
    Geometry const grid(domain,physical,CoordSys::cartesian,{0,0,1});
    BoxArray cells(domain);
    cells.maxSize(4);
    DistributionMapping const mapping(cells);
    Surface mesh;
    append_box(mesh,0.48);
    SurfaceSearch const cube(std::move(mesh));
    AdvanceOptions options;
    options.inlet_velocity = 0.8;
    options.viscosity = 0.03;
    options.wallfunction = true;
    options.roughness_size = 0.001;
    options.stationary_increment = true; // Predictor storage is reused in this mode.
    Advance plain(grid,cells,mapping,cube,options);
    options.surface_statistics = true;
    Advance flow(grid,cells,mapping,cube,options);
    rejected([&] { flow.restart("unused",""); },"checkpoints are unsupported");
    plain.initialize(step);
    auto const report = flow.initialize(step);
    check(report.forced == 152,"unexpected periodic box mask");
    rejected([&] { plain.surface_frame(); },"statistics are disabled");
    rejected([&] { flow.checkpoint("unused","",""); },"checkpoints are unsupported");
    rejected([&] { flow.write_surface("unused",1,step,SurfaceFormat::csv); },"step mismatch");
    std::vector<MultiFab> history;
    verify(flow,cube,options,0,history);
    for (int level = 1; level <= 3; ++level) {
        flow.trial(step*0.5,{},{});
        rejected([&] { flow.write_surface("unused",level-1,0,SurfaceFormat::csv); },"before surface output");
        rejected([&] { flow.trial_body_loads({}); },"reference moment center");
        flow.reject_trial();
        rejected([&] { flow.trial(step,{},{0.1,0,0}); },"stationary body");
        check(!flow.has_trial() && difference(flow.velocity(),plain.velocity()) < 2.e-10,
              "rejection changed accepted flow");
        verify(flow,cube,options,level-1,history);
        if (level > 1) {
            auto& copy = history.emplace_back(cells,mapping,3,image_radius);
            MultiFab::Copy(copy,flow.velocity(),0,0,3,image_radius);
        }
        flow.trial(step,{},{});
        flow.accept_trial();
        plain.advance(step,{},{});
        check(difference(flow.velocity(),plain.velocity()) < 2.e-10 &&
              difference(flow.pressure(),plain.pressure()) < 2.e-8,"statistics changed flow");
        verify(flow,cube,options,level,history);
    }
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        run();
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(status);
    amrex::Finalize();
    return status;
}
