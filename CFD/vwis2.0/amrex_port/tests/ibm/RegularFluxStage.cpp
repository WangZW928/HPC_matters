// Replay the accepted CN step with independent copies at each stage.
// The additional projections observe pressure increments only. No result
// from those solves enters the trajectory or the true load history.
#include "RegularFluxDiagnostic.H"
#include "AVWiSIBCheckpoint.H"

namespace {
double difference(MultiFab const& a, MultiFab const& b)
{
    MultiFab diff(a.boxArray(),a.DistributionMap(),a.nComp(),0);
    MultiFab::Copy(diff,a,0,0,a.nComp(),0);
    MultiFab::Subtract(diff,b,0,0,b.nComp(),0);
    require(diff.is_finite(0,a.nComp(),0),"nonfinite replay");
    double peak = 0;
    for (int n=0; n<a.nComp(); ++n) peak = std::max(peak,diff.norm0(n));
    return peak;
}

void run(std::string const& mode, int steps, std::ostream& out)
{
    Cylinder const model;
    auto const& grid = model.grid;
    auto const& cells = model.cells;
    auto const& mapping = model.mapping;
    auto const& mesh = model.mesh;
    std::vector<Body> const bodies{{"body",&mesh}};
    AdvanceOptions options;
    options.legacy_regular = options.legacy_cn = true;
    options.regular_refresh = mode == "uniform" || mode == "clear";
    options.legacy_imm = mode == "sealed" ? 3 : 1;
    auto const repair = options.legacy_imm == 3 ? detail::RegularRepair::zero_interface
                                                : detail::RegularRepair::interface_flux;
    Advance base(grid,cells,mapping,bodies,options), restarted(grid,cells,mapping,bodies,options);
    auto const init = base.initialize(dt);
    require(!init.regular_projected && init.fluid == 5792 && init.forced == 144 && init.solid == 208,
            "wrong initial mask");
    auto const& tags = base.tags();
    MultiFab velocity(cells,mapping,3,2), pressure(cells,mapping,1,1), phi(cells,mapping,1,1);
    MultiFab old_rhs(cells,mapping,3,1), trial_rhs(cells,mapping,3,1);
    Faces q, probe;
    auto project = [&](Faces& flux, MultiFab& correction) {
        correction.setVal(0);
        return detail::project_regular(grid,tags,flux,correction,dt,options.projection_tolerance,
                                       options.projection_max_iterations,repair);
    };
    auto load = [&](MultiFab const& u, MultiFab const& p) {
        return legacy_face_loads(grid,{0,0,.25},tags,u,p,options.viscosity).cartesian;
    };
    bool const custom = mode == "clear";
    Vec seed_impulse{};
    if (custom) {
        copy(q,base.flux());
        MultiFab::Copy(velocity,base.velocity(),0,0,3,1);
        project(q,phi);
        auto const force = load(velocity,phi).pressure_force;
        for (int d=0; d<3; ++d) seed_impulse[d] = dt*force[d];
        detail::recover_regular(grid,tags,q,velocity);
        pressure.setVal(0);
        std::string const signature = "flux-stage-v1 dt=.005 "+mode;
        detail::write_checkpoint(mode,signature,{base.body_motions(),"step=0 t=0",true},
                                 grid,bodies,options,velocity,pressure,q);
        require(restarted.restart(mode,signature) == "step=0 t=0","wrong restart time");
        require(difference(restarted.tags(),tags) == 0,"mask changed");
    }
    auto& flow = custom ? restarted : base;
    for (int step=1; step<=steps; ++step) {
        copy(q,flow.flux());
        MultiFab::Copy(velocity,flow.velocity(),0,0,3,1);
        auto const accepted = load(flow.velocity(),flow.pressure());
        auto write = [&](char const* stage, MultiFab const& increment, double input_divergence,
                         double u_error, double q_error, double p_error, double residual,
                         Loads const& actual) {
            auto const a = observe(grid,tags,q);
            auto const audit = detail::regular_seed_report(grid,tags,q,increment,dt,repair);
            auto const& b = audit.projection;
            auto const correction = load(velocity,increment).pressure_force;
            out << mode << ',' << step << ',' << stage << ',' << b.divergence << ','
                << a.regular_div << ',' << a.forced_div << ',' << b.wall_flux_error << ','
                << a.wall << ',' << a.interface_abs << ',' << a.asymmetry << ',' << a.near_asymmetry
                << ',' << a.exit_asymmetry << ',' << audit.net_before_solve << ','
                << b.inlet_flux << ',' << b.outlet_flux << ',' << input_divergence << ','
                << u_error << ',' << q_error << ',' << p_error << ',' << residual;
            for (auto const& v : {correction,actual.pressure_force,actual.viscous_force,seed_impulse}) {
                for (double x : v) out << ',' << x;
            }
            out << '\n';
        };
        auto shadow = [&](char const* stage) {
            copy(probe,q);
            auto const budget = project(probe,phi);
            write(stage,phi,budget.projection.initial_divergence,0,0,0,0,accepted);
        };
        shadow("old");
        if (options.regular_refresh) {
            auto const stencil = detail::initialize_regular(grid,tags,q,velocity,mesh);
            require(stencil.rejected == 32 && stencil.triangles == 112,"wrong refresh stencil");
        }
        shadow("refresh");
        AdvanceReport replay{};
        detail::predict_regular_cn(grid,tags,flow.flux(),flow.velocity(),flow.pressure(),step == 1,
                                   options,dt,old_rhs,trial_rhs,q,velocity,replay);
        copy(probe,q);
        auto const budget = project(probe,phi);
        auto const div = budget.projection.initial_divergence;
        write("predict",phi,div,0,0,0,replay.momentum_residual,accepted);
        copy(q,probe);
        detail::recover_regular(grid,tags,q,velocity);
        velocity.FillBoundary(grid.periodicity());
        MultiFab::Copy(pressure,phi,0,0,1,0);
        MultiFab::Add(pressure,flow.pressure(),0,0,1,0);
        pressure.FillBoundary(grid.periodicity());
        auto const report = flow.advance(dt,{},{});
        auto const actual = flow.body_loads({Vec{0,0,.25}},ShearScheme::LinearFit,
                                             LoadScheme::LegacyFaces).at(0);
        auto const mirrored = load(velocity,pressure);
        for (int d=0; d<3; ++d) {
            require(std::abs(actual.pressure_force[d]-mirrored.pressure_force[d]) < 1.e-8 &&
                    std::abs(actual.viscous_force[d]-mirrored.viscous_force[d]) < 1.e-11,
                    "force replay mismatch");
        }
        auto const du = difference(velocity,flow.velocity());
        auto const dp = difference(pressure,flow.pressure());
        double dq = 0;
        for (int d=0; d<3; ++d) dq = std::max(dq,difference(q[d],flow.flux()[d]));
        require(report.regular_projected && report.projection.divergence <= 1.e-10 &&
                report.momentum_residual <= 1.e-12 && du < 1.e-10 && dq < 1.e-11 && dp < 1.e-8,
                "accepted state differs from stage replay");
        write("project",phi,div,du,dq,dp,report.momentum_residual,actual);
    }
}
} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int failed = 0;
    try {
        std::ostringstream out;
        out << std::setprecision(17)
            << "mode,step,phase,divergence,regular_div,forced_div,wall_flux_error,wall,"
            << "interface_abs,asymmetry,near_asymmetry,exit_asymmetry,net,inlet,outlet,"
            << "after_repair,u_error,q_error,p_error,cn_residual";
        for (auto const* group : {"increment","pressure","viscous","startup_impulse"}) {
            for (char d : std::string("xyz")) out << ',' << group << '_' << d;
        }
        out << '\n';
        run("uniform",24,out);
        run("clear",24,out);
        run("frozen",4,out);
        run("sealed",4,out);
        if (amrex::ParallelDescriptor::IOProcessor()) {
            std::ofstream stream("stages.csv");
            stream << out.str();
            stream.close();
            failed = stream.fail();
        }
        amrex::ParallelDescriptor::ReduceIntMax(failed);
    } catch (std::exception const& e) {
        amrex::Print() << "Regular flux replay failed: " << e.what() << '\n';
        failed = 1;
    }
    amrex::Finalize();
    return failed;
}
