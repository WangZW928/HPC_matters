// Paired restart experiment only. Never selected by the flow application.
#include "AVWiSIBCheckpoint.H"
#include "AVWiSIBRegularInterpolation.H"
#include "AVWiSIBRegularProjection.H"

#include <AMReX.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace {
using namespace avwis::ibm;
using amrex::MultiFab;

void require(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

void identical(MultiFab const& a, MultiFab const& b, int ng, char const* message)
{
    MultiFab diff(a.boxArray(),a.DistributionMap(),a.nComp(),ng);
    MultiFab::Copy(diff,a,0,0,a.nComp(),ng);
    MultiFab::Subtract(diff,b,0,0,b.nComp(),ng);
    require(!diff.contains_nan(0,a.nComp(),ng),"nonfinite restart comparison");
    for (int n=0; n<a.nComp(); ++n) require(diff.norm0(n,ng) == 0,message);
}

// Both regular pressures vanish outside tag 0. Remove the arbitrary
// Neumann constant over tag 0 only, without shifting the other cells.
double pressure_difference(Advance const& keep, Advance const& clear, double count,
                           MultiFab& scratch, double& mean)
{
    MultiFab::Copy(scratch,keep.pressure(),0,0,1,0);
    MultiFab::Subtract(scratch,clear.pressure(),0,0,1,0);
    mean = scratch.sum()/count;
    double const offset = mean;
    for (amrex::MFIter mfi(scratch); mfi.isValid(); ++mfi) {
        auto const p = scratch.array(mfi);
        auto const tag = keep.tags().const_array(mfi);
        amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            p(i,j,k) = tag(i,j,k) == 0 ? p(i,j,k)-offset : 0.;
        });
    }
    return scratch.norm2()/std::sqrt(count);
}

void record(std::ostream& out, char const* branch, int step, double dt, Advance const& flow,
            AdvanceReport const& r, double mean, double rms)
{
    auto const f = flow.body_loads({Vec{0,0,.25}},ShearScheme::LinearFit,
                                    LoadScheme::LegacyFaces).at(0);
    auto const& p = r.projection;
    require(r.regular_projected && r.fluid == 5792 && r.forced == 144 && r.solid == 208 &&
            !r.newly_covered && !r.newly_revealed && !r.fallback_stencils &&
            r.regular_rejected_stencils == 32,"unexpected regular mask or stencil");
    out << branch << ',' << step << ',' << step*dt << ',' << p.iterations << ','
        << p.initial_divergence << ',' << p.divergence << ',' << p.wall_flux_error << ','
        << p.inlet_flux << ',' << p.outlet_flux << ',' << r.regular_net << ','
        << r.regular_corrected_flux << ',' << r.momentum_iterations << ',' << r.momentum_residual
        << ',' << f.area << ',' << mean << ',' << rms;
    for (auto const& vec : {f.pressure_force,f.viscous_force,f.pressure_moment,f.viscous_moment}) {
        for (double v : vec) out << ',' << v;
    }
    out << '\n';
}

void run()
{
    int steps = 0;
    amrex::ParmParse("seed").get("steps",steps);
    require(steps == 24 || steps == 48 || steps == 96,"unexpected time refinement level");
    double const dt = .12/steps;
    amrex::Box const domain({0,0,0},{47,31,3});
    amrex::RealBox const bounds({-2.,-2.,0.},{4.,2.,.5});
    amrex::Geometry const grid(domain,&bounds,0,amrex::Array<int,3>{0,0,1}.data());
    amrex::BoxArray cells(domain);
    cells.maxSize(16);
    amrex::DistributionMapping const mapping(cells);
    SurfaceSearch const mesh(read_ucd("cylinder.ucd"));
    std::vector<Body> const bodies{{"body",&mesh}};
    AdvanceOptions options;
    options.legacy_regular = options.legacy_cn = options.regular_refresh = true;
    Advance base(grid,cells,mapping,bodies,options);
    auto initial = base.initialize(dt);
    require(!initial.regular_projected && initial.projection.divergence > 0,
            "expected the uniform restart before projection");

    MultiFab u(cells,mapping,3,1), p(cells,mapping,1,1);
    amrex::Array<MultiFab,3> q;
    MultiFab::Copy(u,base.velocity(),0,0,3,1); // Preserve the old reflected inlet.
    for (int d=0; d<3; ++d) {
        q[d].define(base.flux()[d].boxArray(),mapping,1,1);
        MultiFab::Copy(q[d],base.flux()[d],0,0,1,1);
    }
    p.setVal(0);
    auto const budget = detail::project_regular(grid,base.tags(),q,p,dt,
        options.projection_tolerance,options.projection_max_iterations);
    detail::recover_regular(grid,base.tags(),q,u);
    initial.projection = budget.projection;
    initial.regular_projected = true;
    initial.regular_net = budget.net_before_solve;
    initial.regular_corrected_flux = 0;
    for (auto const& face : budget.faces) initial.regular_corrected_flux += face.corrected_flux;

    std::string const id = "seed-study-v1 end=0.12 steps="+std::to_string(steps)+" ";
    Advance keep(grid,cells,mapping,bodies,options), clear(grid,cells,mapping,bodies,options);
    auto restart = [&](Advance& flow, std::string const& name) {
        detail::write_checkpoint(name,id+name,{base.body_motions(),"step=0 t=0",true},
                                 grid,bodies,options,u,p,q);
        require(flow.restart(name,id+name) == "step=0 t=0","wrong startup time");
        identical(flow.pressure(),p,0,"pressure changed during restart");
    };
    restart(keep,"keep");
    p.setVal(0);
    restart(clear,"clear");
    identical(keep.tags(),base.tags(),0,"projection changed mask");
    identical(keep.tags(),clear.tags(),0,"different masks");
    identical(keep.velocity(),u,0,"lost projected velocity");
    identical(keep.velocity(),clear.velocity(),1,"different velocity or inlet history");
    for (int d=0; d<3; ++d) {
        identical(keep.flux()[d],q[d],0,"lost projected flux");
        identical(keep.flux()[d],clear.flux()[d],1,"different face fluxes");
    }
    auto wrong = options;
    wrong.regular_refresh = false;
    Advance mismatch(grid,cells,mapping,bodies,wrong);
    bool rejected = false;
    try {
        mismatch.restart("keep",id+"keep");
    } catch (std::runtime_error const& error) {
        rejected = std::string(error.what()).find("incompatible format, geometry, surface or configuration")
                   != std::string::npos;
    }
    require(rejected,"restart accepted a changed refresh configuration");
    amrex::Print() << "MATCHED_SEED_PAIR REJECTED_REFRESH_MISMATCH\n";

    std::ostringstream trace;
    trace << std::setprecision(17)
          << "branch,step,time,projection_iterations,initial_divergence,divergence,wall_flux_error,"
          << "inlet_flux,outlet_flux,regular_net,regular_corrected_flux,momentum_iterations,"
          << "momentum_residual,wetted_area,dp_mean,dp_rms";
    for (auto const* field : {"pressure_force","viscous_force","pressure_moment","viscous_moment"}) {
        for (char axis : std::string("xyz")) trace << ',' << field << '_' << axis;
    }
    trace << '\n';
    for (int k=0; k<=steps; ++k) {
        auto const a = k ? keep.advance(dt,{},{}) : initial;
        auto const b = k ? clear.advance(dt,{},{}) : initial;
        double mean = 0;
        double const rms = pressure_difference(keep,clear,a.fluid,p,mean);
        record(trace,"keep",k,dt,keep,a,mean,rms);
        record(trace,"clear",k,dt,clear,b,mean,rms);
    }
    int failed = 0;
    if (amrex::ParallelDescriptor::IOProcessor()) {
        std::ofstream out("pair.csv");
        out << trace.str();
        out.close();
        failed = out.fail();
    }
    amrex::ParallelDescriptor::ReduceIntMax(failed);
    require(!failed,"cannot write pair.csv");
}
} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int result = 0;
    try {
        run();
    } catch (std::exception const& error) {
        amrex::Print() << "Regular seed study failed: " << error.what() << '\n';
        result = 1;
    }
    amrex::Finalize();
    return result;
}
