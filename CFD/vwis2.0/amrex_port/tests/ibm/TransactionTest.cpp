#include "AVWiSIBCoupling.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

using namespace avwis::ibm;
using amrex::MultiFab;
namespace parallel = amrex::ParallelDescriptor;
namespace fs = std::filesystem;

constexpr double dt = 0.005;
constexpr Vec moved{0,0,-0.25};
constexpr Vec speed{0,0,-0.3};
std::string const signature = "fsi-v1\ndt=0.005;mu=1";
std::string const history = "state-v1\nstep=1\nprevious=\"0 0 0\"";

void check(bool ok, std::string const& message)
{
    if (!ok) throw std::runtime_error(message);
}

template<class Error, class Call>
void rejected(Call const& call, std::string const& message)
{
    int failed = 0;
    try {
        call();
    } catch (Error const&) {
        failed = 1;
    }
    parallel::ReduceIntMin(failed);
    check(failed != 0,message);
}

SurfaceSearch body(double lower = 0.10, double upper = 0.58)
{
    Surface box;
    box.points = {{-0.58,-0.34,lower},{0.58,-0.34,lower},{0.58,0.34,lower},{-0.58,0.34,lower},
                  {-0.58,-0.34,upper},{0.58,-0.34,upper},{0.58,0.34,upper},{-0.58,0.34,upper}};
    box.faces = {{0,2,1},{0,3,2},{4,5,6},{4,6,7},{0,1,5},{0,5,4},
                 {1,2,6},{1,6,5},{2,3,7},{2,7,6},{3,0,4},{3,4,7}};
    return SurfaceSearch(std::move(box));
}

void compare(MultiFab const& expected, MultiFab const& actual, double tolerance)
{
    MultiFab diff(actual.boxArray(),actual.DistributionMap(),actual.nComp(),0);
    diff.ParallelCopy(expected,0,0,actual.nComp(),0,0);
    MultiFab::Subtract(diff,actual,0,0,actual.nComp(),0);
    check(diff.is_finite(0,diff.nComp(),0),"nonfinite field difference");
    for (int n = 0; n < diff.nComp(); ++n) {
        check(diff.norm0(n) <= tolerance,"field mismatch after trial or restart");
    }
}

void compare(Advance const& expected, Advance const& actual, double tolerance = 0)
{
    auto const& a = expected.rotor();
    auto const& b = actual.rotor();
    check(expected.displacement() == actual.displacement() &&
          expected.wall_velocity() == actual.wall_velocity() && a.enabled == b.enabled &&
          a.axis == b.axis && a.center == b.center && a.angle == b.angle && a.omega == b.omega,
          "motion mismatch");
    compare(expected.tags(),actual.tags(),0);
    compare(expected.velocity(),actual.velocity(),tolerance);
    compare(expected.pressure(),actual.pressure(),tolerance);
    for (int d = 0; d < 3; ++d) compare(expected.flux()[d],actual.flux()[d],tolerance);
}

void corrupt_payload(fs::path const& root)
{
    int changed = 0;
    if (parallel::IOProcessor()) {
        for (auto const& entry : fs::directory_iterator(root)) {
            if (entry.path().filename().string().find("Fx_D_") != 0) continue;
            std::fstream file(entry.path(),std::ios::binary | std::ios::in | std::ios::out);
            char byte = 0;
            if (!file.get(byte)) continue;
            file.seekp(0);
            file.put(static_cast<char>(byte ^ 1));
            file.close();
            changed = file.good();
            break;
        }
    }
    parallel::Bcast(&changed,1,parallel::IOProcessorNumber());
    check(changed != 0,"corruption test did not change a payload");
}

void run(std::string const& dir)
{
    amrex::Box const domain({0,0,0},{11,11,7});
    amrex::RealBox const physical({-1.5,-1.5,0.},{1.5,1.5,2.});
    amrex::Geometry const grid(domain,physical,amrex::CoordSys::cartesian,{0,0,1});
    amrex::BoxArray cells(domain), other(domain);
    cells.maxSize(4);
    other.maxSize(6);
    amrex::DistributionMapping const mapping(cells), changed(other);
    auto const mesh = body();
    AdvanceOptions options;
    options.persistent_increment = true;
    Advance flow(grid,cells,mapping,mesh,options);
    Advance direct(grid,cells,mapping,mesh,options);
    auto const path = dir + "/step";
    rejected<std::logic_error>([&] { flow.trial(dt,{},{}); },"trial before initialization");
    rejected<std::logic_error>([&] { flow.checkpoint(path,signature,history); },"empty checkpoint");
    direct.initialize(dt);
    flow.initialize(dt);

    // Replace a trial on one side by one a whole cell on the opposite
    // side. Each move is legal relative to the accepted pose, not its peer.
    flow.trial(dt,{0,0,0.25},{0,0,0.3});
    auto const crossing = flow.trial(dt,moved,speed);
    check(crossing.newly_covered == 8 && crossing.newly_revealed == 8 && flow.has_trial(),
          "geometry did not start at the accepted pose");
    compare(direct,flow);
    rejected<std::logic_error>([&] { flow.checkpoint(path,signature,history); },"checkpoint with a trial");
    flow.reject_trial();
    rejected<std::logic_error>([&] { (void)flow.trial_tags(); },"stale trial geometry");
    rejected<std::logic_error>([&] { (void)flow.trial_velocity(); },"stale trial velocity");
    rejected<std::logic_error>([&] { (void)flow.trial_pressure(); },"stale trial pressure");
    rejected<std::logic_error>([&] { flow.accept_trial(); },"commit after rejection");
    compare(direct,flow);

    flow.trial(dt,moved,speed);
    rejected<std::invalid_argument>([&] { flow.trial(dt,{0,0,-0.5},speed); },"oversized step");
    check(!flow.has_trial(),"a failed trial retained its predecessor");
    compare(direct,flow);
    direct.advance(dt,moved,speed);
    flow.trial(dt,moved,speed);
    compare(direct.tags(),flow.trial_tags(),0);
    compare(direct.velocity(),flow.trial_velocity(),0);
    compare(direct.pressure(),flow.trial_pressure(),0);
    flow.accept_trial();
    check(!flow.has_trial(),"trial survived commit");
    compare(direct,flow);

    flow.checkpoint(path,signature,history);
    rejected<std::runtime_error>([&] { flow.checkpoint(path,signature,"overwrite"); },"overwrite");
    rejected<std::logic_error>([&] { flow.restart(path,signature); },"restart over a live flow");
    Advance resumed(grid,other,changed,mesh,options);
    rejected<std::runtime_error>([&] { resumed.restart(path,"other"); },"changed structure controls");
    if (parallel::NProcs() > 1) {
        rejected<std::runtime_error>([&] {
            resumed.restart(path,parallel::IOProcessor() ? signature : "other");
        },"rank-dependent structure controls");
    }
    auto const altered = body(0.11);
    Advance incompatible(grid,other,changed,altered,options);
    rejected<std::runtime_error>([&] { incompatible.restart(path,signature); },"changed surface");
    Advance defaults(grid,other,changed,mesh,{});
    rejected<std::runtime_error>([&] { defaults.restart(path,signature); },"changed increment option");
    amrex::RealBox const wider({-1.5,-1.5,0.},{1.6,1.5,2.});
    amrex::Geometry const shifted(domain,wider,amrex::CoordSys::cartesian,{0,0,1});
    Advance mismatch(shifted,other,changed,mesh,options);
    rejected<std::runtime_error>([&] { mismatch.restart(path,signature); },"changed grid");
    check(resumed.restart(path,signature) == history,"lost structure history");
    compare(flow,resumed);
    for (int step = 0; step < 3; ++step) {
        Vec const position = step == 1 ? moved : Vec{};
        Vec const wall = step == 1 ? speed : Vec{0,0,0.3};
        auto const a = flow.advance(dt,position,wall);
        auto const b = resumed.advance(dt,position,wall);
        check(a.newly_revealed == b.newly_revealed && a.newly_covered == b.newly_covered,
              "restart changed cell phase history");
        compare(flow,resumed,1.e-8);
    }
    corrupt_payload(path);
    Advance damaged(grid,cells,mapping,mesh,options);
    rejected<std::runtime_error>([&] { damaged.restart(path,signature); },"damaged face payload");
    rejected<std::logic_error>([&] { (void)damaged.velocity(); },"partial restart committed");
    damaged.initialize(dt);

    // Force a real projection failure after a successful trial.
    AdvanceOptions limits;
    limits.projection_max_iterations = 1;
    Advance short_run(grid,cells,mapping,mesh,limits);
    Vec const matched{1,0,0};
    short_run.initialize(dt,{},matched);
    short_run.trial(dt,{},matched);
    rejected<std::runtime_error>([&] { short_run.trial(dt,moved,speed); },"projection converged unexpectedly");
    check(!short_run.has_trial() && short_run.displacement() == Vec{} &&
          short_run.wall_velocity() == matched,"failed projection exposed a trial");
    short_run.trial(dt,{},matched);
    short_run.accept_trial();

    auto const blade = body(0.76,1.24);
    Rotor rotor{true,{0,0,1},0.13,0.4,1};
    Advance spin(grid,cells,mapping,blade,{});
    Advance reloaded(grid,other,changed,blade,{});
    spin.initialize(dt,{},{},rotor);
    rotor.angle += dt*rotor.omega;
    spin.advance(dt,{},{},rotor);
    spin.checkpoint(dir + "/spin",signature,history);
    reloaded.restart(dir + "/spin",signature);
    compare(spin,reloaded);
    rotor.angle += dt*rotor.omega;
    spin.advance(dt,{},{},rotor);
    reloaded.advance(dt,{},{},rotor);
    compare(spin,reloaded,1.e-8);

    // A failed *coupled* corrector must leave all flow fields, load and
    // structural time levels available for retry at the same physical time.
    Advance retry(grid,cells,mapping,blade,{});
    Advance control(grid,cells,mapping,blade,{});
    retry.initialize(dt);
    control.initialize(dt);
    CouplingOptions coupling;
    coupling.center = {0,0,1};
    coupling.structure.dgf = {1,0,0};
    coupling.structure.mu_s = 0.01;
    coupling.iterations = 2;
    coupling.tolerance = 1.e-14;
    coupling.relaxation = 0.01;
    StructureHistory a, b;
    BodyLoad la{{12,0,0},{1,2,3}}, lb = la;
    auto solve = [&](Advance& flow_state, StructureHistory& s, BodyLoad& l) {
        return couple(flow_state,grid,blade,options.viscosity,ShearScheme::LinearFit,coupling,dt,s,l);
    };
    auto same = [&] {
        check(structure_residual(a.accepted,b.accepted) < 1.e-12 &&
              structure_residual(a.previous,b.previous) < 1.e-12 &&
              a.previous_moment == b.previous_moment,"FSI history advanced on rejection");
        for (int d = 0; d < 3; ++d) {
            check(std::abs(la.force[d]-lb.force[d]) < 1.e-8 &&
                  std::abs(la.moment[d]-lb.moment[d]) < 1.e-8,"FSI load mismatch");
        }
    };
    auto mixed = coupling;
    mixed.structure.rotation_axis = 0;
    bool rejected_mixed = false;
    try {
        couple(retry,grid,blade,options.viscosity,ShearScheme::LinearFit,mixed,dt,a,la);
    } catch (std::invalid_argument const& error) {
        rejected_mixed = std::string(error.what()).find("An IBM rotor cannot translate its shaft")
                         != std::string::npos;
    }
    check(rejected_mixed && !retry.has_trial(),"single-body FSI did not reject mixed motion controls");
    compare(control,retry);
    same();

    retry.trial(dt,{},{});
    rejected<std::logic_error>([&] {
        solve(retry,a,la);
    },"FSI accepted a caller-owned fluid trial");
    check(retry.has_trial(),"FSI discarded a caller-owned fluid trial");
    retry.reject_trial();
    same();

    // A stiff position term can leave a resolvable state-to-state defect
    // below the outer tolerance while the velocity equation still fails it.
    auto stiff = coupling;
    stiff.structure.red_vel = 2.e5;
    stiff.structure_solve = StructureSolve::Direct;
    auto const guess = solve_structure_trial(stiff.structure,a,dt,la.force,la.moment,
                                             stiff.structure_solve);
    control.trial(dt,guess.displacement,guess.velocity);
    auto const sampled = BodyLoad::total(integrate_loads(grid,blade,guess.displacement,guess.velocity,
        structure_center(stiff,guess),control.trial_tags(),control.trial_velocity(),
        control.trial_pressure(),options.viscosity,ShearScheme::LinearFit,{},blade.planar_sheet()));
    control.reject_trial();
    auto const raw = solve_structure_trial(stiff.structure,a,dt,sampled.force,sampled.moment,
                                           stiff.structure_solve);
    double const outer = structure_residual(guess,raw);
    double const q = guess.displacement[0], v = guess.velocity[0], r = stiff.structure.red_vel;
    double const bdf = std::abs((3*v - 2*dt*(stiff.structure.mu_s*sampled.force[0]-r*r*q))/3);
    stiff.tolerance = 2*outer;
    check(outer > 0 && bdf > 100*stiff.tolerance,"stiff example did not isolate the equation defect");
    rejected<std::runtime_error>([&] {
        couple(retry,grid,blade,options.viscosity,ShearScheme::LinearFit,stiff,dt,a,la);
    },"equation defect accepted despite exceeding the coupling tolerance");
    check(!retry.has_trial(),"equation failure retained candidate");
    compare(control,retry);
    same();

    auto nonfinite = la;
    nonfinite.force[0] = std::numeric_limits<double>::infinity();
    rejected<std::invalid_argument>([&] {
        solve(retry,a,nonfinite);
    },"nonfinite structural input accepted");
    check(!retry.has_trial() && std::isinf(nonfinite.force[0]) &&
          nonfinite.moment == la.moment,"nonfinite failure exposed candidate");
    compare(control,retry);
    same();

    bool exhausted = false;
    try {
        solve(retry,a,la);
    } catch (std::runtime_error const& error) {
        std::string const message(error.what());
        exhausted = message.find("FSI coupling did not converge in 2 iterations") != std::string::npos &&
                    message.find("fixed-point residual") != std::string::npos &&
                    message.find("translation equation residual") != std::string::npos &&
                    message.find("tolerance") != std::string::npos;
    }
    check(exhausted && !retry.has_trial(),"FSI exhaustion failed to report defects and discard the trial");
    compare(control,retry);
    same();
    coupling.iterations = 24;
    coupling.tolerance = 1.e-9;
    coupling.relaxation = 0.7;
    coupling.aitken = true;
    auto const result = solve(retry,a,la);
    auto const clean = solve(control,b,lb);
    check(result.iterations == clean.iterations && result.iterations > 1 &&
          result.residual <= coupling.tolerance,"incorrect retry convergence");
    compare(control,retry,1.e-8);
    same();

    AdvanceOptions reaction_options;
    reaction_options.mirror_remap = true;
    reaction_options.interface_reaction = true;
    Advance reacting(grid,cells,mapping,blade,reaction_options);
    Advance reference(grid,cells,mapping,blade,reaction_options);
    check(!reacting.initialize(dt).reaction.recorded,"startup recorded a step reaction");
    reference.initialize(dt);
    CouplingOptions feedback;
    feedback.center = coupling.center;
    feedback.structure = coupling.structure;
    feedback.reaction_force = true;
    StructureHistory reaction_history;
    // A conspicuously different seed separates the first predictor from the
    // force measured in the fluid trial.
    BodyLoad reaction_load{{12,0,0},{1,2,3}};
    auto const seed = reaction_load;
    auto const predictor = solve_structure_trial(feedback.structure,reaction_history,dt,
        seed.force,seed.moment,feedback.structure_solve);
    auto const trial = reference.trial(dt,predictor.displacement,predictor.velocity);
    check(trial.reaction.recorded && std::abs(trial.reaction.force[0]-seed.force[0]) > 1.e-6,
          "trial did not produce a distinct reaction");
    reference.reject_trial();

    auto feedback_step = [&] {
        return couple(reacting,grid,blade,reaction_options.viscosity,ShearScheme::LinearFit,
                      feedback,dt,reaction_history,reaction_load);
    };
    feedback.iterations = 2;
    feedback.tolerance = 1.e-14;
    feedback.relaxation = 0.01;
    bool reaction_exhausted = false;
    try {
        feedback_step();
    } catch (std::runtime_error const& error) {
        reaction_exhausted = std::string(error.what()).find("FSI coupling did not converge") != std::string::npos;
    }
    check(reaction_exhausted,"reaction FSI did not reject an unconverged corrector");
    check(!reacting.has_trial() && reaction_history.accepted.displacement == Vec{} &&
          reaction_history.previous.displacement == Vec{} &&
          reaction_history.accepted.velocity == Vec{} &&
          reaction_history.previous.velocity == Vec{} &&
          reaction_history.previous_moment == Vec{} &&
          reaction_load.force == seed.force && reaction_load.moment == seed.moment,
          "reaction FSI rejection changed the accepted state");
    compare(reference,reacting);

    feedback.iterations = 1;
    reacting.trial(dt,predictor.displacement,predictor.velocity);
    rejected<std::logic_error>(feedback_step,"reaction FSI accepted a caller-owned trial");
    check(reacting.has_trial(),"reaction FSI discarded a caller-owned trial");
    reacting.reject_trial();
    auto const accepted = feedback_step();
    check(accepted.flow.reaction.recorded && reaction_load.force == accepted.flow.reaction.force &&
          std::abs(reaction_load.force[0]-trial.reaction.force[0]) < 1.e-8,"reaction FSI lost the recorded force");
    check(structure_residual(reaction_history.accepted,predictor) < 1.e-12,
          "weak reaction FSI did not use its accepted load");
    reference.trial(dt,predictor.displacement,predictor.velocity);
    reference.accept_trial();
    compare(reference,reacting,1.e-8);
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    char directory[] = "avwis-transaction-XXXXXX";
    if (parallel::IOProcessor() && !::mkdtemp(directory)) directory[0] = '\0';
    parallel::Bcast(directory,sizeof(directory),parallel::IOProcessorNumber());
    try {
        check(directory[0] != '\0',"cannot create temporary directory");
        run(directory);
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    parallel::Barrier();
    if (parallel::IOProcessor() && directory[0]) {
        std::error_code error;
        fs::remove_all(directory,error);
        if (error) status = 1;
    }
    parallel::ReduceIntMax(status);
    amrex::Finalize();
    return status;
}
