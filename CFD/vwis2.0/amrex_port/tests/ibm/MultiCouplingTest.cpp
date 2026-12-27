#include "AVWiSIBMultiCoupling.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace avwis::ibm;
constexpr double dt = 0.005;
constexpr auto shear = ShearScheme::LinearFit;

void check(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

template<class Failure, class Call>
void rejected(Call const& call, char const* message)
{
    int failed = 0;
    try {
        call();
    } catch (Failure const&) {
        failed = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMin(failed);
    check(failed != 0,message);
}

SurfaceSearch cube()
{
    Surface mesh;
    constexpr double a = 0.24;
    mesh.points = {{-a,-a,1-a},{a,-a,1-a},{a,a,1-a},{-a,a,1-a},
                   {-a,-a,1+a},{a,-a,1+a},{a,a,1+a},{-a,a,1+a}};
    mesh.faces = {{0,2,1},{0,3,2},{4,5,6},{4,6,7},{0,1,5},{0,5,4},
                  {1,2,6},{1,6,5},{2,3,7},{2,7,6},{3,0,4},{3,4,7}};
    return SurfaceSearch(std::move(mesh));
}

bool same(StructureState const& a, StructureState const& b)
{
    return a.displacement == b.displacement && a.velocity == b.velocity &&
           a.angle == b.angle && a.omega == b.omega;
}

bool same(StructureHistory const& a, StructureHistory const& b)
{
    return same(a.accepted,b.accepted) && same(a.previous,b.previous) &&
           a.previous_moment == b.previous_moment;
}

bool same(BodyLoad const& a, BodyLoad const& b)
{
    return a.force == b.force && a.moment == b.moment && a.projected_area == b.projected_area;
}

void check_translation(TranslationResidual const& reported, StructureOptions const& options,
                       StructureHistory const& history, StructureState const& state, Vec const& force,
                       double tolerance)
{
    for (int d = 0; d < 3; ++d) {
        if (!options.dgf[d]) {
            check(reported.displacement[d] == 0 && reported.velocity[d] == 0,
                  "inactive translation must report zero defects");
            continue;
        }
        double const q = state.displacement[d], v = state.velocity[d];
        double const r = options.red_vel;
        double const acceleration = options.mu_s*force[d] - 2*options.damp*r*v - r*r*q;
        double const q_defect = (3*q - 4*history.accepted.displacement[d] + history.previous.displacement[d]
                                 - 2*dt*v)/3;
        double const v_defect = (3*v - 4*history.accepted.velocity[d] + history.previous.velocity[d]
                                 - 2*dt*acceleration)/3;
        check(std::abs(reported.displacement[d]-q_defect) < 1.e-14 &&
              std::abs(reported.velocity[d]-v_defect) < 1.e-14 &&
              std::max(std::abs(q_defect),std::abs(v_defect)) <= tolerance,
              "reported BDF2 defects disagree with the applied structural load");
    }
}

void run()
{
    amrex::Box const domain({0,0,0},{23,11,7});
    amrex::RealBox const physical({-3.,-1.5,0.},{3.,1.5,2.});
    amrex::Geometry const grid(domain,physical,amrex::CoordSys::cartesian,{0,0,1});
    amrex::BoxArray cells(domain);
    cells.maxSize(6);
    amrex::DistributionMapping const mapping(cells);
    auto const block = cube();
    std::vector<Body> const bodies{{"spring",&block},{"driven",&block},{"shaft",&block}};
    Advance flow(grid,cells,mapping,bodies,{});
    std::vector<BodyMotion> const initial{{{-1.5,0,0}},{{1.5,0,0}},{{},{},{true,{0,0,1},0,0.1,0}}};
    flow.initialize_bodies(dt,initial);
    std::vector<CouplingOptions> controls(3);
    for (auto& c : controls) {
        c.center = {0,0,1};
        c.iterations = 20;
        c.tolerance = 1.e-8;
        c.aitken = true;
        c.structure.mu_s = 0.002;
    }
    controls[0].structure.dgf[1] = 1;
    controls[0].legacy_force_scaling = true;
    controls[2].structure.rotation_axis = 0;
    controls[2].structure.applied_moment[0] = 0.1;
    std::vector<StructureHistory> history(3);
    for (std::size_t i = 0; i < history.size(); ++i) {
        history[i].accepted.displacement = initial[i].displacement;
        history[i].accepted.omega = initial[i].rotor.omega;
        history[i].previous = history[i].accepted;
        history[i].previous_moment[0] = 0.2;
    }
    std::vector<BodyLoad> load(3);
    load[0].force[1] = 20;
    load[1].force[0] = 7;
    load[2].moment[0] = 10;
    auto const areas = flow.body_projected_areas();
    Vec const full{1,1,1};
    check(areas == std::vector<Vec>(3,full),"wrong initial per-body areas");
    auto narrowed = initial;
    narrowed[0].displacement[0] += 0.125;
    flow.trial_bodies(dt,narrowed);
    auto const changed = flow.trial_body_projected_areas();
    check(changed[0] == Vec{1,0.75,0.75} && changed[1] == full && changed[2] == full,
          "area attributed to the wrong trial body");
    check(flow.body_projected_areas() == areas,"pending geometry affected accepted area");
    flow.reject_trial();
    rejected<std::logic_error>([&] { flow.trial_body_projected_areas(); },"stale trial areas");
    rejected<std::logic_error>([&] {
        couple_bodies(flow,shear,controls,initial,dt,history,load);
    },"missing projected-area history was accepted");
    load[0].projected_area = areas[0];
    auto const loaded = load;
    auto const committed = history;
    auto prescribed = initial;
    prescribed[1].displacement[2] = 0.25;
    prescribed[1].wall_velocity[2] = 0.3;

    auto different = controls;
    different[1].tolerance *= 2;
    rejected<std::invalid_argument>([&] {
        couple_bodies(flow,shear,different,prescribed,dt,history,load);
    },"inconsistent controls were accepted");

    auto mixed = controls;
    mixed[2].structure.dgf[0] = 1;
    rejected<std::invalid_argument>([&] {
        couple_bodies(flow,shear,mixed,prescribed,dt,history,load);
    },"mixed rotation and translation controls were accepted");
    auto scaled_prescribed = controls;
    scaled_prescribed[1].legacy_force_scaling = true;
    rejected<std::invalid_argument>([&] {
        couple_bodies(flow,shear,scaled_prescribed,prescribed,dt,history,load);
    },"an inactive body accepted legacy force scaling");

    auto limited = controls;
    for (auto& c : limited) {
        c.iterations = 2;
        c.relaxation = 0.1;
        c.tolerance = 1.e-20;
    }
    auto const pressure = flow.pressure().norm0(0);
    bool exhausted = false;
    try {
        couple_bodies(flow,shear,limited,prescribed,dt,history,load);
    } catch (std::runtime_error const& error) {
        std::string const message(error.what());
        exhausted = message.find("FSI coupling did not converge in 2 iterations") != std::string::npos &&
                    message.find("fixed-point residual") != std::string::npos &&
                    message.find("translation equation residual") != std::string::npos &&
                    message.find("tolerance") != std::string::npos;
    }
    check(exhausted,"nonconverged strong step failed to report its iteration count and defects");
    check(!flow.has_trial() && flow.pressure().norm0(0) == pressure,"failed FSI modified flow");
    for (std::size_t i = 0; i < history.size(); ++i) {
        check(same(history[i],committed[i]) && same(load[i],loaded[i]),"partial history update");
        check(flow.body_motions()[i].displacement == initial[i].displacement,"partial geometry update");
    }

    auto const strong = couple_bodies(flow,shear,controls,prescribed,dt,history,load);
    check(strong.iterations > 1 && strong.residual <= controls.front().tolerance && !flow.has_trial(),
          "expected converged strong coupling");
    auto const after = flow.body_projected_areas();
    double worst = 0;
    for (std::size_t i = 0; i < history.size(); ++i) {
        auto const& state = history[i].accepted;
        auto const& applied = flow.body_motions()[i];
        auto total = BodyLoad::total(strong.loads[i]);
        if (i == 0) total.projected_area = after[i];
        check(same(load[i],total) &&
              same(history[i].previous,committed[i].accepted) && history[i].previous_moment == load[i].moment,
              "strong step shifted histories incorrectly");
        check(state.displacement == applied.displacement && state.velocity == applied.wall_velocity &&
              state.angle == applied.rotor.angle && state.omega == applied.rotor.omega,
              "committed structure differs from its fluid trial");
        Vec const force = i == 0 ? legacy_structure_force(load[i].force,after[i]) : load[i].force;
        check_translation(strong.translation_residuals.at(i),controls[i].structure,committed[i],
                          state,force,controls.front().tolerance);
        if (i == 1) continue;
        auto const raw = structure_trial(controls[i].structure,committed[i],dt,force,load[i].moment);
        worst = std::max(worst,structure_residual(state,raw));
    }
    check(strong.residual == worst && history[1].accepted.displacement == prescribed[1].displacement &&
          history[1].accepted.velocity == prescribed[1].wall_velocity,"missing prescribed motion or wrong norm");

    auto const prior = history;
    auto const seed = load;
    for (auto& c : controls) c.iterations = 1;
    auto const weak = couple_bodies(flow,shear,controls,prescribed,dt,history,load);
    check(weak.iterations == 1,"weak step iterated");
    for (std::size_t i : {0u,2u}) {
        Vec const force = i == 0 ? legacy_structure_force(seed[i].force,after[i]) : seed[i].force;
        check_translation(weak.translation_residuals.at(i),controls[i].structure,prior[i],
                          history[i].accepted,force,1.e-14);
        auto const expected = structure_trial(controls[i].structure,prior[i],dt,force,seed[i].moment);
        check(same(history[i].accepted,expected) && history[i].previous_moment == seed[i].moment,
              "weak step used the wrong load level");
    }

    check(same(history[1].accepted,prior[1].accepted) &&
          same(history[1].previous,prior[1].accepted) && history[1].previous_moment == seed[1].moment,
          "weak step did not shift the prescribed body's history with its seed load");

    // Two forcing layers still fit, but a pressure sample crosses the other
    // body. An integration error must reject even an entirely prescribed step.
    Advance close(grid,cells,mapping,std::vector<Body>{{"a",&block},{"b",&block}},{});
    std::vector<BodyMotion> const near{{{-0.5,0,0}},{{0.5,0,0}}};
    close.initialize_bodies(dt,near);
    std::vector<CouplingOptions> fixed(2);
    for (auto& c : fixed) {
        c.center = {0,0,1};
        c.iterations = 5;
    }
    history.assign(2,{});
    load.assign(2,{});
    rejected<std::runtime_error>([&] {
        couple_bodies(close,shear,fixed,near,dt,history,load);
    },"failed load integration committed a prescribed trial");
    check(!close.has_trial() && same(history[0],StructureHistory{}) && same(load[1],BodyLoad{}),
          "prescribed failure changed histories");
    auto const moved = couple_bodies(close,shear,fixed,{{{-0.75,0,0}},{{0.75,0,0}}},dt,history,load);
    check(moved.iterations == 1 && moved.residual == 0,"prescribed bodies requested strong iterations");

    // Compare the singleton adapter and multi-body iteration for identical
    // initial state and a nonzero structural predictor.
    Advance single(grid,cells,mapping,block,{}), grouped(grid,cells,mapping,block,{});
    single.initialize(dt);
    grouped.initialize(dt);
    CouplingOptions option = controls[0];
    option.iterations = 20;
    StructureHistory one;
    BodyLoad force = loaded[0];
    check(force.projected_area == legacy_projected_area(grid,single.tags()) &&
          grouped.body_projected_areas()[0] == areas[0],"single-body projected area regression");
    history = {one};
    load = {force};
    auto const a = couple(single,grid,block,AdvanceOptions{}.viscosity,shear,option,dt,one,force);
    auto const b = couple_bodies(grouped,shear,{option},{{}},dt,history,load);
    check(a.iterations == b.iterations && a.residual == b.residual &&
          a.translation_residual.displacement == b.translation_residuals.at(0).displacement &&
          a.translation_residual.velocity == b.translation_residuals.at(0).velocity &&
          same(one,history.front()) && same(force,load.front()),"single-body FSI regression");
    amrex::Print() << "Multi-body strong iterations " << strong.iterations
                   << ", maximum residual " << strong.residual << '\n';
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
