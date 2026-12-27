#include "AVWiSIBShaft.H"
#include "AVWiSIBStructure.H"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

using namespace avwis::ibm;

void check(bool ok, char const* what)
{
    if (!ok) throw std::runtime_error(what);
}

void close(double actual, double reference, char const* what)
{
    check(std::abs(actual-reference) < 2.e-12,what);
}

template <typename F>
void reject(F operation)
{
    try {
        operation();
    } catch (std::invalid_argument const&) {
        return;
    }
    throw std::runtime_error("Invalid FSI data accepted");
}

void check_sweeps()
{
    StructureOptions options;
    options.dgf = {1,0,1};
    options.red_vel = 2;
    options.damp = 0.25;
    options.mu_s = 0.75;
    StructureHistory history;
    history.previous.displacement = {0.7,-0.3,0.2};
    history.previous.velocity = {0.2,0,0.1};
    history.accepted.displacement = {0.1,-0.3,-0.4};
    history.accepted.velocity = {-0.5,0,0.2};
    Vec const force{0.7,3.2,-0.1};
    auto const snapshot = history;
    auto const trial = structure_trial(options,history,1,force);
    auto const checked = solve_structure_trial(options,history,1,force);
    auto const direct = solve_structure_trial(options,history,1,force,{},StructureSolve::Direct);
    auto const replay_defect = translation_residual(options,history,1,force,trial);
    auto const checked_defect = translation_residual(options,history,1,force,checked);
    check(replay_defect.norm() > 0.1,"outer fixed point hid a large translation defect");
    check(checked_defect.norm() < 2.e-12,"checked solve left an unresolved BDF2 equation");
    check(structure_residual(snapshot.accepted,history.accepted) == 0 &&
          structure_residual(snapshot.previous,history.previous) == 0 &&
          snapshot.previous_moment == history.previous_moment,"trial mutated time levels");

    // Independent finite-iteration reference at dt=1. The error matrix
    // T = [1/4, 1/2; -2, -1/4] satisfies T^2 = (-15/16) I. Applying T^23
    // to the initial defect distinguishes 23 sweeps from a direct BDF2 solve.
    for (int d : {0,2}) {
        auto const& n = history.accepted;
        auto const& old = history.previous;
        double const bq = (4*n.displacement[d]-old.displacement[d])/2;
        double const bv = (4*n.velocity[d]-old.velocity[d])/2 + 0.75*force[d];
        double const q = (2.5*bq+bv)/(1.5*2.5+4);
        double const v = 1.5*q-bq;
        double const eq = n.displacement[d]-q, ev = n.velocity[d]-v;
        double const factor = std::pow(-15./16.,11);
        close(trial.displacement[d],q+factor*(0.25*eq+0.5*ev),"23-sweep displacement");
        close(trial.velocity[d],v+factor*(-2*eq-0.25*ev),"23-sweep velocity");
        close(checked.displacement[d],q,"checked BDF2 displacement");
        close(checked.velocity[d],v,"checked BDF2 velocity");
        close(direct.displacement[d],q,"direct BDF2 displacement");
        close(direct.velocity[d],v,"direct BDF2 velocity");
    }
    close(trial.displacement[1],-0.3,"fixed position");
    close(trial.velocity[1],0,"fixed velocity");
    check(checked.displacement[1] == trial.displacement[1] &&
          checked.velocity[1] == trial.velocity[1] &&
          checked_defect.displacement[1] == 0 && checked_defect.velocity[1] == 0,
          "inactive axis affected the checked solve");
    auto const repeat = structure_trial(options,history,1,force);
    check(structure_residual(repeat,trial) == 0,"trial changed history");
    auto const initial = history.accepted;
    commit_structure(history,trial);
    check(structure_residual(history.previous,initial) == 0,"physical history shift");
    check(structure_residual(history.accepted,trial) == 0,"physical commit");
}

void check_bdf2_equations()
{
    StructureOptions options;
    options.dgf = {1,0,0};
    options.mu_s = 0.75;
    StructureHistory history;
    history.accepted.displacement[0] = 0.11;
    history.accepted.velocity[0] = -0.23;
    history.previous.displacement[0] = 0.19;
    history.previous.velocity[0] = 0.31;
    Vec const force{0.27,0,0};

    for (double dt : {0.0001,0.005,0.1,1.,10.}) {
        for (double r : {0.,0.52,2.,10.}) {
            options.red_vel = r;
            for (double damp : {0.,0.25,1.5,5.}) {
                options.damp = damp;
                auto const state = solve_structure_trial(options,history,dt,force);
                auto const defects = translation_residual(options,history,dt,force,state);
                double const q = state.displacement[0];
                double const v = state.velocity[0];
                double const q_history = 4*history.accepted.displacement[0] - history.previous.displacement[0];
                double const v_history = 4*history.accepted.velocity[0] - history.previous.velocity[0];
                double const q_defect = (3*q - q_history - 2*dt*v)/3;
                double const acceleration = options.mu_s*force[0] - 2*damp*r*v - r*r*q;
                double const v_defect = (3*v - v_history - 2*dt*acceleration)/3;
                close(q_defect,0,"independent BDF2 position equation");
                close(v_defect,0,"independent BDF2 momentum equation");
                close(defects.displacement[0],q_defect,"reported position defect");
                close(defects.velocity[0],v_defect,"reported velocity defect");
            }
        }
    }
    options.red_vel = 0.52;
    options.damp = 0.25;
    double const small_dt = 0.005;
    auto const replay = structure_trial(options,history,small_dt,force);
    auto const checked = solve_structure_trial(options,history,small_dt,force);
    check(structure_residual(replay,checked) == 0,"checked small-step replay lost bitwise agreement");
}

// Exact homogeneous motion on x and a forced harmonic response on y.
// The applied force is evaluated at t_{n+1} for this standalone BDF2 test.
double oscillator_error(int steps)
{
    StructureOptions options;
    options.dgf = {1,1,0};
    options.red_vel = 1.7;
    options.damp = 0.12;
    options.mu_s = 0.3;
    double const dt = 2./steps;
    double const r = options.red_vel;
    double const decay = r*options.damp;
    double const frequency = std::sqrt(r*r-decay*decay);
    auto const exact = [&](double t) {
        StructureState state;
        double const envelope = std::exp(-decay*t);
        state.displacement = {envelope*std::cos(frequency*t),std::sin(3*t),0};
        state.velocity = {-decay*state.displacement[0]-frequency*envelope*std::sin(frequency*t),
                          3*std::cos(3*t),0};
        return state;
    };

    StructureHistory history{exact(0),exact(-dt),{}};
    double error = 0;
    for (int i = 1; i <= steps; ++i) {
        StructureState const ref = exact(i*dt);
        double const drive = ((r*r-9)*ref.displacement[1]+2*decay*ref.velocity[1])/options.mu_s;
        auto const trial = solve_structure_trial(options,history,dt,{0,drive,0});
        commit_structure(history,trial);
        error = std::max(error,structure_residual(history.accepted,ref));
    }
    return error;
}

void check_rotation()
{
    StructureOptions options;
    options.mu_s = 0.5;
    options.damp = 0.2;
    options.applied_moment = {0.4,-1.7,1.1};
    Vec const last{-0.2,0.2,1.5}, current{1.6,2.5,-1.1};
    double const dt = 0.125;
    for (int axis = 0; axis < 3; ++axis) {
        options.rotation_axis = axis;
        StructureHistory history;
        history.accepted.angle = 1.4;
        history.accepted.omega = -0.9;
        history.previous_moment = last;
        auto const trial = structure_trial(options,history,dt,{},current);
        double const mid = (trial.omega+history.accepted.omega)/2;
        double const torque = (last[axis]+current[axis])/2 + options.applied_moment[axis];
        double const drag = axis == 0 ? 2*options.damp*mid : 0;
        close(trial.omega-history.accepted.omega,dt*(options.mu_s*torque-drag),"angular impulse");
        close(trial.angle-history.accepted.angle,dt*mid,"angular travel");
        commit_structure(history,trial,current);
        check(history.previous_moment == current,"fluid moment history");
        close(history.previous.omega,-0.9,"old angular velocity");
        auto const second = structure_trial(options,history,dt,{},{});
        double const drag2 = axis == 0 ? options.damp*(second.omega+trial.omega) : 0;
        close((second.omega-trial.omega)/dt+drag2,
              options.mu_s*(0.5*current[axis]+options.applied_moment[axis]),"moment history reuse");
    }
}

void check_shaft_rotation()
{
    StructureOptions options;
    options.rotation_axis = 0;
    options.mu_s = 0.75;
    options.damp = 0.2;
    double const inertia = 1/options.mu_s;
    double const damping = 2*options.damp*inertia;
    double const dt = 0.125;
    for (double sign : {-1.,1.}) {
        double const applied = 0.4*sign;
        options.applied_moment = {applied,0,0};
        Rotor rotor{true,{},0.7*sign,-0.9*sign,0};
        StructureHistory history;
        history.accepted.angle = rotor.angle;
        history.accepted.omega = rotor.omega;
        history.previous_moment = {-0.2*sign,0,0};
        for (double sample : {1.6,-0.5,0.25,0.8}) {
            Vec const current{sample*sign,0,0};
            double const fluid = 0.5*(history.previous_moment[0]+current[0]);
            auto const trial = structure_trial(options,history,dt,{},current);
            auto const shaft = advance_shaft(rotor,dt,inertia,damping,fluid,applied);
            close(shaft.rotor.omega,trial.omega,"original x-axis angular velocity");
            close(shaft.rotor.angle,trial.angle,"original x-axis angular travel");
            double const mid = 0.5*(rotor.omega+shaft.rotor.omega);
            double const travel = shaft.rotor.angle-rotor.angle;
            double const energy = 0.5*inertia*(shaft.rotor.omega*shaft.rotor.omega-rotor.omega*rotor.omega);
            close(shaft.torque_used,fluid,"shaft fluid torque");
            close(shaft.applied_torque,applied,"shaft external torque");
            close(shaft.applied_power*dt,applied*travel,"shaft external work");
            close(shaft.generator_power,damping*mid*mid,"shaft damping power");
            close(energy,fluid*travel+dt*(shaft.applied_power-shaft.generator_power),
                  "shaft kinetic energy balance");
            rotor = shaft.rotor;
            commit_structure(history,trial,current);
        }

        auto const held = advance_shaft(rotor,dt,inertia,damping,std::nullopt,applied);
        close(held.rotor.omega,rotor.omega,"held shaft speed");
        close(held.rotor.angle-rotor.angle,dt*rotor.omega,"held shaft travel");
        check(held.torque_used == 0 && held.applied_torque == 0 &&
              held.applied_power == 0 && held.generator_power == 0,"held shaft torque or power");

        auto const cancelled = advance_shaft(rotor,dt,inertia,0,-applied,applied);
        close(cancelled.rotor.omega,rotor.omega,"opposed torques cancel");
        close(cancelled.rotor.angle-rotor.angle,dt*rotor.omega,"cancelled shaft travel");
        close(cancelled.torque_used*rotor.omega+cancelled.applied_power,0,"opposed torques cancel work");
    }

    Rotor const rotor{true,{},0.,0.,0};
    double const nan = std::numeric_limits<double>::quiet_NaN();
    reject([&] { advance_shaft(rotor,dt,inertia,damping,std::nullopt,nan); });
    reject([&] { advance_shaft(rotor,dt,0,0,std::nullopt,1); });
}

void check_relaxation()
{
    StructureState guess, raw;
    raw.velocity[1] = 1;
    raw.omega = 2;
    StructureAitken aitken{0.4,0.1,0.8};
    close(aitken.update(guess,raw),0.4,"Aitken initial weight");
    auto const relaxed = relax_structure(guess,raw,0.4);
    close(relaxed.omega,0.8,"relaxed velocity");
    close(structure_residual(guess,raw),2,"unrelaxed residual");
    raw.velocity[1] = 0;
    raw.omega = 1;
    close(aitken.update(guess,raw),0.6,"Aitken vector update");
    raw.omega = 1+1.e-14;
    close(aitken.update(guess,raw),0.6,"Aitken near-constant residual");
    raw.omega = 2;
    close(aitken.update(guess,raw),0.1,"Aitken lower bound");
    raw.omega = 1.98;
    close(aitken.update(guess,raw),0.8,"Aitken upper bound");

    // Fixed point q = 1 - 2*q. The second weight should be 1/3.
    StructureAitken fresh{0.5};
    raw = {};
    for (int i = 0; i < 2; ++i) {
        raw.displacement[0] = 1-2*guess.displacement[0];
        guess = relax_structure(guess,raw,fresh.update(guess,raw));
    }
    close(guess.displacement[0],1./3,"Aitken coupled fixed point");
}

void check_validation()
{
    double const nan = std::numeric_limits<double>::quiet_NaN();
    StructureOptions options;
    reject([&] { options.validate(); });
    options.dgf = {0,1,-1};
    reject([&] { options.validate(); });
    options.dgf = {0,1,0};
    options.rotation_axis = 3;
    reject([&] { options.validate(); });
    options.rotation_axis = -1;
    options.mu_s = 0;
    reject([&] { options.validate(); });
    options.mu_s = 1;
    options.damp = nan;
    reject([&] { options.validate(); });
    options.damp = 0;
    StructureHistory history;
    history.accepted.velocity[1] = 0.5;
    reject([&] { structure_trial(options,history,0,{}); });
    reject([&] { structure_trial(options,history,0.1,{0,nan,0}); });
    reject([&] { solve_structure_trial(options,history,0.1,{0,nan,0}); });
    reject([&] { commit_structure(history,{},{nan,0,0}); });
    close(history.accepted.velocity[1],0.5,"failed commit changed accepted velocity");
    close(history.previous.velocity[1],0,"failed commit shifted history");
    options.red_vel = 0;
    options.mu_s = std::numeric_limits<double>::max();
    bool out_of_range = false;
    try {
        solve_structure_trial(options,history,1,{0,2,0},{},StructureSolve::Direct);
    } catch (std::runtime_error const&) {
        out_of_range = true;
    }
    check(out_of_range,"out-of-range FSI solution was accepted");
    reject([] { relax_structure({},{},0); });
    reject([] { StructureAitken{0.5,0.6,1.0}; });
}

} // namespace

int main()
{
    try {
        check_sweeps();
        check_bdf2_equations();
        check_rotation();
        check_shaft_rotation();
        check_relaxation();
        check_validation();
        double const coarse = oscillator_error(32);
        double const middle = oscillator_error(64);
        double const fine = oscillator_error(128);
        std::cout << "FSI oscillator max errors (32, 64, 128): "
                  << coarse << ' ' << middle << ' ' << fine << '\n';
        check(fine > 0 && coarse/middle > 3.5 && coarse/middle < 4.5
              && middle/fine > 3.5 && middle/fine < 4.5,"expected second-order BDF2 response");
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
