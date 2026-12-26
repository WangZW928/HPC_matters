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
    auto const trial = structure_trial(options,history,1,force);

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
    }
    close(trial.displacement[1],-0.3,"fixed position");
    close(trial.velocity[1],0,"fixed velocity");
    auto const repeat = structure_trial(options,history,1,force);
    check(structure_residual(repeat,trial) == 0,"trial changed history");
    auto const initial = history.accepted;
    commit_structure(history,trial);
    check(structure_residual(history.previous,initial) == 0,"physical history shift");
    check(structure_residual(history.accepted,trial) == 0,"physical commit");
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
        auto const trial = structure_trial(options,history,dt,{0,drive,0});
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
    reject([&] { commit_structure(history,{},{nan,0,0}); });
    close(history.accepted.velocity[1],0.5,"failed commit changed accepted velocity");
    close(history.previous.velocity[1],0,"failed commit shifted history");
    reject([] { relax_structure({},{},0); });
    reject([] { StructureAitken{0.5,0.6,1.0}; });
}

} // namespace

int main()
{
    try {
        check_sweeps();
        check_rotation();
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
