#include "AVWiSActuatorModel.H"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

using namespace avwis::actuator;

void check(bool ok, char const* what)
{
    if (!ok) throw std::runtime_error(what);
}

void close(double actual, double reference, char const* what)
{
    double const tolerance = 2.e-12*std::max(1.,std::abs(reference));
    check(std::abs(actual-reference) < tolerance,what);
}

template <typename F>
void reject(F operation)
{
    try {
        operation();
    } catch (std::invalid_argument const&) {
        return;
    }
    throw std::runtime_error("Invalid actuator data accepted");
}

constexpr double pi = 3.14159265358979323846;

void check_reaction(Parameters const& p, std::vector<Vec> const& positions, Loading const& result)
{
    check(positions.size() == result.fluid_forces.size(),"One force per actuator point");
    Vec reaction{};
    double moment = 0.0;
    for (std::size_t j = 0; j < positions.size(); ++j) {
        auto const& x = positions[j];
        auto const& f = result.fluid_forces[j];
        for (int d = 0; d < 3; ++d) reaction[d] -= f[d];
        moment -= (x[1]-p.center[1])*f[2]-(x[2]-p.center[2])*f[1];
    }
    for (int d = 0; d < 3; ++d) close(result.rotor_force[d],reaction[d],"Fluid and rotor forces balance");
    close(result.torque,moment,"Fluid and rotor shaft moments balance");
}

void check_disk()
{
    Parameters p;
    p.model = Model::Disk;
    p.center = {5,-7,2};
    p.hub_radius = 1;
    p.radius = 2;
    p.radial = 2;
    p.azimuthal = 4;
    p.disk_ct = 0.5;
    p.disk_cq = 0.1;
    auto const x = points(p,0);
    check(x.size() == 8 && x == points(p,0.6),"Disk samples stay at fixed quadrature points");

    std::vector<Vec> u;
    for (std::size_t j = 0; j < x.size(); ++j) {
        double const y = x[j][1]-p.center[1];
        double const z = x[j][2]-p.center[2];
        close(x[j][0],p.center[0],"Disk lies in its rotor plane");
        close(y*y+z*z,j%2 == 0 ? 1.75 : 3.25,"Disk ring uses an equal-area midpoint");
        u.push_back({j%2 == 0 ? 3.0 : 5.0, -2*z, 2*y});
    }

    // A = 3*pi, mean axial speed = 4, angular speed of the sampled flow = 2.
    auto const load = evaluate(p,0,3,u);
    close(load.rotor_force[0],12*pi,"Disk thrust from mean axial speed and annular area");
    close(load.rotor_force[1],0,"Disk has no transverse force");
    close(load.rotor_force[2],0,"Disk has no transverse force");
    close(load.torque,4.8*pi,"Disk shaft torque uses the tip radius");
    close(3*load.torque,14.4*pi,"Disk rotor shaft power");
    close(load.fluid_power,-57.6*pi,"Disk work against axial and tangential sampled velocity");
    check_reaction(p,x,load);

    auto const quiescent = evaluate(p,0,3,std::vector<Vec>(x.size()));
    check(quiescent.rotor_force == Vec{} && quiescent.torque == 0 && quiescent.fluid_power == 0,
          "Disk with zero mean axial speed has zero load");

    for (std::size_t j = 0; j < x.size(); ++j) {
        double const y = x[j][1]-p.center[1];
        double const z = x[j][2]-p.center[2];
        auto const& f = load.fluid_forces[j];
        close(f[0],-1.5*pi,"Disk axial traction is constant");
        close(f[1],0.24*pi*z,"Disk tangential traction varies linearly with radius");
        close(f[2],-0.24*pi*y,"Disk tangential traction varies linearly with radius");
        u[j][0] *= -1;
    }
    auto const reverse = evaluate(p,0,-3,u);
    close(reverse.rotor_force[0],-12*pi,"Disk opposes reverse axial flow");
    close(reverse.torque,load.torque,"Disk coefficient specifies the signed shaft torque");
    close(reverse.fluid_power,load.fluid_power,"Disk extracts the same energy under opposite inflow");
    p.disk_cq *= -1;
    close(evaluate(p,0,3,u).torque,-load.torque,"Disk accepts a negative torque coefficient");
    p.disk_ct = p.disk_cq = 0.0;
    auto const no_load = evaluate(p,0,3,u);
    close(no_load.torque,0,"Zero disk torque coefficient");
    close(no_load.fluid_power,0,"Inactive disk does no work");
    close(no_load.rotor_force[0],0,"Zero disk thrust coefficient");
}

void check_disk_curve()
{
    Parameters p;
    p.model = Model::Disk;
    p.hub_radius = 1;
    p.radius = 2;
    p.radial = 2;
    p.azimuthal = 4;
    p.disk_ct = 0.75;
    p.disk_cq = 0.125;

    auto const x = points(p,0);
    std::vector<Vec> u;
    for (std::size_t j = 0; j < x.size(); ++j) {
        u.push_back({j%2 == 0 ? 3.0 : 5.0,0,0});
    }
    auto const constant = evaluate(p,0,2,u);

    p.disk_curve = {{-2,0.25,-0.125},{0,0.5,0},{2,1,0.25}};
    auto const positive = evaluate(p,0,2,u);
    auto const stationary = evaluate(p,0,0,u);
    auto const negative = evaluate(p,0,-2,u);

    // A = 3*pi and disk mean velocity = 4. Omega = +/-2 gives TSR = +/-1.
    close(positive.rotor_force[0],18*pi,"Positive TSR interpolates disk thrust");
    close(positive.torque,6*pi,"Positive TSR interpolates disk torque");
    close(positive.fluid_power,-72*pi,"Disk curve load gives discrete fluid work");
    check_reaction(p,x,positive);
    check(positive.fluid_forces == constant.fluid_forces && positive.torque == constant.torque,
          "The curve reproduces the constant model at matching coefficients");

    close(stationary.rotor_force[0],12*pi,"Stationary disk uses its TSR zero thrust");
    close(stationary.torque,0,"Stationary disk uses its TSR zero torque");
    close(negative.rotor_force[0],9*pi,"Negative TSR interpolates disk thrust");
    close(negative.torque,-3*pi,"Negative TSR interpolates disk torque");
    check_reaction(p,x,negative);

    double const limit = std::numeric_limits<double>::max();
    auto const upper = evaluate(p,0,limit,u);
    auto const lower = evaluate(p,0,-limit,u);
    close(upper.rotor_force[0],24*pi,"High TSR uses the upper endpoint thrust");
    close(upper.torque,12*pi,"High TSR uses the upper endpoint torque");
    close(lower.rotor_force[0],6*pi,"Low TSR uses the lower endpoint thrust");
    close(lower.torque,-6*pi,"Low TSR uses the lower endpoint torque");

    // Tip speed would overflow in double, but the TSR lies inside this table at limit/2.
    p.disk_curve = {{-limit,0.125,-0.125},{limit,0.625,0.125}};
    auto const wide = evaluate(p,0,limit,u);
    close(wide.rotor_force[0],12*pi,"Finite TSR interpolates across a wide coefficient table");
    close(wide.torque,3*pi,"Wide coefficient table gives the interpolated torque");

    p.disk_curve = {{-2,0.25,-0.125},{0,0.5,0},{2,1,0.25}};
    for (auto& v : u) v[0] *= -1;
    auto const reverse = evaluate(p,0,2,u);
    close(reverse.rotor_force[0],-18*pi,"Reverse inflow changes thrust direction");
    close(reverse.torque,6*pi,"Reverse inflow uses the absolute disk velocity in the TSR");

    for (auto& v : u) v[0] = 1;
    close(evaluate(p,0,limit,u).torque,0.75*pi,"Extreme TSR outside the finite range clamps to an endpoint");

    for (std::size_t j = 0; j < x.size(); ++j) u[j] = {j%2 == 0 ? -4.0 : 4.0,2,-3};
    auto const zero = evaluate(p,0,limit,u);
    check(zero.fluid_forces == std::vector<Vec>(x.size()) && zero.rotor_force == Vec{} &&
          zero.torque == 0 && zero.fluid_power == 0,"Zero disk mean gives exactly zero load");
}

Parameters blade()
{
    Parameters p;
    p.hub_radius = 1;
    p.radius = 3;
    p.chord = 0.5;
    p.pitch_deg = 30;
    p.blades = 1;
    p.radial = 1;
    p.polar = {{-180,1,0.2},{180,1,0.2}};
    return p;
}

void check_blade_load(Loading const& load)
{
    // Ux = 3 and omega*r - Ut = 4 give speed 5. The strip area is 1,
    // with lift 12.5 and drag 2.5. The velocity triangle is 3-4-5.
    close(load.rotor_force[0],11.5,"Blade thrust from lift and drag");
    close(load.rotor_force[1],0,"Blade strip has no radial load");
    close(load.rotor_force[2],5.5,"Blade tangential load from lift and drag");
    close(load.torque,11,"Blade shaft torque");
    close(load.fluid_power,-40,"Blade work against the sampled fluid");
}

void check_line_and_surface()
{
    auto p = blade();
    p.center = {1,2,3};
    auto x = points(p,0);
    check(x.size() == 1 && x[0] == Vec{1,4,3},"Blade line lies on the radial midpoint");
    auto const line = evaluate(p,0,2.5,{{3,4,1}});
    check_blade_load(line);
    check_reaction(p,x,line);
    close(2.5*line.torque,27.5,"Blade shaft power");

    auto const rotated = evaluate(p,pi/2,2.5,{{3,-1,4}});
    close(rotated.rotor_force[0],line.rotor_force[0],"Phase preserves thrust for the rotated inflow");
    close(rotated.rotor_force[1],-line.rotor_force[2],"Phase rotates the tangential direction");
    close(rotated.rotor_force[2],0,"Rotated tangential direction");
    check_reaction(p,points(p,pi/2),rotated);

    p.model = Model::Surface;
    p.chordwise = 3;
    x = points(p,0);
    check(x.size() == 3,"Surface has three samples across the chord");
    for (int j = 0; j < 3; ++j) {
        double const offset = (j-1)/6.0;
        close(x[j][0],p.center[0]-offset*0.5,"Pitched surface samples have axial offsets");
        close(x[j][1],p.center[1]+2,"Chord samples share a radial station");
        close(x[j][2],p.center[2]+offset*std::sqrt(3.)/2,"Surface samples span the tangential chord");
    }
    auto const surface = evaluate(p,0,2.5,{{1,20,-1},{2,-20,1},{6,0,3}});
    check_blade_load(surface);
    check_reaction(p,x,surface);
    for (auto const& f : surface.fluid_forces) {
        for (int d = 0; d < 3; ++d) close(f[d],line.fluid_forces[0][d]/3,"Equal-weight chord load");
    }

    auto const corotating = evaluate(p,0,1.5,{{0,0,3},{0,4,3},{0,-4,3}});
    check(corotating.rotor_force == Vec{} && corotating.torque == 0 && corotating.fluid_power == 0,
          "A spanwise flow has zero strip load when the flow co-rotates");
    p.chordwise = 1;
    check_blade_load(evaluate(p,0,2.5,{{3,4,1}}));
}

void check_polar_and_section()
{
    auto p = blade();
    p.pitch_deg = 15;
    p.sections = {{1,0.25,20},{3,0.75,40}};
    p.polar = {{-180,-1,0.5},{-10,0.2,0.1},{10,0.6,0.3},{180,1,0.5}};
    auto const interpolated = evaluate(p,0,0.5,{{1,0,0}});
    // Interpolated chord 0.5 and twist 30 give beta = phi = 45 degrees.
    // The interior polar segment then gives CL = 0.4, CD = 0.2.
    close(interpolated.rotor_force[0],0.3*std::sqrt(2.),"Twist, chord and polar interpolation in thrust");
    close(interpolated.torque,0.2*std::sqrt(2.),"Twist, chord and polar interpolation in torque");

    p.sections.clear();
    p.polar.clear();
    p.pitch_deg = 0;
    auto const synthetic = evaluate(p,0,0.5,{{1,0,0}});
    close(synthetic.rotor_force[0],0.5*std::sqrt(2.)*(pi+0.76),"Synthetic 45 degree polar thrust");
    close(synthetic.torque,std::sqrt(2.)*(pi-0.76),"Synthetic 45 degree polar torque");

    p.polar = {{-180,0,0.25},{180,0,0.25}};
    auto const reverse = evaluate(p,0,0,{{-2,0,0}});
    close(reverse.rotor_force[0],-0.5,"Blade drag opposes reverse axial flow");
    close(reverse.fluid_power,-1,"Reverse-flow blade drag extracts fluid energy");
    close(reverse.torque,0,"Axial blade drag has zero shaft torque");
}

void check_validation()
{
    double const nan = std::numeric_limits<double>::quiet_NaN();
    reject([&] { auto p = blade(); p.center[0] = nan; validate(p); });
    reject([] { auto p = blade(); p.hub_radius = p.radius; validate(p); });
    reject([] { auto p = blade(); p.radial = 0; validate(p); });
    reject([] { auto p = blade(); p.radial = std::numeric_limits<int>::max(); validate(p); });
    reject([] { auto p = blade(); p.chord = 0; validate(p); });
    reject([] { auto p = blade(); p.sections = {{1,0.5,0},{2,0.5,0}}; validate(p); });
    reject([] { auto p = blade(); p.sections = {{1,0.5,0},{1,0.5,0},{3,0.5,0}}; validate(p); });
    reject([] { auto p = blade(); p.polar = {{-90,0,0},{180,0,0}}; validate(p); });
    reject([] { auto p = blade(); p.polar[0].cd = -0.5; validate(p); });
    reject([] { auto p = blade(); p.model = Model::Surface; p.chordwise = 0; validate(p); });
    reject([] { auto p = blade(); p.model = Model::Disk; p.azimuthal = 0; validate(p); });
    reject([] { auto p = blade(); p.model = Model::Disk; p.disk_ct = -0.5; validate(p); });
    Parameters disk;
    disk.model = Model::Disk;
    disk.disk_curve = {{-1,0.4,-0.1},{1,0.4,0.1}};
    reject([&] { auto p = disk; p.model = Model::Line; validate(p); });
    reject([&] { auto p = disk; p.model = Model::Surface; validate(p); });
    reject([&] { auto p = disk; p.disk_curve.pop_back(); validate(p); });
    reject([&] { auto p = disk; p.disk_curve[0].tsr = 1; validate(p); });
    reject([&] { auto p = disk; p.disk_curve[0].tsr = 2; validate(p); });
    reject([&] { auto p = disk; p.disk_curve[0].tsr = nan; validate(p); });
    reject([&] { auto p = disk; p.disk_curve[0].ct = -1; validate(p); });
    reject([&] { auto p = disk; p.disk_curve[0].ct = nan; validate(p); });
    reject([&] { auto p = disk; p.disk_curve[0].cq = nan; validate(p); });
    reject([&] { points(blade(),nan); });
    reject([] { evaluate(blade(),0,0,{}); });
    reject([&] { evaluate(blade(),0,nan,{{0,0,0}}); });
    reject([&] { evaluate(blade(),0,0,{{0,0,nan}}); });
}

} // namespace

int main()
{
    try {
        check_disk();
        check_disk_curve();
        check_line_and_surface();
        check_polar_and_section();
        check_validation();
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
