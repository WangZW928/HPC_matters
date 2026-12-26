#include "LegacyCollisionCases.H"

#include <iostream>
#include <string>

namespace {

using namespace collision_cases;

void check(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

void expect(Vec const& actual, Vec const& wanted)
{
    for (int d = 0; d < 3; ++d) {
        check(std::abs(actual[d]-wanted[d]) < 1.e-13,"wrong cylinder center or velocity");
    }
}

void reject(std::vector<LegacyCylinder> const& input)
{
    try {
        replay_legacy_collisions(input);
    } catch (std::invalid_argument const&) {
        return;
    }
    throw std::runtime_error("accepted invalid cylinder configuration");
}

void run()
{
    for (auto const& sample : samples()) {
        auto const result = replay_legacy_collisions(sample.input);
        std::string const name = sample.name;
        bool const unchanged = name == "single" || name == "apart" || name == "touching" ||
                               name == "outside_ulp" || name == "miss_yz" || name == "stale_far";
        auto const& bodies = result.cylinders;
        check(bodies.size() == sample.input.size(),"lost a cylinder");
        check(result.events.size() == (unchanged ? 0u : name == "two_contacts" ? 2u : 1u),
              "wrong collision count");
        for (std::size_t i = 0; i < bodies.size(); ++i) {
            auto const& before = sample.input[i];
            auto const& after = bodies[i];
            check(after.state.displacement == before.state.displacement &&
                  after.state.angle == before.state.angle && after.state.omega == before.state.omega,
                  "collision modified displacement or angular state");
            if (unchanged) {
                check(after.state.velocity == before.state.velocity && after.center == before.center,
                      "changed a separated pair");
            }
        }
        if (unchanged) continue;
        auto const& event = result.events.at(0);
        check(event.first == 0 && event.second == 1 && event.distance < 1,
              "order or threshold changed");
        check(event.axial_offset == (name == "axial_offset"),"axial offset flag");
        check(event.axial_velocity_lost == (name == "axial_speed"),"axial velocity flag");
        check(event.second_center_before == sample.input[1].center &&
              event.second_center_after == bodies[1].center,"second center diagnostic");
        if (name == "approaching" || name == "axial_speed") {
            check(event.normal_speed == -3,"approach sign");
            expect(bodies[1].center,{0,-1,0});
            expect(bodies[0].state.velocity,{0,-1,3});
            expect(bodies[1].state.velocity,{0,2,4});
        } else if (name == "separating") {
            check(event.normal_speed == 3,"separation sign");
            expect(bodies[0].state.velocity,{0,1,3});
            expect(bodies[1].state.velocity,{0,-2,4});
        } else if (name == "tangent") {
            check(event.normal_speed == 0,"grazing sign");
            expect(bodies[1].center,{0,-1,0});
            expect(bodies[1].state.velocity,{0,0,4});
        } else if (name == "oblique") {
            expect(event.direction,{0,-.6,-.8});
            expect(bodies[0].state.velocity,{0,1.4,2.2});
            expect(bodies[1].state.velocity,{0,-.4,4.8});
        } else if (name == "axial_offset") {
            expect(bodies[1].center,{0,-.8,0});
            expect(bodies[0].state.velocity,{0,-.64,1.92});
            expect(bodies[1].state.velocity,{0,1.28,2.56});
        } else if (name == "ordered") {
            expect(bodies[1].center,{0,-1,0});
        } else if (name == "reversed") {
            expect(bodies[1].center,{0,2.25,0});
        } else if (name == "two_contacts") {
            check(result.events[1].first == 0 && result.events[1].second == 2,"second pair order");
            expect(bodies[2].state.velocity,{0,-1,0});
        }
    }

    auto a = body({0,0,0},{});
    reject({a,a});
    reject({a,body({.5,0,0},{})});
    // The first collision creates a coincident second/third pair.
    reject({a,body({0,.5,0},{}),body({0,-1,0},{})});
    reject({a,body({0,1.e-250,0},{})});
    reject({a,body({0,1.e250,0},{})});
    double const huge = std::numeric_limits<double>::max();
    reject({body({0,0,0},{0,huge,0}),body({0,.5,0},{0,-huge,0})});
    a.state.velocity[1] = std::numeric_limits<double>::quiet_NaN();
    reject({a});
    a.state.velocity[1] = 0;
    a.center[2] = std::numeric_limits<double>::infinity();
    reject({a});
}

} // namespace

int main()
{
    try {
        run();
        std::cout << "Legacy cylinder collision diagnostics passed\n";
        return 0;
    } catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
