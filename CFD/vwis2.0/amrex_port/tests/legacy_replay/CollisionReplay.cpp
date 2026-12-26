// The fixture supplies only PETSc aliases, a logging hook and one test
// mesh vertex per cylinder. Both legacy methods are extracted without edits.
#include "LegacyCollisionCases.H"

#include <cstdarg>
#include <iomanip>
#include <iostream>
#include <string_view>

using PetscInt = int;
using PetscReal = double;
using PetscErrorCode = int;
using PetscBool = int;
using std::sqrt;
constexpr int PETSC_COMM_WORLD = 0;
std::vector<std::pair<int,int>> hits;

void PetscPrintf(int, char const* format, ...)
{
    if (std::string_view(format).find("Collision Detected") == std::string_view::npos) return;
    va_list args;
    va_start(args,format);
    int const first = va_arg(args,int);
    int const second = va_arg(args,int);
    va_end(args);
    hits.emplace_back(first,second);
}

#include "legacy_fsinfo.inc"

struct IBMNodes {
    int n_v = 1, n_elmt = 0;
    double x_bp0[1]{}, y_bp0[1]{}, z_bp0[1]{};
    double x_bp[1]{}, y_bp[1]{}, z_bp[1]{};
    struct Velocity { double x, y, z; } u[1]{};
};

struct FSI {
    int d_NumberOfBodies;
    FSInfo* d_fsi;
    PetscErrorCode CollisionDetectionOfCylinders();
    PetscErrorCode ElementMoveFSITranslation(FSInfo*,IBMNodes*);
};

#include "legacy_collision.inc"

namespace {

using namespace collision_cases;

void same(double actual, double expected)
{
    if (!std::isfinite(actual) || !std::isfinite(expected) || std::abs(actual-expected) > 1.e-14) {
        throw std::runtime_error("difference in native collision or moved vertex");
    }
}

void replay(Case const& sample)
{
    auto const& input = sample.input;
    std::vector<FSInfo> records(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        auto& r = records[i];
        auto const& body = input[i];
        r.x_c = body.center[0];
        r.y_c = body.center[1];
        r.z_c = body.center[2];
        for (int d = 0; d < 3; ++d) {
            r.S_new[2*d] = body.state.displacement[d];
            r.S_new[2*d+1] = body.state.velocity[d];
        }
    }
    FSI solver{static_cast<int>(records.size()),records.data()};
    hits.clear();
    if (solver.CollisionDetectionOfCylinders()) throw std::runtime_error("native collision failed");
    auto const result = replay_legacy_collisions(input);
    if (hits.size() != result.events.size()) throw std::runtime_error("native event count");
    for (std::size_t j = 0; j < hits.size(); ++j) {
        auto const& event = result.events[j];
        if (hits[j].first != static_cast<int>(event.first) ||
            hits[j].second != static_cast<int>(event.second)) {
            throw std::runtime_error("native pair order");
        }
    }
    for (std::size_t i = 0; i < records.size(); ++i) {
        auto& r = records[i];
        auto const& before = input[i];
        auto const& after = result.cylinders[i];
        IBMNodes mesh;
        // A witness vertex located at the initial center tracks the
        // translation applied to every node, independently of center writes.
        mesh.x_bp0[0] = before.center[0];
        mesh.y_bp0[0] = before.center[1];
        mesh.z_bp0[0] = before.center[2];
        if (solver.ElementMoveFSITranslation(&r,&mesh)) throw std::runtime_error("native translation failed");
        Vec const center{r.x_c,r.y_c,r.z_c};
        Vec const vertex{mesh.x_bp[0],mesh.y_bp[0],mesh.z_bp[0]};
        Vec const velocity{mesh.u[0].x,mesh.u[0].y,mesh.u[0].z};
        std::cout << sample.name << ',' << i << ',' << hits.size();
        for (int d = 0; d < 3; ++d) {
            same(center[d],after.center[d]);
            same(r.S_new[2*d],after.state.displacement[d]);
            same(r.S_new[2*d+1],after.state.velocity[d]);
            same(vertex[d],before.center[d]+before.state.displacement[d]);
            same(velocity[d],after.state.velocity[d]);
            std::cout << ',' << center[d] << ',' << after.center[d] << ',' << vertex[d]
                      << ',' << velocity[d] << ',' << after.state.velocity[d]
                      << ',' << before.state.velocity[d];
        }
        std::cout << '\n';
    }
}

} // namespace

int main()
{
    try {
        std::cout << std::setprecision(17) << "case,body,hits";
        for (char axis : std::string_view("xyz")) {
            for (auto key : {"center","port_center","mesh","speed","port_speed","before"}) {
                std::cout << ',' << key << '_' << axis;
            }
        }
        std::cout << '\n';
        for (auto const& sample : samples()) replay(sample);
        return 0;
    } catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
