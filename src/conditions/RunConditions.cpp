#include "conditions/RunConditions.H"
#include <algorithm>
#include <stdexcept>

namespace avwis {

void configure_conditions(Inputs& in, std::string_view mode, std::optional<double> bulk,
                          std::string_view inlet)
{
    auto& run = in.run;
    const bool restart = !run.restart.empty();
    const bool analytic = in.grid_format == "analytic";
    const bool nodes = in.grid_format == "grid" || in.grid_format == "binary";
    if (in.refined() || (!analytic && !nodes && in.grid_format != "xyz") || in.shear != 0.0
        || in.pressure != 0 || *std::min_element(in.cells.begin(), in.cells.end()) < 4) {
        throw std::invalid_argument(
            "run requires one orthogonal grid or node block, nx,ny,nz >= 4, zero initial pressure");
    }
    if (run.integrator == Integrator::imex && !nodes && !in.periodic[2]) {
        throw std::invalid_argument("imex requires periodic directions or no-slip walls");
    }
    if (nodes) {
        if (in.periodic == Index{1, 0, 0} && in.boundary[4].kind == BoundaryKind::inlet) {
            auto& entry = in.boundary[4];
            const auto exit = in.boundary[5].kind;
            const double speed = entry.value.velocity[2];
            const bool parabola = inlet == "parabolic";
            if ((exit != BoundaryKind::balance && exit != BoundaryKind::pressure)
                || in.boundary[2].kind != BoundaryKind::wall
                || in.boundary[3].kind != BoundaryKind::wall || run.integrator == Integrator::imex
                || !(speed > 0) || entry.value.velocity != Point{0, 0, speed}
                || (bulk && *bulk != speed) || (!parabola && !inlet.empty() && inlet != "uniform")
                || (mode != (parabola ? "poiseuille" : "uniform")
                    && !(restart && mode == "uniform"))
                || (!restart && in.velocity != Point{})) {
                throw std::invalid_argument("invalid mapped inlet, outlet or time integrator");
            }
            run.bulk = speed;
            run.initial = parabola ? Initial::poiseuille : Initial::uniform;
            entry.profile = parabola ? VelocityProfile::parabolic_y : VelocityProfile::uniform;
            return;
        }
        if (mode != "uniform" || bulk || !inlet.empty()) {
            throw std::invalid_argument("node grids require uniform initial velocity");
        }
        for (int side = 0; side < 6; ++side) {
            if (!in.periodic[side / 2] && in.boundary[side].kind != BoundaryKind::wall) {
                throw std::invalid_argument(
                    "node grids require periodic directions or no-slip walls");
            }
        }
        // Check tangency against the supplied area vectors after reading the nodes.
        run.initial = Initial::uniform;
        return;
    }
    for (int d = 0; d < 2; ++d) {
        if (in.periodic[d]) {
            continue;
        }
        for (int side : {2 * d, 2 * d + 1}) {
            const auto& wall = in.boundary[side];
            if (wall.kind != BoundaryKind::wall || wall.value.velocity[d] != 0.0) {
                throw std::invalid_argument("run requires tangential wall velocity");
            }
        }
        if (!restart && in.velocity[d] != 0.0) {
            throw std::invalid_argument("incompatible initial velocity");
        }
    }
    const bool periodic_unit = analytic && in.periodic == Index{1, 1, 1} && in.origin == Point{}
                               && in.length == Point{1, 1, 1} && in.stretch == Point{};
    const bool channel = in.periodic[0] && !in.periodic[1];
    if (mode == "poiseuille" && channel) {
        run.initial = Initial::poiseuille;
    } else if (mode == "shear" && periodic_unit) {
        run.initial = Initial::shear;
    } else if (mode == "vortex" && periodic_unit && in.cells[0] == in.cells[1]) {
        run.initial = Initial::vortex;
    } else if (mode == "user") {
        run.initial = Initial::user;
    } else if (mode != "uniform") {
        throw std::invalid_argument("unsupported run.initial or periodicity");
    }
    // The prescribed sections still use bulk after restart. The initial
    // profile and constant velocity do not participate in a restored step.
    if (!in.periodic[2] || (!restart && run.initial == Initial::poiseuille)) {
        if (!bulk) {
            throw std::invalid_argument("avwis.run.bulk requires 1 value(s)");
        }
        run.bulk = *bulk;
    } else if (bulk && !restart) {
        throw std::invalid_argument("unexpected avwis.run.bulk");
    }
    if (!restart && run.initial != Initial::uniform && in.velocity != Point{}) {
        throw std::invalid_argument("incompatible initial velocity");
    }
    if (!in.periodic[2]) {
        if (run.bulk <= 0.0) {
            throw std::invalid_argument("parabolic inlet requires positive bulk velocity");
        }
        for (int side : {4, 5}) {
            auto& bc = in.boundary[side];
            if (!channel || inlet != "parabolic" || (!restart && run.initial != Initial::poiseuille)
                || bc.kind != BoundaryKind::inlet || bc.value.velocity != Point{0, 0, run.bulk}) {
                throw std::invalid_argument(
                    "run requires paired parabolic z sections with run.bulk");
            }
            bc.profile = VelocityProfile::parabolic_y;
        }
    }
}

} // namespace avwis
