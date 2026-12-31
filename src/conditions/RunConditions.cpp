#include "conditions/RunConditions.H"
#include <algorithm>
#include <stdexcept>

namespace avwis {

void configure_conditions(Inputs& in, std::string_view mode, std::optional<double> bulk,
                          std::string_view inlet)
{
    auto& run = in.run;
    if (in.refined() || in.grid_format != "analytic" || in.shear != 0.0
        || in.length != Point{1, 1, 1} || in.origin != Point{} || in.pressure != 0
        || !in.periodic[0] || in.stretch[0] || in.stretch[2]
        || (in.periodic[1] && (in.stretch[1] || !in.periodic[2]))
        || *std::min_element(in.cells.begin(), in.cells.end()) < 4) {
        throw std::invalid_argument(
            "run requires one orthogonal unit grid, nx,ny,nz >= 4, zero initial pressure, periodic x");
    }
    if (!in.periodic[1]) {
        for (int side : {2, 3}) {
            const auto& wall = in.boundary[side];
            if (wall.kind != BoundaryKind::wall || wall.value.velocity != Point{}) {
                throw std::invalid_argument("run requires stationary y walls");
            }
        }
    }
    if (mode == "poiseuille" && !in.periodic[1]) {
        run.initial = Initial::poiseuille;
        if (!bulk) {
            throw std::invalid_argument("avwis.run.bulk requires 1 value(s)");
        }
        run.bulk = *bulk;
    } else if (mode == "shear" && in.periodic[1]) {
        run.initial = Initial::shear;
    } else if (mode == "vortex" && in.periodic[1] && in.cells[0] == in.cells[1]) {
        run.initial = Initial::vortex;
    } else if (mode == "user") {
        run.initial = Initial::user;
    } else if (mode != "uniform") {
        throw std::invalid_argument("unsupported run.initial or periodicity");
    }
    if (bulk && run.initial != Initial::poiseuille) {
        throw std::invalid_argument("unexpected avwis.run.bulk");
    }
    if ((run.initial != Initial::uniform && in.velocity != Point{})
        || (!in.periodic[1] && in.velocity[1] != 0)) {
        throw std::invalid_argument("incompatible initial velocity");
    }
    if (!in.periodic[2]) {
        if (run.bulk <= 0.0) {
            throw std::invalid_argument("parabolic inlet requires positive bulk velocity");
        }
        for (int side : {4, 5}) {
            auto& bc = in.boundary[side];
            if (inlet != "parabolic" || run.initial != Initial::poiseuille
                || bc.kind != BoundaryKind::inlet || bc.value.velocity != Point{0, 0, run.bulk}) {
                throw std::invalid_argument(
                    "run requires paired parabolic z sections with run.bulk");
            }
            bc.profile = VelocityProfile::parabolic_y;
        }
    }
}

} // namespace avwis
