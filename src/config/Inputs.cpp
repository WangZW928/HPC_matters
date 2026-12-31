#include "config/Inputs.H"

#include <AMReX_ParmParse.H>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace avwis {
namespace {

template <typename T, std::size_t N>
void read(const amrex::ParmParse& pp, const char* key, std::array<T, N>& values,
          bool required = false)
{
    if (!required && !pp.contains(key)) {
        return;
    }
    std::vector<std::string> words;
    if (!pp.queryarr(key, words) || words.size() != N) {
        throw std::invalid_argument(std::string("avwis.") + key + " requires " + std::to_string(N)
                                    + " value(s)");
    }
    for (std::size_t d = 0; d < N; ++d) {
        const auto& word = words[d];
        if constexpr (std::is_same_v<T, std::string>) {
            values[d] = word;
        } else {
            const auto end = word.data() + word.size();
            const auto first = word.data() + (!word.empty() && word[0] == '+');
            if (first != word.data() && first != end && *first == '-') {
                throw std::invalid_argument(std::string("invalid number for avwis.") + key);
            }
            const auto result = std::from_chars(first, end, values[d]);
            if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(values[d])) {
                throw std::invalid_argument(std::string("invalid number for avwis.") + key);
            }
        }
    }
}

template <typename T>
void scalar(const amrex::ParmParse& pp, const char* key, T& value, bool required = false)
{
    std::array<T, 1> a{value};
    read(pp, key, a, required);
    value = a[0];
}

void read_boundary(const amrex::ParmParse& pp, Inputs& in)
{
    int balanced_outlets = 0;
    int free_outlets = 0;
    const char* names[]{"xlo", "xhi", "ylo", "yhi", "zlo", "zhi"};
    for (int side_index = 0; side_index < 6; ++side_index) {
        const std::string key = std::string("bc.") + names[side_index];
        if (in.periodic[side_index / 2]) {
            if (pp.contains(key.c_str())) {
                throw std::invalid_argument("avwis." + key + " conflicts with periodic axis");
            }
            continue;
        }
        std::string type = "extrapolate";
        scalar(pp, key.c_str(), type);
        auto& side = in.boundary[side_index];
        if (type == "wall" || type == "inlet") {
            side.kind = type == "wall" ? BoundaryKind::wall : BoundaryKind::inlet;
            read(pp, (key + ".velocity").c_str(), side.value.velocity, type == "inlet");
        } else if (type == "slip") {
            side.kind = BoundaryKind::slip;
        } else if (type == "balance") {
            side.kind = BoundaryKind::balance;
            ++balanced_outlets;
            if (in.cells[side_index / 2] < 2) {
                throw std::invalid_argument("avwis." + key + " balance requires an interior face");
            }
        } else if (type == "pressure") {
            side.kind = BoundaryKind::pressure;
            scalar(pp, (key + ".pressure").c_str(), side.value.pressure, true);
            ++free_outlets;
        } else if (type == "extrapolate") {
            ++free_outlets;
        } else {
            throw std::invalid_argument("unknown avwis." + key + " type: " + type);
        }
    }
    if (balanced_outlets > 1 || (balanced_outlets && free_outlets)) {
        throw std::invalid_argument(
            "balance requires one outlet and prescribed flux on all other physical sides");
    }
}

void read_run(const amrex::ParmParse& pp, Inputs& in)
{
    auto& run = in.run;
    scalar(pp, "run.dt", run.dt, true);
    scalar(pp, "run.steps", run.steps, true);
    scalar(pp, "run.nu", run.viscosity, true);
    read(pp, "run.force", run.force);
    read(pp, "run.rate", run.rate);
    scalar(pp, "run.max_iter", run.max_iter);
    scalar(pp, "run.rtol", run.rtol);
    scalar(pp, "run.div_tol", run.div_tol);
    scalar(pp, "run.snapshot", run.snapshot);
    scalar(pp, "run.checkpoint", run.checkpoint);
    scalar(pp, "run.restart", run.restart);
    scalar(pp, "run.interval", run.interval);
    scalar(pp, "run.log_interval", run.log_interval);
    if (run.log_interval < 1) {
        throw std::invalid_argument("run.log_interval must be positive");
    }
    if (!(run.dt > 0 && run.steps > 0 && std::isfinite(run.dt * run.steps)) || run.viscosity < 0
        || run.max_iter < 1 || !(run.rtol > 0 && run.rtol < 1) || run.div_tol <= 0) {
        throw std::invalid_argument("invalid run.dt, steps, nu, max_iter, rtol or div_tol");
    }
    if (pp.contains("run.stop_time")) {
        double stop_time = 0;
        scalar(pp, "run.stop_time", stop_time);
        const double count = stop_time / run.dt;
        const double nearest = std::round(count);
        if (!(nearest >= 1 && nearest <= std::numeric_limits<int>::max()
              && std::abs(count - nearest)
                     <= 8.0 * std::numeric_limits<double>::epsilon() * nearest)) {
            throw std::invalid_argument("run.stop_time must lie on a positive fixed step");
        }
        run.steps = std::min(run.steps, static_cast<int>(nearest));
    }
    if (run.interval < 0 || (run.interval && run.checkpoint.empty() && run.snapshot.empty())
        || (!run.snapshot.empty() && run.snapshot == run.checkpoint)) {
        throw std::invalid_argument("invalid output interval or duplicate prefix");
    }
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
    std::string source = "linear";
    scalar(pp, "run.source", source);
    if (source != "linear" && source != "user") {
        throw std::invalid_argument("unknown run.source");
    }
    run.user_source = source == "user";
    std::string mode = "uniform";
    scalar(pp, "run.initial", mode);
    if (mode == "poiseuille" && !in.periodic[1]) {
        run.initial = Initial::poiseuille;
        scalar(pp, "run.bulk", run.bulk, true);
    } else if (mode == "shear" && in.periodic[1]) {
        run.initial = Initial::shear;
    } else if (mode == "vortex" && in.periodic[1] && in.cells[0] == in.cells[1]) {
        run.initial = Initial::vortex;
    } else if (mode == "user") {
        run.initial = Initial::user;
    } else if (mode != "uniform") {
        throw std::invalid_argument("unsupported run.initial or periodicity");
    }
    if ((run.initial != Initial::uniform && in.velocity != Point{})
        || (!in.periodic[1] && in.velocity[1] != 0)) {
        throw std::invalid_argument("incompatible initial velocity");
    }
    if (!in.periodic[2]) {
        if (run.bulk <= 0.0) {
            throw std::invalid_argument("parabolic inlet requires positive bulk velocity");
        }
        std::string inlet;
        scalar(pp, "run.inlet", inlet, true);
        for (int side : {4, 5}) {
            auto& bc = in.boundary[side];
            if (inlet != "parabolic" || run.initial != Initial::poiseuille
                || bc.kind != BoundaryKind::inlet || bc.value.velocity != Point{0, 0, run.bulk}) {
                throw std::invalid_argument(
                    "run requires paired parabolic z sections with run.bulk");
            }
            bc.parabolic = true;
        }
    }
}

void validate(const Inputs& in, bool refine)
{
    const int side = in.max_grid_size;
    if (side < 2 || side % 2 != 0) {
        throw std::invalid_argument("avwis.max_grid_size must be even and at least 2");
    }
    // Divide remaining budgets before multiplying counts. Fine boxes align with coarse cells.
    int cells_left = 1 << 24;
    int boxes_left = 1 << 16;
    for (int d = 0; d < 3; ++d) {
        const int n = in.cells[d];
        if (n < 1 || n > cells_left) {
            throw std::invalid_argument(
                "avwis.n_cell must be positive with at most 2^24 cells in --check");
        }
        cells_left /= n;
        const int boxes = 1 + (n - 1) / side;
        if (boxes > boxes_left) {
            throw std::invalid_argument(
                "avwis.max_grid_size would create more than 2^16 boxes in --check");
        }
        boxes_left /= boxes;
        if (in.periodic[d] != 0 && in.periodic[d] != 1) {
            throw std::invalid_argument("avwis.periodic entries must be 0 or 1");
        }
        if (!(in.length[d] > 0.0) || std::abs(in.stretch[d]) >= 1.0) {
            throw std::invalid_argument("avwis.length must be positive and abs(avwis.stretch) < 1");
        }
        if (refine
            && (in.refine_lo[d] < 0 || in.refine_hi[d] > n
                || (in.periodic[d] && ((in.refine_lo[d] == 0) != (in.refine_hi[d] == n)))
                || in.refine_lo[d] >= in.refine_hi[d])) {
            throw std::invalid_argument(
                "avwis.refine_lo/hi must enclose a nonempty interior patch or span both periodic ends");
        }
    }
    if (refine) {
        long long cells = 8;
        long long boxes = 1;
        for (int d = 0; d < 3; ++d) {
            int width = in.refine_hi[d] - in.refine_lo[d];
            cells *= width;
            boxes *= 1 + (width - 1) / (side / 2);
        }
        if (cells > (1 << 24) || boxes > (1 << 16)) {
            throw std::invalid_argument("avwis.refine_hi exceeds the level budget");
        }
    }
}

} // namespace

Inputs read_inputs(bool running)
{
    const amrex::ParmParse pp("avwis");
    Inputs in;
    read(pp, "n_cell", in.cells, true);
    read(pp, "periodic", in.periodic, true);
    scalar(pp, "max_grid_size", in.max_grid_size, true);
    read(pp, "velocity", in.velocity);
    scalar(pp, "pressure", in.pressure);

    const bool refine = pp.contains("refine_lo") || pp.contains("refine_hi");
    if (refine) {
        read(pp, "refine_lo", in.refine_lo, true);
        read(pp, "refine_hi", in.refine_hi, true);
    }

    scalar(pp, "grid_format", in.grid_format);
    if (in.grid_format == "analytic") {
        read(pp, "origin", in.origin);
        read(pp, "length", in.length);
        read(pp, "stretch", in.stretch);
        scalar(pp, "shear", in.shear);
    } else if (in.grid_format == "xyz" || in.grid_format == "grid" || in.grid_format == "binary") {
        scalar(pp, "grid_file", in.grid_file, true);
        scalar(pp, "reference_length", in.reference_length);
        if (in.reference_length <= 0.0) {
            throw std::invalid_argument("avwis.reference_length must be positive");
        }
        if (refine && in.grid_format != "xyz") {
            throw std::invalid_argument("avwis.refine_lo/hi requires analytic or xyz coordinates");
        }
    } else {
        throw std::invalid_argument("unknown avwis.grid_format");
    }
    validate(in, refine);
    read_boundary(pp, in);
    if (refine) {
        for (int side = 0; side < 6; ++side) {
            const int d = side / 2;
            const auto kind = in.boundary[side].kind;
            const bool touches = side % 2 ? in.refine_hi[d] == in.cells[d] : in.refine_lo[d] == 0;
            if (touches && !in.periodic[d] && kind != BoundaryKind::wall
                && kind != BoundaryKind::slip) {
                throw std::invalid_argument(
                    "refinement may touch only walls, slip or paired periodic ends");
            }
        }
    }
    if (running || pp.contains("run.dt")) {
        read_run(pp, in);
    }
    // Both entry points own the hierarchy. A namespace alone is no evidence
    // that an option has a consumer in this build.
    for (const auto& entry : amrex::ParmParse::getUnusedInputs()) {
        throw std::invalid_argument("unknown input: " + entry);
    }
    return in;
}

} // namespace avwis
