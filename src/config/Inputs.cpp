#include "config/Inputs.H"

#include <AMReX_ParmParse.H>

#include <charconv>
#include <stdexcept>
#include <string>
#include <vector>

namespace avwis {
namespace {

template <std::size_t N>
std::array<int, N> integers(const amrex::ParmParse& pp, const char* key)
{
    std::vector<std::string> words;
    if (!pp.queryarr(key, words) || words.size() != N) {
        throw std::invalid_argument(std::string("avwis.") + key + " requires "
                                    + std::to_string(N) + " integer(s)");
    }
    std::array<int, N> values{};
    for (std::size_t d = 0; d < N; ++d) {
        const auto& word = words[d];
        const char* end = word.data() + word.size();
        auto result = std::from_chars(word.data(), end, values[d]);
        if (result.ec != std::errc{} || result.ptr != end) {
            throw std::invalid_argument(std::string("invalid integer for avwis.") + key);
        }
    }
    return values;
}

} // namespace

Inputs read_inputs()
{
    const amrex::ParmParse pp("avwis");
    Inputs in{integers<3>(pp, "n_cell"), integers<3>(pp, "periodic"),
              integers<1>(pp, "max_grid_size")[0]};
    const auto unused = amrex::ParmParse::getUnusedInputs();
    if (!unused.empty()) {
        throw std::invalid_argument("unknown input: " + unused.front());
    }

    // Bound the allocation made by --check, before constructing AMReX metadata.
    const int side = in.max_grid_size;
    if (side < 2 || side % 2 != 0) {
        throw std::invalid_argument("avwis.max_grid_size must be even and at least 2");
    }
    int cells_left = 1 << 24;
    int boxes_left = 1 << 16;
    for (int d = 0; d < 3; ++d) {
        const int n = in.cells[d];
        if (n < 1 || n > cells_left) {
            throw std::invalid_argument("avwis.n_cell must be positive with at most 2^24 cells in --check");
        }
        cells_left /= n;
        const int boxes = 1 + (n - 1) / side;
        if (boxes > boxes_left) {
            throw std::invalid_argument("avwis.max_grid_size would create more than 2^16 boxes in --check");
        }
        boxes_left /= boxes;
        if (in.periodic[d] != 0 && in.periodic[d] != 1) {
            throw std::invalid_argument("avwis.periodic entries must be 0 or 1");
        }
    }
    return in;
}

} // namespace avwis
