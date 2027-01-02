#include "mesh/Metrics.H"
#include "execution/Collective.H"

#include <AMReX_Utility.H>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace avwis {
namespace {

using Values = amrex::Vector<double>;

// Width of the bin for a stored FP64 value, using the wider side at powers of two.
double spacing(double value)
{
    const double x = std::abs(value);
    const double up = std::nextafter(x, std::numeric_limits<double>::infinity());
    return std::isfinite(up) ? up - x : x - std::nextafter(x, 0.0);
}

// grid.dat is component-major with i varying fastest. Opposite periodic
// planes may be translated, but may not be rotated or differently shaped.
void verify_seams(const Inputs& in, const Values& xyz, std::size_t count)
{
    if (in.periodic == Index{}) {
        return;
    }
    const int nx = in.cells[0] + 1;
    const int ny = in.cells[1] + 1;
    const int stride[] = {1, nx, nx * ny};
    // Roundoff in a periodic mapping (e.g. sin(2*pi)) is tied to its
    // coordinate scale even where both seam values are nominally zero.
    double tolerance[3]{};
    double factor[3]{};
    for (int c = 0; c < 3; ++c) {
        const auto* x = xyz.data() + c * count;
        const auto range = std::minmax_element(x, x + count);
        // A power-of-two rescaling leaves room for the difference of two
        // shifts even if the original endpoints approach opposite FP64 limits.
        const double largest = std::max(std::abs(*range.first), std::abs(*range.second));
        factor[c] = largest > std::numeric_limits<double>::max() / 8.0 ? 0.125 : 1.0;
        const double span = factor[c] * (*range.second) - factor[c] * (*range.first);
        tolerance[c] = 64.0 * std::numeric_limits<double>::epsilon() * span;
    }
    for (int d = 0; d < 3; ++d) {
        if (!in.periodic[d]) {
            continue;
        }
        const int offset = in.cells[d] * stride[d];
        for (int c = 0; c < 3; ++c) {
            const auto* x = xyz.data() + c * count;
            // Intersect the displacement intervals of all pairs. Subtract a
            // common shift first to resolve small differences on large grids.
            const double shift = factor[c] * x[offset] - factor[c] * x[0];
            double lo = -std::numeric_limits<double>::infinity();
            double hi = -lo;
            for (std::size_t p = 0; p < count; ++p) {
                if (p / stride[d] % (in.cells[d] + 1) != 0) {
                    continue;
                }
                const double a = factor[c] * x[p];
                const double b = factor[c] * x[p + offset];
                const double delta = b - a;
                const double residual = delta - shift;
                const double radius = 0.5 * (spacing(a) + spacing(b) + tolerance[c]);
                lo = std::max(lo, residual - radius);
                hi = std::min(hi, residual + radius);
                if (!std::isfinite(residual) || lo > hi) {
                    throw std::invalid_argument("grid.dat: periodic translation mismatch on axis "
                                                + std::to_string(d));
                }
            }
        }
    }
}

template <class T> T number(std::ifstream& file, bool binary)
{
    T value{};
    if (binary) {
        file.read(reinterpret_cast<char*>(&value), sizeof(T));
    } else {
        file >> value;
    }
    if (!file) {
        throw std::invalid_argument("truncated or malformed grid file");
    }
    return value;
}

void read_legacy(const Inputs& in, Values& values)
{
    const bool binary = in.grid_format == "binary";
    const bool axes = in.grid_format == "xyz";
    std::ifstream file(in.grid_file, std::ios::binary);
    if (!file) {
        throw std::invalid_argument("cannot open avwis.grid_file");
    }
    if (!axes && number<std::int32_t>(file, binary) != 1) {
        throw std::invalid_argument("grid.dat requires one block");
    }
    std::size_t count = 1;
    for (int n : in.cells) {
        if (number<std::int32_t>(file, binary) != n + 1) {
            throw std::invalid_argument("grid node counts must equal avwis.n_cell + 1");
        }
        count *= n + 1;
    }
    auto coordinate = [&]() {
        const double x = number<double>(file, binary);
        if (!std::isfinite(x)) {
            throw std::invalid_argument("nonfinite grid coordinate");
        }
        return x;
    };
    if (axes) {
        for (int d = 0; d < 3; ++d) {
            for (int i = 0; i <= in.cells[d]; ++i) {
                for (int c = 0; c < 3; ++c) {
                    const double value = coordinate();
                    if (c == d) {
                        values.push_back(value);
                    }
                }
            }
        }
    } else {
        if (count > (1u << 21)) {
            throw std::invalid_argument("grid.dat staging limit is 2^21 nodes");
        }
        values.resize(3 * count);
        for (auto& x : values) {
            x = coordinate();
        }
        // Scaling can round a mismatch down to the width of the endpoint
        // intervals. Test the actual file coordinates before changing units.
        verify_seams(in, values, count);
    }
    if (in.reference_length != 1.0) {
        for (auto& x : values) {
            x /= in.reference_length;
            if (!std::isfinite(x)) {
                throw std::invalid_argument("nonfinite scaled grid coordinate");
            }
        }
    }
    if (!binary) {
        file >> std::ws;
    }
    if (file.peek() != std::char_traits<char>::eof()) {
        throw std::invalid_argument("trailing grid data");
    }
}

} // namespace

Values read_coordinates(const Inputs& in)
{
    if (in.grid_format == "analytic") {
        return {};
    }
    Values data;
    std::string error;
    if (amrex::ParallelDescriptor::IOProcessor()) {
        try {
            read_legacy(in, data);
        } catch (const std::invalid_argument& e) {
            error = e.what();
        }
    }
    amrex::BroadcastString(error, amrex::ParallelDescriptor::MyProc(),
                           amrex::ParallelDescriptor::IOProcessorNumber(),
                           amrex::ParallelDescriptor::Communicator());
    if (!error.empty()) {
        throw CollectiveError(error);
    }
    if (in.grid_format == "xyz") {
        amrex::BroadcastArray(data, amrex::ParallelDescriptor::MyProc(),
                              amrex::ParallelDescriptor::IOProcessorNumber(),
                              amrex::ParallelDescriptor::Communicator());
    }
    return data;
}

namespace {

void section(const Inputs& in, const Values& data, Values& x, Values& y, Values& heights)
{
    const int nx = in.cells[0];
    const int ny = in.cells[1];
    const int nz = in.cells[2];
    x.resize(nx + 1);
    y.resize(ny + 1);
    heights.resize(2 * nx * (nz + 1));
    int bad = 0;
    namespace pd = amrex::ParallelDescriptor;
    if (pd::IOProcessor()) {
        const auto node = [&](int i, int j, int k, int d) {
            return data[i + (nx + 1) * (j + (ny + 1) * (k + (nz + 1) * d))];
        };
        for (int i = 0; i <= nx; ++i) {
            x[i] = node(i, 0, 0, 0);
            bad |= i && x[i] <= x[i - 1];
        }
        for (int j = 0; j <= ny; ++j) {
            y[j] = node(0, j, 0, 1);
            bad |= j && y[j] <= y[j - 1];
            for (int i = 0; i <= nx; ++i) {
                bad |= node(i, j, 0, 0) != x[i] || node(i, j, 0, 1) != y[j]
                       || node(i, j, 0, 2) != node(0, 0, 0, 2)
                       || node(i, j, nz, 2) != node(0, 0, nz, 2);
            }
        }
        for (int k = 0; k <= nz; ++k) {
            for (int i = 0; i < nx; ++i) {
                const int r = 2 * (i + nx * k);
                const auto edge = [&](int j) {
                    return 0.5 * node(i, j, k, 1) + 0.5 * node(i + 1, j, k, 1);
                };
                heights[r] = edge(0);
                heights[r + 1] = edge(ny);
                for (int j = 0; j < ny; ++j) {
                    bad |= !(edge(j + 1) > edge(j));
                }
            }
        }
    }
    pd::Bcast(&bad, 1, pd::IOProcessorNumber());
    if (bad) {
        throw CollectiveError(
            "mapped channel requires a rectangular z inlet, planar z outlet and ordered y edges");
    }
    pd::Bcast(x.data(), nx + 1, pd::IOProcessorNumber());
    pd::Bcast(y.data(), ny + 1, pd::IOProcessorNumber());
    pd::Bcast(heights.data(), static_cast<int>(heights.size()), pd::IOProcessorNumber());
}

void distribute(const Values& values, const amrex::Box& domain, amrex::MultiFab& nodes)
{
    amrex::BoxArray full(amrex::surroundingNodes(domain));
    amrex::DistributionMapping root(
        amrex::Vector<int>{amrex::ParallelDescriptor::IOProcessorNumber()});
    amrex::MultiFab staging(full, root, 3, 0);
    if (amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Gpu::copy(
            amrex::Gpu::hostToDevice, values.begin(), values.end(), staging[0].dataPtr());
    }
    nodes.ParallelCopy(staging, 0, 0, 3);
    // A physical endpoint and its periodic image have different coordinates.
    nodes.OverrideSync(amrex::Periodicity::NonPeriodic());
}

} // namespace

Metrics::Metrics(const Inputs& in, const Values& values, int level, const amrex::BoxArray& boxes,
                 const amrex::DistributionMapping& owners, const amrex::Geometry& geom,
                 const amrex::Box& covered)
    : shear_(in.shear), affine_(in.grid_format == "analytic" && in.stretch == Point{})
{
    if (in.grid_format == "grid" || in.grid_format == "binary") {
        const bool declared = in.boundary[4].kind == BoundaryKind::inlet;
        const bool inlet = in.run.steps > 0 && declared;
        check_only_inlet_ = declared && !inlet;
        int count = inlet;
        amrex::ParallelDescriptor::ReduceIntSum(count);
        if (count && count != amrex::ParallelDescriptor::NProcs()) {
            throw CollectiveError("inconsistent mapped inlet configuration");
        }
        if (inlet) {
            section(in, values, host_axes_[0], host_axes_[1], host_axes_[2]);
            for (int d : {0, 1, 2}) {
                const auto& axis = host_axes_[d];
                axes_[d].resize(axis.size());
                amrex::Gpu::copy(
                    amrex::Gpu::hostToDevice, axis.begin(), axis.end(), axes_[d].begin());
            }
        }
        nodes_.define(amrex::convert(boxes, amrex::IntVect::TheNodeVector()), owners, 3, 0);
        distribute(values, geom.Domain(), nodes_);
        // Mapped fluxes use the volume on both sides of each interior face.
        cells_.define(boxes, owners, 4, 1);
    } else {
        const bool imported = in.grid_format == "xyz";
        int start = 0;
        std::string axis_error;
        constexpr double tau = 6.28318530717958647693;
        for (int d = 0; d < 3; ++d) {
            const int n = geom.Domain().length(d);
            auto& axis = host_axes_[d];
            axis.resize(n + 1);
            for (int i = 0; i <= n; ++i) {
                if (imported) {
                    const int p = start + (i >> level);
                    axis[i] = level && i % 2 ? 0.5 * (values[p] + values[p + 1]) : values[p];
                } else {
                    const double t = static_cast<double>(i) / n;
                    const double s = i == n ? 1.0 : t + in.stretch[d] * std::sin(tau * t) / tau;
                    axis[i] = in.origin[d] + in.length[d] * s;
                }
                if (!std::isfinite(axis[i]) || (i && axis[i] <= axis[i - 1])) {
                    axis_error = "non-increasing or nonfinite axis " + std::to_string(d)
                                 + " at node " + std::to_string(i);
                    break;
                }
            }
            if (!axis_error.empty()) {
                break;
            }
            start += in.cells[d] + 1;
            axes_[d].resize(n + 1);
            amrex::Gpu::copy(amrex::Gpu::hostToDevice, axis.begin(), axis.end(), axes_[d].begin());
        }
        reject_if_any(std::move(axis_error));
    }
    initialize(boxes, owners, geom, covered, level);
}

MetricView Metrics::view(const amrex::MFIter& it) const
{
    MetricView v;
    if (nodes_.isDefined()) {
        v.nodes = nodes_.const_array(it);
        if (has_inlet()) {
            v.heights = axes_[2].data();
            for (int d : {0, 1}) {
                v.inlet[d] = axes_[d].data();
                v.extent[d] = static_cast<int>(axes_[d].size() - 1);
            }
            // One pair of wall heights per x interval on every z section.
            v.extent[2] = static_cast<int>(axes_[2].size() / 2 / v.extent[0]) - 1;
        }
        v.cells = cells_.const_array(it);
        for (int d = 0; d < 3; ++d) {
            v.areas[d] = areas_[d].const_array(it);
        }
    } else {
        v.shear = shear_;
        for (int d = 0; d < 3; ++d) {
            v.axis[d] = axes_[d].data();
            v.extent[d] = static_cast<int>(axes_[d].size() - 1);
        }
    }
    return v;
}

} // namespace avwis
