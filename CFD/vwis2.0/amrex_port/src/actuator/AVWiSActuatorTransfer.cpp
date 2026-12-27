#include "AVWiSActuatorTransfer.H"

#include <AMReX_BoxIterator.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace avwis::actuator {
namespace {

using amrex::Gpu::DeviceVector;
using DeviceVec = amrex::GpuArray<double,3>;

static_assert(AMREX_SPACEDIM == 3 && std::is_same_v<amrex::Real,double>,
              "Actuator transfer requires a three-dimensional double-precision build");

std::array<double,4> spline_weights(double fraction)
{
    // For centers at offsets -1, 0, 1, 2, the weights sum to one and
    // their weighted offset is fraction. Both transfer directions reuse them.
    double const complement = 1-fraction;
    return {complement*complement*complement/6,
            (4-fraction*fraction*(6-3*fraction))/6,
            (4-complement*complement*(6-3*complement))/6,
            fraction*fraction*fraction/6};
}

double cubic_spline(double distance)
{
    double const x = std::abs(distance);
    if (x < 1) return (4-x*x*(6-3*x))/6;
    if (x >= 2) return 0;
    double const t = 2-x;
    return t*t*t/6;
}

void physical_spline_weights(int first, int last, double center, double scale,
                             std::vector<double>& weights)
{
    weights.resize(last-first+1);
    double sum = 0, first_moment = 0, second_moment = 0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        double const distance = (first+static_cast<double>(i)-center)/scale;
        double const w = cubic_spline(distance);
        weights[i] = w;
        sum += w;
        first_moment += w*distance;
        second_moment += w*distance*distance;
    }
    // Multiplying by an affine function of distance imposes unit sum and
    // zero first moment, even when the scale is not a whole number of cells.
    double const determinant = sum*second_moment-first_moment*first_moment;
    if (!(determinant > 0)) {
        throw std::invalid_argument("Actuator spline has a singular moment correction");
    }
    for (std::size_t i = 0; i < weights.size(); ++i) {
        double const distance = (first+static_cast<double>(i)-center)/scale;
        double const correction = (second_moment-distance*first_moment)/determinant;
        if (!(correction > 0)) {
            throw std::invalid_argument("Actuator spline moment correction must be positive");
        }
        weights[i] *= correction;
    }
}

} // namespace

Transfer::Transfer(amrex::Geometry const& geometry, amrex::MultiFab const& velocity,
                   std::vector<Vec> const& positions, double kernel_width)
    : m_boxes(velocity.boxArray()), m_mapping(velocity.DistributionMap()), m_points(positions.size())
{
    check_field(velocity);
    auto const& domain = geometry.Domain();
    if (geometry.Coord() != amrex::CoordSys::cartesian || !domain.ok() || m_boxes.empty() ||
        m_boxes.minimalBox() != domain || m_boxes.numPts() != domain.numPts() || !m_boxes.isDisjoint()) {
        throw std::invalid_argument("Actuator transfer requires disjoint boxes covering a Cartesian domain");
    }
    if (m_points > std::size_t(std::numeric_limits<int>::max()/3)) {
        throw std::invalid_argument("Too many actuator points for the velocity reduction");
    }
    if (!std::isfinite(kernel_width) || kernel_width < 0) {
        throw std::invalid_argument("Actuator kernel width must be finite and nonnegative");
    }
    bool const physical_width = kernel_width > 0;
    double const physical_radius = 2*kernel_width;
    auto const lower = geometry.ProbLoArray();
    auto const spacing = geometry.CellSizeArray();
    std::array<double,3> scales{};
    double volume = 1;
    for (int d = 0; d < 3; ++d) {
        if (!std::isfinite(lower[d]) || !std::isfinite(spacing[d]) || spacing[d] <= 0) {
            throw std::invalid_argument("Actuator transfer requires finite positive grid spacing");
        }
        volume *= spacing[d];
        if (physical_width) {
            if (kernel_width < spacing[d]) {
                throw std::invalid_argument("Actuator kernel width must be at least the largest cell spacing");
            }
            scales[d] = kernel_width/spacing[d];
            if (scales[d] > 0.25*domain.length(d)) {
                throw std::invalid_argument("Actuator kernel support cannot fit inside the domain on axis " +
                                            std::to_string(d));
            }
        }
    }
    if (!std::isfinite(volume) || volume <= 0 || !std::isfinite(1/volume)) {
        throw std::invalid_argument("Invalid actuator transfer cell volume");
    }
    m_inverse_cell_volume = 1/volume;

    std::vector<detail::TransferEntry> entries;
    std::vector<std::pair<int, amrex::Box>> intersected;
    std::array<std::vector<double>,3> physical_weights;
    int const rank = amrex::ParallelDescriptor::MyProc();
    for (std::size_t point = 0; point < m_points; ++point) {
        amrex::IntVect first, last;
        std::array<std::array<double,4>,3> cell_weights;
        std::array<double const*,3> weights;
        for (int d = 0; d < 3; ++d) {
            double const position = positions[point][d];
            double const grid_position = (position-lower[d])/spacing[d];
            bool const inside = physical_width
                ? (position-lower[d] >= physical_radius && geometry.ProbHi(d)-position >= physical_radius)
                : (grid_position >= 2 && grid_position <= domain.length(d)-2);
            if (!inside) {
                throw std::invalid_argument("Actuator point " + std::to_string(point) +
                                            " has spline support outside the domain on axis " +
                                            std::to_string(d));
            }
            double const center_index = grid_position-0.5;
            if (physical_width) {
                double const grid_radius = 2*scales[d];
                int const first_cell = static_cast<int>(std::ceil(center_index-grid_radius));
                int const last_cell = static_cast<int>(std::floor(center_index+grid_radius));
                first[d] = domain.smallEnd(d)+first_cell;
                last[d] = domain.smallEnd(d)+last_cell;
                physical_spline_weights(first_cell,last_cell,center_index,scales[d],physical_weights[d]);
                weights[d] = physical_weights[d].data();
            } else {
                double const cell = std::floor(center_index);
                first[d] = domain.smallEnd(d)+static_cast<int>(cell)-1;
                last[d] = first[d]+3;
                cell_weights[d] = spline_weights(center_index-cell);
                weights[d] = cell_weights[d].data();
            }
        }
        amrex::Box const stencil(first,last);
        intersected.clear();
        m_boxes.intersections(stencil,intersected);
        int const local_point = static_cast<int>(m_local_points.size());
        auto const begin = entries.size();
        for (auto const& [box, cells] : intersected) {
            if (m_mapping[box] != rank) continue;
            int const local_box = velocity.localindex(box);
            for (amrex::BoxIterator it(cells); it.ok(); ++it) {
                auto const offset = it()-first;
                double const w = weights[0][offset[0]]*weights[1][offset[1]]*weights[2][offset[2]];
                if (w != 0) entries.push_back({it(),local_box,local_point,w});
            }
        }
        if (entries.size() != begin) m_local_points.push_back(point);
    }
    if (!entries.empty()) {
        m_entries.resize(entries.size());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,entries.begin(),entries.end(),m_entries.begin());
    }
}

std::vector<Vec> Transfer::sample(amrex::MultiFab const& velocity) const
{
    check_field(velocity);
    std::vector<double> components(3*m_points,0.0);
    if (!m_entries.empty()) {
        DeviceVector<double> local(3*m_local_points.size(),0.0);
        auto* sums = local.data();
        auto const* entries = m_entries.data();
        auto const velocity_arrays = velocity.const_arrays();
        amrex::ParallelFor(static_cast<amrex::Long>(m_entries.size()),
                           [=] AMREX_GPU_DEVICE(amrex::Long i) noexcept {
            auto const& entry = entries[i];
            auto const u = velocity_arrays[entry.box];
            for (int d = 0; d < 3; ++d) {
                amrex::Gpu::Atomic::Add(sums+3*entry.point+d,entry.weight*u(entry.cell,d));
            }
        });
        std::vector<double> packed(local.size());
        amrex::Gpu::copy(amrex::Gpu::deviceToHost,local.begin(),local.end(),packed.begin());
        for (std::size_t p = 0; p < m_local_points.size(); ++p) {
            for (int d = 0; d < 3; ++d) components[3*m_local_points[p]+d] = packed[3*p+d];
        }
    }
    if (!components.empty()) {
        amrex::ParallelDescriptor::ReduceRealSum(components.data(),static_cast<int>(components.size()));
    }
    std::vector<Vec> result(m_points);
    for (std::size_t p = 0; p < m_points; ++p) {
        for (int d = 0; d < 3; ++d) result[p][d] = components[3*p+d];
    }
    return result;
}

void Transfer::spread(std::vector<Vec> const& force, amrex::MultiFab& acceleration) const
{
    check_field(acceleration);
    if (force.size() != m_points) {
        throw std::invalid_argument("Actuator transfer requires one force vector per point");
    }
    for (auto const& f : force) {
        for (double value : f) {
            if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite actuator force");
        }
    }
    std::vector<DeviceVec> packed;
    packed.reserve(m_local_points.size());
    for (auto const point : m_local_points) {
        packed.push_back({force[point][0],force[point][1],force[point][2]});
    }
    DeviceVector<DeviceVec> local(packed.size());
    if (!packed.empty()) {
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,packed.begin(),packed.end(),local.begin());
    }

    acceleration.setVal(0.0,0,3,0);
    // setVal can use several streams when it traverses the valid boxes.
    amrex::Gpu::streamSynchronizeAll();
    if (m_entries.empty()) return;

    auto const* forces = local.data();
    auto const* entries = m_entries.data();
    auto const acceleration_arrays = acceleration.arrays();
    double const inverse_cell_volume = m_inverse_cell_volume;
    amrex::ParallelFor(static_cast<amrex::Long>(m_entries.size()),
                       [=] AMREX_GPU_DEVICE(amrex::Long i) noexcept {
        auto const& entry = entries[i];
        auto const a = acceleration_arrays[entry.box];
        double const weight_per_volume = entry.weight*inverse_cell_volume;
        for (int d = 0; d < 3; ++d) {
            amrex::Gpu::Atomic::Add(&a(entry.cell,d),weight_per_volume*forces[entry.point][d]);
        }
    });
    amrex::Gpu::streamSynchronize();
}

void Transfer::check_field(amrex::MultiFab const& field) const
{
    if (!field.isDefined() || field.nComp() != 3 || !field.boxArray().ixType().cellCentered() ||
        field.boxArray() != m_boxes || field.DistributionMap() != m_mapping) {
        throw std::invalid_argument("Actuator transfer requires matching three-component cell-centered fields");
    }
}

} // namespace avwis::actuator
