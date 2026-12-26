#include "AVWiSIBMappedLoads.H"

#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace avwis::ibm::detail {

namespace {

std::vector<double> collect_nodes(MetricData const& metric)
{
    auto const& domain = metric.logical_grid().cell_domain;
    auto const lo = domain.smallEnd();
    auto const hi = domain.bigEnd();
    auto const count = domain.length(1);
    amrex::Gpu::DeviceVector<double> line(count+1,0);
    auto* y = line.data();
    // Assign each node to the cell just above it, except the upper end.
    // Loop over disjoint cells, avoiding duplicates in the nodal layout.
    for (amrex::MFIter mfi(metric.cell_volume_cc()); mfi.isValid(); ++mfi) {
        auto const box = mfi.validbox();
        if (box.smallEnd(0) != lo[0] || box.smallEnd(2) != lo[2]) continue;
        auto const xyz = metric.node_coordinates_nd().const_array(mfi);
        int const first = box.smallEnd(1);
        amrex::ParallelFor(box.length(1),[=] AMREX_GPU_DEVICE(int offset) noexcept {
            int const j = first+offset;
            y[j-lo[1]] = xyz(lo[0],j,lo[2],1);
            if (j == hi[1]) y[count] = xyz(lo[0],j+1,lo[2],1);
        });
    }
    std::vector<double> nodes(count+1);
    amrex::Gpu::copy(amrex::Gpu::deviceToHost,line.begin(),line.end(),nodes.begin());
    amrex::ParallelDescriptor::ReduceRealSum(nodes.data(),count+1);
    return nodes;
}

} // namespace

MappedLoadGrid::MappedLoadGrid(MetricData const& source, std::uint64_t expected)
    : metric(source), epoch(expected)
{
    require_mapped_epoch(metric,epoch);
    nodes = collect_nodes(metric);
    int const count = metric.logical_grid().cell_domain.length(1);
    centers.reserve(count);
    for (int j = 0; j < count; ++j) {
        double const mid = 0.5*nodes[j]+0.5*nodes[j+1];
        if (!(nodes[j] < mid && mid < nodes[j+1])) {
            throw std::invalid_argument("Mapped IBM load coordinates must be strictly increasing");
        }
        centers.push_back(mid);
    }
}

void MappedLoadGrid::require_layout(amrex::Geometry const& grid, amrex::MultiFab const& tags) const
{
    require_mapped_epoch(metric,epoch);
    auto const& v = metric.cell_volume_cc();
    auto const& logical = metric.logical_grid();
    if (tags.boxArray() != v.boxArray() || tags.DistributionMap() != v.DistributionMap() ||
        grid.Domain() != logical.cell_domain) {
        throw std::invalid_argument("Mapped IBM load fields and metric layouts differ");
    }
    for (int d = 0; d < 3; ++d) {
        if (grid.CellSize(d) != logical.spacing[d] || grid.ProbLo(d) != logical.lower[d] ||
            grid.isPeriodic(d) != logical.periodic[d]) {
            throw std::invalid_argument("Mapped IBM load and metric grids differ");
        }
    }
}

int MappedLoadGrid::cell(double y) const
{
    if (!(y >= nodes.front() && y < nodes.back())) {
        throw std::runtime_error("Mapped IBM load sample is outside the y domain");
    }
    return int(std::upper_bound(nodes.begin(),nodes.end(),y)-nodes.begin())-1;
}

double MappedLoadGrid::width(double y) const
{
    int const j = cell(y);
    return nodes[j+1]-nodes[j];
}

void MappedLoadGrid::locate(double y, int low, int& owner, int& left, double& fraction) const
{
    owner = low+cell(y);
    if (y < centers.front() || y > centers.back()) {
        throw std::runtime_error("Mapped IBM load sample cannot be bracketed by physical y centers");
    }
    int const j = int(std::upper_bound(centers.begin(),centers.end(),y)-centers.begin())-1;
    left = low+j;
    fraction = y == centers[j] ? 0 : (y-centers[j])/(centers[j+1]-centers[j]);
}

} // namespace avwis::ibm::detail
