#ifndef AVWIS_ACTUATOR_TRANSFER_H_
#define AVWIS_ACTUATOR_TRANSFER_H_

#include "AVWiSActuatorModel.H"

#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>

#include <cstddef>
#include <vector>

namespace avwis::actuator {
namespace detail {

struct TransferEntry {
    amrex::IntVect cell;
    int box;
    int point;
    double weight;
};

} // namespace detail

// Positions are physical coordinates in a single uniform Cartesian level.
// Every rank supplies the same positions in the same order and the same width.
// A zero width uses one cell spacing per axis as the cubic spline scale. A
// positive width is one isotropic physical spline scale, at least as large as
// every cell spacing. The full support (two scales on each side in each axis)
// must fit inside the physical domain, including periodic axes.
// Both transfer directions use the same weights with unit sum and zero first
// moment about the point.
class Transfer {
public:
    Transfer(amrex::Geometry const& geometry, amrex::MultiFab const& velocity,
             std::vector<Vec> const& positions, double kernel_width = 0.0);

    // Reads completed valid cells and returns velocities at all points on all ranks.
    std::vector<Vec> sample(amrex::MultiFab const& velocity) const;

    // Each rank supplies the same integral forces on the fluid. Overwrites
    // all valid accelerations at unit density before returning. Ghost cells are untouched.
    void spread(std::vector<Vec> const& force, amrex::MultiFab& acceleration) const;

private:
    void check_field(amrex::MultiFab const& field) const;

    amrex::BoxArray m_boxes;
    amrex::DistributionMapping m_mapping;
    std::size_t m_points;
    double m_inverse_cell_volume;
    std::vector<std::size_t> m_local_points;
    amrex::Gpu::DeviceVector<detail::TransferEntry> m_entries;
};

} // namespace avwis::actuator

#endif
