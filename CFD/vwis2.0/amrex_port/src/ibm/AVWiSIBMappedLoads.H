#ifndef AVWIS_IB_MAPPED_LOADS_H_
#define AVWIS_IB_MAPPED_LOADS_H_

#include "AVWiSIBLoads.H"
#include "AVWiSIBMapped.H"

#include <vector>

namespace avwis::ibm::detail {

// Built once for a validated fixed y-stretched level. All ranks plan
// quadrature with the same physical coordinate line, even on split layouts.
class MappedLoadGrid {
public:
    MappedLoadGrid(MetricData const& metric, std::uint64_t epoch);
    void require_layout(amrex::Geometry const& grid, amrex::MultiFab const& tags) const;
    double width(double y) const;
    double center(int offset) const { return centers.at(offset); }
    void locate(double y, int low, int& owner, int& left, double& fraction) const;

private:
    int cell(double y) const;
    MetricData const& metric;
    std::uint64_t epoch;
    std::vector<double> nodes, centers;
};

Loads integrate_mapped_loads(amrex::Geometry const& grid, MappedLoadGrid const& line,
                             SurfaceSearch const& surface, Vec const& center,
                             amrex::MultiFab const& tags, amrex::MultiFab const& velocity,
                             amrex::MultiFab const& pressure, double viscosity, ShearScheme scheme);

} // namespace avwis::ibm::detail
#endif
