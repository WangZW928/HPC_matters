#ifndef AVWIS_IB_MAPPED_H_
#define AVWIS_IB_MAPPED_H_

#include "AVWiSIBProjection.H"
#include "AVWiSIBSurface.H"
#include "AVWiSMetricData.H"

#include <cstdint>

namespace avwis::ibm {

namespace detail {
void require_mapped_epoch(MetricData const& metric, std::uint64_t epoch);
amrex::MultiFab mapped_tags(amrex::Geometry const& grid, MetricData const& metric,
                            std::uint64_t epoch, SurfaceSearch const& surface, int nghost);
}

// Pressure projection on a fixed, full logical level, with Cartesian x and
// periodic z and optionally stretched y (unscaled physical endpoints).
// One resolved, stationary closed body. A compact body may cross the z seam.
// MetricData must outlive this object. Rebuild the projection after a metric
// change. The surface is consumed only during classification.
class MappedProjection {
public:
    MappedProjection(amrex::Geometry const& grid, MetricData const& metric,
                     std::uint64_t expected_epoch, SurfaceSearch const& surface);

    amrex::MultiFab const& tags() const;

    // Same boundary conditions and storage contract as project(). Fluxes
    // are integrated physical volumes per time; the tolerance is in 1/time.
    ProjectionReport project(amrex::Array<amrex::MultiFab,3>& flux, amrex::MultiFab& pressure,
                             double dt, double tolerance, int max_iterations) const;

private:
    amrex::Geometry m_grid;
    MetricData const& m_metric;
    std::uint64_t m_epoch;
    amrex::MultiFab m_tags;
};

} // namespace avwis::ibm
#endif
