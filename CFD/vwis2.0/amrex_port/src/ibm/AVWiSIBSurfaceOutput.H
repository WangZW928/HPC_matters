#ifndef AVWIS_IB_SURFACE_OUTPUT_H_
#define AVWIS_IB_SURFACE_OUTPUT_H_

#include "AVWiSIBSurfaceStats.H"

namespace avwis::ibm::detail {

void write_surface_frame(std::string const& path, amrex::Long step, double time, SurfaceFormat format,
                         Surface const& mesh, SurfaceFrame const& frame);

} // namespace avwis::ibm::detail
#endif
