#ifndef AVWIS_PLOT3D_GRID_H_
#define AVWIS_PLOT3D_GRID_H_

#include "AVWiSLegacyGrid.H"

// Host-only assembly on the reader rank. Returned coordinates are
// component-major over the complete consistent global logical domain.
std::vector<amrex::Real> assemble_plot3d_grid(
    std::string const& path, std::string const& topology_path,
    LegacyGridFormat format, amrex::Real characteristic_length,
    amrex::Array<int,3>& global_nodes, std::vector<LegacyGridBlock>& blocks);

#endif
