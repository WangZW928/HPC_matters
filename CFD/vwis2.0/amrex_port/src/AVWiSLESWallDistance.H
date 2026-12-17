#ifndef AVWIS_LES_WALL_DISTANCE_H_
#define AVWIS_LES_WALL_DISTANCE_H_

#include "AVWiSGeneralVelocityBoundary.H"

class MetricData;

// For a fixed, complete structured mesh, project each physical cell center
// onto the wall-face planes at the same tangential indices and take the
// smallest inward distance. Only nonperiodic no-slip sides contribute. Each
// logical column must stay in the inward half-space of its wall-face plane.
// The returned field uses the metric's cell layout without ghosts.
// Rebuild it if the mesh or physical wall directions change.
amrex::MultiFab build_les_wall_distance(MetricData const& metric,
                                        amrex::Geometry const& geometry,
                                        GeneralVelocityBoundaryData const& boundary);

#endif
