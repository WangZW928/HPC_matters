#ifndef AVWIS_FLOW_DATA_H_
#define AVWIS_FLOW_DATA_H_

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>

namespace avwis {

using PhysicalVector = amrex::GpuArray<amrex::Real,3>;

struct FlowData {
    std::string initial_condition;
    PhysicalVector velocity{};
    PhysicalVector acceleration{};
    bool forced() const noexcept;
};

FlowData read_flow_data(amrex::ParmParse const& pp, bool restarting);

// Project a uniform physical vector onto each oriented area, exactly once
// per grid. Initial flux must be tangent to every impermeable wall.
void fill_integrated_faces(amrex::Geometry const& geometry,
                           amrex::Array<amrex::MultiFab const*,3> const& areas,
                           PhysicalVector vector, bool initial_flux,
                           amrex::Array<amrex::MultiFab,3>& faces);

} // namespace avwis
#endif
