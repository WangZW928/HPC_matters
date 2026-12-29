#include "AVWiSFlowData.H"

#include <AMReX_MFParallelFor.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace avwis {

bool FlowData::forced() const noexcept
{
    return acceleration[0] != 0 || acceleration[1] != 0 || acceleration[2] != 0;
}

FlowData read_flow_data(amrex::ParmParse const& pp, bool restarting)
{
    using namespace amrex;
    FlowData data;
    auto const read_vector = [&](char const* key, PhysicalVector& value) {
        Vector<Real> v;
        if (!pp.queryarr(key, v)) return false;
        if (v.size() != 3 || !std::all_of(v.begin(), v.end(), [](Real x) { return std::isfinite(x); }))
            throw std::invalid_argument(std::string("avwis.") + key + " requires three finite components");
        for (int d = 0; d < 3; ++d) value[d] = v[d];
        return true;
    };
    read_vector("body_force", data.acceleration);
    bool const specified = pp.query("initial_condition", data.initial_condition);
    bool const supplied = read_vector("initial_velocity", data.velocity);
    if (restarting && (specified || supplied))
        throw std::invalid_argument("avwis.restart_file supplies the initial state; omit initial_condition and initial_velocity");
    if (restarting) {
        data.initial_condition = "restart";
    } else {
        if (!specified) data.initial_condition = supplied ? "uniform" : "periodic_vortex";
        if (data.initial_condition != "periodic_vortex" && data.initial_condition != "zero" &&
            data.initial_condition != "uniform")
            throw std::invalid_argument("avwis.initial_condition must be periodic_vortex, zero or uniform");
        if (supplied != (data.initial_condition == "uniform"))
            throw std::invalid_argument("avwis.initial_velocity must be supplied only for a uniform initial condition");
    }
    return data;
}

void fill_integrated_faces(amrex::Geometry const& geometry,
                           amrex::Array<amrex::MultiFab const*,3> const& areas,
                           PhysicalVector vector, bool initial_flux,
                           amrex::Array<amrex::MultiFab,3>& faces)
{
    using namespace amrex;
    for (int d = 0; d < 3; ++d) {
        auto const& area = *areas[d];
        auto& face = faces[d];
        if (!face.isDefined()) face.define(area.boxArray(), area.DistributionMap(), 1, 0);
        int const lo = geometry.Domain().smallEnd(d);
        int const hi = geometry.Domain().bigEnd(d) + 1;
        bool const wall = initial_flux && !geometry.isPeriodic(d);
        for (MFIter mfi(face); mfi.isValid(); ++mfi) {
            auto const a = area.const_array(mfi);
            auto const f = face.array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                Real const normal = vector[0]*a(i,j,k,0) + vector[1]*a(i,j,k,1) + vector[2]*a(i,j,k,2);
                int const index = d == 0 ? i : (d == 1 ? j : k);
                f(i,j,k) = normal;
                if (wall && (index == lo || index == hi)) {
                    // Snap round-off in a tangential velocity to exact zero.
                    // A resolved normal component fails the initial wall-flux check.
                    Real const scale = (std::abs(vector[0])+std::abs(vector[1])+std::abs(vector[2])) *
                        (std::abs(a(i,j,k,0))+std::abs(a(i,j,k,1))+std::abs(a(i,j,k,2)));
                    if (std::abs(normal) <= 64*std::numeric_limits<Real>::epsilon()*scale)
                        f(i,j,k) = 0;
                }
            });
        }
        face.OverrideSync(geometry.periodicity());
    }
}

} // namespace avwis
