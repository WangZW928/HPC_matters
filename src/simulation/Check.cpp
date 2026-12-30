#include "simulation/Check.H"
#include "mesh/Hierarchy.H"
#include "state/FlowState.H"

#include <AMReX_iMultiFab.H>

namespace avwis {

void check_simulation(const Inputs& inputs, std::ostream& report)
{
    Hierarchy mesh(inputs);
    mesh.describe(report);
    const FlowState state(mesh.boxArray(0), mesh.DistributionMap(0));

    const auto& pressure = state.pressure;
    if (!pressure.ok() || !pressure.is_cell_centered() || pressure.nComp() != 1
        || pressure.boxArray() != mesh.boxArray(0)) {
        amrex::Abort("Invalid pressure layout");
    }
    amrex::Long count = 0;
    for (amrex::MFIter it(pressure); it.isValid(); ++it) {
        count += it.validbox().numPts();
    }
    amrex::ParallelDescriptor::ReduceLongSum(count);
    report << " pressure_cells=" << count << " faces=";
    for (int d = 0; d < 3; ++d) {
        const auto& face = state.flux[d];
        const auto expected = amrex::convert(pressure.boxArray(), amrex::IntVect::TheDimensionVector(d));
        if (!face.ok() || face.nComp() != 1 || face.boxArray() != expected) {
            amrex::Abort("Invalid face flux layout");
        }
        // Discard both Box-interface duplicates and repeated periodic endpoints.
        const auto mask = face.OwnerMask(mesh.Geom(0).periodicity());
        report << (d == 0 ? "" : ",") << mask->sum(0);
    }
    report << " centering=cell,xface,yface,zface";
}

} // namespace avwis
