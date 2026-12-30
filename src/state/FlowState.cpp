#include "state/FlowState.H"

namespace avwis {

FlowState::FlowState(const amrex::BoxArray& cells, const amrex::DistributionMapping& owners)
    : pressure(cells, owners, 1, 0)
{
    pressure.setVal(0.);
    for (int d = 0; d < 3; ++d) {
        flux[d].define(amrex::convert(cells, amrex::IntVect::TheDimensionVector(d)), owners, 1, 0);
        flux[d].setVal(0.);
    }
}

} // namespace avwis
