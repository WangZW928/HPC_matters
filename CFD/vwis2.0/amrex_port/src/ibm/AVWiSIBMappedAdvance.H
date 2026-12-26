#ifndef AVWIS_IB_MAPPED_ADVANCE_H_
#define AVWIS_IB_MAPPED_ADVANCE_H_

#include "AVWiSIBAdvance.H"
#include "AVWiSIBInterpolation.H"
#include "AVWiSIBMapped.H"

namespace avwis::ibm::detail {

struct MappedTile {
    struct Mirror {
        amrex::IntVect cell;
        ImageStencil stencil;
    };
    amrex::Long solid = 0;
    std::vector<Mirror> forced;
};

MappedTile mapped_tile(amrex::Geometry const& grid, MetricData const& metric,
                       SurfaceSearch const& surface, double zmid,
                       amrex::MultiFab const& tags, amrex::MFIter const& mfi);

void predict_mapped(MetricData const& metric, amrex::MultiFab const& tags,
                    amrex::Array<amrex::MultiFab,3> const& flux,
                    amrex::MultiFab const& velocity, amrex::MultiFab& predicted,
                    AdvanceOptions const& options, double dt);

void provisional_mapped(MetricData const& metric, amrex::MultiFab const& tags,
                        amrex::Array<amrex::MultiFab,3> const* accepted,
                        amrex::MultiFab const& start, amrex::MultiFab const& velocity,
                        amrex::Array<amrex::MultiFab,3>& flux, AdvanceOptions const& options,
                        double dt);

void reconstruct_mapped(MetricData const& metric, amrex::MultiFab const& tags,
                        amrex::Array<amrex::MultiFab,3> const& flux, amrex::MultiFab& velocity);

} // namespace avwis::ibm::detail
#endif
