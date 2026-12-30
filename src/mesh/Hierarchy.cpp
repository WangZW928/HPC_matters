#include "mesh/Hierarchy.H"
#include "config/Inputs.H"

#include <AMReX_ParallelDescriptor.H>

namespace avwis {
namespace {

amrex::Geometry unit_cube(const Inputs& in)
{
    const amrex::IntVect cells(in.cells[0], in.cells[1], in.cells[2]);
    const amrex::Box domain(amrex::IntVect(0), cells - 1);
    return {domain, amrex::RealBox(0., 0., 0., 1., 1., 1.), 0, in.periodic};
}

amrex::AmrInfo level_zero(const Inputs& in)
{
    amrex::AmrInfo info;
    info.max_level = 0;
    info.blocking_factor[0] = amrex::IntVect(1);
    info.max_grid_size[0] = amrex::IntVect(in.max_grid_size);
    // Keep the requested boxes fixed when changing the rank count.
    info.refine_grid_layout = false;
    return info;
}

} // namespace

Hierarchy::Hierarchy(const Inputs& inputs)
    : AmrCore(unit_cube(inputs), level_zero(inputs))
{
    InitFromScratch(0.);
}

void Hierarchy::MakeNewLevelFromScratch(int level, amrex::Real, const amrex::BoxArray&,
                                        const amrex::DistributionMapping&)
{
    if (level != 0) { amrex::Abort("Only level zero is available"); }
    // AmrCore installs the BoxArray and DistributionMapping after this callback.
}

void Hierarchy::MakeNewLevelFromCoarse(int, amrex::Real, const amrex::BoxArray&,
                                       const amrex::DistributionMapping&)
{
    amrex::Abort("Refinement is not implemented");
}

void Hierarchy::RemakeLevel(int, amrex::Real, const amrex::BoxArray&,
                            const amrex::DistributionMapping&)
{
    amrex::Abort("Regridding is not implemented");
}

void Hierarchy::ClearLevel(int) {} // No level data are owned by this hierarchy.

void Hierarchy::ErrorEst(int, amrex::TagBoxArray&, amrex::Real, int)
{
    amrex::Abort("Refinement tagging is not implemented");
}

void Hierarchy::describe(std::ostream& report) const
{
    const auto& geometry = Geom(0);
    const auto n = geometry.Domain().length();
    const auto& boxes = boxArray(0);
    const auto& owners = DistributionMap(0);
    amrex::Long cells = 0;
    for (int i = 0; i < boxes.size(); ++i) {
        if (owners[i] == amrex::ParallelDescriptor::MyProc()) {
            cells += boxes[i].numPts();
        }
    }
    amrex::ParallelDescriptor::ReduceLongSum(cells);
    if (cells != geometry.Domain().numPts() || !boxes.isDisjoint()) {
        amrex::Abort("Invalid level-zero coverage");
    }
    report << " n_cell=" << n[0] << 'x' << n[1] << 'x' << n[2]
           << " periodic=" << geometry.isPeriodic(0) << geometry.isPeriodic(1) << geometry.isPeriodic(2)
           << " max_grid_size=" << maxGridSize(0)[0] << " boxes=" << boxes.size() << " cells=" << cells;
}

void check_mesh(const Inputs& inputs, std::ostream& report)
{
    Hierarchy(inputs).describe(report);
}

} // namespace avwis
