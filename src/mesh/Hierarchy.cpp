#include "mesh/Hierarchy.H"
#include "config/Inputs.H"
#include "execution/Collective.H"

#include <AMReX_ParallelDescriptor.H>
#include <iomanip>
#include <limits>

namespace avwis {
namespace {

amrex::Geometry logical_domain(const Inputs& in)
{
    const amrex::IntVect cells(in.cells[0], in.cells[1], in.cells[2]);
    const amrex::Box domain(amrex::IntVect(0), cells - 1);
    return {domain, amrex::RealBox(0.0, 0.0, 0.0, 1.0, 1.0, 1.0), 0, in.periodic};
}

amrex::AmrInfo mesh_info(const Inputs& in)
{
    amrex::AmrInfo info;
    info.max_level = in.refined() ? 1 : 0;
    info.blocking_factor[0] = amrex::IntVect(1);
    info.max_grid_size[0] = amrex::IntVect(in.max_grid_size);
    // Keep the requested boxes fixed when changing the rank count.
    info.refine_grid_layout = false;
    return info;
}

} // namespace

Hierarchy::Hierarchy(const Inputs& inputs) : AmrCore(logical_domain(inputs), mesh_info(inputs))
{
    // Static refinement is prescribed exactly, without clustering error tags.
    auto boxes = MakeBaseGrids();
    SetBoxArray(0, boxes);
    SetDistributionMap(0, MakeDistributionMap(0, boxes));
    if (inputs.refined()) {
        const auto& lo = inputs.refine_lo;
        const auto& hi = inputs.refine_hi;
        covered_ = amrex::Box({lo[0], lo[1], lo[2]}, {hi[0] - 1, hi[1] - 1, hi[2] - 1});
        amrex::BoxArray patch(covered_);
        patch.maxSize(inputs.max_grid_size / 2);
        patch.refine(2);
        SetBoxArray(1, patch);
        SetDistributionMap(1, MakeDistributionMap(1, patch));
    }
    SetFinestLevel(maxLevel());
    const auto coordinates = read_coordinates(inputs);
    for (int lev = 0; lev <= finestLevel(); ++lev) {
        metrics_.push_back(std::make_unique<Metrics>(inputs, coordinates, lev, boxArray(lev),
                                                     DistributionMap(lev), Geom(lev),
                                                     lev == 0 ? covered_ : amrex::Box{}));
    }
}

void Hierarchy::MakeNewLevelFromScratch(int, amrex::Real, const amrex::BoxArray&,
                                        const amrex::DistributionMapping&)
{
    amrex::Abort("Static hierarchy is already defined");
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

void Hierarchy::ClearLevel(int)
{
    amrex::Abort("Cannot clear static levels");
}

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
    auto stats = metrics(0).quality();
    auto active = cells;
    if (finestLevel() == 1) {
        const auto fine = metrics(1).quality();
        active += boxArray(1).numPts() - covered_.numPts();
        stats.volume += fine.volume;
        stats.min_volume = std::min(stats.min_volume, fine.min_volume);
        stats.max_aspect = std::max(stats.max_aspect, fine.max_aspect);
        stats.max_closure = std::max(stats.max_closure, fine.max_closure);
        stats.max_nonorthogonality =
            std::max(stats.max_nonorthogonality, fine.max_nonorthogonality);
    }
    report << std::setprecision(std::numeric_limits<double>::max_digits10) << " n_cell=" << n[0]
           << 'x' << n[1] << 'x' << n[2] << " periodic=" << geometry.isPeriodic(0)
           << geometry.isPeriodic(1) << geometry.isPeriodic(2)
           << " max_grid_size=" << maxGridSize(0)[0] << " boxes=" << boxes.size()
           << " cells=" << cells << " levels=" << finestLevel() + 1 << " active_cells=" << active
           << " volume=" << stats.volume << " min_volume=" << stats.min_volume
           << " max_closure=" << stats.max_closure << " max_aspect=" << stats.max_aspect
           << " max_nonorthogonality=" << stats.max_nonorthogonality;
}

void check_mesh(const Inputs& inputs, std::ostream& report)
{
    Hierarchy mesh(inputs);
    if (!valid_walls(mesh, inputs.boundary)) {
        throw CollectiveError("wall velocity must be tangential to every physical face");
    }
    mesh.describe(report);
}

} // namespace avwis
