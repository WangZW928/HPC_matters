#include "execution/Collective.H"
#include "execution/Launch.H"
#include "io/Fields.H"

namespace {
// Snapshot the loaded state before a projection can replace a bad pressure.
void restore(const avwis::Inputs& in, std::ostream& report)
{
    if (in.run.restart.empty() || in.run.snapshot.empty()) {
        throw avwis::CollectiveError("restore probe needs both restart and snapshot");
    }
    avwis::Hierarchy mesh(in);
    avwis::FieldIO io;
    const auto seed = [&](const avwis::Hierarchy& hierarchy, int, avwis::LevelFields& fields,
                          avwis::Clock& clock) {
        io.load_checkpoint(hierarchy, fields, clock, in);
    };
    avwis::FlowState state(mesh, in.velocity, in.pressure, 1, in.boundary, nullptr, seed);
    io.save_fields(mesh, state, in, in.run.snapshot, false);
    int fewest = state.current().level(0).pressure.local_size();
    int most = fewest;
    amrex::ParallelDescriptor::ReduceIntMin(fewest);
    amrex::ParallelDescriptor::ReduceIntMax(most);
    report << " boxes=" << mesh.boxArray(0).size() << " min_local=" << fewest
           << " max_local=" << most;
}
} // namespace

int main(int argc, char** argv)
{
    return avwis::launch(argc, argv, "restore", restore, restore);
}
