#include "conditions/Profiles.H"
#include "conditions/Initial.H"
#include "execution/Collective.H"
#include "RunProfile.H"
#include AVWIS_USER_FUNCTIONS

namespace avwis {

void initialize_faces(const Hierarchy& mesh, LevelFields& fields, const RunOptions& run)
{
    const auto kind = run.initial;
    const auto bulk = run.bulk;
    if (kind == Initial::uniform) {
        return;
    }
    if (mesh.metrics(0).skew()) {
        throw CollectiveError("nonuniform initial profiles require orthogonal axes");
    }
    for (int d = 0; d < 3; ++d) {
        auto& flux = fields.flux[d];
        for (amrex::MFIter it(flux); it.isValid(); ++it) {
            const auto q = flux.array(it);
            const auto metrics = mesh.metrics(0).view(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const amrex::IntVect face(i, j, k);
                const double x = metrics.axis[0][i] + (d == 0 ? 0.0 : 0.5 * metrics.width(0, face));
                const double y = metrics.axis[1][j] + (d == 1 ? 0.0 : 0.5 * metrics.width(1, face));
                const auto area = metrics.area(d, face);
                if (kind == Initial::user) {
                    const double z =
                        metrics.axis[2][k] + (d == 2 ? 0.0 : 0.5 * metrics.width(2, face));
                    q(face) = user::initial(d, amrex::RealVect(x, y, z)) * area[d];
                } else if (kind == Initial::poiseuille) {
                    // Use the same operation order as the prescribed end faces.
                    q(face) = d == 2 ? profiles::parabolic(metrics, 1, j) * (bulk * area[d]) : 0.0;
                } else {
                    q(face) = profiles::initial(kind, d, x, y) * area[d];
                }
            });
        }
    }
}

} // namespace avwis
