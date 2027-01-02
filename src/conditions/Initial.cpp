#include "conditions/Profiles.H"
#include "conditions/Initial.H"
#include "execution/Collective.H"
#include "RunProfile.H"
#include AVWIS_USER_FUNCTIONS

namespace avwis {

namespace {
// Integrate the streamfunction difference directly. Subtracting two
// cumulative discharges near the upper wall can erase a thin strip.
AMREX_GPU_DEVICE double discharge(const MetricView& m, int i, int j, int k, int d, double bulk,
                                  Initial kind) noexcept
{
    const auto* x = m.inlet[0];
    const auto* y = m.inlet[1];
    const auto* wall = m.heights + 2 * (i + k * m.extent[0]);
    const double height = y[m.extent[1]] - y[0];
    const auto edge = [=] AMREX_GPU_DEVICE(int row, int section) noexcept {
        return 0.5 * m.nodes(i, row, section, 1) + 0.5 * m.nodes(i + 1, row, section, 1);
    };
    const double start = edge(j, k);
    const double h = wall[1] - wall[0];
    double width;
    double mid;
    double span;
    if (d == 2) {
        const double end = edge(j + 1, k);
        width = (end - start) / h;
        mid = amrex::min(start - wall[0], wall[1] - end) / h + 0.5 * width;
        span = (end - start) * (height / h);
    } else {
        const auto* next = wall + 2 * m.extent[0];
        const double end = edge(j, k + 1);
        const double depth = next[1] - next[0];
        const bool lower = start - wall[0] <= wall[1] - start;
        const double a = (lower ? start - wall[0] : wall[1] - start) / h;
        const double b = (lower ? end - next[0] : next[1] - end) / depth;
        width = lower ? a - b : b - a;
        mid = 0.5 * (a + b);
        span = height * width;
    }
    const double scale = kind == Initial::poiseuille ? profiles::strip_average(mid, width) : 1.;
    return scale * (bulk * ((x[i + 1] - x[i]) * span));
}
} // namespace

void initialize_faces(const Hierarchy& mesh, LevelFields& fields, const RunOptions& run)
{
    const auto kind = run.initial;
    const auto bulk = run.bulk;
    if (mesh.metrics(0).has_inlet()) {
        fields.flux[0].setVal(0.);
        for (int d : {1, 2}) {
            for (amrex::MFIter it(fields.flux[d]); it.isValid(); ++it) {
                const auto q = fields.flux[d].array(it);
                const auto m = mesh.metrics(0).view(it);
                amrex::ParallelFor(
                    it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        q(i, j, k) = discharge(m, i, j, k, d, bulk, kind);
                    });
            }
        }
        return;
    }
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
