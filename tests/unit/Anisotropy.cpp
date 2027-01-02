#include "execution/Collective.H"
#include "execution/Launch.H"
#include "numerics/projection/Projection.H"
#include <AMReX_Reduce.H>
#include <iomanip>
#include <string_view>

namespace {
using amrex::IntVect;
using Vector = amrex::RealVect;

// For an affine cell with edge vectors e_i the pressure tensor is
// S_d dot S_t / V. Use the first cell of the input grid independently
// of the solver's metric fields and pressure difference stencil.
struct Wave {
    Vector theta;
    Vector symbol;

    AMREX_GPU_DEVICE double phase(IntVect p) const noexcept
    {
        return (p[0] + .5) * theta[0] + (p[1] + .5) * theta[1] + (p[2] + .5) * theta[2];
    }
};

using Basis = std::array<Vector, 3>;

Basis first_cell(const avwis::Inputs& in)
{
    const auto nodes = avwis::read_coordinates(in);
    double basis[9]{};
    if (amrex::ParallelDescriptor::IOProcessor()) {
        int stride = 1;
        for (int d = 0; d < 3; ++d) {
            for (int t = 0; t < 3; ++t) {
                const auto offset = t * (nodes.size() / 3);
                basis[3 * d + t] = nodes[offset + stride] - nodes[offset];
            }
            stride *= in.cells[d] + 1;
        }
    }
    amrex::ParallelDescriptor::Bcast(basis, 9, amrex::ParallelDescriptor::IOProcessorNumber());
    Basis e;
    for (int d = 0; d < 3; ++d) {
        e[d] = Vector(basis[3 * d], basis[3 * d + 1], basis[3 * d + 2]);
    }
    return e;
}

Wave wave(const avwis::Inputs& in, const Basis& e, bool mixed)
{
    Basis area;
    int weak = 0;
    for (int d = 0; d < 3; ++d) {
        area[d] = e[(d + 1) % 3].crossProduct(e[(d + 2) % 3]);
        if (area[d].vectorLength() < area[weak].vectorLength()) {
            weak = d;
        }
    }
    const double volume = e[0].dotProduct(area[0]);
    Wave w{Vector(0.), Vector(0.)};
    for (int t = 0; t < 3; ++t) {
        if (mixed || t == weak) {
            w.theta[t] = 6.28318530717958647693 / in.cells[t];
        }
    }
    for (int d = 0; d < 3; ++d) {
        for (int t = 0; t < 3; ++t) {
            const double diff = t == d ? 2. * std::sin(.5 * w.theta[d])
                                       : std::sin(w.theta[t]) * std::cos(.5 * w.theta[d]);
            w.symbol[d] += area[d].dotProduct(area[t]) * diff / volume;
        }
    }
    return w;
}

void inject(avwis::LevelFields& fields, Wave w, double scale)
{
    for (int d = 0; d < 3; ++d) {
        auto& q = fields.flux[d];
        for (amrex::MFIter it(q); it.isValid(); ++it) {
            const auto a = q.array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                a(i, j, k) = -scale * w.symbol[d] * std::sin(w.phase({i, j, k}) - .5 * w.theta[d]);
            });
        }
    }
}

void check_shared_faces(const avwis::LevelFields& fields, const amrex::Periodicity& periodicity)
{
    // Compare every copy with the owner's value before synchronizing the trial.
    for (const auto& q : fields.flux) {
        amrex::MultiFab synced(q.boxArray(), q.DistributionMap(), 1, 0);
        amrex::MultiFab::Copy(synced, q, 0, 0, 1, 0);
        synced.OverrideSync(periodicity);
        amrex::MultiFab::Subtract(synced, q, 0, 0, 1, 0);
        if (synced.norm0() != 0.) {
            throw avwis::CollectiveError("inconsistent projected face copies");
        }
    }
}

double error(const avwis::LevelFields& fields, Wave w, double scale)
{
    amrex::ReduceOps<amrex::ReduceOpMax> ops;
    amrex::ReduceData<double> data(ops);
    using Result = decltype(data)::Type;
    const double norm = w.symbol.vectorLength();
    double source = 0.;
    for (int d = 0; d < 3; ++d) {
        source += 2. * std::sin(.5 * w.theta[d]) * w.symbol[d];
    }
    for (amrex::MFIter it(fields.pressure); it.isValid(); ++it) {
        const auto p = fields.pressure.const_array(it);
        const amrex::GpuArray<avwis::MetricView::Field, 3> flux{fields.flux[0].const_array(it),
                                                                fields.flux[1].const_array(it),
                                                                fields.flux[2].const_array(it)};
        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const IntVect c(i, j, k);
            double net = 0.;
            double worst = avwis::finite_magnitude(p(c) / scale - std::cos(w.phase(c)));
            for (int d = 0; d < 3; ++d) {
                const auto hi = c + IntVect::TheDimensionVector(d);
                net += flux[d](hi) - flux[d](c);
                worst = amrex::max(worst, avwis::finite_magnitude(flux[d](c) / (scale * norm)),
                                   avwis::finite_magnitude(flux[d](hi) / (scale * norm)));
            }
            // Check the actual corrected faces against the input divergence amplitude.
            return {amrex::max(worst, avwis::finite_magnitude(net / (scale * source)))};
        });
    }
    double worst = amrex::get<0>(data.value(ops));
    amrex::ParallelDescriptor::ReduceRealMax(worst);
    return worst;
}

void probe(const avwis::Inputs& in, std::ostream& out)
{
    if (in.grid_format != "binary" || in.periodic != avwis::Index{1, 1, 1}) {
        throw avwis::CollectiveError("expected periodic affine nodes");
    }
    avwis::Hierarchy mesh(in);
    avwis::Projection projection(mesh);
    avwis::LevelFields first(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    avwis::LevelFields next(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    avwis::RunOptions run;
    run.dt = 1.;
    const auto basis = first_cell(in);
    for (bool mixed : {false, true}) {
        const auto w = wave(in, basis, mixed);
        amrex::Long cycles = 0;
        double residual = 0.;
        double worst = 0.;
        const auto record = [&](const avwis::LevelFields& fields, double scale,
                                const avwis::SolveInfo& info) {
            // Each nonzero wave has its own globally measured solve result.
            if (info.iterations <= 0 || info.iterations > run.max_iter
                || !(info.relative_residual >= 0. && info.relative_residual <= run.rtol)) {
                throw avwis::CollectiveError("invalid pressure wave solve diagnostics");
            }
            check_shared_faces(fields, mesh.Geom(0).periodicity());
            worst = std::max(worst, error(fields, w, scale));
            residual = std::max(residual, info.relative_residual);
            cycles = std::max(cycles, info.iterations);
        };
        inject(first, w, 1.);
        record(first, 1., projection.apply(first, run));
        // A bottom solve can finish a single Fourier mode in one iteration.
        // Test rejection only where this same load needs more than one.
        if (!mixed && cycles > 1) {
            inject(first, w, 1.);
            auto limited = run;
            limited.max_iter = 1;
            int rejected = 0;
            try {
                projection.apply(first, limited);
            } catch (const avwis::CollectiveError& e) {
                const std::string_view message(e.what());
                if (message != "mapped projection iteration limit reached"
                    && message != "MLMG failed to converge.") {
                    throw;
                }
                rejected = 1;
            }
            amrex::ParallelDescriptor::ReduceIntMin(rejected);
            if (!rejected) {
                throw avwis::CollectiveError("missing budget rejection");
            }
            record(first, 1., projection.apply(first, run));
        }
        inject(next, w, -.5);
        record(next, -.5, projection.increment(next, run, first.pressure));
        const auto name = mixed ? " mixed_" : " long_";
        out << std::setprecision(17) << name << "cycles=" << cycles << name
            << "residual=" << residual << name << "error=" << worst;
    }
}
} // namespace

int main(int argc, char** argv)
{
    return avwis::launch(argc, argv, "test_anisotropy", probe);
}
