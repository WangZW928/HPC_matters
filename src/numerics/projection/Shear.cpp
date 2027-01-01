#include "numerics/projection/Projection.H"
#include "execution/Collective.H"
#include <AMReX_Reduce.H>

namespace avwis {
namespace {
using amrex::IntVect;
using Tensor = amrex::GpuArray<double, 4>;

// Integrated normal gradient at a face. Average the two centered transverse
// derivatives, using the same corner ghosts on both copies of a shared face.
AMREX_GPU_DEVICE double gradient(const amrex::Array4<const double>& p, const Tensor& w, int d,
                                 IntVect face) noexcept
{
    const auto lo = face - IntVect::TheDimensionVector(d);
    double flux = w[d] * (p(face) - p(lo));
    if (d < 2) {
        const auto t = IntVect::TheDimensionVector(1 - d);
        flux += w[3] * ((p(face + t) - p(face - t)) + (p(lo + t) - p(lo - t)));
    }
    return flux;
}

double residual_norm(amrex::MultiFab& residual, const amrex::MultiFab& pressure,
                     const amrex::MultiFab& rhs, Tensor weights)
{
    amrex::ReduceOps<amrex::ReduceOpMax> ops;
    amrex::ReduceData<double> data(ops);
    using Result = decltype(data)::Type;
    for (amrex::MFIter it(residual); it.isValid(); ++it) {
        const auto r = residual.array(it);
        const auto b = rhs.const_array(it);
        const auto p = pressure.const_array(it);
        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const IntVect cell(i, j, k);
            double value = b(cell);
            for (int d = 0; d < 3; ++d) {
                const auto hi = cell + IntVect::TheDimensionVector(d);
                value += gradient(p, weights, d, hi) - gradient(p, weights, d, cell);
            }
            r(cell) = value;
            return {finite_magnitude(value)};
        });
    }
    double norm = amrex::get<0>(data.value(ops));
    amrex::ParallelDescriptor::ReduceRealMax(norm);
    return norm;
}
} // namespace

Projection::Shear::Shear(const Hierarchy& mesh, double slope)
    : residual(mesh.boxArray(0), mesh.DistributionMap(0), 1, 0),
      correction(mesh.boxArray(0), mesh.DistributionMap(0), 1, 1)
{
    const auto width = [&](int d) {
        const auto& axis = mesh.metrics(0).axis(d);
        const int n = mesh.Geom(0).Domain().length(d);
        const double h = (axis.back() - axis.front()) / n;
        // A large translation can quantize equal logical intervals into
        // unequal stored widths. The constant tensor must match those used by MetricView.
        constexpr double spacing_rtol = 1.e-12;
        for (int i = 0; i < n; ++i) {
            if (!(std::abs((axis[i + 1] - axis[i]) - h) <= spacing_rtol * h)) {
                throw CollectiveError("affine projection requires uniform stored spacing");
            }
        }
        return h;
    };
    // x = X + slope * Y, y = Y. The off-diagonal metric is -slope.
    const double hx = width(0);
    const double hy = width(1);
    const double hz = width(2);
    weights = {(1 + slope * slope) * hy * hz / hx, hx * hz / hy, hx * hy / hz, -0.25 * slope * hz};
}

SolveInfo Projection::Shear::solve_tensor(amrex::MLMG& solver, amrex::MultiFab& pressure,
                                          const amrex::MultiFab& rhs, double norm,
                                          const RunOptions& options,
                                          const amrex::Periodicity& periodicity)
{
    // Defect correction. MLMG inverts only the diagonal metric. Charge all
    // inner cycles to the same budget and check b + DGp against the original b.
    amrex::MultiFab::Copy(residual, rhs, 0, 0, 1, 0);
    double remaining = norm;
    SolveInfo result;
    RunOptions inner = options;
    // One decade of reduction suffices for the preconditioner. Only the
    // full tensor residual below controls convergence of the projection.
    inner.rtol = 0.1;
    while (result.iterations < options.max_iter) {
        inner.max_iter = options.max_iter - static_cast<int>(result.iterations);
        correction.setVal(0.0);
        const auto step = solve(solver, correction, residual, remaining, inner);
        if (step.iterations == 0) {
            break;
        }
        result.iterations += step.iterations;
        amrex::MultiFab::Add(pressure, correction, 0, 0, 1, 0);
        pressure.FillBoundary(periodicity);
        remaining = residual_norm(residual, pressure, rhs, weights);
        result.relative_residual = remaining / norm;
        if (!std::isfinite(result.relative_residual)) {
            break;
        }
        if (result.relative_residual <= options.rtol) {
            return result;
        }
    }
    throw CollectiveError("affine projection residual outside tolerance");
}

namespace {
void correct_tensor(std::array<amrex::MultiFab, 3>& fluxes, const amrex::MultiFab& phi, double dt,
                    Tensor w)
{
    for (int d = 0; d < 3; ++d) {
        for (amrex::MFIter it(fluxes[d]); it.isValid(); ++it) {
            const auto p = phi.const_array(it);
            const auto q = fluxes[d].array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect face(i, j, k);
                q(face) -= dt * gradient(p, w, d, face);
            });
        }
    }
}
} // namespace

void Projection::Shear::correct(std::array<amrex::MultiFab, 3>& fluxes, const amrex::MultiFab& phi,
                                double dt) const
{
    correct_tensor(fluxes, phi, dt, weights);
}
} // namespace avwis
