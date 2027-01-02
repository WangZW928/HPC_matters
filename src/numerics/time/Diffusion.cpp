#include "numerics/time/Diffusion.H"
#include "execution/Collective.H"
#include "numerics/operators/Halo.H"
#include "numerics/operators/Momentum.H"
#include <cmath>

namespace avwis {
namespace {
using amrex::MultiFab;

double magnitude(const MultiFab& v)
{
    amrex::ReduceOps<amrex::ReduceOpMax> ops;
    amrex::ReduceData<double> data(ops);
    using Result = decltype(data)::Type;
    for (amrex::MFIter it(v); it.isValid(); ++it) {
        const auto a = v.const_array(it);
        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            return {amrex::max(finite_magnitude(a(i, j, k, 0)), finite_magnitude(a(i, j, k, 1)),
                               finite_magnitude(a(i, j, k, 2)))};
        });
    }
    double result = amrex::get<0>(data.value(ops));
    amrex::ParallelDescriptor::ReduceRealMax(result);
    if (!std::isfinite(result)) {
        throw CollectiveError("nonfinite implicit residual");
    }
    return result;
}

// Minimize ||r-alpha*A*r||_2 along r. No symmetry assumption on mapped grids.
double relaxation(const MultiFab& r, const MultiFab& ar, double scale)
{
    // A common scale cancels in the quotient. Use the known residual norm
    // to avoid squaring a dimensional quantity near FP64 underflow.
    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum> ops;
    amrex::ReduceData<double, double> data(ops);
    using Result = decltype(data)::Type;
    for (amrex::MFIter it(r); it.isValid(); ++it) {
        const auto x = r.const_array(it);
        const auto y = ar.const_array(it);
        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            double xy = 0;
            double yy = 0;
            for (int d = 0; d < 3; ++d) {
                const double a = y(i, j, k, d) / scale;
                xy += x(i, j, k, d) / scale * a;
                yy += a * a;
            }
            return {xy, yy};
        });
    }
    const auto result = data.value(ops);
    double sums[]{amrex::get<0>(result), amrex::get<1>(result)};
    amrex::ParallelDescriptor::ReduceRealSum(sums, 2);
    if (!(sums[1] > 0 && std::isfinite(sums[1]) && std::isfinite(sums[0]) && sums[0] != 0)) {
        throw CollectiveError("implicit diffusion breakdown");
    }
    return sums[0] / sums[1];
}
} // namespace

Diffusion::Diffusion(const Hierarchy& mesh, bool on_faces)
    : mesh_(mesh), on_faces_(on_faces), rhs_(mesh.boxArray(0), mesh.DistributionMap(0), 3, 0),
      residual_(mesh.boxArray(0), mesh.DistributionMap(0), 3,
                mesh.metrics(0).has_nodes() && mesh.Geom(0).isAllPeriodic() ? 0 : 1),
      image_(mesh.boxArray(0), mesh.DistributionMap(0), 3, 0)
{
    if (!on_faces_) {
        velocity_.define(mesh.boxArray(0), mesh.DistributionMap(0), 3, 1);
    }
}

SolveInfo Diffusion::solve(const FlowState& state, MultiFab& acceleration, LevelFields& trial,
                           Projection& projection, const RunOptions& half)
{
    SolveInfo info;
    const double norm = magnitude(rhs_);
    acceleration.setVal(0.0);
    if (norm == 0) {
        return info;
    }
    auto boundary = state.current().boundary();
    // Moving walls and external forcing are already in F_n. The linear
    // increment has homogeneous walls and no explicit transport or source.
    for (auto& side : boundary) {
        side.value.velocity = {};
    }
    RunOptions viscous;
    viscous.viscosity = half.viscosity;

    // For face interpolation T, projection P and reconstruction R solve
    // (I - h D R P T) a = F_n, h = dt/2. With direct face diffusion,
    // solve (I - h D_face P) a = F_n in face velocity units.
    const auto apply = [&](MultiFab& v) {
        const auto periodicity = mesh_.Geom(0).periodicity();
        if (v.nGrow() > 0) {
            v.FillBoundary(periodicity);
        }
        if (on_faces_) {
            predict_faces(mesh_, v, nullptr, trial, half.dt);
        } else {
            projection.predict_centers(v, nullptr, trial, half.dt);
        }
        info.add(projection.apply(trial, half));
        for (auto& q : trial.flux) {
            q.OverrideSync(periodicity);
            if (on_faces_) {
                q.FillBoundary(periodicity);
            }
        }
        if (on_faces_) {
            face_momentum(mesh_, trial, boundary, half.viscosity, nullptr, image_);
        } else {
            reconstruct(mesh_, 0, trial, velocity_);
            fill_velocity(mesh_, 0, velocity_, boundary);
            momentum(mesh_, nullptr, velocity_, boundary, 0, image_, viscous);
        }
        MultiFab::LinComb(image_, 1, v, 0, -1, image_, 0, 0, 3, 0);
    };

    MultiFab::Copy(residual_, rhs_, 0, 0, 3, 0);
    double scale = norm;
    for (int i = 0; i < half.max_iter; ++i) {
        apply(residual_);
        const double alpha = relaxation(residual_, image_, scale);
        MultiFab::Saxpy(acceleration, alpha, residual_, 0, 0, 3, 0);
        MultiFab::Saxpy(residual_, -alpha, image_, 0, 0, 3, 0);
        scale = magnitude(residual_);
        if (scale / norm <= half.rtol) {
            // Re-evaluate with the actual inner projection tolerances before accepting.
            apply(acceleration);
            MultiFab::LinComb(residual_, 1, rhs_, 0, -1, image_, 0, 0, 3, 0);
            scale = magnitude(residual_);
            const double relative = scale / norm;
            if (relative <= half.rtol) {
                info.diffusion_iterations = i + 1;
                info.diffusion_residual = relative;
                return info;
            }
        }
    }
    throw CollectiveError("implicit diffusion did not converge");
}

} // namespace avwis
