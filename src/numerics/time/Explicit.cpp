#include "numerics/time/Explicit.H"
#include "execution/Collective.H"
#include <AMReX_Reduce.H>
#include <utility>

namespace avwis {
namespace {

const Hierarchy& step_mesh(const Hierarchy& mesh, Integrator method)
{
    if (mesh.metrics(0).has_inlet()) {
        int unsupported = method == Integrator::imex;
        amrex::ParallelDescriptor::ReduceIntMax(unsupported);
        if (unsupported) {
            throw CollectiveError("mapped inlet requires explicit time integration");
        }
    }
    if (mesh.metrics(0).skew() && !mesh.metrics(0).has_nodes()) {
        throw CollectiveError("momentum requires an orthogonal grid");
    }
    return mesh;
}

bool dual_volumes(const Hierarchy& mesh, const Boundary& boundary)
{
    if (mesh.metrics(0).skew()) {
        return false;
    }
    for (int side = 0; side < 6; ++side) {
        if (!mesh.Geom(0).isPeriodic(side / 2) && boundary[side].kind != BoundaryKind::wall) {
            return false;
        }
    }
    return true;
}

bool periodic_nodes(const Hierarchy& mesh)
{
    return mesh.metrics(0).has_nodes() && mesh.Geom(0).isAllPeriodic();
}

// Divergence does not fix the three uniform Cartesian modes on a torus.
// Constrain them by the integrated stage impulse. A constant velocity adds
// S_f dot delta to every face and has zero divergence by cell closure.
void conserve_momentum(const Hierarchy& mesh, const amrex::MultiFab& initial,
                       const amrex::MultiFab& stage, const amrex::MultiFab& acceleration,
                       LevelFields& trial, double dt, double weight)
{
    using amrex::IntVect;
    using amrex::RealVect;
    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum> ops;
    amrex::ReduceData<double, double, double> data(ops);
    using Result = decltype(data)::Type;
    for (amrex::MFIter it(initial); it.isValid(); ++it) {
        const auto metrics = mesh.metrics(0).view(it);
        const auto u = initial.const_array(it);
        const auto v = stage.const_array(it);
        const auto a = acceleration.const_array(it);
        amrex::GpuArray<MetricView::Field, 3> q;
        for (int d = 0; d < 3; ++d) {
            q[d] = trial.flux[d].const_array(it);
        }
        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const IntVect c(i, j, k);
            RealVect flux;
            for (int d = 0; d < 3; ++d) {
                flux[d] = 0.5 * (q[d](c) + q[d](c + IntVect::TheDimensionVector(d)));
            }
            const auto base = MetricView::vector(u, c);
            const auto change = MetricView::vector(v, c) - base + dt * MetricView::vector(a, c);
            const auto defect =
                metrics.volume(c) * ((base - metrics.cartesian(c, flux)) + weight * change);
            return {defect[0], defect[1], defect[2]};
        });
    }
    const auto local = data.value(ops);
    double total[]{amrex::get<0>(local), amrex::get<1>(local), amrex::get<2>(local)};
    amrex::ParallelDescriptor::ReduceRealSum(total, 3);
    const auto delta = RealVect(total[0], total[1], total[2]) / mesh.metrics(0).quality().volume;
    for (int d = 0; d < 3; ++d) {
        for (amrex::MFIter it(trial.flux[d]); it.isValid(); ++it) {
            const auto metrics = mesh.metrics(0).view(it);
            const auto q = trial.flux[d].array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect f(i, j, k);
                q(f) += metrics.area(d, f).dotProduct(delta);
            });
        }
    }
}

} // namespace

ExplicitStepper::ExplicitStepper(const Hierarchy& mesh, const RunOptions& run,
                                 const Boundary& boundary, FaceForce force)
    : mesh_(step_mesh(mesh, run.integrator)), stage_(run), run_(run), projection_(mesh, boundary),
      acceleration_(mesh.boxArray(0), mesh.DistributionMap(0), 3, 1), transport_(run),
      force_(std::move(force))
{
    if (run.viscosity > 0.0 && dual_volumes(mesh, boundary)) {
        transport_.viscosity = 0.0;
        center_.define(mesh.boxArray(0), mesh.DistributionMap(0), 3, 1);
    }
    int forces[]{int(bool(force_)),
                 int(force_ && (!center_.isDefined() || run_.integrator == Integrator::imex))};
    amrex::ParallelDescriptor::ReduceIntSum(forces, 2);
    if (forces[1] || (forces[0] && forces[0] != amrex::ParallelDescriptor::NProcs())) {
        throw CollectiveError("face force requires explicit dual volumes on all ranks");
    }
    if (run_.integrator == Integrator::imex && run_.viscosity > 0) {
        diffusion_.emplace(mesh_, center_.isDefined());
    }
}

void ExplicitStepper::assemble(const LevelFields& fields, const amrex::MultiFab& velocity,
                               const Boundary& boundary, double time, amrex::MultiFab& rhs)
{
    auto& center = center_.isDefined() ? center_ : rhs;
    momentum(mesh_, fields, velocity, boundary, time, center, transport_);
    if (center_.isDefined()) {
        face_momentum(mesh_, fields, boundary, run_.viscosity, &center_, rhs);
        if (force_) {
            force_(fields, rhs);
        }
        if (rhs.nGrow() > 0) {
            rhs.FillBoundary(mesh_.Geom(0).periodicity());
        }
    }
}

void ExplicitStepper::predict_stage(const LevelFields& fields, LevelFields& trial,
                                    const Boundary& boundary, double dt, double weight)
{
    if (center_.isDefined()) {
        predict_faces(mesh_, acceleration_, &fields, trial, dt, weight);
    } else {
        projection_.predict_centers(acceleration_, &fields, trial, dt, weight);
    }
    if (mesh_.metrics(0).has_inlet()) {
        if (const auto error = predict_exit(mesh_, trial, boundary)) {
            throw CollectiveError(error);
        }
    }
}

int ExplicitStepper::stages() const
{
    if (run_.integrator == Integrator::rk3) {
        return 3;
    }
    return run_.integrator == Integrator::euler ? 1 : 2;
}

SolveInfo ExplicitStepper::project_stage(FlowState& state, int stage)
{
    const auto& current = state.current();
    const auto& fields = current.level(0);
    const auto* guess = current.clock().step > 0 ? &fields.pressure : nullptr;
    if (stage == 0) {
        stage_.dt = stages() == 2 ? 0.5 * run_.dt : run_.dt;
        auto& rhs = diffusion_ ? diffusion_->rhs() : acceleration_;
        assemble(fields, state.velocity(0), current.boundary(), current.clock().time, rhs);
        auto& trial = state.edit_trial(0);
        SolveInfo info;
        if (diffusion_) {
            info = diffusion_->solve(state, acceleration_, trial, projection_, stage_);
        }
        // The accepted flux can carry a small divergence. Always project
        // the full predictor. Only reuse the inner pressure as a guess.
        const bool inner = info.diffusion_iterations > 0 && mesh_.metrics(0).has_nodes();
        predict_stage(fields, trial, current.boundary(), stage_.dt);
        info.add(projection_.apply(trial, stage_, inner ? &trial.pressure : guess));
        if (periodic_nodes(mesh_)) {
            conserve_momentum(
                mesh_, state.velocity(0), state.velocity(0), acceleration_, trial, stage_.dt, 1.);
        }
        return info;
    }

    // SSPRK(3,3) evaluates F at t, t+dt and t+dt/2. Its second stage is
    // 3/4 q^n + 1/4 (q1 + dt F1), its third 1/3 q^n + 2/3 (q2 + dt F2).
    // Midpoint goes directly from the half stage to q^n + dt F_half.
    const bool end_time = stage == 1 && run_.integrator == Integrator::rk3;
    const double time = (current.clock().step + (end_time ? 1.0 : 0.5)) * run_.dt;
    const auto& velocity = state.trial_velocity(0);
    assemble(state.trial(0), velocity, current.boundary(), time, acceleration_);
    auto& trial = state.edit_trial(0);
    const double weight = stages() == 2 ? 1.0 : (end_time ? 0.25 : 2.0 / 3.0);
    predict_stage(fields, trial, current.boundary(), run_.dt, weight);
    // The projected stage entering the blend is solenoidal. Scale the
    // pressure gradient by the same weight as the new acceleration.
    stage_.dt = weight * run_.dt;
    const auto info = end_time ? projection_.apply(trial, stage_, guess)
                               : projection_.increment(trial, stage_, fields.pressure);
    if (periodic_nodes(mesh_)) {
        conserve_momentum(mesh_, state.velocity(0), stages() == 2 ? state.velocity(0) : velocity,
                          acceleration_, trial, run_.dt, weight);
    }
    return info;
}

} // namespace avwis
