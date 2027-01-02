#include "numerics/projection/Projection.H"
#include "numerics/operators/Momentum.H"
#include "numerics/time/Explicit.H"
#include "simulation/Run.H"
#include "execution/Collective.H"
#include "diagnostics/Step.H"
#include "conditions/Profiles.H"
#include "execution/Launch.H"
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>

namespace {

void expect_rejection(avwis::Projection& projection, avwis::LevelFields& trial,
                      const avwis::RunOptions& options, std::string_view reason)
{
    int rejected = 0;
    try {
        projection.apply(trial, options);
    } catch (const avwis::CollectiveError& error) {
        rejected = reason == error.what();
    }
    amrex::ParallelDescriptor::ReduceIntMin(rejected);
    if (!rejected) {
        throw avwis::CollectiveError("missing collective rejection for " + std::string(reason));
    }
}

void check_rejection(const avwis::Inputs& in)
{
    avwis::Hierarchy mesh(in);
    avwis::Projection projection(mesh);
    avwis::LevelFields trial(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    for (auto& flux : trial.flux) {
        flux.setVal(0.0);
    }

    // One interior y face produces opposite unit contributions. The prescribed
    // lower face adds an imbalance on just one rank of the channel fixture.
    auto& qy = trial.flux[1];
    const amrex::IntVect origin(0);
    const amrex::IntVect y(0, 1, 0);
    const auto reject = [&](double imbalance, std::string_view reason) {
        qy.setVal(1.0, amrex::Box(y, y, y), 0, 1);
        qy.setVal(imbalance, amrex::Box(origin, origin, y), 0, 1);
        expect_rejection(projection, trial, in.run, reason);
    };

    // N = 1024. This defect exceeds 1e-13 sqrt(N) but is below 1e-13 N.
    reject(1.e-11, "incompatible projection RHS");
    reject(std::numeric_limits<double>::quiet_NaN(), "nonfinite projection RHS");
    reject(std::numeric_limits<double>::infinity(), "nonfinite projection RHS");

    qy.setVal(0.0);
    trial.pressure.setVal(7.0);
    const auto result = projection.apply(trial, in.run);
    const double pressure = trial.pressure.norm0();
    if (result.iterations != 0 || result.relative_residual != 0.0 || pressure != 0.0) {
        throw avwis::CollectiveError("zero projection after rejection");
    }
}

void check_nonfinite()
{
    avwis::Inputs in;
    in.cells = {8, 8, 8};
    in.max_grid_size = 4;
    in.periodic = {1, 1, 1};
    avwis::Hierarchy mesh(in);
    avwis::LevelFields trial(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    amrex::MultiFab u(mesh.boxArray(0), mesh.DistributionMap(0), 3, 0);
    u.setVal(0.0);
    const bool last =
        amrex::ParallelDescriptor::MyProc() == amrex::ParallelDescriptor::NProcs() - 1;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (auto& q : trial.flux) {
        q.setVal(0.0);
    }
    if (last) {
        trial.flux[0].setVal(nan);
    }
    avwis::MaxAndSums reduction;
    const auto result = reduction.reduce(last ? nan : 1.0, 0.0, 0.0);
    const auto balance = avwis::measure(mesh, trial, u, reduction);
    if (!std::isinf(result[0]) || !std::isinf(balance.divergence)) {
        throw avwis::CollectiveError("lost nonfinite maximum");
    }
}

void check_guess(int axis, int n = 8)
{
    avwis::Inputs in;
    in.cells = {n, n, n};
    in.max_grid_size = n == 8 ? 4 : 8;
    in.periodic = {1, 1, 1};
    in.length[axis] = 0.125;
    // The short-axis conductance is 8/n. Hold dt times conductance at one.
    in.run.dt = n / 8.0;
    avwis::Hierarchy mesh(in);
    avwis::Projection projection(mesh);
    avwis::LevelFields trial(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    amrex::MultiFab previous(mesh.boxArray(0), mesh.DistributionMap(0), 1, 1);
    // Alternating pressures +1,-1 give flux corrections +2,-2 on successive faces.
    for (amrex::MFIter it(previous); it.isValid(); ++it) {
        const auto p = previous.array(it);
        amrex::ParallelFor(it.fabbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            p(i, j, k) = (amrex::IntVect(i, j, k)[axis] & 1) ? -1.0 : 1.0;
        });
    }
    const auto gradient = [&](double amplitude) {
        for (auto& q : trial.flux) {
            q.setVal(0.0);
        }
        auto& flux = trial.flux[axis];
        for (amrex::MFIter it(flux); it.isValid(); ++it) {
            const auto q = flux.array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                q(i, j, k) =
                    (amrex::IntVect(i, j, k)[axis] & 1) ? -2.0 * amplitude : 2.0 * amplitude;
            });
        }
    };
    // A vanishing increment must retain the full pressure. Also check a
    // nonzero increment with both signs of the gradient across Box seams.
    for (double amplitude : {1.0, -0.5}) {
        gradient(amplitude);
        const auto info = projection.increment(trial, in.run, previous);
        amrex::MultiFab::Saxpy(trial.pressure, -amplitude, previous, 0, 0, 1, 0);
        const double error = trial.pressure.norm0();
        const double flux = trial.flux[axis].norm0();
        if (info.pressure_reuses != 0 || (info.iterations == 0) != (amplitude == 1.0)
            || !(error <= 5.e-12 && flux <= 5.e-12)) {
            throw avwis::CollectiveError("incremental projection lost the pressure reference");
        }
    }
    if (axis == 1) {
        // A closed circulation plus a tiny internal face. After subtracting
        // the base gradient, 1 - 2^-55 rounds to 1 before cancellation.
        const auto circulate = [&]() {
            gradient(1.0);
            const auto set = [&](int dir, int i, int j, double value) {
                const amrex::IntVect face(i, j, 2);
                const auto node = amrex::IntVect::TheDimensionVector(dir);
                trial.flux[dir].setVal(value, amrex::Box(face, face, node), 0, 1);
            };
            set(0, 3, 2, 1.0);
            set(0, 3, 3, -1.0);
            set(1, 2, 3, -3.0);
            set(1, 3, 3, -1.0);
            set(0, 2, 2, 0x1p-55);
        };
        circulate();
        projection.apply(trial, in.run, &previous);
        circulate();
        const auto info = projection.increment(trial, in.run, previous);
        if (info.iterations < 1 || !(info.relative_residual <= in.run.rtol)) {
            throw avwis::CollectiveError("lost the internal flux perturbation");
        }
    }
    const auto project = [&](double amplitude, const amrex::MultiFab* guess, int reuses = 0) {
        gradient(amplitude);
        const auto result = projection.apply(trial, in.run, guess);
        const double error = trial.flux[axis].norm0();
        if (result.pressure_reuses != reuses || !(error <= 1.e-11 * std::abs(amplitude))) {
            throw avwis::CollectiveError("gradient recovery with pressure guess");
        }
        return result.iterations;
    };
    const auto exact = project(1.0, &previous, 1);
    project(0.0, &previous);
    project(-1.0, &previous);
    const auto cold = project(1.e-8, nullptr);
    const auto fallback = project(1.e-8, &previous);
    previous.setVal(std::numeric_limits<double>::quiet_NaN());
    const auto invalid = project(1.e-8, &previous);
    if (exact != 0 || cold < 1 || fallback != cold || invalid != cold) {
        throw avwis::CollectiveError("unexpected pressure guess selection");
    }
}

void check_thin_grid()
{
    // Two strongly coupled axes. The RHS varies only along the weak one.
    avwis::Inputs in;
    in.cells = {32, 32, 4};
    in.max_grid_size = 16;
    in.periodic = {1, 1, 1};
    in.run.dt = 1.0;
    avwis::Hierarchy mesh(in);
    avwis::Projection projection(mesh);
    avwis::LevelFields trial(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    trial.flux[0].setVal(0.0);
    trial.flux[1].setVal(0.0);
    auto& flux = trial.flux[2];
    for (amrex::MFIter it(flux); it.isValid(); ++it) {
        const auto q = flux.array(it);
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            q(i, j, k) = (k & 1) ? -1.0 / 128 : 1.0 / 128;
        });
    }
    const auto result = projection.apply(trial, in.run);
    const auto speed = flux.norm0() * 1024;
    const auto pressure = trial.pressure.norm0();
    if (result.iterations == 0 || !(std::abs(pressure - 1.0) < 5.e-12 && speed < 5.e-12)) {
        throw avwis::CollectiveError("weak-direction gradient recovery on thin grid");
    }
}

void check_face_cancellation(int small, bool three_scales = false)
{
    avwis::Inputs in;
    in.cells = {4, 4, 4};
    in.length = {0x1p-20, 0x1p-20, 0x1p-20};
    in.max_grid_size = 2;
    in.periodic = {1, 1, 1};
    in.run.dt = three_scales ? 0x1p-85 : 0x1p-26;
    in.run.steps = 1;
    const auto seed = [small, three_scales](
                          const avwis::Hierarchy&, int, avwis::LevelFields& fields, avwis::Clock&) {
        const int a = (small + 1) % 3;
        const int b = (small + 2) % 3;
        for (int d = 0; d < 3; ++d) {
            for (amrex::MFIter it(fields.flux[d]); it.isValid(); ++it) {
                const auto q = fields.flux[d].array(it);
                amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j,
                                                                       int k) noexcept {
                    const amrex::IntVect p(i, j, k);
                    const bool odd = (p[a] + p[b]) & 1;
                    // In even columns, 2^12,-2^-44,-2^12,2^-44 leave
                    // opposite partial sums that can both swallow 2^-99.
                    const double large = odd ? (three_scales ? 0x1p12 : -0x1p-44) : 0x1p-44;
                    const double tiny = three_scales && odd ? 0. : 0x1p-99;
                    q(p) = d == small ? ((p[small] & 1) ? -tiny : tiny) : (d == a ? large : -large);
                });
            }
        }
    };
    avwis::Hierarchy mesh(in);
    avwis::FlowState state(mesh, {}, 0., 1, in.boundary, nullptr, seed);
    avwis::MaxAndSums reduction;
    const auto balance =
        avwis::measure(mesh, state.current().level(0), state.velocity(0), reduction);
    // Two opposite large differences cancel. The remaining 2^-98 per cell
    // divided by the volume 2^-66 exceeds the default divergence limit.
    if (balance.divergence != 0x1p-32 || balance.net_flux != 0.) {
        throw avwis::CollectiveError("lost small flux difference");
    }
    bool rejected = false;
    try {
        avwis::evolve(mesh, state, in);
    } catch (const avwis::CollectiveError& error) {
        rejected = std::string_view(error.what()) == "invalid initial mass or divergence";
    }
    if (!rejected || state.current().clock().step != 0 || state.previous()) {
        throw avwis::CollectiveError("accepted divergent initial field");
    }
    avwis::Projection projection(mesh);
    state.begin_trial(in.run.dt, 0.5 * in.run.dt);
    const auto info = projection.apply(state.edit_trial(0), in.run);
    if (!state.refresh_trial() || info.iterations == 0) {
        throw avwis::CollectiveError("projection missed small flux difference");
    }
    // In the three-scale case some corrections are below one ulp of
    // the stored transverse flux. Check a nonzero solve and the actual field.
    const auto after = avwis::measure(mesh, state.trial(0), state.trial_velocity(0), reduction);
    if (!(three_scales ? after.divergence < balance.divergence
                       : after.divergence <= in.run.div_tol)) {
        throw avwis::CollectiveError("incorrect correction of small flux difference");
    }
    state.finish_trial(false);
    const auto restored =
        avwis::measure(mesh, state.current().level(0), state.velocity(0), reduction);
    if (restored.divergence != balance.divergence || restored.net_flux != 0.
        || state.current().clock().step != 0 || state.previous()) {
        throw avwis::CollectiveError("rejected correction changed initial state");
    }
}

void check_partial_overflow()
{
    avwis::Inputs in;
    in.cells = {4, 4, 4};
    in.length = {4., 4., 4.};
    in.periodic = {1, 1, 1};
    in.max_grid_size = 2;
    in.run.dt = 1.;
    avwis::Hierarchy mesh(in);
    avwis::LevelFields fields(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    for (int d = 0; d < 3; ++d) {
        for (amrex::MFIter it(fields.flux[d]); it.isValid(); ++it) {
            const auto q = fields.flux[d].array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                // Three consecutive positive terms overflow before cancellation.
                constexpr double a = 0x1.8p1022;
                const double x = ((i + k) & 1) ? -a : a;
                q(i, j, k) = d == 0 ? x : (d == 1 ? a : -x);
            });
        }
    }
    amrex::MultiFab velocity(mesh.boxArray(0), mesh.DistributionMap(0), 3, 0);
    velocity.setVal(0.);
    const avwis::MaxAndSums reduction;
    const auto balance = avwis::measure(mesh, fields, velocity, reduction);
    avwis::Projection projection(mesh);
    if (balance.divergence != 0. || balance.net_flux != 0.
        || projection.apply(fields, in.run).iterations != 0) {
        throw avwis::CollectiveError("overflow of compatible fluxes");
    }
}

// A moving lid generates a nontrivial first projection from exact rest.
// Force rejection at the stage check, then reuse the same state.
void check_stage_rollback()
{
    avwis::Inputs in;
    in.cells = {8, 8, 4};
    in.max_grid_size = 4;
    in.periodic = {0, 0, 1};
    for (int s = 0; s < 4; ++s) {
        in.boundary[s].kind = avwis::BoundaryKind::wall;
    }
    in.boundary[3].value.velocity[0] = 1.;
    in.run.dt = .001;
    in.run.viscosity = .01;
    in.run.steps = 1;
    avwis::Hierarchy mesh(in);
    avwis::FlowState state(mesh, in);
    auto strict = in;
    strict.run.div_tol = 0x1p-90;
    bool rejected = false;
    try {
        avwis::evolve(mesh, state, strict);
    } catch (const avwis::CollectiveError& error) {
        rejected = std::string_view(error.what())
                   == "rejected at step=0 mass or divergence outside tolerance";
    }
    const auto& clock = state.current().clock();
    const auto& fields = state.current().level(0);
    if (!rejected || state.previous() || clock.step || clock.time != 0. || clock.dt != 0.
        || clock.pressure_time != 0. || fields.pressure.norm0() != 0.) {
        throw avwis::CollectiveError("stage rejection changed accepted state");
    }
    for (int d = 0; d < 3; ++d) {
        if (fields.flux[d].norm0() != 0. || state.velocity(0).norm0(d) != 0.) {
            throw avwis::CollectiveError("stage rejection changed accepted velocity");
        }
    }
    avwis::evolve(mesh, state, in);
    if (state.current().clock().step != 1 || !state.previous()
        || state.previous()->clock().step != 0) {
        throw avwis::CollectiveError("failed retry after stage rejection");
    }
}

void check_cancellation(int box_size)
{
    avwis::Inputs in;
    in.cells = {32, 32, 32};
    in.periodic = {1, 1, 1};
    in.max_grid_size = box_size;
    in.run.dt = 1.0;
    avwis::Hierarchy mesh(in);
    avwis::Projection projection(mesh);
    avwis::LevelFields trial(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    trial.flux[0].setVal(0.0);
    trial.flux[1].setVal(0.0);

    // Four slabs give RHS values -1, -eps, 1, eps. All differences are exact,
    // but a serial sum loses the second slab once the partial sum reaches -8192.
    auto& qz = trial.flux[2];
    for (amrex::MFIter it(qz); it.isValid(); ++it) {
        const auto q = qz.array(it);
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            constexpr double eps = 0x1p-46;
            if (k <= 8) {
                q(i, j, k) = k;
            } else if (k <= 16) {
                q(i, j, k) = 8 + (k - 8) * eps;
            } else if (k <= 24) {
                q(i, j, k) = 24 - k + 8 * eps;
            } else {
                q(i, j, k) = (32 - k) * eps;
            }
        });
    }
    const auto result = projection.apply(trial, in.run);
    if (result.iterations < 1 || !(result.relative_residual <= in.run.rtol)) {
        throw avwis::CollectiveError("compatible periodic projection failed");
    }
}

void check_rank_cancellation(double offset)
{
    avwis::Inputs in;
    in.cells = {32, 64, 32};
    in.periodic = {1, 0, 1};
    in.max_grid_size = 32;
    in.run.dt = 1.0;
    avwis::Hierarchy mesh(in);
    avwis::Projection projection(mesh);
    avwis::LevelFields trial(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    trial.flux[0].setVal(0.0);
    trial.flux[2].setVal(0.0);
    auto& qy = trial.flux[1];
    for (amrex::MFIter it(qy); it.isValid(); ++it) {
        const auto q = qy.array(it);
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            // For offset 0 the defect is part of a term near -1. For offset 1
            // it is a separate small term. The exact sum exceeds 2.56e-11 in both.
            constexpr double delta = 29.0 * 0x1p-40;
            if (i == 0 && k == 0 && (j == 0 || j == 64)) {
                q(i, j, k) = j == 0 ? offset + delta : offset;
            } else {
                q(i, j, k) = amrex::min(j, 64 - j);
            }
        });
    }
    expect_rejection(projection, trial, in.run, "incompatible projection RHS");
}

// A constant internal pressure difference has a known flux in all directions.
// Keep an odd weak axis on the fine level to exercise the last row of a color.
void check_segmented_lines(int axis, bool odd_rows)
{
    avwis::Inputs in;
    in.cells = {12, 14, 18};
    in.max_grid_size = 8;
    if (odd_rows) {
        const int weak = axis == 2 ? 1 : 2;
        in.cells = {16, 16, 16};
        in.cells[weak] = 13;
        in.length[3 - axis - weak] = 0.5;
    }
    in.length[axis] = 0.25;
    in.run.dt = 1.;
    avwis::Hierarchy mesh(in);
    avwis::Projection projection(mesh);
    avwis::LevelFields fields(mesh.boxArray(0), mesh.DistributionMap(0), 1);
    const double step[]{1., -2., 3.};
    for (int d = 0; d < 3; ++d) {
        const int end = in.cells[d];
        const int a = (d + 1) % 3;
        const int b = (d + 2) % 3;
        const double gradient = step[d] * (in.length[a] / in.cells[a])
                                * (in.length[b] / in.cells[b]) / (in.length[d] / end);
        for (amrex::MFIter it(fields.flux[d]); it.isValid(); ++it) {
            const auto q = fields.flux[d].array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const int f = amrex::IntVect(i, j, k)[d];
                q(i, j, k) = f == 0 || f == end ? 0. : gradient;
            });
        }
    }
    const auto info = projection.apply(fields, in.run);
    // Projection corrects valid faces. The trial refresh owns the halo exchange.
    for (const auto& q : fields.flux) {
        if (info.iterations < 1 || !(info.relative_residual <= in.run.rtol) || !q.is_finite(0, 1, 0)
            || !(q.norm0() < 1.e-10)) {
            throw avwis::CollectiveError("split line gradient recovery failed");
        }
    }
}

// Exercise the entry points independently of the manufactured wave's input checks.
void check_mapped_walls()
{
    avwis::Inputs in;
    in.cells = {8, 8, 8};
    in.max_grid_size = 4;
    in.shear = 0.25;
    in.periodic = {1, 0, 1};
    avwis::Hierarchy mesh(in);
    const auto& boxes = mesh.boxArray(0);
    const auto& owners = mesh.DistributionMap(0);
    avwis::LevelFields fields(boxes, owners, 1);
    avwis::LevelFields predicted(boxes, owners, 1);
    for (auto& q : fields.flux) {
        q.setVal(0.);
    }
    amrex::MultiFab velocity(boxes, owners, 3, 1);
    amrex::MultiFab rhs(boxes, owners, 3, 1);
    velocity.setVal(0.);
    rhs.setVal(0.);
    const auto must_reject = [](auto call) {
        int rejected = 0;
        try {
            call();
        } catch (const avwis::CollectiveError& error) {
            rejected = std::string_view(error.what()).find("mapped momentum requires") == 0;
        }
        amrex::ParallelDescriptor::ReduceIntMin(rejected);
        if (!rejected) {
            throw avwis::CollectiveError("allowed mapped wall stencil");
        }
    };
    must_reject([&] {
        avwis::momentum(mesh, fields, velocity, in.boundary, 0., rhs, in.run);
    });
    must_reject([&] {
        avwis::predict(mesh, rhs, fields, predicted, 1.);
    });
}

void check_affine_domain()
{
    avwis::Inputs in;
    in.cells = {16, 16, 4};
    in.max_grid_size = 8;
    in.periodic = {1, 1, 1};
    in.length = {1.125, 1.0, 1.0};
    in.shear = 0.15;
    avwis::Hierarchy mesh(in);
    avwis::Projection projection(mesh);
    int rejected = 0;
    try {
        avwis::ExplicitStepper integrator(mesh, in.run, in.boundary);
    } catch (const avwis::CollectiveError& error) {
        rejected = std::string_view(error.what()) == "momentum requires an orthogonal grid";
    }
    amrex::ParallelDescriptor::ReduceIntMin(rejected);
    if (!rejected) {
        throw avwis::CollectiveError("allowed skew momentum");
    }
    in.origin[0] = 0x1p47;
    avwis::Hierarchy translated(in);
    rejected = 0;
    try {
        avwis::Projection invalid(translated);
    } catch (const avwis::CollectiveError& error) {
        rejected =
            std::string_view(error.what()) == "affine projection requires uniform stored spacing";
    }
    amrex::ParallelDescriptor::ReduceIntMin(rejected);
    if (!rejected) {
        throw avwis::CollectiveError("allowed quantized shear metrics");
    }
}

void check_schedule(avwis::Inputs in)
{
    avwis::Hierarchy mesh(in);
    avwis::FlowState state(mesh, in);
    const bool serial = amrex::ParallelDescriptor::NProcs() == 1;
    for (int field = 0; field < (serial ? 3 : 20); ++field) {
        auto test = in;
        if (serial || amrex::ParallelDescriptor::MyProc() != 0) {
            if (field == 0) {
                test.run.dt = serial ? 0.0 : 0.5 * in.run.dt;
            } else if (field == 1) {
                test.run.steps = serial ? -1 : in.run.steps + 1;
            } else if (field == 2) {
                test.run.log_interval = serial ? 0 : 2;
            } else if (field == 3) {
                test.run.integrator = avwis::Integrator::midpoint;
            } else if (field == 4) {
                test.run.integrator = avwis::Integrator::rk3;
            } else if (field == 5) {
                test.run.max_cfl = 0.2;
            } else if (field == 6) {
                test.run.viscosity = in.run.viscosity == 0.0 ? 0.1 : 0.0;
            } else if (field == 7) {
                test.run.max_iter = in.run.max_iter == 1 ? 2 : 1;
            } else if (field == 8) {
                test.run.rtol *= 0.5;
            } else if (field == 9) {
                test.run.div_tol *= 0.5;
            } else if (field == 10) {
                test.run.snapshot = "rank-local-snapshot";
            } else if (field == 11) {
                test.run.checkpoint = "rank-local-checkpoint";
            } else if (field < 15) {
                test.run.force[field - 12] += 1.;
            } else if (field < 18) {
                test.run.rate[field - 15] += 1.;
            } else if (field == 18) {
                test.run.user_source = !in.run.user_source;
            } else {
                test.run.bulk += 1.;
            }
        }
        int rejected = 0;
        try {
            avwis::evolve(mesh, state, test);
        } catch (const avwis::CollectiveError& error) {
            rejected = std::string_view(error.what()) == "invalid or inconsistent fixed schedule";
        }
        amrex::ParallelDescriptor::ReduceIntMin(rejected);
        if (!rejected || state.current().clock().step != 0 || state.previous()) {
            throw avwis::CollectiveError("fixed schedule changed the accepted state");
        }
    }
}

void check_callback(const avwis::Inputs& in)
{
    avwis::Hierarchy mesh(in);
    const bool root = amrex::ParallelDescriptor::IOProcessor();
    const avwis::BoundaryFunction sample = [](int, const avwis::BoundarySide& side, double,
                                              double) noexcept {
        return side.value;
    };
    avwis::FlowState sampled(mesh, in, sample);
    auto output = in;
    output.run.checkpoint = "invalid-callback";
    output.run.steps = 0;
    bool blocked = false;
    try {
        avwis::evolve(mesh, sampled, output);
    } catch (const avwis::CollectiveError& error) {
        blocked = std::string_view(error.what()) == "invalid or inconsistent fixed schedule";
    }
    if (!blocked || sampled.current().clock().step != 0) {
        throw avwis::CollectiveError("permitted checkpoint of a boundary callback");
    }
#ifdef AVWIS_HDF5
    for (int mode = 0; mode < 3; ++mode) {
        if (mode && amrex::ParallelDescriptor::NProcs() == 1) {
            break;
        }
        const bool checkpoint = mode == 0 || (mode == 1 ? root : !root);
        const auto expected =
            mode ? "inconsistent field output mode" : "cannot checkpoint a boundary callback";
        int denied = 0;
        try {
            avwis::FieldIO{}.save_fields(mesh, sampled, in, output.run.checkpoint, checkpoint);
        } catch (const avwis::CollectiveError& error) {
            denied = std::string_view(error.what()) == expected;
        }
        amrex::ParallelDescriptor::ReduceIntMin(denied);
        if (!denied) {
            throw avwis::CollectiveError("inconsistent rejection of field output");
        }
    }
#endif
    if (amrex::ParallelDescriptor::NProcs() == 1) {
        return;
    }
    for (int mode = 0; mode < 4; ++mode) {
        auto boundary = in.boundary;
        if (mode == 2 && root) {
            boundary[3].value.velocity[0] += 1.;
        }
        avwis::InitialField seed;
        if (mode == 3 && root) {
            seed = [](const avwis::Hierarchy&, int, avwis::LevelFields&, avwis::Clock&) {};
        }
        const bool enabled = mode == 0 ? root : (mode == 1 && !root);
        int rejected = 0;
        try {
            avwis::FlowState state(mesh, {}, 0., 1, boundary, enabled ? sample : nullptr, seed);
        } catch (const avwis::CollectiveError& error) {
            rejected =
                std::string_view(error.what()) == "inconsistent boundary or callback configuration";
        }
        amrex::ParallelDescriptor::ReduceIntMin(rejected);
        if (!rejected) {
            throw avwis::CollectiveError("accepted inconsistent boundary or callback");
        }
    }
}

// Rotate a quadratic tangential velocity between two wall orientations.
// u_z = 2 + s(1-s), so both walls have speed 2 and d²u_z/ds² = -2.
void check_wall(int axis)
{
    avwis::Inputs in;
    in.cells = {8, 8, 8};
    in.max_grid_size = 4;
    in.periodic = {1, 1, 1};
    in.periodic[axis] = 0;
    in.run.viscosity = 0.5;
    for (int s = 2 * axis; s < 2 * axis + 2; ++s) {
        in.boundary[s].kind = avwis::BoundaryKind::wall;
        in.boundary[s].value.velocity[2] = 2.0;
    }
    avwis::Hierarchy mesh(in);
    const auto seed = [axis](
                          const avwis::Hierarchy&, int, avwis::LevelFields& fields, avwis::Clock&) {
        auto& flux = fields.flux[2];
        for (amrex::MFIter it(flux); it.isValid(); ++it) {
            const auto q = flux.array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const double s = ((axis == 0 ? i : j) + 0.5) / 8.0;
                q(i, j, k) = (2.0 + s * (1.0 - s)) / 64.0;
            });
        }
    };
    avwis::FlowState state(mesh, {}, 0.0, 1, in.boundary, nullptr, seed);
    amrex::MultiFab rhs(mesh.boxArray(0), mesh.DistributionMap(0), 3, 1);
    avwis::momentum(mesh, state, rhs, in.run);
    rhs.plus(1.0, 2, 1, 0);
    const double error = rhs.norm0(2);
    if (rhs.contains_nan(2, 1, 0) || !(error < 1.e-12)) {
        throw avwis::CollectiveError("tangential momentum error on wall axis "
                                     + std::to_string(axis) + ": " + std::to_string(error));
    }

    // The same quadratic has face acceleration -1 on the complete dual volume.
    in.run.steps = 1;
    in.run.dt = 0.001;
    avwis::evolve(mesh, state, in);
    const auto& last = state.current().level(0).flux;
    const auto& first = state.previous()->level(0).flux;
    amrex::MultiFab change(last[2].boxArray(), last[2].DistributionMap(), 1, 0);
    amrex::MultiFab::LinComb(change, 64.0, last[2], 0, -64.0, first[2], 0, 0, 1, 0);
    change.plus(in.run.dt, 0, 1, 0);
    if (!(change.norm0() < 1.e-12 && last[axis].norm0() == 0.0)) {
        throw avwis::CollectiveError("incorrect tangential face diffusion at a moving wall");
    }
}

// Each normal pair cancels in the reconstruction, even though the face
// velocities have unit amplitude. Each of two axes contributes -4/h^2.
void check_checkerboard(avwis::Integrator method, int x, double dt, double nu)
{
    avwis::Inputs in;
    in.cells = {8, 8, 8};
    in.periodic = {1, 1, 1};
    in.max_grid_size = 4;
    in.run.integrator = method;
    in.run.viscosity = nu;
    in.run.dt = dt;
    in.run.steps = 2;
    const int y = (x + 1) % 3;
    const auto seed = [=](const avwis::Hierarchy&, int, avwis::LevelFields& fields, avwis::Clock&) {
        for (int d = 0; d < 3; ++d) {
            const double amplitude = (d == x ? 1.0 : d == y ? -1.0 : 0.0) / 64.0;
            auto& flux = fields.flux[d];
            for (amrex::MFIter it(flux); it.isValid(); ++it) {
                const auto q = flux.array(it);
                amrex::ParallelFor(
                    it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        const amrex::IntVect f(i, j, k);
                        q(f) = ((f[x] + f[y]) & 1) ? -amplitude : amplitude;
                    });
            }
        }
    };
    avwis::Hierarchy mesh(in);
    avwis::FlowState state(mesh, {}, 0.0, 1, in.boundary, nullptr, seed);
    avwis::LevelFields initial(mesh.boxArray(0), mesh.DistributionMap(0), 0);
    avwis::Clock clock;
    seed(mesh, 0, initial, clock);
    avwis::evolve(mesh, state, in);

    const double z = -8.0 * 64.0 * nu * dt;
    double gain = 1.0 + z;
    if (method == avwis::Integrator::midpoint) {
        gain += z * z / 2.0;
    } else if (method == avwis::Integrator::rk3) {
        gain += z * z / 2.0 + z * z * z / 6.0;
    } else if (method == avwis::Integrator::imex) {
        gain = (1.0 + 0.5 * z) / (1.0 - 0.5 * z);
    }
    for (int d = 0; d < 3; ++d) {
        auto& diff = initial.flux[d];
        const auto& first = state.previous()->level(0).flux[d];
        const auto& last = state.current().level(0).flux[d];
        for (const auto* actual : {&first, &last}) {
            amrex::MultiFab::LinComb(diff, gain, diff, 0, -1.0, *actual, 0, 0, 1, 0);
            if (diff.contains_nan() || !(64.0 * diff.norm0() < 5.e-12)) {
                throw avwis::CollectiveError("incorrect face-mode amplification");
            }
            amrex::MultiFab::Copy(diff, *actual, 0, 0, 1, 0);
        }
    }
}

void check(const avwis::Inputs& in, std::ostream&)
{
    if (std::getenv("AVWIS_TEST_TWO_RANKS") && amrex::ParallelDescriptor::NProcs() != 2) {
        throw avwis::CollectiveError("expected two MPI ranks");
    }
    const double nodes[]{0, 0.25, 0.5, 1.0 - 0x1p-53, 1};
    avwis::MetricView metrics;
    metrics.axis[1] = nodes;
    metrics.extent[1] = 4;
    if (avwis::profiles::parabolic(metrics, 1, 3) != 6.0 * 0x1p-54) {
        throw avwis::CollectiveError("lost upper half-cell width");
    }
    check_rejection(in);
    check_nonfinite();
    check_thin_grid();
    check_face_cancellation(2, true);
    check_partial_overflow();
    check_stage_rollback();
    for (int d = 0; d < 3; ++d) {
        check_face_cancellation(d);
        check_guess(d);
        check_segmented_lines(d, false);
        check_segmented_lines(d, true);
    }
    check_guess(1, 16);
    check_guess(1, 32);
    check_cancellation(32);
    check_cancellation(8);
    check_rank_cancellation(0.0);
    check_rank_cancellation(1.0);
    check_schedule(in);
    check_callback(in);
    check_affine_domain();
    check_mapped_walls();
    check_wall(0);
    check_wall(1);
    using avwis::Integrator;
    check_checkerboard(Integrator::euler, 0, 0.001, 0.1);
    check_checkerboard(Integrator::midpoint, 1, 0.001, 0.1);
    check_checkerboard(Integrator::rk3, 2, 0.001, 0.1);
    check_checkerboard(Integrator::imex, 0, 0.08, 0.1);
    check_checkerboard(Integrator::imex, 1, 0.001, 0.0);
}

} // namespace

int main(int argc, char** argv)
{
    return avwis::launch(argc, argv, "test_projection", check);
}
