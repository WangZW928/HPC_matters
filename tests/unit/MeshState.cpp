#include "execution/Launch.H"
#include "execution/Collective.H"
#include "state/FlowState.H"

#include <AMReX_Reduce.H>
#include <AMReX_iMultiFab.H>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {

using amrex::IntVect;
using amrex::RealVect;
using Faces = amrex::GpuArray<amrex::Array4<const double>, 3>;

AMREX_GPU_HOST_DEVICE double error(double value, double expected) noexcept
{
    if (!amrex::Math::isfinite(value)) {
        return 1.0e30;
    }
    return std::abs(value - expected) / amrex::max(1.0, std::abs(expected));
}

AMREX_GPU_HOST_DEVICE double error(RealVect value, RealVect expected) noexcept
{
    double e = 0.0;
    for (int d = 0; d < 3; ++d) {
        e = amrex::max(e, error(value[d], expected[d]));
    }
    return e;
}

// Independent exact maps for the fixtures, including a bilinear (warped) x-face.
struct Reference {
    bool stretched;
    bool warped;
    int scale;

    AMREX_GPU_HOST_DEVICE RealVect point(IntVect p) const noexcept
    {
        const double x = double(p[0]) / (8 * scale);
        const double y = double(p[1]) / (6 * scale);
        const double z = double(p[2]) / (4 * scale);
        constexpr double tau = 6.28318530717958647693;
        const double h = 3.0 * (stretched ? y + 0.35 * std::sin(tau * y) / tau : y);
        const double shift = stretched ? 0.2 * h : (warped ? 0.25 * y * z : 0.0);
        return {1.0 + 2.0 * x + shift, -2.0 + h, 4.0 + 4.0 * z};
    }

    AMREX_GPU_HOST_DEVICE double dy(IntVect p) const noexcept
    {
        const RealVect high = point(p + IntVect(0, 1, 0));
        const RealVect low = point(p);
        return high[1] - low[1];
    }

    AMREX_GPU_HOST_DEVICE double volume(IntVect p) const noexcept
    {
        return 0.25 * dy(p) / (scale * scale);
    }

    AMREX_GPU_HOST_DEVICE RealVect area(IntVect p, int d) const noexcept
    {
        const double dx = 0.25 / scale;
        const double dz = 1.0 / scale;
        if (d == 1) {
            return {0.0, dx * dz, 0.0};
        }
        if (d == 2) {
            return {0.0, 0.0, dx * dy(p)};
        }
        const double a = dy(p) * dz;
        const double sy = warped ? 0.25 * (p[2] + 0.5) / (4 * scale * 3) : (stretched ? 0.2 : 0.0);
        const double sz = warped ? 0.25 * (p[1] + 0.5) / (6 * scale * 4) : 0.0;
        return {a, -a * sy, -a * sz};
    }
};

AMREX_GPU_HOST_DEVICE double flux(RealVect s) noexcept
{
    return s[0] - 2.0 * s[1] + 0.5 * s[2];
}

AMREX_GPU_HOST_DEVICE RealVect check_children(avwis::MetricView m, Faces q, IntVect p,
                                              Reference parent) noexcept
{
    double volume = 0.0;
    for (int b = 0; b < 8; ++b) {
        volume += m.volume(p + IntVect(b & 1, (b >> 1) & 1, (b >> 2) & 1));
    }
    RealVect errors(error(volume, parent.volume(p / 2)), 0.0, 0.0);
    for (int d = 0; d < 3; ++d) {
        const auto u = IntVect::TheDimensionVector((d + 1) % 3);
        const auto v = IntVect::TheDimensionVector((d + 2) % 3);
        for (int side = 0; side <= 2; side += 2) {
            const IntVect face = p + IntVect::TheDimensionVector(d) * side;
            const RealVect s = parent.area(face / 2, d);
            RealVect area(0.0);
            double flow = 0.0;
            for (int b = 0; b < 4; ++b) {
                const auto r = face + u * (b & 1) + v * (b >> 1);
                area += m.area(d, r);
                flow += q[d](r);
            }
            errors[1] = amrex::max(errors[1], error(area, s));
            errors[2] = amrex::max(errors[2], error(flow, flux(s)));
        }
    }
    return errors;
}

struct Measurements {
    double field;
    double volume;
    double area;
    double flux;
    amrex::Long parents;
};

Measurements check_initial(const avwis::Inputs& in, const avwis::Hierarchy& mesh,
                           const avwis::FlowState& state, bool history = false)
{
    using Max = amrex::ReduceOpMax;
    amrex::ReduceOps<Max, Max, Max, Max, amrex::ReduceOpSum> ops;
    amrex::ReduceData<double, double, double, double, amrex::Long> data(ops);
    using Result = decltype(data)::Type;
    for (int lev = 0; lev <= mesh.finestLevel(); ++lev) {
        const auto& f = (history ? *state.previous() : state.current()).level(lev);
        const auto& velocity = state.velocity(lev);
        const Reference ref{in.grid_format == "analytic",
                            in.grid_format == "grid" || in.grid_format == "binary", 1 << lev};
        for (amrex::MFIter it(f.pressure); it.isValid(); ++it) {
            const auto m = mesh.metrics(lev).view(it);
            const auto pressure = f.pressure.const_array(it);
            const auto u = velocity.const_array(it);
            Faces q;
            for (int d = 0; d < 3; ++d) {
                q[d] = f.flux[d].const_array(it);
            }
            ops.eval(
                it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
                    const IntVect p(i, j, k);
                    double e = error(pressure(p), 7.0);
                    RealVect center(0.0);
                    for (int b = 0; b < 8; ++b) {
                        const IntVect r = p + IntVect(b & 1, (b >> 1) & 1, (b >> 2) & 1);
                        center += ref.point(r) * 0.125;
                        e = amrex::max(e, error(m.node(r), ref.point(r)));
                    }
                    e = amrex::max(
                        e, error(m.center(p), center), error(m.volume(p), ref.volume(p)));
                    if (!history) {
                        e = amrex::max(e, error(RealVect(u(p, 0), u(p, 1), u(p, 2)),
                                                RealVect(1.0, -2.0, 0.5)));
                    }
                    for (int d = 0; d < 3; ++d) {
                        for (int side = 0; side < 2; ++side) {
                            const IntVect r = p + IntVect::TheDimensionVector(d) * side;
                            const RealVect s = ref.area(r, d);
                            e = amrex::max(e, error(m.area(d, r), s), error(q[d](r), flux(s)));
                        }
                    }
                    if (lev && ((i | j | k) & 1) == 0) {
                        const auto r = check_children(m, q, p, Reference{ref.stretched, false, 1});
                        return {e, r[0], r[1], r[2], 1L};
                    }
                    return {e, 0.0, 0.0, 0.0, 0L};
                });
        }
    }
    const auto values = data.value(ops);
    return {amrex::get<0>(values), amrex::get<1>(values), amrex::get<2>(values),
            amrex::get<3>(values), amrex::get<4>(values)};
}

void require(bool ok)
{
    if (!ok) {
        throw std::invalid_argument("unexpected trial or history state");
    }
}

void change_trial(avwis::FlowState& state, const avwis::Hierarchy& mesh)
{
    for (int lev = 0; lev < 2; ++lev) {
        auto& f = state.edit_trial(lev);
        for (amrex::MFIter it(f.pressure); it.isValid(); ++it) {
            const auto a = f.pressure.array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                a(i, j, k) = lev ? 1.0 + 4.0 * (j % 2) : -3.0;
            });
        }
        for (int d = 0; d < 3; ++d) {
            auto& q = f.flux[d];
            const auto mask = q.OwnerMask(mesh.Geom(lev).periodicity());
            for (amrex::MFIter it(q); it.isValid(); ++it) {
                const auto owner = mask->const_array(it);
                const auto a = q.array(it);
                amrex::ParallelFor(
                    it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        a(i, j, k) = owner(i, j, k) ? double(lev * (d + 1)) : -100.0;
                    });
            }
        }
    }
}

double check_restricted(const avwis::Snapshot& snap, const amrex::Box& patch)
{
    amrex::ReduceOps<amrex::ReduceOpMax> ops;
    amrex::ReduceData<double> data(ops);
    using Result = decltype(data)::Type;
    const auto& f = snap.level(0);
    for (amrex::MFIter it(f.pressure); it.isValid(); ++it) {
        const auto a = f.pressure.const_array(it);
        ops.eval(it.fabbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            if (j < 0 || j >= 6) {
                return {0.0};
            } // physical ghosts
            const IntVect p(i, j, k);
            const Reference fine{true, false, 2};
            const double low = fine.dy(p * 2);
            const double high = fine.dy(p * 2 + IntVect(0, 1, 0));
            const double expected = patch.contains(p) ? 1.0 + 4.0 * high / (low + high) : -3.0;
            return {error(a(p), expected)};
        });
    }
    for (int d = 0; d < 3; ++d) {
        const auto faces = amrex::surroundingNodes(patch, d);
        for (amrex::MFIter it(f.flux[d]); it.isValid(); ++it) {
            const auto a = f.flux[d].const_array(it);
            ops.eval(
                it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
                    return {
                        error(a(i, j, k), faces.contains(IntVect(i, j, k)) ? 4.0 * (d + 1) : 0.0)};
                });
        }
    }
    const auto& fine = snap.level(1).pressure;
    for (amrex::MFIter it(fine); it.isValid(); ++it) {
        const auto a = fine.const_array(it);
        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            return {error(a(i, j, k), 1.0 + 4.0 * (j % 2))};
        });
    }
    // Check every copy on level 1, even those not used for coarse restriction.
    for (int d = 0; d < 3; ++d) {
        const auto& q = snap.level(1).flux[d];
        for (amrex::MFIter it(q); it.isValid(); ++it) {
            const auto a = q.const_array(it);
            ops.eval(
                it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
                    return {error(a(i, j, k), double(d + 1))};
                });
        }
    }
    return amrex::get<0>(data.value(ops));
}

double check_trials(const avwis::Inputs& in, const avwis::Hierarchy& mesh, avwis::FlowState& state,
                    int& rollbacks)
{
    require(!state.previous());
    bool caught = false;
    try {
        state.begin_trial(amrex::ParallelDescriptor::MyProc()
                              ? 0.5
                              : (amrex::ParallelDescriptor::NProcs() == 1 ? 0.0 : 0.25),
                          0.0);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    require(caught);

    state.begin_trial(0.25, 0.125);
    change_trial(state, mesh);
    require(!state.finish_trial(amrex::ParallelDescriptor::MyProc() != 0));
    require(!state.previous() && state.current().clock().step == 0);
    double e = check_initial(in, mesh, state).field;
    ++rollbacks;

    state.begin_trial(0.25, 0.125);
    change_trial(state, mesh);
    require(state.finish_trial(true));
    require(state.previous() && state.previous()->clock().time == 0.0);
    e = std::max(e, check_restricted(state.current(), mesh.covered()));
    state.velocity(0);

    state.begin_trial(0.5, 0.5);
    require(state.refresh_trial());
    // Exactly one rank poisons a valid cell, including in the one-box layout.
    if (amrex::ParallelDescriptor::MyProc() == mesh.DistributionMap(0)[0]) {
        state.edit_trial(0).pressure.setVal(std::numeric_limits<double>::quiet_NaN(), 0, 1, 0);
    }
    require(!state.finish_trial(true));
    require(state.previous() && state.previous()->clock().step == 0
            && state.current().clock().pressure_time == 0.125);
    e = std::max(e, check_initial(in, mesh, state, true).field);
    e = std::max(e, check_restricted(state.current(), mesh.covered()));
    ++rollbacks;

    state.begin_trial(0.5, 0.5);
    for (int lev = 0; lev < 2; ++lev) {
        for (auto& q : state.edit_trial(lev).flux) {
            q.setVal(0.0, 0, 1, 0);
        }
    }
    require(state.finish_trial(true));
    const auto now = state.current().clock();
    require(now.step == 2 && now.time == 0.75 && now.dt == 0.5 && now.pressure_time == 0.5);
    require(state.previous()->clock().time == 0.25);
    e = std::max(e, check_restricted(*state.previous(), mesh.covered()));
    for (int lev = 0; lev < 2; ++lev) {
        const auto& u = state.velocity(lev);
        require(u.is_finite());
        for (int d = 0; d < 3; ++d) {
            e = std::max(e, u.norm0(d));
        }
    }
    state.begin_trial(0.25, 0.875);
    require(state.finish_trial(true) && state.previous()->clock().step == 2);
    require(state.current().clock().time == 1.0);
    return e;
}

void check(const avwis::Inputs& in, std::ostream& out)
{
    avwis::Hierarchy mesh(in);
    avwis::FlowState state(mesh, in.velocity, in.pressure);
    auto measured = check_initial(in, mesh, state);
    const bool trials = in.refined() && in.grid_format == "analytic";
    int rollbacks = 0;
    double errors[]{measured.field, measured.volume, measured.area, measured.flux, 0.0};
    if (trials) {
        errors[4] = check_trials(in, mesh, state, rollbacks);
    }
    amrex::ParallelDescriptor::ReduceRealMax(errors, 5);
    amrex::ParallelDescriptor::ReduceLongSum(measured.parents);
    amrex::ParallelDescriptor::ReduceIntMin(rollbacks);
    out << std::setprecision(17) << " field_error=" << errors[0] << " volume_error=" << errors[1]
        << " area_error=" << errors[2] << " flux_error=" << errors[3]
        << " state_error=" << errors[4] << " parents=" << measured.parents
        << " rollbacks=" << rollbacks << " trials=" << trials;
}

void local_failure(const avwis::Inputs&, std::ostream&)
{
    if (amrex::ParallelDescriptor::MyProc() == 1) {
        throw std::invalid_argument("injected local failure");
    }
    amrex::ParallelDescriptor::
        Barrier(); // A catch-time reduction or a lone Finalize would hang here.
}

int rejection_rank = -1;

void agreed_failure(const avwis::Inputs&, std::ostream&)
{
    rejection_rank = amrex::ParallelDescriptor::MyProc();
    avwis::reject_if_any(rejection_rank == 1 ? "injected collective rejection" : "");
}

} // namespace

int main(int argc, char** argv)
{
    char option[] = "--check";
    if (argc > 1) {
        const std::string_view mode(argv[1]);
        if (mode == "--local-failure" || mode == "--agreed-failure") {
            argv[1] = option;
            if (mode == "--local-failure") {
                return avwis::launch(argc, argv, "test_local_failure", local_failure);
            }
            const int rc = avwis::launch(argc, argv, "test_agreed_failure", agreed_failure);
            // Only a normal return through Finalize can emit this marker.
            std::cout << ("returned rank=" + std::to_string(rejection_rank)
                          + " rc=" + std::to_string(rc) + "\n");
            // Report the actual launch status in-band. A nonzero probe exit
            // can make the launcher kill peers before forwarding their output.
            return rc == 2 ? 0 : 1;
        }
    }
    return avwis::launch(argc, argv, "test_mesh_state", check);
}
