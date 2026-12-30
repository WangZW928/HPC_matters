// Tiny analytic fixtures. Read every local copy, including edges and corners,
// back to a host reference independent of the production halo kernels.
#include "execution/Launch.H"
#include "state/FlowState.H"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>

namespace {
using amrex::IntVect;
using Field = amrex::MultiFab;
namespace pd = amrex::ParallelDescriptor;

void require(bool ok)
{
    if (!ok) {
        amrex::Abort("boundary probe failed");
    }
}

template <class Check> void inspect(const Field& field, Check check)
{
    require(field.nGrow() == 1);
    for (amrex::MFIter it(field); it.isValid(); ++it) {
        const auto box = it.fabbox();
        amrex::FArrayBox copy(box, field.nComp(), amrex::The_Pinned_Arena());
        amrex::Gpu::dtoh_memcpy(
            copy.dataPtr(), field[it].dataPtr(), box.numPts() * field.nComp() * sizeof(double));
        const auto data = copy.const_array();
        for (amrex::Long n = 0; n < box.numPts(); ++n) {
            const auto p = box.atOffset(n);
            check(p, data);
        }
    }
}

struct Errors {
    double pressure = 0.0, flux = 0.0, velocity = 0.0, balance = 0.0;
    amrex::Long exterior = 0, interface = 0;
    static void compare(double& error, double a, double b)
    {
        require(std::isfinite(a) && std::isfinite(b));
        error = std::max(error, std::abs(a - b) / std::max(1.0, std::abs(b)));
    }
    void report(std::ostream& out) const
    {
        double values[]{pressure, flux, velocity, balance};
        amrex::Long counts[]{exterior, interface};
        pd::ReduceRealMax(values, 4);
        pd::ReduceLongSum(counts, 2);
        out << std::setprecision(17) << " pressure=" << values[0] << " flux=" << values[1]
            << " velocity=" << values[2] << " balance=" << values[3] << " exterior=" << counts[0]
            << " interface=" << counts[1];
    }
};

void seed(const avwis::Hierarchy& mesh, avwis::FlowState& state)
{
    state.begin_trial(0.5, 0.25);
    for (int lev = 0; lev <= 1; ++lev) {
        auto& fields = state.trial(lev);
        auto& pressure = fields.pressure;
        pressure.setBndry(std::numeric_limits<double>::quiet_NaN());
        for (amrex::MFIter it(pressure); it.isValid(); ++it) {
            const auto p = pressure.array(it);
            const auto m = mesh.metrics(lev).view(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const auto x = m.center(IntVect(i, j, k));
                p(i, j, k) = 1.0 + 2.0 * x[0] + 3.0 * x[1] + x[2];
            });
        }
        for (int d = 0; d < 3; ++d) {
            auto& f = fields.flux[d];
            f.setBndry(std::numeric_limits<double>::quiet_NaN());
            for (amrex::MFIter it(f); it.isValid(); ++it) {
                const auto q = f.array(it);
                const auto m = mesh.metrics(lev).view(it);
                amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j,
                                                                       int k) noexcept {
                    const IntVect p(i, j, k);
                    const auto x = m.node(p);
                    double u = d == 0 ? 0.25 + 0.5 * x[0] : (d == 1 ? 0.5 + 0.125 * x[1] : 0.75);
                    // Four different outlet donors, one in backflow.
                    if (!lev && !d && i == 7) {
                        u = k ? 0.25 * k : -1.0;
                    }
                    const auto area = m.area(d, p);
                    q(p) = u * area[d];
                });
            }
        }
    }
    require(state.refresh_trial());
    for (int lev = 0; lev < 2; ++lev) {
        require(state.trial_velocity(lev).is_finite(0, 3, 1));
    }
    for (int lev = 0; lev <= 1; ++lev) {
        const auto& f = state.trial(lev);
        require(f.pressure.is_finite(0, 1, 1));
        for (const auto& q : f.flux) {
            require(q.is_finite(0, 1, 1));
        }
    }
    require(state.finish_trial(true));
}

double y(int j, int r)
{
    constexpr double tau = 6.28318530717958647693;
    const double s = double(j) / (6 * r);
    return 3.0 * (s + 0.35 * std::sin(tau * s) / tau);
}

double ux(int i, int k, int r)
{
    if (r == 1) {
        if (i == 0) {
            return 1.0;
        }
        if (i == 7) {
            return k ? 0.25 * k : -1.0;
        }
        if (i == 8) {
            return 0.625 + 0.25 * k;
        }
    }
    // At the fine patch high edge the first exterior x-face lies halfway
    // between coarse faces 6 and 7. The latter has the nonuniform donor.
    if (r == 2 && i == 13) {
        return 0.5 * (1.0 + ux(7, k / 2, 1));
    }
    return 0.25 + 0.125 * i / r;
}

double uy(int j, int r)
{
    // At either wall the coarse normal flux has already been set to zero.
    if (r == 2 && (j == 1 || j == 11)) {
        const int wall = j == 1 ? 0 : 6;
        const int inside = j == 1 ? 1 : 5;
        return uy(inside, 1) * (y(j, 2) - y(wall, 1)) / (y(inside, 1) - y(wall, 1));
    }
    return r == 1 && (j == 0 || j == 6) ? 0.0 : 0.5 + 0.125 * y(j, r);
}

void channel_cells(const avwis::FlowState& state, int lev, Errors& errors)
{
    const int r = 1 << lev;
    inspect(state.current().level(lev).pressure, [&](IntVect p, auto data) {
        const auto i = std::clamp(p[0], 0, 8 * r - 1), j = std::clamp(p[1], 0, 6 * r - 1);
        const int k = (p[2] + 4 * r) % (4 * r);
        if (p[0] != i || p[1] != j) {
            ++errors.exterior;
        }
        if (lev && (i < 4 || i >= 12 || j < 2 || j >= 10 || k < 2 || k >= 6)) {
            ++errors.interface;
        }
        const double expected =
            1.0 + 0.5 * (i + 0.5) / r + 1.5 * (y(j, r) + y(j + 1, r)) + (k + 0.5) / r;
        Errors::compare(errors.pressure, data(p), expected);
    });
    inspect(state.velocity(lev), [&](IntVect p, auto data) {
        const auto i = std::clamp(p[0], 0, 8 * r - 1), j = std::clamp(p[1], 0, 6 * r - 1);
        const int k = (p[2] + 4 * r) % (4 * r);
        double x = 0.5 * (ux(i, k, r) + ux(i + 1, k, r)), v = 0.5 * (uy(j, r) + uy(j + 1, r)),
               z = 0.75;
        if (p[0] < 0) {
            x = 2.0 - x;
            v = -v;
            z = -z;
        }
        if (p[1] < 0) {
            v = -v;
        }
        if (p[1] >= 6 * r) {
            x = 1.0 - x;
            v = -v;
            z = -z;
        }
        Errors::compare(errors.velocity, data(p, 0), x);
        Errors::compare(errors.velocity, data(p, 1), v);
        Errors::compare(errors.velocity, data(p, 2), z);
    });
}

void channel_faces(const avwis::FlowState& state, int lev, Errors& errors)
{
    const int r = 1 << lev;
    for (int d = 0; d < 3; ++d) {
        inspect(state.current().level(lev).flux[d], [&](IntVect p, auto data) {
            const int i = std::clamp(p[0], 0, 8 * r - 1 + (d == 0));
            const int j = std::clamp(p[1], 0, 6 * r - 1 + (d == 1));
            const int k = (p[2] + 4 * r) % (4 * r);
            double v;
            if (d == 0) {
                v = ux(i, k, r);
                if (p[0] < 0) {
                    v = 2.0 - ux(1, k, r);
                }
                if (p[0] > 8 * r) {
                    v = 2.0 * v - ux(7, k, r);
                }
                if (p[1] >= 6 * r) {
                    v = 1.0 - v;
                }
                v *= (y(j + 1, r) - y(j, r)) / r;
            } else if (d == 1) {
                v = uy(j, r);
                if (p[1] < 0) {
                    v = -uy(1, r);
                }
                if (p[1] > 6 * r) {
                    v = -uy(5, r);
                }
                if (p[0] < 0) {
                    v = -v;
                }
                v *= 0.25 / (r * r);
            } else {
                v = 0.75 * 0.25 * (y(j + 1, r) - y(j, r)) / r;
                if (p[0] < 0) {
                    v = -v;
                }
                if (p[1] >= 6 * r) {
                    v = -v;
                }
            }
            Errors::compare(errors.flux, data(p), v);
        });
    }
}

avwis::BoundaryValue profile(int side, const avwis::BoundarySide& base, double t,
                             double tp) noexcept
{
    auto value = base.value;
    if (side == 0 && base.kind == avwis::BoundaryKind::inlet) {
        value.velocity[0] = 0.5 + t;
    }
    if (side == 1 && base.kind == avwis::BoundaryKind::pressure) {
        value.pressure = t >= 1.0 ? std::numeric_limits<double>::quiet_NaN() : value.pressure + tp;
    }
    return value;
}

void skew(const avwis::Inputs& in, const avwis::Hierarchy& mesh, Errors& errors)
{
    avwis::FlowState state(mesh, in, profile);
    state.begin_trial(0.5, 0.25);
    require(state.finish_trial(true));
    state.begin_trial(0.5, 0.75);
    require(!state.finish_trial(true));
    require(state.current().clock().time == 0.5 && state.previous()->clock().time == 0.0);
    inspect(state.current().level(0).pressure, [&](IntVect p, auto data) {
        Errors::compare(errors.pressure, data(p), p[0] == 8 ? -2.5 : 7.0);
    });
    inspect(state.previous()->level(0).pressure, [&](IntVect p, auto data) {
        Errors::compare(errors.pressure, data(p), p[0] == 8 ? -3.0 : 7.0);
    });
    inspect(state.velocity(0), [&](IntVect p, auto data) {
        if (p[0] != -1) {
            return;
        }
        ++errors.exterior;
        const double slopes[]{0.5, 0.0, 0.5, 1.0, 1.0, 0.0};
        const double s = in.grid_format == "grid" ? slopes[(p[1] + 6) % 6] : 0.5;
        const double u = 0.5 * (1.0 + s);
        const double a = 2.0 * (u - s) / (1.0 + s * s);
        Errors::compare(errors.velocity, data(p, 0), u - a);
        Errors::compare(errors.velocity, data(p, 1), 1.0 + s * a);
        Errors::compare(errors.velocity, data(p, 2), 0.5);
    });
    const auto& q = state.current().level(0).flux;
    for (int d = 0; d < 3; ++d) {
        inspect(q[d], [&](IntVect p, auto data) {
            const double slopes[]{0.5, 0.0, 0.5, 1.0, 1.0, 0.0};
            const double s = in.grid_format == "grid" ? slopes[(p[1] + 6) % 6] : 0.5;
            const double x = 0.5 * (1.0 - s) * (p[0] < 0 ? -1.0 : (p[0] == 0 ? 0.0 : 1.0));
            Errors::compare(errors.flux, data(p), d == 0 ? x : (d == 1 ? 0.25 : 0.0625));
        });
    }
}

avwis::BoundaryValue moving_wall(int, const avwis::BoundarySide&, double t, double) noexcept
{
    return {{0.0, t >= 1.0 ? 1.0e308 : t, 0.0}, 0.0};
}

void check(const avwis::Inputs& in, std::ostream& out)
{
    avwis::Hierarchy mesh(in);
    Errors errors;
    if (in.refined()) {
        avwis::FlowState state(mesh, in, profile);
        Errors::compare(errors.balance, state.current().budget().inflow, 6.0);
        seed(mesh, state);
        for (int lev = 0; lev < 2; ++lev) {
            channel_cells(state, lev, errors);
            channel_faces(state, lev, errors);
        }
        const auto b = state.current().budget();
        Errors::compare(errors.balance, b.correction, 0.625);
        Errors::compare(errors.balance, b.inflow, 12.0);
        Errors::compare(errors.balance, b.outflow, 12.0);
    } else if (in.boundary[0].kind == avwis::BoundaryKind::wall) {
        avwis::FlowState state(mesh, in, moving_wall);
        state.begin_trial(0.5, 0.25);
        require(state.finish_trial(true));
        const auto& before = state.velocity(0);
        state.begin_trial(0.5, 0.75);
        require(!state.finish_trial(true));
        require(state.current().clock().time == 0.5 && state.previous()->clock().time == 0.0);
        inspect(before, [&](IntVect p, auto data) {
            Errors::compare(errors.velocity, data(p, 1), p[0] < 0 ? 1.0 : 0.0);
            if (p[0] < 0) {
                ++errors.exterior;
            }
        });
        state.begin_trial(0.25, 0.625);
        require(state.finish_trial(true));
        inspect(state.velocity(0), [&](IntVect p, auto data) {
            Errors::compare(errors.velocity, data(p, 1), p[0] < 0 ? 1.5 : 0.0);
        });
        out << " recovered=1";
    } else {
        skew(in, mesh, errors);
    }
    errors.report(out);
}

} // namespace

int main(int argc, char** argv)
{
    return avwis::launch(argc, argv, "test_boundary", check);
}
