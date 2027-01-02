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
    double pressure = 0.0;
    double flux = 0.0;
    double velocity = 0.0;
    double balance = 0.0;
    amrex::Long exterior = 0;
    amrex::Long interface = 0;
    static void compare(double& error, double a, double b)
    {
        require(std::isfinite(a) && std::isfinite(b));
        error = std::max(error, std::abs(a - b) / std::max(1.0, std::abs(b)));
    }
    void report(std::ostream& out) const
    {
        double values[]{pressure, flux, velocity, balance};
        amrex::Long counts[]{exterior, interface};
        amrex::ParallelDescriptor::ReduceRealMax(values, 4);
        amrex::ParallelDescriptor::ReduceLongSum(counts, 2);
        out << std::setprecision(17) << " pressure=" << values[0] << " flux=" << values[1]
            << " velocity=" << values[2] << " balance=" << values[3] << " exterior=" << counts[0]
            << " interface=" << counts[1];
    }
};

void seed(const avwis::Hierarchy& mesh, avwis::FlowState& state)
{
    state.begin_trial(0.5, 0.25);
    for (int lev = 0; lev <= 1; ++lev) {
        auto& fields = state.edit_trial(lev);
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
                    const auto center = d == 2 ? m.center(IntVect(i, j, 0)) : amrex::RealVect(0.0);
                    double u = d == 0 ? 0.25 + 0.5 * x[0]
                                      : (d == 1 ? 0.5 + 0.125 * x[1] : 0.75 + center[1]);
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
        const int c = k / 2;
        const int a = (c + 3) % 4;
        const int b = (c + 1) % 4;
        const double slope = (ux(7, b, 1) - ux(7, a, 1)) / 2.0;
        return 0.5 * (1.0 + ux(7, c, 1) + (k % 2 ? 0.25 : -0.25) * slope);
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
        const auto i = std::clamp(p[0], 0, 8 * r - 1);
        const auto j = std::clamp(p[1], 0, 6 * r - 1);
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
        const auto i = std::clamp(p[0], 0, 8 * r - 1);
        const auto j = std::clamp(p[1], 0, 6 * r - 1);
        const int k = (p[2] + 4 * r) % (4 * r);
        double velocity_x = 0.5 * (ux(i, k, r) + ux(i + 1, k, r));
        double velocity_y = 0.5 * (uy(j, r) + uy(j + 1, r));
        double velocity_z = 0.75 + 0.5 * (y(j, r) + y(j + 1, r));
        if (p[0] < 0) {
            velocity_x = 2.0 - velocity_x;
            velocity_y = -velocity_y;
            velocity_z = -velocity_z;
        }
        if (p[1] < 0) {
            velocity_y = -velocity_y;
        }
        if (p[1] >= 6 * r) {
            velocity_x = p[0] < 0 ? 2.0 - velocity_x : 1.0 - velocity_x;
            velocity_y = -velocity_y;
            velocity_z = -velocity_z;
        }
        Errors::compare(errors.velocity, data(p, 0), velocity_x);
        Errors::compare(errors.velocity, data(p, 1), velocity_y);
        Errors::compare(errors.velocity, data(p, 2), velocity_z);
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
                    v = p[0] < 0 ? ux(1, k, r) : (p[0] > 8 * r ? ux(7, k, r) : 1.0 - v);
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
                v = (0.75 + 0.5 * (y(j, r) + y(j + 1, r))) * 0.25 * (y(j + 1, r) - y(j, r)) / r;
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
            const auto reflected_y = [&](int j) {
                const double slope = in.grid_format == "grid" ? slopes[(j + 6) % 6] : 0.5;
                return 1.0 + slope * (1.0 - slope) / (1.0 + slope * slope);
            };
            const double y_velocity =
                p[0] < 0 ? 0.5 * (reflected_y(p[1] - 1) + reflected_y(p[1])) : 1.0;
            Errors::compare(
                errors.flux, data(p), d == 0 ? x : (d == 1 ? 0.25 * y_velocity : 0.0625));
        });
    }
}

avwis::BoundaryValue moving_wall(int, const avwis::BoundarySide&, double t, double) noexcept
{
    return {{0.0, t >= 1.0 ? 1.0e308 : t, 0.0}, 0.0};
}

void clipped_outlet(const avwis::Inputs& in, const avwis::Hierarchy& mesh, Errors& errors)
{
    auto config = in;
    config.boundary[0].value.velocity[0] = 0.1;
    avwis::FlowState state(mesh, config);
    seed(mesh, state);
    const auto budget = state.current().budget();
    Errors::compare(errors.balance, budget.inflow, 1.2);
    Errors::compare(errors.balance, budget.outflow, 1.2);
    // Extrapolated velocities [0,.25,.5,.75]. Only the last two
    // remain active. Their mean over the entire outlet must be .1.
    Errors::compare(errors.balance, budget.correction, -0.425);
    inspect(state.current().level(0).flux[0], [&](IntVect p, auto data) {
        if (p[0] != 8 || p[1] < 0 || p[1] >= 6) {
            return;
        }
        const double speed = std::max(0.0, 0.25 * ((p[2] + 4) % 4) - 0.425);
        Errors::compare(errors.balance, data(p), speed * (y(p[1] + 1, 1) - y(p[1], 1)));
        require(data(p) >= 0.0);
    });
    config.boundary[0].value.velocity[0] = 0.0;
    avwis::FlowState closed(mesh, config);
    seed(mesh, closed);
    Errors::compare(errors.balance, closed.current().budget().correction, -0.75);
    inspect(closed.current().level(0).flux[0], [&](IntVect p, auto data) {
        if (p[0] == 8 && p[1] >= 0 && p[1] < 6) {
            require(data(p) == 0.0);
        }
    });
}

void outlet_distribution(int box_size, Errors& errors)
{
    avwis::Inputs in;
    in.cells = {4, 4, 4};
    in.length = {4, 4, 4};
    in.periodic = {0, 1, 1};
    in.max_grid_size = box_size;
    in.boundary[0].kind = avwis::BoundaryKind::inlet;
    in.boundary[1].kind = avwis::BoundaryKind::balance;
    avwis::Hierarchy mesh(in);
    // The exact mean prediction is 2^54 + 3. Rounding that mean before
    // clipping can shut faces that should carry a positive flux.
    for (int split : {1, 3}) {
        const double excess = split == 1 ? 4.0 : 12.0;
        const double base = split == 1 ? 0.25 : 0.5;
        in.boundary[0].value.velocity[0] = 3.0 + base;
        avwis::FlowState state(mesh, in);
        state.begin_trial(0.5, 0.25);
        auto& flux = state.edit_trial(0).flux[0];
        for (amrex::MFIter it(flux); it.isValid(); ++it) {
            const auto q = flux.array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                if (i == 3) {
                    q(i, j, k) = 0x1p54 + (j >= split ? excess : 0.0);
                }
            });
        }
        require(state.finish_trial(true));
        inspect(state.current().level(0).flux[0], [&](IntVect p, auto data) {
            if (p[0] == 4 && p[1] >= 0 && p[1] < 4 && p[2] >= 0 && p[2] < 4) {
                Errors::compare(errors.balance, data(p), base + (p[1] >= split ? excess : 0.0));
            }
        });
    }
}

void uniform_outlet(int box_size, Errors& errors, int rows, double area, double target)
{
    avwis::Inputs in;
    in.cells = {4, rows, 4};
    in.length = {4, rows * area, 4};
    in.periodic = {0, 1, 1};
    in.max_grid_size = box_size;
    avwis::Hierarchy mesh(in);
    for (int side : {0, 1}) {
        const double sign = side ? 1.0 : -1.0;
        in.velocity[0] = sign * (0x1p54 + 4.0);
        in.boundary[side].kind = avwis::BoundaryKind::balance;
        in.boundary[1 - side].kind = avwis::BoundaryKind::inlet;
        in.boundary[1 - side].value.velocity[0] = sign * target;
        avwis::FlowState state(mesh, in);
        Errors::compare(
            errors.balance, state.current().budget().outflow / (4 * rows * area * target), 1.0);
        inspect(state.current().level(0).flux[0], [&](IntVect p, auto data) {
            if (p[0] == side * 4 && p[1] >= 0 && p[1] < rows && p[2] >= 0 && p[2] < 4) {
                Errors::compare(errors.balance, data(p) / (area * target), sign);
            }
        });
        in.boundary = {};
    }
}

void wall_band(avwis::Inputs in, Errors& errors, double length, double speed)
{
    for (auto& v : in.length) {
        v *= length;
    }
    in.periodic = {1, 0, 1};
    in.refine_lo = {0, 0, 0};
    in.refine_hi = {8, 3, 4};
    in.boundary = {};
    in.boundary[2].kind = in.boundary[3].kind = avwis::BoundaryKind::wall;
    in.velocity = {};
    in.pressure = std::numeric_limits<double>::denorm_min();
    avwis::Hierarchy mesh(in);
    avwis::FlowState state(mesh, in);
    state.begin_trial(0.1, 0.05);
    for (int level = 0; level < 2; ++level) {
        auto& flux = state.edit_trial(level).flux[0];
        for (amrex::MFIter it(flux); it.isValid(); ++it) {
            auto q = flux.array(it);
            const auto m = mesh.metrics(level).view(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect face(i, j, k);
                const auto area = m.area(0, face);
                q(face) = area[0] * speed * (0.5 * (m.axis[1][j] + m.axis[1][j + 1]) / length);
            });
        }
    }
    require(state.finish_trial(true));
    for (int lev = 0; lev < 2; ++lev) {
        inspect(state.current().level(lev).pressure, [&](IntVect p, auto data) {
            require(data(p) == in.pressure);
        });
    }
    inspect(state.velocity(1), [&](IntVect p, auto data) {
        const int j = p[1];
        const double center = j < 0 ? -0.5 * y(1, 2) : 0.5 * (y(j, 2) + y(j + 1, 2));
        Errors::compare(errors.velocity, data(p, 0) / speed, center);
        Errors::compare(errors.velocity, data(p, 1), 0.0);
        Errors::compare(errors.velocity, data(p, 2), 0.0);
    });
    inspect(state.current().level(1).flux[0], [&](IntVect p, auto data) {
        const int j = p[1];
        const double a = j < 0 ? -y(1, 2) : y(j, 2);
        const double b = y(j + 1, 2);
        Errors::compare(errors.flux, data(p) / (length * length * speed), 0.25 * (b * b - a * a));
    });
}

void wall_flux(const avwis::FlowState& wall, Errors& errors)
{
    inspect(wall.current().level(0).flux[1], [&](IntVect p, auto data) {
        if (p[0] == -1 && p[1] == 0) {
            ++errors.exterior;
            Errors::compare(errors.flux, data(p), 0.0);
            Errors::compare(errors.flux, data(p - IntVect(0, 1, 0)), -data(p + IntVect(0, 1, 0)));
        }
    });
}

void corners(avwis::Inputs in, Errors& errors)
{
    in.refine_lo = {};
    in.refine_hi = {};
    in.boundary = {};
    in.boundary[0] = {avwis::BoundaryKind::pressure, {{}, 2.0}};
    in.boundary[2] = {avwis::BoundaryKind::pressure, {{}, 5.0}};
    in.shear = 0.5;
    in.velocity = {1, 1, 0};
    avwis::Hierarchy mesh(in);
    avwis::FlowState pressure(mesh, in);
    inspect(pressure.current().level(0).pressure, [&](IntVect p, auto data) {
        if (p[0] == -1 && p[1] == -1) {
            Errors::compare(errors.pressure, data(p), 7.0);
        }
    });
    in.boundary[0].kind = avwis::BoundaryKind::slip;
    in.boundary[2].kind = avwis::BoundaryKind::wall;
    avwis::FlowState wall(mesh, in);
    inspect(wall.velocity(0), [&](IntVect p, auto data) {
        if (p[0] == -1 && p[1] == -1) {
            Errors::compare(errors.velocity, data(p, 0), -0.1);
            Errors::compare(errors.velocity, data(p, 1), -0.7);
        }
    });
    wall_flux(wall, errors);
    in.boundary[2].kind = avwis::BoundaryKind::slip;
    avwis::FlowState slip(mesh, in);
    // At the low-low corner u=(.5,.5,0). The two Householder products
    // average to (2*(nx.ny)^2-1) times the in-plane identity.
    inspect(slip.velocity(0), [&](IntVect p, auto data) {
        if (p[0] == -1 && p[1] == -1) {
            Errors::compare(errors.velocity, data(p, 0), -0.3);
            Errors::compare(errors.velocity, data(p, 1), -0.3);
        }
    });
}

void check(const avwis::Inputs& in, std::ostream& out)
{
    avwis::Hierarchy mesh(in);
    Errors errors;
    if (in.refined()) {
        avwis::FlowState state(mesh, in, profile);
        Errors::compare(errors.balance, state.current().budget().inflow, 6.0);
        seed(mesh, state);
        clipped_outlet(in, mesh, errors);
        outlet_distribution(in.max_grid_size / 2, errors);
        // Half-area faces can all close at once. Area three also makes
        // the velocity inferred from stored flux inexact.
        uniform_outlet(in.max_grid_size, errors, 6, 0.5, 1.0);
        uniform_outlet(in.max_grid_size / 2, errors, 4, 3.0, 0x1p-21 + 0x1p-54);
        wall_band(in, errors, 1.0, 1.0);
        wall_band(in, errors, 1.0e100, 1.0e20);
        corners(in, errors);
        for (int lev = 0; lev < 2; ++lev) {
            channel_cells(state, lev, errors);
            channel_faces(state, lev, errors);
        }
        const auto b = state.current().budget();
        Errors::compare(errors.balance, b.correction, 0.625);
        Errors::compare(errors.balance, b.inflow, 12.0);
        Errors::compare(errors.balance, b.outflow, 12.0);
    } else if (in.grid_format == "grid" && in.boundary[2].kind == avwis::BoundaryKind::wall) {
        avwis::FlowState state(mesh, in);
        wall_flux(state, errors);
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
