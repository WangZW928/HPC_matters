#include "diagnostics/Step.H"
#include "execution/Collective.H"
#include "execution/Launch.H"
#include "io/Fields.H"
#include "numerics/time/Explicit.H"
#include "Stress.H"
#include <string_view>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>
#include <AMReX_Utility.H>
#include <cmath>
#include <fstream>
#include <iomanip>

namespace {
namespace pd = amrex::ParallelDescriptor;

// Experimental seed, not a restart. Each component contains the velocity
// on the low faces of all cells. The two normal wall values are zero.
void seed(const avwis::Hierarchy& mesh, avwis::LevelFields& fields, const std::string& path)
{
    const auto box = mesh.Geom(0).Domain();
    const auto n = box.length();
    std::ifstream file;
    if (pd::IOProcessor()) {
        file.open(path, std::ios::binary);
    }
    const auto read = [&](double* data, int count) {
        int bad = 0;
        if (pd::IOProcessor()) {
            file.read(reinterpret_cast<char*>(data), count * sizeof(double));
            bad = !file;
        }
        pd::Bcast(&bad, 1, pd::IOProcessorNumber());
        if (bad) {
            throw avwis::CollectiveError("incomplete channel seed");
        }
        pd::Bcast(data, count, pd::IOProcessorNumber());
    };
    for (int d = 0; d < 3; ++d) {
        const auto& axis = mesh.metrics(0).axis(d);
        amrex::Vector<double> nodes(axis.size());
        read(nodes.data(), static_cast<int>(nodes.size()));
        avwis::reject_if_any(nodes != axis ? "channel seed grid mismatch" : "");
    }
    amrex::Vector<double> host(box.numPts());
    amrex::Gpu::DeviceVector<double> device(host.size());
    for (int d = 0; d < 3; ++d) {
        read(host.data(), static_cast<int>(host.size()));
        for (amrex::Long i = 0; i < box.numPts(); ++i) {
            if (!std::isfinite(host[i]) || (d == 1 && (i / n[0]) % n[1] == 0 && host[i] != 0.)) {
                // Every rank received the same seed before this check.
                throw avwis::CollectiveError("invalid channel seed velocity");
            }
        }
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.end(), device.begin());
        const auto* data = device.data();
        for (amrex::MFIter it(fields.flux[d]); it.isValid(); ++it) {
            const auto m = mesh.metrics(0).view(it);
            const auto q = fields.flux[d].array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                amrex::IntVect c(i, j, k);
                if (c[d] == n[d]) {
                    c[d] = 0;
                }
                const auto area = m.area(d, c);
                q(i, j, k) = area[d] * data[box.index(c)];
            });
        }
    }
    avwis::reject_if_any(pd::IOProcessor() && file.peek() != EOF ? "extra channel data" : "");
}

// The x width is uniform up to coordinate roundoff. Count one low x
// face per cell, weighted by its streamwise control-volume length.
double bulk_error(const avwis::Hierarchy& mesh, const avwis::LevelFields& fields)
{
    amrex::ReduceOps<amrex::ReduceOpSum> ops;
    amrex::ReduceData<double> data(ops);
    using Result = decltype(data)::Type;
    for (amrex::MFIter it(fields.pressure); it.isValid(); ++it) {
        const auto m = mesh.metrics(0).view(it);
        const auto q = fields.flux[0].const_array(it);
        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const amrex::IntVect c(i, j, k);
            // Subtract the unit-flow reference before summation. The
            // acceleration divides this small difference by the stage dt.
            const auto area = m.area(0, c);
            return {(q(c) - area[0]) * m.width(0, c)};
        });
    }
    double integral = amrex::get<0>(data.value(ops));
    pd::ReduceRealSum(integral);
    return integral / mesh.metrics(0).quality().volume;
}

double drive(const avwis::Hierarchy& mesh, avwis::LevelFields& fields)
{
    const double delta = -bulk_error(mesh, fields);
    for (amrex::MFIter it(fields.flux[0]); it.isValid(); ++it) {
        const auto m = mesh.metrics(0).view(it);
        const auto q = fields.flux[0].array(it);
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const auto area = m.area(0, amrex::IntVect(i, j, k));
            q(i, j, k) += delta * area[0];
        });
    }
    return delta;
}

enum class Model { molecular, les, wall };

// FlowState will impose the wall condition after initialization. Reject
// a penetrating restart before that overwrite can hide a bad input.
void check_walls(const amrex::MultiFab& flux, int ny)
{
    amrex::ReduceOps<amrex::ReduceOpMax> ops;
    amrex::ReduceData<int> data(ops);
    using Result = decltype(data)::Type;
    for (amrex::MFIter it(flux); it.isValid(); ++it) {
        const auto q = flux.const_array(it);
        for (int wall : {0, ny}) {
            auto slab = it.validbox();
            if (slab.smallEnd(1) > wall || slab.bigEnd(1) < wall) {
                continue;
            }
            slab.setSmall(1, wall).setBig(1, wall);
            ops.eval(slab, data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
                return {int(q(i, j, k) != 0.)};
            });
        }
    }
    avwis::reject_if_any(amrex::get<0>(data.value(ops)) > 0 ? "nonzero channel wall flux" : "");
}

// The edge interpolation assumes uniform periodic axes. Statistics also
// fold the two half channels about the plane y=1.
void check_axes(const avwis::Hierarchy& mesh)
{
    constexpr double pi = 3.14159265358979323846;
    const auto& m = mesh.metrics(0);
    const auto& y = m.axis(1);
    bool bad = y.size() < 5 || y.size() % 2 == 0 || y[0] != 0.;
    for (int j = 0; j < y.size(); ++j) {
        bad |= std::abs(y[j] + y[y.size() - 1 - j] - 2.) > 1.e-14;
    }
    for (int d : {0, 2}) {
        const auto& x = m.axis(d);
        const double dx = (d == 0 ? 8. : 3.) * pi / (x.size() - 1);
        for (int i = 0; i < x.size(); ++i) {
            bad |= std::abs(x[i] - i * dx) > 1.e-14;
        }
    }
    avwis::reject_if_any(bad ? "invalid channel axes" : "");
}

template <Model model> void channel(const avwis::Inputs& in, std::ostream& report)
{
    const auto& r = in.run;
    if (in.grid_format != "xyz" || in.periodic != avwis::Index{1, 0, 1}
        || in.boundary[2].value.velocity != avwis::Point{}
        || in.boundary[3].value.velocity != avwis::Point{}
        || r.integrator != avwis::Integrator::midpoint || r.dt != 1. / 256 || r.viscosity != .00035
        || r.user_source || r.initial != avwis::Initial::uniform || in.velocity != avwis::Point{}
        || r.force != avwis::Point{} || r.rate != avwis::Point{} || r.max_cfl != 0.
        || r.interval < 1 || (r.snapshot.empty() && r.checkpoint.empty())) {
        throw avwis::CollectiveError("expected channel180 midpoint experiment");
    }
    avwis::Hierarchy mesh(in);
    check_axes(mesh);
    constexpr const char* tag = model == Model::molecular ? "channel180-bulk1-v1"
                                : model == Model::les     ? "channel180-cs01-v1"
                                                          : "channel180-cs01-wall-v1";
    avwis::FieldIO io(tag);
    const auto initialize = [&](const avwis::Hierarchy& grid, int, avwis::LevelFields& fields,
                                avwis::Clock& clock) {
        if (r.restart.empty()) {
            seed(grid, fields, in.grid_file + ".seed");
        } else {
            io.load_checkpoint(grid, fields, clock, in);
            check_walls(fields.flux[1], in.cells[1]);
        }
    };
    avwis::FlowState state(mesh, {}, 0., 1, in.boundary, nullptr, initialize);
    amrex::MultiFab eddy;
    avwis::ExplicitStepper::FaceForce stress;
    if constexpr (model != Model::molecular) {
        eddy.define(mesh.boxArray(0), mesh.DistributionMap(0), 1, 1);
        stress = [&](const avwis::LevelFields& fields, amrex::MultiFab& rhs) {
            channel180::add_stress(mesh, fields, eddy, rhs, r.viscosity, model == Model::wall);
        };
    }
    avwis::ExplicitStepper stepper(mesh, r, in.boundary, stress);
    const avwis::MaxAndSums reduction;
    const auto check = [&](const avwis::LevelFields& fields, const amrex::MultiFab& velocity) {
        const auto b = avwis::measure(mesh, fields, velocity, reduction);
        if (!(b.divergence <= r.div_tol
              && std::abs(b.net_flux) <= r.div_tol * mesh.metrics(0).quality().volume
              && std::abs(bulk_error(mesh, fields)) < 1.e-11)) {
            throw avwis::CollectiveError("invalid channel balance");
        }
        return b;
    };
    check(state.current().level(0), state.velocity(0));
    const auto first = state.current().clock().step;
    for (amrex::Long s = first + 1; s <= r.steps; ++s) {
        const double start = amrex::second();
        state.begin_trial(r.dt, (s - .5) * r.dt, avwis::TrialStart::overwrite);
        avwis::SolveInfo info;
        avwis::Balance balance{};
        double delta = 0.;
        try {
            for (int stage = 0; stage < stepper.stages(); ++stage) {
                info.add(stepper.project_stage(state, stage));
                delta = drive(mesh, state.edit_trial(0));
                if (!state.refresh_trial()) {
                    throw avwis::CollectiveError("invalid channel stage");
                }
                balance = check(state.trial(0), state.trial_velocity(0));
            }
        } catch (const avwis::CollectiveError&) {
            state.finish_trial(false);
            throw;
        }
        if (!state.finish_trial(true)) {
            throw avwis::CollectiveError("channel step rejected");
        }
        if (s % r.interval == 0 || s == r.steps) {
            if (!r.snapshot.empty()) {
                io.save_fields(mesh, state, in, r.snapshot, false);
            }
            if (!r.checkpoint.empty()) {
                io.save_fields(mesh, state, in, r.checkpoint, true);
            }
        }
        if (s % r.log_interval == 0 || s == r.steps) {
            amrex::Gpu::streamSynchronizeAll();
            avwis::log_step(state.current(), balance, info, amrex::second() - start);
            amrex::Print() << std::setprecision(17) << "channel step=" << s
                           << " acceleration=" << delta / r.dt << '\n';
        }
    }
    report << " steps=" << state.current().clock().step << " bulk=" << std::setprecision(17)
           << 1. + bulk_error(mesh, state.current().level(0)) << " interval=" << r.interval
           << " box=" << in.max_grid_size << " rtol=" << r.rtol << " div_tol=" << r.div_tol
           << " max_iter=" << r.max_iter << " snapshot=" << !r.snapshot.empty()
           << " checkpoint=" << !r.checkpoint.empty()
           << " control=constant_bulk seed=" << (r.restart.empty() ? "mac_low_faces" : "checkpoint")
           << " start_step=" << first << " nx=" << in.cells[0] << " ny=" << in.cells[1]
           << " nz=" << in.cells[2] << " experiment=" << tag;
}
void reject_check(const avwis::Inputs&, std::ostream&)
{
    throw avwis::CollectiveError("channel180 requires --run");
}
} // namespace

int main(int argc, char** argv)
{
    if (argc > 1 && std::string_view(argv[1]) == "--les") {
        return avwis::launch(
            argc - 1, argv + 1, "channel180_les", reject_check, channel<Model::les>);
    }
    if (argc > 1 && std::string_view(argv[1]) == "--wall") {
        return avwis::launch(
            argc - 1, argv + 1, "channel180_wall", reject_check, channel<Model::wall>);
    }
    return avwis::launch(argc, argv, "channel180", reject_check, channel<Model::molecular>);
}
