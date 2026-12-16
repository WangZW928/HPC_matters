#include "NasaBumpDiagnostics.H"
#include "NasaBumpWork.H"

#include "AVWiSGeneralAdvance.H"
#include "AVWiSLegacyGrid.H"
#include "AVWiSGeneralMomentum.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <fstream>
#include <optional>
#include <limits>
#include <sstream>
#include <type_traits>
#include <stdexcept>

namespace {
using namespace amrex;
using Faces = Array<MultiFab,3>;
constexpr char const* flux_names[]{"flux_i", "flux_j", "flux_k"};

void load_faces(std::string const& path, Faces& faces, Geometry const& geometry)
{
    std::ifstream input;
    if (ParallelDescriptor::IOProcessor()) input.open(path);
    for (int d = 0; d < 3; ++d) {
        Box const face_domain = convert(geometry.Domain(), IntVect::TheDimensionVector(d));
        FArrayBox table(face_domain, 1, The_Pinned_Arena());
        int ready = 1;
        if (ParallelDescriptor::IOProcessor()) {
            for (Long n = 0; n < table.size(); ++n) {
                if (!(input >> table.dataPtr()[n]) || !std::isfinite(table.dataPtr()[n])) {
                    ready = 0;
                    break;
                }
            }
            if (d == 2) {
                input >> std::ws;
                ready = ready && input.eof();
            }
        }
        ParallelDescriptor::Bcast(&ready, 1, ParallelDescriptor::IOProcessorNumber());
        if (!ready) throw std::runtime_error("invalid shared initial face file");
        ParallelDescriptor::Bcast(table.dataPtr(), table.size(), ParallelDescriptor::IOProcessorNumber());
        for (MFIter mfi(faces[d]); mfi.isValid(); ++mfi) {
            FArrayBox host(mfi.validbox(), 1, The_Pinned_Arena());
            host.copy<RunOn::Host>(table, mfi.validbox(), 0, mfi.validbox(), 0, 1);
            Gpu::htod_memcpy(faces[d][mfi].dataPtr(), host.dataPtr(), host.size()*sizeof(Real));
        }
        faces[d].OverrideSync(geometry.periodicity());
    }
}

void dump(std::ostream& out, MultiFab const& field, Box const& box)
{
    DistributionMapping const io(Vector<int>{ParallelDescriptor::IOProcessorNumber()});
    MultiFab gathered(BoxArray(box), io, field.nComp(), 0);
    gathered.ParallelCopy(field, 0, 0, field.nComp(), 0, 0);
    Gpu::streamSynchronize();
    if (!ParallelDescriptor::IOProcessor()) return;
    FArrayBox host(box, field.nComp(), The_Pinned_Arena());
    Gpu::dtoh_memcpy(host.dataPtr(), gathered[0].dataPtr(), host.size()*sizeof(Real));
    out << '[';
    for (Long n = 0; n < host.size(); ++n) {
        if (n) out << ',';
        out << host.dataPtr()[n];
    }
    out << ']';
}

Real wall_speed(MultiFab const& velocity, Box const& domain)
{
    MultiFab wall_error(velocity.boxArray(), velocity.DistributionMap(), 1, 0);
    int const top = domain.bigEnd(1);
    for (MFIter mfi(wall_error); mfi.isValid(); ++mfi) {
        auto const v = velocity.const_array(mfi);
        auto const out = wall_error.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            Real speed_sq = 0;
            if (j == 0 || j == top) {
                int const ghost = j == 0 ? -1 : top + 1;
                for (int d = 0; d < 3; ++d) {
                    Real const component = Real(0.5) * (v(i,j,k,d) + v(i,ghost,k,d));
                    speed_sq += component * component;
                }
            }
            out(i,j,k) = speed_sq;
        });
    }
    return std::sqrt(wall_error.norm0(0));
}

void write_snapshot(std::ostream& out, GeneralAdvanceState const& state, Box const& domain)
{
    bool const io = ParallelDescriptor::IOProcessor();
    if (io) {
        out << "{\"step\":" << state.step << ",\"velocity_time\":" << state.time
            << ",\"pressure_time\":";
        if (state.step == 0) out << "null";
        else out << state.pressure_time;
        out << ",\"velocity\":";
    }
    dump(out, state.velocity, domain);
    if (io) out << ",\"pressure\":";
    dump(out, state.pressure, domain);
    for (int d = 0; d < 3; ++d) {
        if (io) out << ",\"" << flux_names[d] << "\":";
        dump(out, *state.flux[d], convert(domain, IntVect::TheDimensionVector(d)));
    }
    // Gather just the two physical boundary ghost traces, using the adjacent
    // valid cell's box as the unique owner of each trace sample.
    auto const& u = state.velocity;
    MultiFab trace(u.boxArray(), u.DistributionMap(), 3, 0);
    if (io) out << ",\"wall_ghost_velocity\":[";
    for (int s = 0; s < 2; ++s) {
        int const j_wall = s == 0 ? domain.smallEnd(1) : domain.bigEnd(1);
        int const j_ghost = j_wall+(s == 0 ? -1 : 1);
        Box plane = domain;
        plane.setRange(1, j_wall, 1);
        for (MFIter mfi(trace); mfi.isValid(); ++mfi) {
            Box const box = mfi.validbox() & plane;
            if (!box.ok()) continue;
            auto const velocity = u.const_array(mfi);
            auto const dest = trace.array(mfi);
            ParallelFor(box, 3, [=] AMREX_GPU_DEVICE (int i, int j, int k, int d) {
                dest(i,j,k,d) = velocity(i,j_ghost,k,d);
            });
        }
        if (io && s > 0) out << ',';
        dump(out, trace, plane);
    }
    if (io) out << "]}";
}

std::string read_solver_options(ParmParse const& input, GeneralAdvanceOptions& options,
                                bool vwis_incremental)
{
    options.divergence_tolerance = 1e-9;
    options.pressure.max_iterations = 3000;
    if (vwis_incremental) {
        options.relative_tolerance = 1e-13;
        options.absolute_tolerance = 1e-15;
        options.pressure.relative_tolerance = 1e-12;
        options.pressure.absolute_tolerance = 1e-13;
    }
#ifdef AVWIS_HAVE_NORMAL_LDLT
    std::string preconditioner = "normal_ldlt";
#else
    std::string preconditioner = "diagonal";
#endif
    input.query("relative_tolerance", options.relative_tolerance);
    input.query("absolute_tolerance", options.absolute_tolerance);
    input.query("max_iterations", options.max_iterations);
    input.query("pressure_relative_tolerance", options.pressure.relative_tolerance);
    input.query("pressure_absolute_tolerance", options.pressure.absolute_tolerance);
    input.query("pressure_max_iterations", options.pressure.max_iterations);
    input.query("pressure_preconditioner", preconditioner);
    if (preconditioner == "diagonal") {
        options.pressure.preconditioner = GeneralPressurePreconditioner::Diagonal;
    } else if (preconditioner == "geometric_mg") {
        options.pressure.preconditioner = GeneralPressurePreconditioner::GeometricMG;
#ifdef AVWIS_HAVE_NORMAL_LDLT
    } else if (preconditioner == "normal_ldlt") {
        options.pressure.preconditioner = GeneralPressurePreconditioner::NormalLDLT;
#endif
#ifdef AVWIS_HAVE_BOOMERAMG
    } else if (preconditioner == "boomer_amg") {
        options.pressure.preconditioner = GeneralPressurePreconditioner::BoomerAMG;
#endif
    } else {
        throw std::invalid_argument("unknown or unavailable channel pressure preconditioner");
    }
    auto const valid = [](Real a, Real r, int iterations) {
        return std::isfinite(a) && a >= 0 && std::isfinite(r) && r >= 0 && r < 1 &&
               (a > 0 || r > 0) && iterations > 0;
    };
    if (!valid(options.absolute_tolerance, options.relative_tolerance, options.max_iterations) ||
        !valid(options.pressure.absolute_tolerance, options.pressure.relative_tolerance,
               options.pressure.max_iterations)) {
        throw std::invalid_argument("invalid channel solver tolerances or iteration limits");
    }
    return preconditioner;
}

void run(std::string const& grid_file, std::string const& initial_file,
         std::string const& output, Real dt, Real viscosity, int steps, int box_size,
         bool vwis_stencil, bool vwis_incremental, bool zero_padded_restart, bool analytic_fixture,
         bool compact_report, int snapshot_interval, bool audit_discrete_work)
{
    IdentityCoordinateMapping const identity;
    std::optional<LegacyGridMapping> legacy;
    if (!analytic_fixture) legacy.emplace(grid_file);
    auto const cell_counts = legacy ? legacy->cell_counts() : IntVect(4,6,8);
    Box const domain(IntVect::TheZeroVector(), cell_counts - 1);
    RealBox const unit({0,0,0}, {1,1,1});
    int const period[3]{1,0,0};
    Geometry const geometry(domain, &unit, CoordSys::cartesian, period);
    BoxArray boxes(domain);
    boxes.maxSize(box_size);
    DistributionMapping const dm(boxes);
    MetricData metric;
    metric.define(boxes, dm, 2);
    CoordinateMapping const& mapping = legacy ?
        static_cast<CoordinateMapping const&>(*legacy) : identity;
    metric.build(mapping, LogicalGrid::from_cartesian_geometry(geometry), geometry);
    auto const diagnostics = metric.validate();
    if (!diagnostics.passed) throw std::runtime_error("NASA bump metrics failed validation");

    std::optional<VWiSFaceMetrics> vwis_metrics;
    if (vwis_stencil) vwis_metrics.emplace(build_vwis_face_metrics(metric));

    MultiFab u(boxes, dm, 3, 2), p(boxes, dm, 1, 0);
    u.setVal(0);
    p.setVal(0);
    Faces faces;
    GeneralAdvanceState state{{}, u, p};
    GeneralAdvanceGeometry grid{geometry, metric.cell_volume_cc(), {}, {},
                                vwis_metrics ? &*vwis_metrics : nullptr};
    for (int d = 0; d < 3; ++d) {
        BoxArray const layout = convert(boxes, IntVect::TheDimensionVector(d));
        faces[d].define(layout, dm, 1, 0);
        grid.face_area[d] = &metric.face_area_vector_fc(d);
        grid.face_coefficients[d] = &metric.face_gradient_metric_fc(d);
        state.flux[d] = &faces[d];
    }
    if (analytic_fixture && initial_file.empty()) {
        for (auto& face : faces) face.setVal(0);
        MultiFab::Copy(faces[2], *grid.face_area[2], 2, 0, 1, 0);
    } else {
        load_faces(initial_file, faces, geometry);
    }

    MultiFab inlet(faces[2].boxArray(), dm, 3, 2);
    inlet.setVal(0);
    inlet.setVal(1, 2, 1, 2);
    GeneralVelocityBoundaryData velocity_bc;
    velocity_bc.type[2] = GeneralVelocityBoundary::NoSlipWall;
    velocity_bc.type[3] = GeneralVelocityBoundary::NoSlipWall;
    velocity_bc.type[4] = GeneralVelocityBoundary::Inlet;
    velocity_bc.velocity[4] = &inlet;
    GeneralPressureBoundaryData pressure_bc;
    pressure_bc.type[5] = GeneralPressureBoundary::Dirichlet;
    GeneralAdvanceOptions options;
    options.dt = dt;
    options.viscosity = viscosity;
    std::string const preconditioner = read_solver_options(ParmParse{}, options, vwis_incremental);

    GeneralPressureWorkspace pressure_workspace;
    VWiSIncrementalHistory history;
    history.zero_padded_restart = zero_padded_restart;
    std::ofstream report;
    int ready = 1;
    bool const io = ParallelDescriptor::IOProcessor();
    if (io) {
        report.open(output);
        ready = bool(report);
        report.precision(17);
        report << "{\"shape\":[" << domain.length(0) << ',' << domain.length(1) << ','
               << domain.length(2) << "],\"dt\":" << dt << ",\"viscosity\":" << viscosity
               << ",\"discretization\":\"" << (vwis_stencil ? "vwis" : "default") << '\"'
               << ",\"vwis_incremental\":" << (vwis_incremental ? "true" : "false")
               << ",\"vwis_zero_padded_restart\":"
               << (vwis_incremental && zero_padded_restart ? "true" : "false")
               << ",\"pressure_scheme\":\""
               << (vwis_incremental ? "vwis_incremental" : "full_pressure") << '\"'
               << ",\"metric_fingerprint\":\"" << (legacy ? legacy->fingerprint() : identity.id())
               << "\",\"volume\":";
    }
    ParallelDescriptor::ReduceIntMin(ready);
    if (!ready) throw std::runtime_error("cannot open channel output");
    dump(report, metric.cell_volume_cc(), domain);
    std::optional<bump_channel::ChannelDiagnostics> channel;
    std::ostringstream series;
    if (compact_report) {
        channel.emplace(domain);
        Faces target;
        Array<MultiFab const*,3> read_flux{};
        Array<MultiFab*,3> write_target{};
        for (int d = 0; d < 3; ++d) {
            target[d].define(faces[d].boxArray(), dm, 1, 0);
            read_flux[d] = &faces[d];
            write_target[d] = &target[d];
        }
        reconstruct_general_cell_velocity(read_flux, grid.face_area, u);
        fill_general_velocity_boundary(u, grid.face_area, geometry, velocity_bc, write_target);
        auto const initial_values = channel->measure(state, metric, viscosity);
        if (analytic_fixture && initial_file.empty()) {
            bump_channel::verify_analytic_initial_state(initial_values, viscosity, domain.length(1));
        }
        char const* backend = "cpu";
#ifdef AMREX_USE_GPU
        int device_launch = Gpu::inLaunchRegion() ? 1 : 0;
        ParallelDescriptor::ReduceIntMin(device_launch);
        if (device_launch) {
#ifdef AMREX_USE_CUDA
            backend = "cuda";
#elif defined(AMREX_USE_HIP)
            backend = "hip";
#elif defined(AMREX_USE_SYCL)
            backend = "sycl";
#endif
        }
#endif
        if (io) {
            series.precision(17);
            report << ",\"report_format\":\"compact-v1\",\"snapshot_interval\":" << snapshot_interval
                   << ",\"audit_discrete_work\":" << (audit_discrete_work ? "true" : "false")
                   << ",\"backend\":\"" << backend << '\"'
                   << ",\"pressure_preconditioner\":\"" << preconditioner << '\"'
                   << ",\"nprocs\":" << ParallelDescriptor::NProcs()
                   << ",\"box_count\":" << boxes.size()
                   << ",\"solver_options\":{\"relative_tolerance\":" << options.relative_tolerance
                   << ",\"absolute_tolerance\":" << options.absolute_tolerance
                   << ",\"max_iterations\":" << options.max_iterations
                   << ",\"divergence_tolerance\":" << options.divergence_tolerance
                   << ",\"pressure_relative_tolerance\":" << options.pressure.relative_tolerance
                   << ",\"pressure_absolute_tolerance\":" << options.pressure.absolute_tolerance
                   << ",\"pressure_max_iterations\":" << options.pressure.max_iterations
                   << ",\"pressure_preconditioner\":\"" << preconditioner << "\"}"
                   << ",\"snapshots\":[";
        }
        bump_channel::write_step(io ? static_cast<std::ostream&>(series) : report,
                                 state, initial_values, {}, nullptr, dt, 0);
        write_snapshot(report, state, domain);
    } else if (io) {
        report << ",\"series\":[";
    }
    for (int n = 1; n <= steps; ++n) {
        bool const sample = compact_report && (n == 1 || n >= steps-1 ||
            (snapshot_interval > 0 && n % snapshot_interval == 0));
        std::optional<bump_channel::DiscreteWorkSample> before;
        if (audit_discrete_work && sample) {
            before.emplace(state, grid, vwis_incremental ? &history : nullptr);
        }
        double const step_start = compact_report ? second() : 0;
        VWiSIncrementalAdvanceResult incremental;
        VWiSIncrementalDiagnostics stages;
        GeneralAdvanceResult result;
        if (vwis_incremental) {
            incremental = advance_vwis_incremental_flow(state, grid, velocity_bc, options,
                                                        history, {}, &pressure_workspace,
                                                        (!compact_report || before) ? &stages : nullptr);
            result = incremental;
        } else {
            result = advance_general_flow(state, grid, velocity_bc, pressure_bc, options,
                                          {}, &pressure_workspace);
        }
        if (!result.converged) {
            amrex::Print() << "step=" << n << " status=" << static_cast<int>(result.status)
                << " iterations=" << result.iterations << " pressure_status="
                << static_cast<int>(result.pressure.status) << " divergence="
                << result.max_divergence << " boundary_error=" << result.max_boundary_flux_error
                << " momentum_defect=" << result.momentum_defect << " pressure_residual="
                << result.pressure.residual_l2 << " pressure_compatibility="
                << result.pressure.integrated_compatibility_defect << '\n';
            throw std::runtime_error("AMReX NASA bump channel advance failed");
        }
        if (compact_report) {
            Gpu::streamSynchronize();
            Real step_seconds = second()-step_start;
            ParallelDescriptor::ReduceRealMax(step_seconds);
            ParallelDescriptor::ReduceRealMax(result.pressure_preconditioner_setup_seconds);
            auto const values = channel->measure(state, metric, viscosity);
            std::optional<bump_channel::DiscreteWork> work;
            if (before) {
                work = before->evaluate(state, grid, velocity_bc, pressure_bc, options, result,
                                        vwis_incremental ? &stages : nullptr);
            }
            if (io) series << ',';
            bump_channel::write_step(io ? static_cast<std::ostream&>(series) : report, state, values,
                                     result, vwis_incremental ? &incremental : nullptr, dt, step_seconds,
                                     work ? &*work : nullptr);
            if (sample) {
                if (io) report << ',';
                write_snapshot(report, state, domain);
                if (io) {
                    report.flush();
                    ready = bool(report) && bool(series);
                }
                ParallelDescriptor::ReduceIntMin(ready);
                if (!ready) throw std::runtime_error("cannot write channel snapshot");
                Print() << "channel step " << n << '/' << steps << " divergence=" << values.divergence
                        << " pressure_residual_l2=" << result.pressure.residual_l2
                        << " step_seconds=" << step_seconds << '\n';
            }
            continue;
        }
        Real const no_slip_trace = wall_speed(u, domain);
        if (io) {
            if (n > 1) report << ',';
            report << "{\"step\":" << state.step << ",\"velocity_time\":" << state.time
                   << ",\"pressure_time\":" << state.pressure_time << ",\"divergence\":"
                   << result.max_divergence << ",\"boundary_flux_error\":"
                   << result.max_boundary_flux_error << ",\"wall_trace_linf\":" << no_slip_trace
                   << ",\"iterations\":" << result.iterations
                   << ",\"pressure_solves\":" << result.pressure_solves
                   << ",\"pressure_iterations\":" << result.pressure.iterations
                   << ",\"pressure_residual_l2\":" << result.pressure.residual_l2
                   << ",\"pressure_preconditioner_builds\":" << result.pressure_preconditioner_builds
                   << ",\"pressure_preconditioner_reuses\":" << result.pressure_preconditioner_reuses
                   << ",\"momentum_defect\":" << result.momentum_defect << ",\"velocity\":";
        }
        dump(report, u, domain);
        if (io) report << ",\"pressure\":";
        dump(report, p, domain);
        for (int d = 0; d < 3; ++d) {
            if (io) report << ",\"" << flux_names[d] << "\":";
            dump(report, faces[d], convert(domain, IntVect::TheDimensionVector(d)));
        }
        if (vwis_incremental) {
            if (io) report << ",\"inlet_flux\":" << incremental.inlet_flux
                           << ",\"outlet_area\":" << incremental.outlet_area
                           << ",\"outlet_velocity_correction\":" << incremental.outlet_velocity_correction
                           << ",\"predictor_momentum_residual_linf\":" << incremental.momentum_defect/dt
                           << ",\"phi\":";
            dump(report, stages.phi, domain);
            for (int d = 0; d < 3; ++d) {
                if (io) report << ",\"predictor_" << flux_names[d] << "\":";
                dump(report, stages.predictor_flux[d], convert(domain, IntVect::TheDimensionVector(d)));
            }
            for (int d = 0; d < 3; ++d) {
                Box const box = convert(domain, IntVect::TheDimensionVector(d));
                if (io) report << ",\"old_momentum_rate_" << flux_names[d] << "\":";
                dump(report, stages.old_momentum_rate[d], box);
                if (io) report << ",\"old_pressure_gradient_" << flux_names[d] << "\":";
                dump(report, stages.old_pressure_gradient[d], box);
            }
            Box outlet = convert(domain, IntVect::TheDimensionVector(2));
            outlet.setRange(2, outlet.bigEnd(2), 1);
            if (io) report << ",\"outlet_flux_raw\":";
            dump(report, stages.outlet_flux_raw, outlet);
            if (io) report << ",\"outlet_flux_clipped\":";
            dump(report, stages.outlet_flux_clipped, outlet);
            if (io) report << ",\"outlet_flux_corrected\":";
            dump(report, stages.predictor_flux[2], outlet);
        }
        if (io) report << '}';
    }
    if (io) {
        if (compact_report) report << "],\"series\":[" << series.str();
        report << "]}\n";
        report.close();
        ready = bool(report);
    }
    ParallelDescriptor::ReduceIntMin(ready);
    if (!ready) throw std::runtime_error("cannot write channel output");
}
}

int main(int argc, char** argv)
{
    amrex::Initialize(argc, argv);
    int status = 0;
    try {
        std::string grid, initial, output;
        amrex::Real dt, viscosity;
        int steps, box_size = 16, snapshot_interval = 0;
        bool compact_report = false, audit_discrete_work = false;
        bool vwis_stencil = false, vwis_incremental = false, analytic_fixture = false;
        amrex::ParmParse const input;
        input.query("analytic_fixture", analytic_fixture);
        if (!analytic_fixture) {
            input.get("grid", grid);
            input.get("initial_faces", initial);
        } else {
            input.query("initial_faces", initial);
        }
        bool zero_padded_restart = !analytic_fixture;
        input.get("report", output);
        input.get("dt", dt);
        input.get("viscosity", viscosity);
        input.get("steps", steps);
        input.query("box_size", box_size);
        input.query("compact_report", compact_report);
        input.query("audit_discrete_work", audit_discrete_work);
        input.query("snapshot_interval", snapshot_interval);
        input.query("vwis_stencil", vwis_stencil);
        input.query("vwis_incremental", vwis_incremental);
        input.query("vwis_zero_padded_restart", zero_padded_restart);
        if (vwis_incremental && !vwis_stencil) {
            throw std::invalid_argument("vwis_incremental requires vwis_stencil");
        }
        if (!std::isfinite(dt) || dt <= 0 || !std::isfinite(viscosity) || viscosity <= 0 ||
            steps < 2 || box_size < 1) {
            throw std::invalid_argument("channel dt, viscosity and box size must be positive and steps >= 2");
        }
        if (steps == std::numeric_limits<int>::max() || snapshot_interval < 0 ||
            (snapshot_interval > 0 && !compact_report)) {
            throw std::invalid_argument("invalid channel step count or compact snapshot interval");
        }
        if (audit_discrete_work && !(compact_report && vwis_stencil)) {
            throw std::invalid_argument("audit_discrete_work requires compact_report and vwis_stencil");
        }
        if (compact_report && !std::is_same_v<amrex::Real,double>) {
            throw std::invalid_argument("compact channel diagnostics require a double precision AMReX build");
        }
        run(grid, initial, output, dt, viscosity, steps, box_size,
            vwis_stencil, vwis_incremental, zero_padded_restart, analytic_fixture,
            compact_report, snapshot_interval, audit_discrete_work);
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
