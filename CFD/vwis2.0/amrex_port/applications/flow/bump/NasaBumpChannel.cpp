#include "AVWiSGeneralFieldOutput.H"
#include <iomanip>
#include "AVWiSInput.H"
#include "NasaBumpDiagnostics.H"
#include "NasaBumpWork.H"

#include "AVWiSGeneralCheckpoint.H"
#include "AVWiSLegacyGrid.H"
#include "AVWiSGeneralMomentum.H"
#include "AVWiSMetricData.H"
#include "AVWiSLESWallDistance.H"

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

struct ChannelRun {
    std::string grid_file, initial_file, report_file, checkpoint_file, restart_file;
    std::string vtk_dir;
    Real inlet_velocity = 1;
    GeneralAdvanceOptions options;
    GeneralTimeMethod time_method = GeneralTimeMethod::CoupledCN;
    int steps = 0, stop_after = -1, box_size = 16, snapshot_interval = 0;
    bool vwis_stencil = false, zero_padded_restart = false, analytic_fixture = false;
    bool zero_padded_outlet_corners = false;
    bool compact_report = false, audit_discrete_work = false;
    std::string preconditioner;

    bool native() const { return time_method != GeneralTimeMethod::CoupledCN; }
};

ChannelRun read_channel_run(ParmParse const& input)
{
    ChannelRun run;
    input.query("analytic_fixture", run.analytic_fixture);
    input.query("checkpoint_file", run.checkpoint_file);
    input.query("restart_file", run.restart_file);
    if (!run.analytic_fixture) input.get("grid", run.grid_file);
    input.query("initial_faces", run.initial_file);
    input.get("report", run.report_file);
    input.query("vtk_dir", run.vtk_dir);
    input.query("inlet_velocity", run.inlet_velocity);
    if (!std::isfinite(run.inlet_velocity) || run.inlet_velocity <= 0)
        throw std::invalid_argument("inlet_velocity requires a positive finite axial velocity");
    input.get("dt", run.options.dt);
    input.get("viscosity", run.options.viscosity);
    input.get("steps", run.steps);
    input.query("stop_after", run.stop_after);
    if (run.stop_after == -1) run.stop_after = run.steps;
    input.query("box_size", run.box_size);
    input.query("compact_report", run.compact_report);
    input.query("audit_discrete_work", run.audit_discrete_work);
    input.query("snapshot_interval", run.snapshot_interval);
    run.time_method = read_general_time_options(input, run.options, true);
    run.options.les = read_general_les_options(input);
    run.vwis_stencil = run.native() && input.contains("time_scheme");
    input.query("vwis_stencil", run.vwis_stencil);
    if (run.native() && !run.vwis_stencil) {
        throw std::invalid_argument("native time_scheme (or vwis_incremental=1) requires vwis_stencil");
    }
    run.zero_padded_restart = !run.analytic_fixture;
    input.query("vwis_zero_padded_restart", run.zero_padded_restart);
    input.query("vwis_zero_padded_outlet_corners", run.zero_padded_outlet_corners);
    if (run.zero_padded_outlet_corners && (!run.native() || run.zero_padded_restart)) {
        throw std::invalid_argument(
            "vwis_zero_padded_outlet_corners requires a native time_scheme and vwis_zero_padded_restart=0");
    }
    auto const& o = run.options;
    int const minimum_steps = input.contains("time_scheme") ? 1 : 2;
    if (!std::isfinite(o.dt) || o.dt <= 0 || !std::isfinite(run.steps*o.dt) ||
        !std::isfinite(o.viscosity) || o.viscosity < 0 ||
        (o.viscosity == 0 && o.les.model == LESModel::None) || run.box_size < 1 ||
        run.steps < minimum_steps || run.steps == std::numeric_limits<int>::max() ||
        run.stop_after < 1 || run.stop_after > run.steps ||
        (run.stop_after != run.steps && run.checkpoint_file.empty()) ||
        (!run.checkpoint_file.empty() && run.checkpoint_file == run.restart_file) ||
        run.report_file.empty()) {
        throw std::invalid_argument("invalid channel time, mesh, or checkpoint controls");
    }
    if (run.restart_file.empty() ? (!run.analytic_fixture && run.initial_file.empty()) :
                                   !run.initial_file.empty()) {
        throw std::invalid_argument("provide initial_faces for a fresh imported grid or restart_file for continuation");
    }
    if (run.snapshot_interval < 0 || (run.snapshot_interval > 0 && !run.compact_report)) {
        throw std::invalid_argument("invalid compact snapshot interval");
    }
    if (run.audit_discrete_work && run.options.les.model != LESModel::None) {
        throw std::invalid_argument("LES is incompatible with audit_discrete_work");
    }
    if (run.audit_discrete_work && !(run.compact_report && run.vwis_stencil &&
                                    run.time_method != GeneralTimeMethod::VWiSBDF2)) {
        throw std::invalid_argument("audit_discrete_work requires a CN time_scheme, compact_report and vwis_stencil");
    }
    if (run.compact_report && !std::is_same_v<Real,double>) {
        throw std::invalid_argument("compact channel diagnostics require a double precision AMReX build");
    }
    run.preconditioner = read_solver_options(input, run.options, run.native());
    avwis::input::check_unused(input, {""});
    avwis::check_general_output_paths(run.report_file, {}, run.checkpoint_file, run.vtk_dir,
                                      {run.grid_file, run.initial_file, run.restart_file});
    return run;
}

void restore_channel_halos(GeneralAdvanceState const& state, GeneralAdvanceGeometry const& grid,
                           GeneralVelocityBoundaryData const& boundary,
                           VWiSIncrementalHistory const* history)
{
    auto const& dm = state.velocity.DistributionMap();
    Faces targets;
    Array<MultiFab*,3> target_view{};
    for (int d = 0; d < 3; ++d) {
        targets[d].define(state.flux[d]->boxArray(), dm, 1, 0);
        target_view[d] = &targets[d];
    }
    VWiSMomentumBoundaryData native_boundary;
    MultiFab previous;
    if (history) {
        // The saved endpoint's inlet ghosts were frozen using the previous
        // accepted velocity, which is also the history for the next old RHS.
        auto const& old = history->previous_velocity;
        previous.define(old.boxArray(), dm, 3, 2);
        MultiFab::Copy(previous, old, 0, 0, 3, 0);
        previous.FillBoundary(grid.geometry.periodicity());
        native_boundary.inlet_reference_velocity = &previous;
    }
    fill_general_velocity_boundary(state.velocity, grid.face_area, grid.geometry, boundary,
                                   target_view, history ? &native_boundary : nullptr);
}

char const* channel_backend()
{
#ifdef AMREX_USE_GPU
    int device_launch = Gpu::inLaunchRegion() ? 1 : 0;
    ParallelDescriptor::ReduceIntMin(device_launch);
    if (device_launch) {
#ifdef AMREX_USE_CUDA
        return "cuda";
#elif defined(AMREX_USE_HIP)
        return "hip";
#elif defined(AMREX_USE_SYCL)
        return "sycl";
#endif
    }
#endif
    return "cpu";
}

void write_solver_controls(std::ostream& report, ChannelRun const& run, amrex::Long box_count,
                           char const* backend)
{
    auto const& options = run.options;
    report << ",\"backend\":\"" << backend << '"'
           << ",\"pressure_preconditioner\":\"" << run.preconditioner << '"'
           << ",\"nprocs\":" << ParallelDescriptor::NProcs()
           << ",\"box_count\":" << box_count
           << ",\"solver_options\":{\"relative_tolerance\":" << options.relative_tolerance
           << ",\"absolute_tolerance\":" << options.absolute_tolerance
           << ",\"max_iterations\":" << options.max_iterations
           << ",\"divergence_tolerance\":" << options.divergence_tolerance
           << ",\"pressure_relative_tolerance\":" << options.pressure.relative_tolerance
           << ",\"pressure_absolute_tolerance\":" << options.pressure.absolute_tolerance
           << ",\"pressure_max_iterations\":" << options.pressure.max_iterations
           << ",\"pressure_preconditioner\":\"" << run.preconditioner << '"';
    if (options.nonlinear_solver == GeneralNonlinearSolver::NewtonGMRES) {
        report << ",\"krylov_restart\":" << options.krylov_restart
               << ",\"max_linear_iterations\":" << options.max_linear_iterations;
    }
    if (options.nonlinear_solver == GeneralNonlinearSolver::Anderson)
        report << ",\"anderson_depth\":" << options.krylov_restart;
    report << '}';
}

void write_les_fields(std::ostream& report, GeneralLESStep const& step,
                      LESDiagnostics const& fields, Box const& domain)
{
    bool const io = ParallelDescriptor::IOProcessor();
    if (io) {
        report << ",\"les\":{";
        write_les_statistics(report, step);
    }
    auto const write_field = [&](char const* name, MultiFab const& field, Box const& box) {
        if (io) report << ",\"" << name << "\":";
        dump(report, field, box);
    };
    write_field("cs2", fields.cs2, domain);
    write_field("eddy_viscosity", fields.eddy_viscosity, domain);
    write_field("strain_magnitude", fields.strain_magnitude, domain);
    write_field("stress", fields.stress, domain);
    constexpr char const* traction_names[]{"traction_i", "traction_j", "traction_k"};
    for (int d = 0; d < 3; ++d) {
        write_field(traction_names[d], fields.traction[d],
                    convert(domain, IntVect::TheDimensionVector(d)));
    }
    if (fields.lm.isDefined()) {
        write_field("lm", fields.lm, domain);
        write_field("mm", fields.mm, domain);
    }
    if (io) report << '}';
}

void write_replay_step(std::ostream& report, GeneralAdvanceState const& state, Box const& domain,
                       GeneralTimeMethod time_method, GeneralAdvanceResult const& result,
                       VWiSIncrementalAdvanceResult const* incremental,
                       VWiSIncrementalDiagnostics const& stages, LESDiagnostics const* les,
                       Real dt, bool first)
{
    bool const io = ParallelDescriptor::IOProcessor();
    Real const no_slip_trace = wall_speed(state.velocity, domain);
    if (io) {
        if (!first) report << ',';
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
               << ",\"momentum_defect\":" << result.momentum_defect;
        write_time_diagnostics(report, time_method, result);
        report << ",\"velocity\":";
    }
    dump(report, state.velocity, domain);
    if (io) report << ",\"pressure\":";
    dump(report, state.pressure, domain);
    for (int d = 0; d < 3; ++d) {
        if (io) report << ",\"" << flux_names[d] << "\":";
        dump(report, *state.flux[d], convert(domain, IntVect::TheDimensionVector(d)));
    }
    if (incremental) {
        if (io) report << ",\"inlet_flux\":" << incremental->inlet_flux
                       << ",\"outlet_area\":" << incremental->outlet_area
                       << ",\"outlet_velocity_correction\":" << incremental->outlet_velocity_correction
                       << ",\"predictor_momentum_residual_linf\":" << result.time_coefficient*result.momentum_defect/dt
                       << ",\"phi\":";
        dump(report, stages.phi, domain);
        if (result.pressure.compensated_increment) {
            if (io) report << ",\"phi_low\":";
            dump(report, stages.phi_low, domain);
        }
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
    if (result.les && les) write_les_fields(report, *result.les, *les, domain);
    if (io) report << '}';
}

void run(ChannelRun const& controls)
{
    auto const& options = controls.options;
    auto const dt = options.dt, viscosity = options.viscosity;
    auto const steps = controls.steps, stop_after = controls.stop_after;
    auto const snapshot_interval = controls.snapshot_interval;
    auto const compact_report = controls.compact_report;
    auto const vwis_stencil = controls.vwis_stencil, vwis_incremental = controls.native();
    auto const zero_padded_restart = controls.zero_padded_restart;
    auto const time_method = controls.time_method;
    IdentityCoordinateMapping const identity{};
    std::optional<LegacyGridMapping> legacy;
    if (!controls.analytic_fixture) legacy.emplace(controls.grid_file);
    auto const cell_counts = legacy ? legacy->cell_counts() : IntVect(4,6,8);
    Box const domain(IntVect::TheZeroVector(), cell_counts - 1);
    RealBox const unit({0,0,0}, {1,1,1});
    int const period[3]{1,0,0};
    Geometry const geometry(domain, &unit, CoordSys::cartesian, period);
    BoxArray boxes(domain);
    boxes.maxSize(controls.box_size);
    DistributionMapping const dm(boxes);
    MetricData metric;
    metric.define(boxes, dm, 2);
    CoordinateMapping const& mapping = legacy ?
        static_cast<CoordinateMapping const&>(*legacy) : identity;
    metric.build(mapping, LogicalGrid::from_cartesian_geometry(geometry), geometry);
    auto const diagnostics = metric.validate();
    if (!diagnostics.passed) throw std::runtime_error("NASA bump metrics failed validation");

    std::optional<VWiSFaceMetrics> vwis_metrics;
    std::optional<Faces> native_areas;
    if (vwis_stencil) {
        vwis_metrics.emplace(build_vwis_face_metrics(metric));
        if (options.les.model != LESModel::None) {
            native_areas.emplace(build_vwis_reconstruction_areas(metric));
        }
    }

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
        grid.face_area[d] = native_areas ? &(*native_areas)[d] : &metric.face_area_vector_fc(d);
        grid.face_coefficients[d] = &metric.face_gradient_metric_fc(d);
        state.flux[d] = &faces[d];
    }

    MultiFab inlet(faces[2].boxArray(), dm, 3, 2);
    inlet.setVal(0);
    inlet.setVal(controls.inlet_velocity, 2, 1, 2);
    GeneralVelocityBoundaryData velocity_bc;
    velocity_bc.type[2] = GeneralVelocityBoundary::NoSlipWall;
    velocity_bc.type[3] = GeneralVelocityBoundary::NoSlipWall;
    velocity_bc.type[4] = GeneralVelocityBoundary::Inlet;
    velocity_bc.velocity[4] = &inlet;
    std::optional<MultiFab> wall_distance;
    if (options.les.wall_treatment == LESWallTreatment::MixingLength) {
        wall_distance.emplace(build_les_wall_distance(metric, geometry, velocity_bc));
        grid.wall_distance = &*wall_distance;
    }
    GeneralPressureBoundaryData pressure_bc;
    if (!vwis_incremental) pressure_bc.type[5] = GeneralPressureBoundary::Dirichlet;
    std::string const fingerprint = legacy ? legacy->fingerprint() : identity.id();
    std::ostringstream inlet_id;
    inlet_id << "axial-inlet-" << std::setprecision(std::numeric_limits<Real>::max_digits10)
             << controls.inlet_velocity << "/derived-neumann";
    GeneralCheckpointIdentity const checkpoint_identity{
        metric.mapping_id(), fingerprint, {cell_counts[0], cell_counts[1], cell_counts[2]}, {1, 0, 0},
        {"periodic", "periodic", "stationary-no-slip/derived-neumann",
         "stationary-no-slip/derived-neumann", inlet_id.str(),
         vwis_incremental ? "vwis-type4/zero-correction" : "outflow/dirichlet-0"},
        dt, viscosity, -1, false, false, time_method, vwis_stencil, vwis_incremental,
        vwis_incremental && zero_padded_restart, false, controls.zero_padded_outlet_corners, options.les};
    GeneralPressureWorkspace pressure_workspace;
    VWiSIncrementalHistory history;
    history.zero_padded_restart = zero_padded_restart;
    history.zero_padded_outlet_corners = controls.zero_padded_outlet_corners;
    auto* checkpoint_history = vwis_incremental ? &history : nullptr;
    MultiFab unused_sample;
    bool const fresh = controls.restart_file.empty();
    bool const analytic_plug = controls.analytic_fixture && controls.initial_file.empty() && fresh;
    if (!fresh) {
        read_general_checkpoint(controls.restart_file, checkpoint_identity, geometry, state,
                                unused_sample, checkpoint_history, stop_after);
        restore_channel_halos(state, grid, velocity_bc, checkpoint_history);
    } else if (analytic_plug) {
        for (auto& face : faces) face.setVal(0);
        MultiFab::Copy(faces[2], *grid.face_area[2], 2, 0, 1, 0);
        faces[2].mult(controls.inlet_velocity, 0, 1, 0);
    } else {
        load_faces(controls.initial_file, faces, geometry);
    }
    int const initial_step = state.step;
    GeneralRunReport run_report(controls.report_file);
    run_report.check();
    auto& report = run_report.stream();
    int ready = 1;
    bool const io = ParallelDescriptor::IOProcessor();
    auto const* backend = channel_backend();
    if (io) {
        report.precision(17);
        report << "{\"shape\":[" << domain.length(0) << ',' << domain.length(1) << ','
               << domain.length(2) << "],\"dt\":" << dt << ",\"viscosity\":" << viscosity
               << ",\"inlet_velocity\":" << controls.inlet_velocity
               << ",\"time_scheme\":\"" << time_method_name(time_method) << '"'
               << ",\"nonlinear_solver\":\"" << nonlinear_solver_name(options.nonlinear_solver) << '"'
               << ",\"steps\":" << steps << ",\"initial_step\":" << initial_step
               << ",\"stop_after\":" << stop_after
               << ",\"discretization\":\"" << (vwis_stencil ? "vwis" : "default") << '\"'
               << ",\"vwis_incremental\":" << (vwis_incremental ? "true" : "false")
               << ",\"vwis_zero_padded_restart\":"
               << (vwis_incremental && zero_padded_restart ? "true" : "false")
               << ",\"vwis_zero_padded_outlet_corners\":"
               << (controls.zero_padded_outlet_corners ? "true" : "false")
               << ",\"pressure_scheme\":\""
               << (vwis_incremental ? "vwis_incremental" : "full_pressure") << '\"'
               << ",\"metric_fingerprint\":\"" << fingerprint << '"';
        if (vwis_incremental) report << ",\"st\":1";
        write_solver_controls(report, controls, boxes.size(), backend);
        write_les_options(report, options.les);
        report << ",\"volume\":";
    }
    dump(report, metric.cell_volume_cc(), domain);
    std::optional<bump_channel::ChannelDiagnostics> channel;
    std::ostringstream series;
    if (compact_report || !fresh) channel.emplace(domain);
    if (!fresh || compact_report) {
        if (fresh) {
            reconstruct_general_cell_velocity({&faces[0], &faces[1], &faces[2]}, grid.face_area, u);
            restore_channel_halos(state, grid, velocity_bc, nullptr);
        }
        auto const initial_values = channel->measure(state, metric, viscosity, controls.inlet_velocity);
        if (!fresh && (initial_values.divergence > options.divergence_tolerance ||
                       initial_values.boundary_flux_error > options.absolute_tolerance)) {
            throw std::runtime_error("channel restart violates accepted divergence or boundary flux");
        }
        if (analytic_plug) {
            bump_channel::verify_analytic_initial_state(initial_values, viscosity, domain.length(1),
                                                        controls.inlet_velocity);
        }
        if (compact_report) {
            if (io) {
                series.precision(17);
                bool const legacy_format = time_method != GeneralTimeMethod::VWiSBDF2 &&
                    initial_step == 0 && stop_after == steps;
                report << ",\"report_format\":\"" << (legacy_format ? "compact-v1" : "compact-v2") << '"'
                       << ",\"snapshot_interval\":" << snapshot_interval
                       << ",\"audit_discrete_work\":" << (controls.audit_discrete_work ? "true" : "false")
                       << ",\"snapshots\":[";
            }
            bump_channel::write_step(io ? static_cast<std::ostream&>(series) : report,
                                     state, initial_values, time_method, nullptr, nullptr, dt, 0);
            write_snapshot(report, state, domain);
        }
    }
    if (!compact_report && io) report << ",\"series\":[";
    for (int n = initial_step+1; n <= stop_after; ++n) {
        bool const sample = compact_report && (n == initial_step+1 || n >= stop_after-1 ||
            (snapshot_interval > 0 && n % snapshot_interval == 0));
        std::optional<bump_channel::DiscreteWorkSample> before;
        if (controls.audit_discrete_work && sample) {
            before.emplace(state, grid, vwis_incremental ? &history : nullptr);
        }
        double const step_start = compact_report ? second() : 0;
        VWiSIncrementalAdvanceResult incremental;
        VWiSIncrementalDiagnostics stages;
        std::optional<LESDiagnostics> les;
        if (!compact_report && options.les.model != LESModel::None) les.emplace();
        auto* les_diagnostics = les ? &*les : nullptr;
        GeneralAdvanceResult result;
        if (vwis_incremental) {
            incremental = advance_vwis_incremental_flow(state, grid, velocity_bc, options,
                                                        history, {}, &pressure_workspace,
                                                        (!compact_report || before) ? &stages : nullptr,
                                                        les_diagnostics);
            result = incremental;
        } else {
            result = advance_general_flow(state, grid, velocity_bc, pressure_bc, options,
                                          {}, &pressure_workspace, les_diagnostics);
        }
        if (!result.converged || result.status != GeneralAdvanceResult::Status::Converged) {
            throw std::runtime_error("AMReX NASA bump channel advance failed: " +
                                     advance_failure_message(n, result));
        }
        validate_accepted_time_step(time_method, state, result, dt);
        if (compact_report) {
            Gpu::streamSynchronize();
            Real step_seconds = second()-step_start;
            ParallelDescriptor::ReduceRealMax(step_seconds);
            ParallelDescriptor::ReduceRealMax(result.pressure_preconditioner_setup_seconds);
            auto const values = channel->measure(state, metric, viscosity, controls.inlet_velocity);
            std::optional<bump_channel::DiscreteWork> work;
            if (before) {
                work = before->evaluate(state, grid, velocity_bc, pressure_bc, options, result,
                                        vwis_incremental ? &stages : nullptr);
            }
            if (io) series << ',';
            bump_channel::write_step(io ? static_cast<std::ostream&>(series) : report, state, values,
                                     time_method, &result, vwis_incremental ? &incremental : nullptr,
                                     dt, step_seconds,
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
        write_replay_step(report, state, domain, time_method, result,
                          vwis_incremental ? &incremental : nullptr, stages, les_diagnostics,
                          dt, n == initial_step+1);
    }
    if (!controls.checkpoint_file.empty()) {
        write_general_checkpoint(controls.checkpoint_file, checkpoint_identity, state, {},
                                 unused_sample, checkpoint_history);
    }
    if (io) {
        if (compact_report) report << "],\"series\":[" << series.str();
        report << "],\"accepted_time\":" << state.time
               << ",\"accepted_pressure_time\":" << state.pressure_time
               << ",\"status\":\"" << (stop_after == steps ? "COMPLETED" : "CHECKPOINTED") << "\"}\n";
    }
    if (!controls.vtk_dir.empty())
        avwis::write_general_vtk(controls.vtk_dir, domain, metric.node_coordinates_nd(), state, nullptr, -1);
    run_report.publish();
}
}

int main(int argc, char** argv)
{
    constexpr auto usage = R"(Usage: avwis_nasa_bump_channel [inputs] key=value ...
  grid=FILE initial_faces=FILE (or restart_file=DIR), dt, viscosity, steps, report=FILE
  time_scheme=coupled_cn|vwis_cn|vwis_bdf2, box_size, checkpoint_file, stop_after
  inlet_velocity=1 sets the positive axial speed. vtk_dir=DIR writes the final grid and fields.
  Use compact_report=1 for large runs. Small built-in inlet/outlet example:
  avwis_nasa_bump_channel analytic_fixture=1 compact_report=1 dt=0.001 viscosity=0.01 steps=2 report=bump.json
)";
    if (avwis::input::print_help(argc, argv, usage, "")) return 0;
    amrex::Initialize(argc, argv);
    int status = 0;
    try {
        run(read_channel_run(amrex::ParmParse{}));
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
