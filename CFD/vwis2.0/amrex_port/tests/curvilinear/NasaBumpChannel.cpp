#include "AVWiSGeneralAdvance.H"
#include "AVWiSLegacyGrid.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <fstream>
#include <optional>
#include <stdexcept>

namespace {
using namespace amrex;
using Faces = Array<MultiFab,3>;

void load_faces(std::string const& path, Faces& faces, Geometry const& geometry)
{
    std::ifstream input;
    if (ParallelDescriptor::IOProcessor()) input.open(path);
    for (int d = 0; d < 3; ++d) {
        Box const face_domain = convert(geometry.Domain(), IntVect::TheDimensionVector(d));
        FArrayBox table(face_domain, 1, The_Pinned_Arena());
        int ready = 1;
        if (ParallelDescriptor::IOProcessor()) {
            for (Long n = 0; n < table.size(); ++n) input >> table.dataPtr()[n];
            ready = bool(input);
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

void run(std::string const& grid_file, std::string const& initial_file,
         std::string const& output, Real dt, Real viscosity, int steps, int box_size,
         bool vwis_stencil, bool vwis_incremental, bool zero_padded_restart, bool analytic_fixture)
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
    if (analytic_fixture) {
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
    options.divergence_tolerance = 1e-9;
    options.pressure.max_iterations = 3000;
    if (vwis_incremental) {
        options.relative_tolerance = 1e-13;
        options.absolute_tolerance = 1e-15;
        options.pressure.relative_tolerance = 1e-12;
        options.pressure.absolute_tolerance = 1e-13;
    }
#ifdef AVWIS_HAVE_NORMAL_LDLT
    options.pressure.preconditioner = GeneralPressurePreconditioner::NormalLDLT;
#endif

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
    if (io) report << ",\"series\":[";
    for (int n = 1; n <= steps; ++n) {
        VWiSIncrementalAdvanceResult incremental;
        VWiSIncrementalDiagnostics stages;
        GeneralAdvanceResult result;
        if (vwis_incremental) {
            incremental = advance_vwis_incremental_flow(state, grid, velocity_bc, options,
                                                        history, {}, &pressure_workspace, &stages);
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
        constexpr char const* names[]{"flux_i", "flux_j", "flux_k"};
        for (int d = 0; d < 3; ++d) {
            if (io) report << ",\"" << names[d] << "\":";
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
                if (io) report << ",\"predictor_" << names[d] << "\":";
                dump(report, stages.predictor_flux[d], convert(domain, IntVect::TheDimensionVector(d)));
            }
            for (int d = 0; d < 3; ++d) {
                Box const box = convert(domain, IntVect::TheDimensionVector(d));
                if (io) report << ",\"old_momentum_rate_" << names[d] << "\":";
                dump(report, stages.old_momentum_rate[d], box);
                if (io) report << ",\"old_pressure_gradient_" << names[d] << "\":";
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
        int steps, box_size = 16;
        bool vwis_stencil = false, vwis_incremental = false, analytic_fixture = false;
        amrex::ParmParse const input;
        input.query("analytic_fixture", analytic_fixture);
        if (!analytic_fixture) {
            input.get("grid", grid);
            input.get("initial_faces", initial);
        }
        bool zero_padded_restart = !analytic_fixture;
        input.get("report", output);
        input.get("dt", dt);
        input.get("viscosity", viscosity);
        input.get("steps", steps);
        input.query("box_size", box_size);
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
        run(grid, initial, output, dt, viscosity, steps, box_size,
            vwis_stencil, vwis_incremental, zero_padded_restart, analytic_fixture);
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
