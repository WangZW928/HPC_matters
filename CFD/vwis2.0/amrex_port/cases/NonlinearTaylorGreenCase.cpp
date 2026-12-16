#include "NonlinearTaylorGreenCase.H"
#include "AVWiSCaseRunnerAccess.H"
#include "AVWiSSolver.H"

#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace {
constexpr amrex::Real wave_number = 6.283185307179586476925286766559;
constexpr amrex::Real speed = 0.25;
constexpr amrex::Real startup_relative_pressure_budget = 1e-8;

amrex::Real global_sum(amrex::Real value)
{
    amrex::ParallelDescriptor::ReduceRealSum(value);
    return value;
}

void check_io(bool local_ok)
{
    int ok = local_ok;
    amrex::ParallelDescriptor::ReduceIntMin(ok);
    if (!ok) throw std::runtime_error("cannot write nonlinear Taylor-Green report");
}
}

void AVWiSCaseRunnerAccess::run_nonlinear_taylor_green_case_impl(
    AVWiSSolver& solver, amrex::Real dt, amrex::Real final_time,
    amrex::Real viscosity, std::string const& report_path)
{
    auto const& cfg = solver.m_mapping_operator;
    auto const& geom = solver.m_geom;
    auto const domain = geom.Domain();
    auto const h = geom.CellSizeArray();
    for (int d = 0; d < 3; ++d) {
        if (!geom.isPeriodic(d) || geom.ProbLo(d) != 0 || geom.ProbLength(d) != 1 ||
            domain.smallEnd(d) != 0)
            throw std::runtime_error("nonlinear Taylor-Green requires the periodic unit cube");
    }
    if (cfg.mapping_type != "identity" ||
        cfg.coordinates != CoordinateSystemMode::Cartesian ||
        cfg.state_contract != "face_authoritative" ||
        cfg.pressure_contract != "incremental_pressure" ||
        domain.length(0) < 8 || domain.length(1) < 8)
        throw std::runtime_error("nonlinear Taylor-Green requires Cartesian face-authoritative incremental pressure and at least eight x/y cells");
    auto const count = final_time / dt;
    if (!std::isfinite(dt) || dt <= 0 || !std::isfinite(count) ||
        count < 1 || count > std::numeric_limits<int>::max()-1 ||
        !std::isfinite(viscosity) || viscosity <= 0)
        throw std::runtime_error("nonlinear Taylor-Green requires positive finite dt/final_time/viscosity and a valid step count");
    int const final_pressure_step = static_cast<int>(std::llround(count));
    if (std::abs(count-final_pressure_step) >
        128*std::numeric_limits<amrex::Real>::epsilon()*std::max(amrex::Real(1), count))
        throw std::runtime_error("nonlinear Taylor-Green final_time must be an integer multiple of dt");
    int const advances = final_pressure_step+1;

    // psi = speed*sin(k*x)*sin(k*y)/k. The face integrals of (psi_y,-psi_x,0)
    // are differences of the same streamfunction values at face endpoints.
    // Wrap endpoint indices before evaluation so both periodic copies agree.
    int const nx = domain.length(0), ny = domain.length(1), nz = domain.length(2);
    auto const periodicity = geom.periodicity();
    amrex::Array<amrex::MultiFab const*, 3> faces{};
    for (int d = 0; d < 3; ++d) {
        auto& face = solver.m_ucont[d];
        for (amrex::MFIter mfi(face, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const flux = face.array(mfi);
            amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                auto const sin_x = std::sin(wave_number*(i%nx)*h[0]);
                auto const sin_y = std::sin(wave_number*(j%ny)*h[1]);
                if (d == 0) {
                    auto const next_y = std::sin(wave_number*((j+1)%ny)*h[1]);
                    flux(i,j,k) = ((speed/wave_number*sin_x*next_y) -
                                   (speed/wave_number*sin_x*sin_y))*h[2];
                } else if (d == 1) {
                    auto const next_x = std::sin(wave_number*((i+1)%nx)*h[0]);
                    flux(i,j,k) = ((speed/wave_number*sin_x*sin_y) -
                                   (speed/wave_number*next_x*sin_y))*h[2];
                } else {
                    flux(i,j,k) = 0;
                }
            });
        }
        face.OverrideSync(periodicity);
        face.FillBoundary(periodicity);
        faces[d] = &face;
    }
    auto const& metric = solver.m_metric_data;
    auto const epoch = solver.m_metric_epoch;
    amrex::MultiFab divergence(solver.m_ba, solver.m_dm, 1, 0);
    compute_metric_divergence(faces, metric, epoch, cfg, divergence);
    auto initial_divergence = divergence.norm0(0, 0);
    // Bound the mean-free startup pressure in RMS by ||D F^0||_inf/dt
    // times the inverse Cartesian periodic Laplacian spectral gap.
    amrex::Real lambda_min = std::numeric_limits<amrex::Real>::max();
    for (int d = 0; d < 3; ++d) {
        if (domain.length(d) == 1) continue;
        auto const mode = std::sin(wave_number/(2*domain.length(d)))/h[d];
        lambda_min = std::min(lambda_min, 4*mode*mode);
    }
    auto const startup_rhs_linf = initial_divergence/dt;
    auto const startup_pressure_relative_bound =
        startup_rhs_linf/(lambda_min*(speed*speed/4));
    if (!std::isfinite(initial_divergence) || initial_divergence > 1e-10 ||
        !std::isfinite(startup_pressure_relative_bound) ||
        startup_pressure_relative_bound > startup_relative_pressure_budget)
        throw std::runtime_error("nonlinear Taylor-Green startup divergence/dt exceeds pressure pollution budget");

    sync_metric_ucat_from_ucont(faces, metric, epoch, cfg, solver.m_ucat);
    for (amrex::MFIter mfi(solver.m_p, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const p = solver.m_p.array(mfi);
        amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            p(i,j,k) = speed*speed/4*(std::cos(2*wave_number*(i+0.5)*h[0]) +
                                     std::cos(2*wave_number*(j+0.5)*h[1]));
        });
    }
    solver.m_phi.setVal(0);
    solver.mark_valid_modified();
    solver.fill_ghost_cells();
    for (auto* older : {&solver.m_ucat_old, &solver.m_ucat_older})
        amrex::MultiFab::Copy(*older, solver.m_ucat, 0, 0, 3, solver.m_nghost);
    for (int d=0; d<3; ++d)
        for (auto* older : {&solver.m_ucont_old[d], &solver.m_ucont_older[d]})
            amrex::MultiFab::Copy(*older, solver.m_ucont[d], 0, 0, 1, solver.m_nghost);
    solver.m_time = 0;
    solver.m_step = 0;
    solver.m_history_depth = 1;

    std::ofstream report;
    auto const io = amrex::ParallelDescriptor::IOProcessor();
    if (io) {
        report.open(report_path);
        report.precision(17);
    }
    check_io(!io || bool(report));
    if (io)
        report << "{\"schema\":\"avwis-nonlinear-taylor-green-v1\",\"forcing\":\"none\","
               << "\"pressure_time_layer\":\"explicit n; paired with pre-step velocity\","
               << "\"ranks\":" << amrex::ParallelDescriptor::NProcs()
               << ",\"n_cell\":[" << nx << ',' << ny << ',' << nz << ']'
               << ",\"dt\":" << dt << ",\"viscosity\":" << viscosity
               << ",\"velocity_amplitude\":" << speed << ",\"advances\":" << advances
               << ",\"initial_divergence_linf\":" << initial_divergence
               << ",\"startup_rhs_linf\":" << startup_rhs_linf
               << ",\"startup_laplacian_gap\":" << lambda_min
               << ",\"startup_pressure_relative_bound\":" << startup_pressure_relative_bound
               << ",\"startup_pressure_relative_budget\":" << startup_relative_pressure_budget
               << ",\"series\":[";

    amrex::MultiFab previous(solver.m_ba, solver.m_dm, 3, 0);
    amrex::MultiFab errors(solver.m_ba, solver.m_dm, 8, 0);
    auto const cell_count = domain.numPts();
    auto const decay = 2*viscosity*wave_number*wave_number;
    amrex::Real max_divergence = initial_divergence;
    amrex::Real max_residual = 0;
    for (int n=0; n<advances; ++n) {
        auto const time = solver.m_time;
        auto const u_amplitude = speed*std::exp(-decay*time);
        auto const u_next = u_amplitude*std::exp(-decay*dt);
        amrex::MultiFab::Copy(previous, solver.m_ucat, 0, 0, 3, 0);
        solver.advance_one_step(dt, viscosity, {});
        auto const& projection = solver.last_step_projection();
        max_divergence = std::max(max_divergence, projection.max_divergence_after);
        max_residual = std::max(max_residual, projection.full_relative_residual);
        for (amrex::MFIter mfi(errors, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const out = errors.array(mfi);
            auto const old = previous.const_array(mfi);
            auto const curr = solver.m_ucat.const_array(mfi);
            auto const p = solver.m_p.const_array(mfi);
            auto const phi = solver.m_phi.const_array(mfi);
            amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                auto const x = wave_number*(i+0.5)*h[0];
                auto const y = wave_number*(j+0.5)*h[1];
                auto const ux = std::sin(x)*std::cos(y);
                auto const uy = -std::cos(x)*std::sin(y);
                auto const pe = u_amplitude*u_amplitude/4*(std::cos(2*x)+std::cos(2*y));
                auto const dp = p(i,j,k)-pe;
                auto const du = old(i,j,k,0)-u_amplitude*ux;
                auto const dv = old(i,j,k,1)-u_amplitude*uy;
                auto const dun = curr(i,j,k,0)-u_next*ux;
                auto const dvn = curr(i,j,k,1)-u_next*uy;
                out(i,j,k,0) = dp*dp;
                out(i,j,k,1) = du*du+dv*dv+old(i,j,k,2)*old(i,j,k,2);
                out(i,j,k,2) = dun*dun+dvn*dvn+curr(i,j,k,2)*curr(i,j,k,2);
                out(i,j,k,3) = p(i,j,k);
                out(i,j,k,4) = phi(i,j,k)*phi(i,j,k);
                out(i,j,k,5) = p(i,j,k)*p(i,j,k);
                out(i,j,k,6) = pe*pe;
                out(i,j,k,7) = old(i,j,k,0)*old(i,j,k,0) + old(i,j,k,1)*old(i,j,k,1)
                             + old(i,j,k,2)*old(i,j,k,2);
            });
        }
        amrex::Array<amrex::Real, 8> norms{};
        for (int c=0; c<8; ++c) {
            auto const value = global_sum(errors.sum(c, true))/cell_count;
            norms[c] = c==3 ? value : std::sqrt(value);
            if (!std::isfinite(norms[c]))
                throw std::runtime_error("nonlinear Taylor-Green produced a nonfinite error");
        }
        if (io) {
            if (n) report << ',';
            report << "{\"step\":" << solver.m_step
                   << ",\"pressure_time\":" << time << ",\"velocity_time\":" << time
                   << ",\"advanced_velocity_time\":" << solver.m_time
                   << ",\"pressure_l2\":" << norms[0] << ",\"velocity_l2\":" << norms[1]
                   << ",\"advanced_velocity_l2\":" << norms[2] << ",\"pressure_mean\":" << norms[3]
                   << ",\"phi_rms\":" << norms[4] << ",\"pressure_rms\":" << norms[5]
                   << ",\"analytic_pressure_rms\":" << norms[6]
                   << ",\"velocity_rms\":" << norms[7] << '}';
        }
    }
    if (io)
        report << "],\"max_divergence\":" << max_divergence
               << ",\"max_full_relative_residual\":" << max_residual
               << ",\"status\":\"COMPLETED\"}\n";
    check_io(!io || bool(report));
}

void run_nonlinear_taylor_green_case(
    AVWiSSolver& solver, amrex::Real dt, amrex::Real final_time,
    amrex::Real viscosity, std::string const& report_path)
{
    AVWiSCaseRunnerAccess::run_nonlinear_taylor_green_case_impl(
        solver, dt, final_time, viscosity, report_path);
}
