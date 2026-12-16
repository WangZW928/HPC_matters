#include "AVWiSGeneralRunOptions.H"

#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

GeneralTimeMethod read_general_time_options(amrex::ParmParse const& input,
                                           GeneralAdvanceOptions& options,
                                           bool accept_legacy_incremental)
{
    bool legacy_incremental = false;
    bool const has_legacy = accept_legacy_incremental &&
        input.query("vwis_incremental", legacy_incremental);
    std::string method = legacy_incremental ? "vwis_cn" : "coupled_cn";
    bool const explicit_method = input.query("time_scheme", method);
    auto selected = GeneralTimeMethod::CoupledCN;
    if (method == "vwis_cn") {
        selected = GeneralTimeMethod::VWiSCN;
    } else if (method == "vwis_bdf2") {
        selected = GeneralTimeMethod::VWiSBDF2;
        options.vwis_time_scheme = VWiSTimeScheme::BDF2;
    } else if (method != "coupled_cn") {
        throw std::invalid_argument("time_scheme must be coupled_cn, vwis_cn or vwis_bdf2");
    }
    bool const native = selected != GeneralTimeMethod::CoupledCN;
    if (native) {
        amrex::Real st = 1, legacy_st = 1;
        input.query("st", st);
        input.query("St", legacy_st);
        if (st != 1 || legacy_st != 1) {
            throw std::invalid_argument("native time_scheme requires st=1 (legacy St=1)");
        }
    }
    if (has_legacy && legacy_incremental != native) {
        throw std::invalid_argument("vwis_incremental conflicts with time_scheme");
    }

    std::string solver = explicit_method && native ? "newton_gmres" : "picard";
    input.query("nonlinear_solver", solver);
    if (solver == "newton_gmres" && native) {
        options.nonlinear_solver = GeneralNonlinearSolver::NewtonGMRES;
        input.query("krylov_restart", options.krylov_restart);
        input.query("max_linear_iterations", options.max_linear_iterations);
        if (options.krylov_restart <= 0 || options.max_linear_iterations <= 0) {
            throw std::invalid_argument("Newton-GMRES iteration limits must be positive");
        }
    } else {
        if (solver == "anderson" && !native) {
            options.nonlinear_solver = GeneralNonlinearSolver::Anderson;
            input.query("anderson_depth", options.krylov_restart);
            if (options.krylov_restart <= 0) {
                throw std::invalid_argument("anderson_depth must be positive");
            }
        } else if (solver != "picard") {
            throw std::invalid_argument(native ?
                "native time_scheme requires nonlinear_solver=picard or newton_gmres" :
                "coupled_cn requires nonlinear_solver=picard or anderson");
        }
        if (input.contains("krylov_restart") || input.contains("max_linear_iterations")) {
            throw std::invalid_argument("Krylov controls require nonlinear_solver=newton_gmres");
        }
    }
    if (solver != "anderson" && input.contains("anderson_depth")) {
        throw std::invalid_argument("anderson_depth requires nonlinear_solver=anderson");
    }
    return selected;
}

char const* time_method_name(GeneralTimeMethod method)
{
    switch (method) {
    case GeneralTimeMethod::CoupledCN: return "coupled_cn";
    case GeneralTimeMethod::VWiSCN: return "vwis_cn";
    case GeneralTimeMethod::VWiSBDF2: return "vwis_bdf2";
    }
    throw std::invalid_argument("unknown time scheme");
}

char const* nonlinear_solver_name(GeneralNonlinearSolver solver)
{
    switch (solver) {
    case GeneralNonlinearSolver::Picard: return "picard";
    case GeneralNonlinearSolver::NewtonGMRES: return "newton_gmres";
    case GeneralNonlinearSolver::Anderson: return "anderson";
    }
    throw std::invalid_argument("unknown nonlinear solver");
}

amrex::Real accepted_pressure_time(GeneralTimeMethod method, int step, amrex::Real dt)
{
    if (step == 0) return 0;
    return (method == GeneralTimeMethod::VWiSBDF2 && step > 1 ?
        amrex::Real(step) : amrex::Real(step) - amrex::Real(0.5))*dt;
}

char const* advance_status(GeneralAdvanceResult::Status status)
{
    using Status = GeneralAdvanceResult::Status;
    switch (status) {
    case Status::Converged: return "Converged";
    case Status::InvalidInitialState: return "InvalidInitialState";
    case Status::PressureFailure: return "PressureFailure";
    case Status::IterationLimit: return "IterationLimit";
    case Status::LinearFailure: return "LinearFailure";
    case Status::LineSearchFailure: return "LineSearchFailure";
    }
    return "unknown";
}

char const* pressure_status(GeneralPressureSolveResult::Status status)
{
    using Status = GeneralPressureSolveResult::Status;
    switch (status) {
    case Status::Converged: return "Converged";
    case Status::Incompatible: return "Incompatible";
    case Status::Breakdown: return "Breakdown";
    case Status::IterationLimit: return "IterationLimit";
    }
    return "unknown";
}

void validate_accepted_time_step(GeneralTimeMethod method, GeneralAdvanceState const& state,
                                 GeneralAdvanceResult const& result, amrex::Real dt)
{
    using amrex::Real;
    bool const bdf2_step = method == GeneralTimeMethod::VWiSBDF2 && state.step > 1;
    Real const coefficient = bdf2_step ? Real(1.5) : Real(1);
    Real const expected = accepted_pressure_time(method, state.step, dt);
    Real const slop = std::min(dt/8, 8*std::numeric_limits<Real>::epsilon()*state.step*(state.step*dt));
    if (result.time_coefficient != coefficient || state.pressure_time != result.pressure_time ||
        std::abs(state.pressure_time - expected) > slop) {
        throw std::runtime_error("inconsistent accepted pressure time or integration coefficient");
    }
    for (Real const value : {state.time, state.pressure_time, result.fixed_point_error,
                            result.momentum_defect, result.pressure.residual_l2,
                            result.max_divergence, result.max_boundary_flux_error,
                            result.initial_residual_l2, result.final_residual_l2,
                            result.min_spacing, result.cfl_dt}) {
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite time-integrator diagnostics");
    }
}

std::string advance_failure_message(int step, GeneralAdvanceResult const& result)
{
    auto const& pressure = result.pressure;
    std::ostringstream text;
    text << std::setprecision(17) << "step " << step
         << " status=" << advance_status(result.status)
         << " pressure_status=" << pressure_status(pressure.status)
         << " pressure_residual_l2=" << pressure.residual_l2
         << " integrated_compatibility_defect=" << pressure.integrated_compatibility_defect
         << " iterations=" << result.iterations << " pressure_iterations=" << pressure.iterations;
    if (pressure.refinement_iterations != 0 || pressure.rounding_trials != 0) {
        text << " pressure_refinement_iterations=" << pressure.refinement_iterations
             << " pressure_rounding_trials=" << pressure.rounding_trials;
    }
    text << " time_coefficient=" << result.time_coefficient << " pressure_time=" << result.pressure_time
         << " linear_iterations=" << result.linear_iterations
         << " nonlinear_evaluations=" << result.nonlinear_evaluations
         << " rejected_steps=" << result.rejected_steps
         << " initial_residual_l2=" << result.initial_residual_l2
         << " final_residual_l2=" << result.final_residual_l2
         << " fixed_point_error=" << result.fixed_point_error
         << " momentum_defect=" << result.momentum_defect
         << " max_divergence=" << result.max_divergence
         << " boundary_error=" << result.max_boundary_flux_error;
    return text.str();
}

void write_time_diagnostics(std::ostream& out, GeneralTimeMethod method,
                            GeneralAdvanceResult const& result)
{
    if (method == GeneralTimeMethod::VWiSBDF2 && result.time_coefficient == 1) {
        method = GeneralTimeMethod::VWiSCN;
    }
    out << ",\"time_scheme\":\"" << time_method_name(method) << '"'
        << ",\"time_coefficient\":" << result.time_coefficient
        << ",\"advance_status\":\"" << advance_status(result.status) << '"'
        << ",\"linear_iterations\":" << result.linear_iterations
        << ",\"nonlinear_evaluations\":" << result.nonlinear_evaluations
        << ",\"rejected_steps\":" << result.rejected_steps
        << ",\"initial_residual_l2\":" << result.initial_residual_l2
        << ",\"final_residual_l2\":" << result.final_residual_l2
        << ",\"min_spacing\":" << result.min_spacing
        << ",\"cfl_dt\":";
    if (std::isfinite(result.cfl_dt) && result.cfl_dt > 0) out << result.cfl_dt;
    else out << "null";
    auto const& pressure = result.pressure;
    if (pressure.refinement_iterations != 0 || pressure.rounding_trials != 0) {
        out << ",\"pressure_refinement_iterations\":" << pressure.refinement_iterations
            << ",\"pressure_rounding_trials\":" << pressure.rounding_trials;
    }
}

GeneralRunReport::GeneralRunReport(std::string const& path) : path_(path)
{
    if (amrex::ParallelDescriptor::IOProcessor()) {
        staging_ = path + ".staging-XXXXXX";
        int const fd = ::mkstemp(staging_.data());
        if (fd >= 0) {
            ::close(fd);
            output_.open(staging_);
        } else {
            staging_.clear();
            output_.setstate(std::ios::failbit);
        }
    }
}

GeneralRunReport::~GeneralRunReport()
{
    if (!staging_.empty()) {
        output_.close();
        std::error_code error;
        std::filesystem::remove(staging_, error);
    }
}

void GeneralRunReport::check() const
{
    int good = !amrex::ParallelDescriptor::IOProcessor() || bool(output_);
    amrex::ParallelDescriptor::ReduceIntMin(good);
    if (!good) throw std::runtime_error("cannot write flow report: " + path_);
}

void GeneralRunReport::publish()
{
    int good = 1;
    if (amrex::ParallelDescriptor::IOProcessor()) {
        output_.close();
        std::error_code error;
        if (output_) std::filesystem::rename(staging_, path_, error);
        good = bool(output_) && !error;
        if (good) staging_.clear();
    }
    amrex::ParallelDescriptor::ReduceIntMin(good);
    if (!good) throw std::runtime_error("cannot publish flow report: " + path_);
}
