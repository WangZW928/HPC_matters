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

LESOptions read_general_les_options(amrex::ParmParse const& input)
{
    LESOptions options;
    std::string model = "none", filter = "full", average = "local";
    input.query("les_model", model);
    input.query("les_filter", filter);
    input.query("les_average", average);
    if (model == "smagorinsky") options.model = LESModel::Smagorinsky;
    else if (model == "dynamic") options.model = LESModel::Dynamic;
    else if (model != "none") {
        throw std::invalid_argument("les_model must be none, smagorinsky or dynamic");
    }
    if (filter == "ik") options.filter = LESFilter::IK;
    else if (filter != "full") {
        throw std::invalid_argument("les_filter must be full or ik");
    }
    if (average == "i") options.average = LESAverage::I;
    else if (average == "j") options.average = LESAverage::J;
    else if (average == "k") options.average = LESAverage::K;
    else if (average == "ik") options.average = LESAverage::IK;
    else if (average != "local") {
        throw std::invalid_argument("les_average must be local, i, j, k or ik");
    }
    input.query("les_cs2", options.cs2);
    input.query("les_max_cs2", options.max_cs2);
    input.query("les_epsilon", options.epsilon);
    std::string time = "frozen", wall = "none";
    bool const has_time = input.query("les_time", time);
    bool const has_wall = input.query("les_wall", wall);
    if (time == "implicit") options.time_treatment = LESTimeTreatment::Implicit;
    else if (time != "frozen") throw std::invalid_argument("les_time must be frozen or implicit");
    if (wall == "mixing_length") options.wall_treatment = LESWallTreatment::MixingLength;
    else if (wall != "none") throw std::invalid_argument("les_wall must be none or mixing_length");
    if (options.model == LESModel::None && (has_time || has_wall)) {
        throw std::invalid_argument("les_time and les_wall require an LES model");
    }
    validate_les_options(options);
    return options;
}

char const* les_model_name(LESModel model)
{
    switch (model) {
    case LESModel::None: return "none";
    case LESModel::Smagorinsky: return "smagorinsky";
    case LESModel::Dynamic: return "dynamic";
    }
    throw std::invalid_argument("unknown LES model");
}

char const* les_filter_name(LESFilter filter)
{
    switch (filter) {
    case LESFilter::Full: return "full";
    case LESFilter::IK: return "ik";
    }
    throw std::invalid_argument("unknown LES filter");
}

char const* les_average_name(LESAverage average)
{
    switch (average) {
    case LESAverage::Local: return "local";
    case LESAverage::I: return "i";
    case LESAverage::J: return "j";
    case LESAverage::K: return "k";
    case LESAverage::IK: return "ik";
    }
    throw std::invalid_argument("unknown LES average");
}

char const* les_time_name(LESTimeTreatment treatment)
{
    switch (treatment) {
    case LESTimeTreatment::Frozen: return "frozen";
    case LESTimeTreatment::Implicit: return "implicit";
    }
    throw std::invalid_argument("unknown LES time treatment");
}

char const* les_wall_name(LESWallTreatment treatment)
{
    switch (treatment) {
    case LESWallTreatment::None: return "none";
    case LESWallTreatment::MixingLength: return "mixing_length";
    }
    throw std::invalid_argument("unknown LES wall treatment");
}

bool has_opt_in_les_treatment(LESOptions const& options)
{
    return options.time_treatment != LESTimeTreatment::Frozen ||
           options.wall_treatment != LESWallTreatment::None;
}

void write_les_options(std::ostream& out, LESOptions const& options)
{
    if (options.model == LESModel::None) return;
    out << ",\"les\":{\"model\":\"" << les_model_name(options.model)
        << "\",\"filter\":\"" << les_filter_name(options.filter)
        << "\",\"average\":\"" << les_average_name(options.average) << '"'
        << ",\"cs2\":" << options.cs2 << ",\"max_cs2\":" << options.max_cs2
        << ",\"epsilon\":" << options.epsilon;
    if (has_opt_in_les_treatment(options)) {
        out << ",\"time_treatment\":\"" << les_time_name(options.time_treatment)
            << "\",\"wall_treatment\":\"" << les_wall_name(options.wall_treatment) << '"';
    }
    out << '}';
}

void write_les_statistics(std::ostream& out, GeneralLESStep const& les)
{
    auto const& stats = les.statistics;
    out << "\"time\":" << les.time
        << ",\"cs2_min\":" << stats.cs2_min << ",\"cs2_max\":" << stats.cs2_max
        << ",\"eddy_viscosity_min\":" << stats.eddy_viscosity_min
        << ",\"eddy_viscosity_max\":" << stats.eddy_viscosity_max
        << ",\"modeled_dissipation\":" << stats.modeled_dissipation
        << ",\"discrete_work\":" << stats.discrete_work
        << ",\"boundary_work\":" << stats.boundary_work
        << ",\"outlet_work\":" << stats.outlet_work
        << ",\"interior_work\":" << stats.interior_work
        << ",\"work_residual\":" << stats.work_residual;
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
    auto const& pressure = result.pressure;
    if (pressure.compensated_increment &&
        (method == GeneralTimeMethod::CoupledCN || !std::isfinite(pressure.single_residual_l2) ||
         !std::isfinite(pressure.residual_limit) ||
         !(0 <= pressure.residual_l2 && pressure.residual_l2 <= pressure.residual_limit &&
           pressure.residual_limit < pressure.single_residual_l2))) {
        throw std::runtime_error("inconsistent compensated pressure increment diagnostics");
    }
    if (result.les) {
        auto const& les = *result.les;
        auto const& stats = les.statistics;
        if (les.time + dt != state.time) throw std::runtime_error("inconsistent LES evaluation time");
        for (Real const value : {les.time, stats.cs2_min, stats.cs2_max, stats.eddy_viscosity_min,
                                 stats.eddy_viscosity_max, stats.modeled_dissipation, stats.discrete_work,
                                 stats.boundary_work, stats.outlet_work, stats.interior_work, stats.work_residual}) {
            if (!std::isfinite(value)) throw std::runtime_error("nonfinite LES diagnostics");
        }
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
    if (result.converged && pressure.compensated_increment) {
        // pressure_residual_l2 is the accepted combined residual, emitted by
        // the caller. The rejected single-field norm uses the same limit.
        out << ",\"pressure_compensated_increment\":true"
            << ",\"pressure_single_residual_l2\":" << pressure.single_residual_l2
            << ",\"pressure_residual_limit\":" << pressure.residual_limit;
    }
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
