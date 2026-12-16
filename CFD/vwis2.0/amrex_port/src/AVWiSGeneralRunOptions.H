#ifndef AVWIS_GENERAL_RUN_OPTIONS_H_
#define AVWIS_GENERAL_RUN_OPTIONS_H_

#include "AVWiSGeneralAdvance.H"

#include <AMReX_ParmParse.H>

#include <fstream>
#include <string>

enum class GeneralTimeMethod { CoupledCN, VWiSCN, VWiSBDF2 };

GeneralTimeMethod read_general_time_options(amrex::ParmParse const& input,
                                           GeneralAdvanceOptions& options,
                                           bool accept_legacy_incremental = false);

char const* time_method_name(GeneralTimeMethod method);
char const* nonlinear_solver_name(GeneralNonlinearSolver solver);
char const* advance_status(GeneralAdvanceResult::Status status);
char const* pressure_status(GeneralPressureSolveResult::Status status);

// Expected pressure timestamp in a fixed-dt trajectory starting at time zero.
amrex::Real accepted_pressure_time(GeneralTimeMethod method, int step, amrex::Real dt);

void validate_accepted_time_step(GeneralTimeMethod method, GeneralAdvanceState const& state,
                                 GeneralAdvanceResult const& result, amrex::Real dt);

std::string advance_failure_message(int step, GeneralAdvanceResult const& result);

// Appends fields to a JSON object whose step and pressure_time are supplied
// by the caller. The method reported here is the actual method for this step.
void write_time_diagnostics(std::ostream& out, GeneralTimeMethod method,
                            GeneralAdvanceResult const& result);

// Write the report in a sibling file on the I/O rank. A completed document
// replaces the target atomically; rejected steps leave the target untouched.
class GeneralRunReport {
public:
    explicit GeneralRunReport(std::string const& path);
    ~GeneralRunReport();
    std::ofstream& stream() { return output_; }
    void check() const;
    void publish();

private:
    std::string path_;
    std::string staging_;
    std::ofstream output_;
};

#endif
