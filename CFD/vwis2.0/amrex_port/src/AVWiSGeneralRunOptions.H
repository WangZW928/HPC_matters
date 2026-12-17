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

LESOptions read_general_les_options(amrex::ParmParse const& input);
char const* les_model_name(LESModel model);
char const* les_filter_name(LESFilter filter);
char const* les_average_name(LESAverage average);
char const* les_time_name(LESTimeTreatment treatment);
char const* les_wall_name(LESWallTreatment treatment);
bool has_opt_in_les_treatment(LESOptions const& options);

// The options are a top-level report field; the statistics are the contents
// of a step's LES object, to which a full report can append field arrays.
void write_les_options(std::ostream& out, LESOptions const& options);
void write_les_statistics(std::ostream& out, GeneralLESStep const& les);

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
