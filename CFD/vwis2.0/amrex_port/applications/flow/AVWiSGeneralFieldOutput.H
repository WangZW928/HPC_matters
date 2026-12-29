#ifndef AVWIS_GENERAL_FIELD_OUTPUT_H_
#define AVWIS_GENERAL_FIELD_OUTPUT_H_

#include "AVWiSGeneralRunOptions.H"

#include <initializer_list>
#include <string>

namespace avwis {

// Collective. Check destinations against each other and every input path.
void check_general_output_paths(std::string const& report, std::string const& csv,
                                std::string const& checkpoint, std::string const& vtk_dir,
                                std::initializer_list<std::string> inputs);

// Collective. Preserve the indexed CSV contract using bounded gathers.
void write_general_csv(std::string const& path, amrex::Box const& domain,
                       GeneralAdvanceState const& state, amrex::MultiFab const& sampled_pressure,
                       GeneralTimeMethod time_method);

// Collective. Each rank writes its boxes with physical node coordinates and
// valid cell data. A null sampled_pressure omits the sample and its time.
void write_general_vtk(std::string const& directory, amrex::Box const& domain,
                       amrex::MultiFab const& nodes, GeneralAdvanceState const& state,
                       amrex::MultiFab const* sampled_pressure, amrex::Real sample_time);

} // namespace avwis

#endif
