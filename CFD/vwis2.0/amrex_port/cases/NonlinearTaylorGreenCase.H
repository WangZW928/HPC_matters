#ifndef AVWIS_NONLINEAR_TAYLOR_GREEN_CASE_H_
#define AVWIS_NONLINEAR_TAYLOR_GREEN_CASE_H_

#include <AMReX_REAL.H>
#include <string>

class AVWiSSolver;

// Advance the unforced vortex through the pressure sample at final_time.
void run_nonlinear_taylor_green_case(
    AVWiSSolver& solver, amrex::Real dt, amrex::Real final_time,
    amrex::Real viscosity, std::string const& report_path);

#endif
