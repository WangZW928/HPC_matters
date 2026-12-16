#ifndef AVWIS_GENERAL_CHECKPOINT_H_
#define AVWIS_GENERAL_CHECKPOINT_H_

#include "AVWiSGeneralAdvance.H"

#include <string>

struct GeneralCheckpointIdentity {
    std::string mapping;
    std::string grid_fingerprint;
    amrex::Array<int, 3> cells;
    amrex::Array<int, 3> periodic;
    // Side identities, including the supported homogeneous boundary data.
    amrex::Array<std::string, 6> boundaries;
    amrex::Real dt;
    amrex::Real viscosity;
    amrex::Real requested_pressure_sample;
    bool energy_constraint = false;
    bool local_conservation = false;
};

struct GeneralPressureSample {
    bool ready = false;
    amrex::Real lower_time = -1;
    amrex::Real upper_time = -1;
};

// Store only accepted valid cells and faces. Pressure is the accepted midpoint
// multiplier. Destination halos are rebuilt by the driver after loading;
// the saved layouts and MPI rank count can differ from the current run.
void write_general_checkpoint(
    std::string const& path, GeneralCheckpointIdentity const& identity,
    GeneralAdvanceState const& state, GeneralPressureSample const& sample,
    amrex::MultiFab const& sampled_pressure);

GeneralPressureSample read_general_checkpoint(
    std::string const& path, GeneralCheckpointIdentity const& identity,
    amrex::Geometry const& geometry, GeneralAdvanceState& state,
    amrex::MultiFab& sampled_pressure);

#endif
