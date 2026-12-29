#ifndef AVWIS_GENERAL_CHECKPOINT_H_
#define AVWIS_GENERAL_CHECKPOINT_H_

#include "AVWiSGeneralRunOptions.H"

#include <limits>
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
    GeneralTimeMethod time_method = GeneralTimeMethod::CoupledCN;
    bool vwis_stencil = false;
    bool inlet_history = false;
    bool zero_padded_restart = false;
    bool stores_pressure_sample = true;
    bool zero_padded_outlet_corners = false;
    LESOptions les;
    amrex::GpuArray<amrex::Real,3> body_force{};
};

struct GeneralPressureSample {
    bool ready = false;
    amrex::Real lower_time = -1;
    amrex::Real upper_time = -1;
};

// Store accepted valid cells and faces, including the previous velocity or
// flux endpoint when the native step needs it. Destination halos are rebuilt
// after loading. The saved layouts and MPI rank count may differ from the
// destination. The state and history are published together after validation.
// Algebraic LES fields are regenerated from that state and history; the
// checkpoint records the LES configuration used to advance them.
void write_general_checkpoint(
    std::string const& path, GeneralCheckpointIdentity const& identity,
    GeneralAdvanceState const& state, GeneralPressureSample const& sample,
    amrex::MultiFab const& sampled_pressure, VWiSIncrementalHistory const* history = nullptr);

GeneralPressureSample read_general_checkpoint(
    std::string const& path, GeneralCheckpointIdentity const& identity,
    amrex::Geometry const& geometry, GeneralAdvanceState& state,
    amrex::MultiFab& sampled_pressure, VWiSIncrementalHistory* history = nullptr,
    int stop_after = std::numeric_limits<int>::max());

#endif
