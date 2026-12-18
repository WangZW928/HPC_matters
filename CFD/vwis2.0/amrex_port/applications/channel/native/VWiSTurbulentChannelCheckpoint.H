#ifndef AVWIS_VWIS_TURBULENT_CHANNEL_CHECKPOINT_H_
#define AVWIS_VWIS_TURBULENT_CHANNEL_CHECKPOINT_H_

#include "AVWiSChannelCheckpoint.H"
#include "AVWiSGeneralCheckpoint.H"

namespace vwis_channel {

enum class WallDamping { None, VanDriest };
inline constexpr int van_driest_a_plus = 26;

struct MacOrigin {
    avwis::channel::Options grid;
    avwis::channel::CheckpointState state;
    amrex::Real max_divergence = 0;
    amrex::Real bulk_velocity = 0;
    amrex::Real kinetic_energy = 0;
    amrex::Real plane_error = 0;
    amrex::Real shear_error = 0;
};

struct NativeContract {
    MacOrigin mac;
    std::uint64_t run_id = 0;
    amrex::Real dt = 0;
    std::string time_scheme, les_model, les_filter, les_average;
    amrex::Real cs2 = 0, max_cs2 = 0, epsilon = 0;
    WallDamping wall_damping = WallDamping::None;
};

NativeContract read_native_contract(std::string const& directory);
void check_native_checkpoint_before_allocation(std::string const& directory,
    NativeContract const& contract, GeneralTimeMethod method, int stop_after);

GeneralCheckpointIdentity native_identity(NativeContract const& contract,
    std::string const& mapping, GeneralTimeMethod method, GeneralAdvanceOptions const& options);

void write_native_checkpoint(std::string const& directory, NativeContract const& contract,
    GeneralCheckpointIdentity const& identity, GeneralAdvanceState const& state,
    VWiSIncrementalHistory const& history);

} // namespace vwis_channel
#endif
