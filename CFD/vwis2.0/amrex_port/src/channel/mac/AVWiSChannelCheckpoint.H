#ifndef AVWIS_CHANNEL_CHECKPOINT_H_
#define AVWIS_CHANNEL_CHECKPOINT_H_

#include "AVWiSTurbulentChannel.H"

#include <functional>
#include <iosfwd>

namespace avwis::channel {

class ChannelSlab;

struct CheckpointState {
    std::uint64_t run_id = 0;
    int step = 0;
    int sample_step = -1;
    int sample_index = -1;
};

struct CheckpointInfo {
    Options options;
    CheckpointState state;
};

CheckpointInfo inspect_checkpoint(const std::string& path);

// The checkpoint stores component-major AMReX FAB data, x varying fastest,
// with the padded velocity bounds specified by Mesh::velocity_box. Reading
// into a null budget pointer verifies the file and discards that payload.
CheckpointState read_checkpoint(const std::string& path, const Options& expected,
                                amrex::FArrayBox& velocity,
                                amrex::FArrayBox* budget = nullptr);
void write_checkpoint(const std::string& path, const Options& options, CheckpointState state,
                      const amrex::FArrayBox& velocity, const amrex::FArrayBox* budget);

// Every rank participates. The AVWCHAN1 field ordering is independent of rank
// count. The reader restores owned rows, and the caller refreshes the halos.
CheckpointInfo inspect_slab_checkpoint(const std::string& path);
CheckpointState read_slab_checkpoint(const std::string& path, const Options& expected,
                                     ChannelSlab& slab);
void write_slab_checkpoint(const std::string& path, const Options& options,
                           CheckpointState state, ChannelSlab& slab);

void publish_channel_file(const std::string& path,
                          const std::function<void(std::ostream&)>& write);
std::uint64_t new_channel_id();

} // namespace avwis::channel

#endif
