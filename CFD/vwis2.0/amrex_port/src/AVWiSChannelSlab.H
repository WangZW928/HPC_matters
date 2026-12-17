#ifndef AVWIS_CHANNEL_SLAB_H
#define AVWIS_CHANNEL_SLAB_H

#include "AVWiSTurbulentChannel.H"

#include <AMReX_ccse-mpi.H>

#include <cstddef>
#include <cstdint>
#include <optional>

namespace avwis::channel {

// In a two-rank run, the half-open y interval owns cells and their lower faces.
// The upper rank also owns the physical top wall and its ghost layer.
class ChannelSlab {
public:
    explicit ChannelSlab(const Mesh& mesh);
    ~ChannelSlab();

    ChannelSlab(const ChannelSlab&) = delete;
    ChannelSlab& operator=(const ChannelSlab&) = delete;

    bool split() const noexcept { return peer_ >= 0; }
    bool lower() const noexcept { return begin_ == 0; }
    int begin() const noexcept { return begin_; }
    int end() const noexcept { return end_; }

    // Both ranks call in the same order. Zero bytes permit a null buffer.
    // The send is consumed and the receive is visible to the next AMReX launch.
    void exchange(const void* send, std::size_t send_bytes,
                  void* receive, std::size_t receive_bytes);

    // Both ranks participate. Rank zero receives the complete checkpoint fields.
    void gather(amrex::FArrayBox& velocity, amrex::FArrayBox* budget, const Mesh& mesh);

private:
    int begin_ = 0;
    int end_;
    int peer_ = -1;
#ifdef AMREX_USE_MPI
    MPI_Comm comm_ = MPI_COMM_NULL;
#endif
    bool gpu_aware_mpi_ = false;
    amrex::Gpu::PinnedVector<unsigned char> host_send_, host_receive_;
    amrex::Gpu::DeviceVector<Real> plane_send_, plane_receive_;

#if defined(AMREX_USE_MPI) && defined(AMREX_USE_CUDA)
    MPI_Win shared_window_ = MPI_WIN_NULL;
    unsigned char* shared_buffer_ = nullptr;
    std::size_t shared_stride_ = 0;
    std::uint64_t shared_epoch_ = 0;

    void initialize_shared(std::size_t capacity);
    void exchange_shared(const void* send, std::size_t send_bytes,
                         void* receive, std::size_t receive_bytes);
#endif

    void exchange_impl(const void* send, std::size_t send_bytes,
                       void* receive, std::size_t receive_bytes, bool allow_shared);
    void exchange_plane(amrex::FArrayBox& field, std::optional<int> send_y,
                        std::optional<int> receive_y,
                        int first_component, int components);

    friend void advance_channel_slab_step(amrex::FArrayBox&, amrex::FArrayBox&,
                                          amrex::FArrayBox&, amrex::FArrayBox&,
                                          amrex::FArrayBox*, ChannelProjection&,
                                          const Mesh&, Real, ChannelSlab&);
    friend void fill_slab_boundary(amrex::FArrayBox&, const Mesh&, ChannelSlab&);
    friend void compute_slab_eddy(amrex::FArrayBox&, const amrex::FArrayBox&,
                                  const Mesh&, ChannelSlab&);
};

// The distinct velocity FABs have the same global padded layout and
// exchange ownership each stage. The updated state is returned in velocity.
void advance_channel_slab_step(amrex::FArrayBox& velocity, amrex::FArrayBox& next_velocity,
                               amrex::FArrayBox& residual, amrex::FArrayBox& eddy,
                               amrex::FArrayBox* face_budget,
                               ChannelProjection& pressure, const Mesh& mesh,
                               Real dt, ChannelSlab& slab);
void fill_slab_boundary(amrex::FArrayBox& velocity, const Mesh& mesh, ChannelSlab& slab);
void compute_slab_eddy(amrex::FArrayBox& eddy, const amrex::FArrayBox& velocity,
                       const Mesh& mesh, ChannelSlab& slab);

} // namespace avwis::channel

#endif
