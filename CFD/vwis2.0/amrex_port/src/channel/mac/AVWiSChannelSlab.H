#ifndef AVWIS_CHANNEL_SLAB_H_
#define AVWIS_CHANNEL_SLAB_H_

#include "AVWiSTurbulentChannel.H"

#include <AMReX_MultiFab.H>
#include <AMReX_ccse-mpi.H>

#include <array>
#include <cstddef>

namespace avwis::channel {

// Each rank owns its half-open interval of cells and their lower y faces.
// The last rank also owns the physical top face. All FAB indices are global.
class ChannelSlab {
public:
    ChannelSlab(const Mesh& mesh, bool integrate_budget);
    ~ChannelSlab();

    ChannelSlab(const ChannelSlab&) = delete;
    ChannelSlab& operator=(const ChannelSlab&) = delete;

    bool split() const noexcept { return ranks_ > 1; }
    bool lower() const noexcept { return rank_ == 0; }
    bool upper() const noexcept { return rank_ == ranks_-1; }
    int rank() const noexcept { return rank_; }
    int ranks() const noexcept { return ranks_; }
    int begin() const noexcept { return begin_; }
    int end() const noexcept { return end_; }
    int boundary(int rank) const noexcept;

    amrex::FArrayBox& velocity() noexcept { return velocity_[active_][rank_]; }
    amrex::FArrayBox& eddy() noexcept { return eddy_[rank_]; }
    amrex::FArrayBox* budget() noexcept { return integrate_budget_ ? &budget_[rank_] : nullptr; }

    // Calls on a rank are serial. Adjacent ranks match by message order.
    // A rank of -1
    // skips that direction, while zero bytes permit a null buffer.
    // On return the send buffer can be reused and the receive is visible to
    // the next launch on the calling AMReX stream.
    void transfer(int dest, const void* send, std::size_t send_bytes,
                  int src, void* receive, std::size_t receive_bytes);

private:
    const int rank_, ranks_, ny_, begin_, end_;
    const bool integrate_budget_;
    int active_ = 0;
    std::array<amrex::MultiFab,2> velocity_;
    amrex::MultiFab residual_, eddy_, budget_;

    // Direction 0 is the lower neighbor, direction 1 the upper neighbor.
    struct Message {
        bool sends = false;
        bool receives = false;
        const void* send = nullptr;
        void* receive = nullptr;
        std::size_t send_bytes = 0;
        std::size_t receive_bytes = 0;
    };
    std::array<amrex::Gpu::DeviceVector<Real>,2> plane_send_, plane_receive_;
#ifdef AMREX_USE_MPI
    MPI_Comm comm_ = MPI_COMM_NULL;
    bool gpu_aware_mpi_ = false;
    std::array<amrex::Gpu::PinnedVector<unsigned char>,2> host_send_, host_receive_;
#endif

#if defined(AMREX_USE_MPI) && defined(AMREX_USE_CUDA)
    MPI_Win shared_window_ = MPI_WIN_NULL;
    std::size_t shared_stride_ = 0;
    std::array<unsigned char*,2> shared_send_{}, shared_receive_{};

    void initialize_shared(std::size_t capacity);
#endif

    int neighbor(int direction) const noexcept;
    void transfer(const std::array<Message,2>& messages);
    // An upper-only exchange receives from above and sends the lower face below.
    void exchange_halos(amrex::FArrayBox& field, int first_component, int components,
                        bool upper_only = false);

    friend void advance_channel_slab_step(ChannelSlab&, ChannelProjection&, const Mesh&,
                                          Real, bool);
    friend void fill_slab_boundary(amrex::FArrayBox&, const Mesh&, ChannelSlab&);
    friend void compute_slab_eddy(amrex::FArrayBox&, const amrex::FArrayBox&,
                                  const Mesh&, ChannelSlab&);
};

void initialize_slab_velocity(ChannelSlab& slab, const Mesh& mesh, const Options& options);
void advance_channel_slab_step(ChannelSlab& slab, ChannelProjection& pressure,
                               const Mesh& mesh, Real dt, bool collect_budget = true);
void fill_slab_boundary(amrex::FArrayBox& velocity, const Mesh& mesh, ChannelSlab& slab);
void compute_slab_eddy(amrex::FArrayBox& eddy, const amrex::FArrayBox& velocity,
                       const Mesh& mesh, ChannelSlab& slab);

} // namespace avwis::channel

#endif
