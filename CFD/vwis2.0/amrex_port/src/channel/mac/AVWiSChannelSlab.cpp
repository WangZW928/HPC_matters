#include "AVWiSChannelSlab.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#if defined(AMREX_USE_CUDA) && defined(OPEN_MPI) && __has_include(<mpi-ext.h>)
#include <mpi-ext.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <numeric>
#include <utility>

#if defined(AMREX_USE_MPI) && defined(AMREX_USE_CUDA)
#include <unistd.h>
#endif

namespace avwis::channel {
namespace {

constexpr int y = 1;

amrex::Box y_slice(amrex::Box box, int first, int last)
{
    box.setSmall(y,first);
    box.setBig(y,last);
    return box;
}

void pack(Real* data, const amrex::FArrayBox& field, const amrex::Box& region,
          int first_component, int components)
{
    const amrex::Array4<Real> packed(data,region,components);
    const auto source = field.const_array();
    amrex::ParallelFor(region,components,[=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
        packed(i,j,k,n) = source(i,j,k,first_component+n);
    });
}

void unpack(amrex::FArrayBox& field, const Real* data, const amrex::Box& region,
            int first_component, int components)
{
    const amrex::Array4<const Real> packed(data,region,components);
    const auto destination = field.array();
    amrex::ParallelFor(region,components,[=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
        destination(i,j,k,first_component+n) = packed(i,j,k,n);
    });
}

#ifdef AMREX_USE_MPI
void stage_send(void* host, const void* source, std::size_t bytes)
{
#ifdef AMREX_USE_CUDA
    if (bytes != 0) {
        AMREX_CUDA_SAFE_CALL(cudaMemcpyAsync(host,source,bytes,cudaMemcpyDefault,
                                             amrex::Gpu::gpuStream()));
    }
#else
    amrex::Gpu::dtoh_memcpy_async(host,source,bytes);
#endif
}

void stage_receive(void* destination, const void* host, std::size_t bytes)
{
#ifdef AMREX_USE_CUDA
    if (bytes != 0) {
        AMREX_CUDA_SAFE_CALL(cudaMemcpyAsync(destination,host,bytes,cudaMemcpyDefault,
                                             amrex::Gpu::gpuStream()));
    }
#else
    amrex::Gpu::htod_memcpy_async(destination,host,bytes);
#endif
}
#endif

} // namespace

ChannelSlab::ChannelSlab(const Mesh& mesh, bool integrate_budget)
    : rank_(amrex::ParallelDescriptor::MyProc()), ranks_(amrex::ParallelDescriptor::NProcs()),
      ny_(mesh.cells.length(y)), begin_(boundary(rank_)), end_(boundary(rank_+1)),
      integrate_budget_(integrate_budget)
{
    if (ranks_ < 1 || ranks_ > ny_ || mesh.cells.smallEnd(y) != 0) {
        amrex::Abort("Channel slabs require a zero-based y grid and at least one cell per MPI rank");
    }

    amrex::Vector<amrex::Box> boxes(ranks_);
    amrex::Vector<int> owners(ranks_);
    for (int rank = 0; rank < ranks_; ++rank) {
        boxes[rank] = y_slice(mesh.cells,boundary(rank),boundary(rank+1)-1);
    }
    std::iota(owners.begin(),owners.end(),0);
    const amrex::BoxArray cells(boxes.data(),ranks_);
    const amrex::DistributionMapping mapping(std::move(owners));
    amrex::MFInfo allocation;
    allocation.SetArena(amrex::The_Device_Arena());
    velocity_[0].define(cells,mapping,3,1,allocation);
    residual_.define(cells,mapping,3,0,allocation);
    eddy_.define(cells,mapping,1,amrex::IntVect{1,split() ? 1 : 0,1},allocation);
    if (integrate_budget_) {
        boxes.back().setBig(y,ny_);
        budget_.define(amrex::BoxArray(boxes.data(),ranks_),mapping,3,0,allocation);
    }
    if (!split()) {
        return;
    }

    velocity_[1].define(cells,mapping,3,1,allocation);

#ifdef AMREX_USE_MPI
    amrex::ParmParse parameters;
    int gpu_aware = 0, shared_pinned = 0;
    parameters.query("channel_gpu_aware_mpi",gpu_aware);
    parameters.query("channel_shared_pinned",shared_pinned);
    if ((gpu_aware != 0 && gpu_aware != 1) || (shared_pinned != 0 && shared_pinned != 1)) {
        amrex::Abort("channel_gpu_aware_mpi and channel_shared_pinned must be 0 or 1");
    }
    if (shared_pinned && gpu_aware) {
        amrex::Abort("channel_shared_pinned and channel_gpu_aware_mpi are mutually exclusive");
    }
    gpu_aware_mpi_ = gpu_aware == 1;
    if (gpu_aware_mpi_) {
#ifndef AMREX_USE_CUDA
        amrex::Abort("channel_gpu_aware_mpi=1 requires a CUDA build");
#elif defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
        if (!MPIX_Query_cuda_support()) {
            amrex::Abort("channel_gpu_aware_mpi=1 requires CUDA-aware support in Open MPI");
        }
#elif defined(OPEN_MPI)
        amrex::Abort("channel_gpu_aware_mpi=1 requires an Open MPI build with CUDA support");
#endif
    }

    // Reserve a message context separate from AMReX and the driver.
    BL_MPI_REQUIRE(MPI_Comm_dup(amrex::ParallelDescriptor::Communicator(),&comm_));
    BL_MPI_REQUIRE(MPI_Comm_set_errhandler(comm_,MPI_ERRORS_RETURN));
    const int mode = gpu_aware+2*shared_pinned;
    int minimum_mode = 0;
    BL_MPI_REQUIRE(MPI_Allreduce(&mode,&minimum_mode,1,MPI_INT,MPI_MIN,comm_));
    if (mode != minimum_mode) {
        amrex::Abort("All channel ranks must select the same MPI transport");
    }

    const auto halo_values = std::size_t(mesh.velocity_box.length(0))*mesh.velocity_box.length(2)*3;
    for (int d = 0; d < 2; ++d) {
        if (neighbor(d) >= 0) {
            plane_send_[d].resize(halo_values);
            plane_receive_[d].resize(halo_values);
        }
    }
    if (shared_pinned) {
#ifdef AMREX_USE_CUDA
        const auto modes = std::size_t(mesh.cells.length(0)/2+1)*mesh.cells.length(2);
        initialize_shared(std::max(halo_values,2*modes)*sizeof(Real));
#else
        amrex::Abort("channel_shared_pinned=1 requires a CUDA build");
#endif
    }
    const char* transport = shared_pinned ? "shared pinned host (same-node neighbors), pinned host elsewhere"
        : (gpu_aware_mpi_ ? "CUDA-aware" : "pinned host");
    amrex::Print() << "channel MPI transport: " << transport
                   << " (channel_gpu_aware_mpi=" << gpu_aware
                   << ", channel_shared_pinned=" << shared_pinned << ")\n";
#else
    amrex::Abort("Channel slabs require an MPI build");
#endif
}

ChannelSlab::~ChannelSlab()
{
#ifdef AMREX_USE_MPI
    // The driver aborts MPI on failure. Do not enter collective cleanup
    // while another rank might still be blocked in a transfer.
    if (!split() || std::uncaught_exceptions() != 0) {
        return;
    }
#ifdef AMREX_USE_CUDA
    if (shared_window_ != MPI_WIN_NULL) {
        amrex::Gpu::streamSynchronize();
        BL_MPI_REQUIRE(MPI_Win_unlock_all(shared_window_));
        for (int d = 0; d < 2; ++d) {
            if (shared_send_[d]) {
                AMREX_CUDA_SAFE_CALL(cudaHostUnregister(shared_send_[d]));
                AMREX_CUDA_SAFE_CALL(cudaHostUnregister(shared_receive_[d]));
            }
        }
        BL_MPI_REQUIRE(MPI_Win_free(&shared_window_));
    }
#endif
    BL_MPI_REQUIRE(MPI_Comm_free(&comm_));
#endif
}

int ChannelSlab::boundary(int rank) const noexcept
{
    return static_cast<int>(std::int64_t(ny_)*rank/ranks_);
}

int ChannelSlab::neighbor(int direction) const noexcept
{
    const int peer = rank_+(direction == 0 ? -1 : 1);
    return peer >= 0 && peer < ranks_ ? peer : -1;
}

#if defined(AMREX_USE_MPI) && defined(AMREX_USE_CUDA)
void ChannelSlab::initialize_shared(std::size_t capacity)
{
    MPI_Comm node_comm = MPI_COMM_NULL;
    BL_MPI_REQUIRE(MPI_Comm_split_type(comm_,MPI_COMM_TYPE_SHARED,rank_,MPI_INFO_NULL,&node_comm));
    BL_MPI_REQUIRE(MPI_Comm_set_errhandler(node_comm,MPI_ERRORS_RETURN));
    int node_rank = 0, node_ranks = 0;
    BL_MPI_REQUIRE(MPI_Comm_rank(node_comm,&node_rank));
    BL_MPI_REQUIRE(MPI_Comm_size(node_comm,&node_ranks));
    // The split key puts global ranks in ascending order on every node.
    amrex::Vector<int> global_ranks(node_ranks);
    BL_MPI_REQUIRE(MPI_Allgather(&rank_,1,MPI_INT,global_ranks.data(),1,MPI_INT,node_comm));
    int adjacent = 0;
    for (int r = 1; r < node_ranks; ++r) {
        adjacent += global_ranks[r]-global_ranks[r-1] == 1;
    }
    if (adjacent == 0) {
        BL_MPI_REQUIRE(MPI_Comm_free(&node_comm));
        return;
    }

    const long host_page_size = sysconf(_SC_PAGESIZE);
    if (host_page_size <= 0) {
        amrex::Abort("Invalid host page size for shared pinned channel transport");
    }
    const auto page_size = static_cast<std::size_t>(host_page_size);
    shared_stride_ = ((capacity+page_size-1)/page_size)*page_size;
    const auto allocation_bytes = static_cast<MPI_Aint>(2*std::size_t(node_ranks)*shared_stride_+page_size-1);
    void* storage = nullptr;
    BL_MPI_REQUIRE(MPI_Win_allocate_shared(node_rank == 0 ? allocation_bytes : 0,1,MPI_INFO_NULL,
                                           node_comm,&storage,&shared_window_));
    BL_MPI_REQUIRE(MPI_Win_set_errhandler(shared_window_,MPI_ERRORS_RETURN));
    int* model = nullptr;
    int found = 0;
    BL_MPI_REQUIRE(MPI_Win_get_attr(shared_window_,MPI_WIN_MODEL,&model,&found));
    MPI_Aint mapped_bytes = 0;
    int displacement_unit = 0;
    BL_MPI_REQUIRE(MPI_Win_shared_query(shared_window_,0,&mapped_bytes,&displacement_unit,&storage));
    if (!found || model == nullptr || *model != MPI_WIN_UNIFIED || mapped_bytes != allocation_bytes
        || displacement_unit != 1 || storage == nullptr) {
        amrex::Abort("channel_shared_pinned=1 requires a unified, directly mapped MPI window");
    }

    const auto address = reinterpret_cast<std::uintptr_t>(storage);
    std::uint64_t offset = (page_size-address%page_size)%page_size;
    BL_MPI_REQUIRE(MPI_Bcast(&offset,1,MPI_UINT64_T,0,node_comm));
    if (offset >= page_size || (address+offset)%page_size != 0) {
        amrex::Abort("Cannot align the mappings of the shared pinned channel window");
    }
    auto* const base = static_cast<unsigned char*>(storage)+offset;
    for (int d = 0; d < 2; ++d) {
        const int node_peer = node_rank+(d == 0 ? -1 : 1);
        if (node_peer >= 0 && node_peer < node_ranks && global_ranks[node_peer] == neighbor(d)) {
            shared_send_[d] = base+(2*std::size_t(node_rank)+d)*shared_stride_;
            shared_receive_[d] = base+(2*std::size_t(node_peer)+(1-d))*shared_stride_;
            // First-touch each outgoing slot before its peer registers it.
            std::memset(shared_send_[d],0,shared_stride_);
        }
    }
    BL_MPI_REQUIRE(MPI_Win_lock_all(MPI_MODE_NOCHECK,shared_window_));
    BL_MPI_REQUIRE(MPI_Win_sync(shared_window_));
    BL_MPI_REQUIRE(MPI_Barrier(node_comm));
    for (int d = 0; d < 2; ++d) {
        if (shared_send_[d]) {
            AMREX_CUDA_SAFE_CALL(cudaHostRegister(shared_send_[d],shared_stride_,cudaHostRegisterDefault));
            AMREX_CUDA_SAFE_CALL(cudaHostRegister(shared_receive_[d],shared_stride_,cudaHostRegisterDefault));
        }
    }
    BL_MPI_REQUIRE(MPI_Comm_free(&node_comm));
}
#endif

void ChannelSlab::transfer(int dest, const void* send, std::size_t send_bytes,
                           int src, void* receive, std::size_t receive_bytes)
{
    if ((dest != -1 && dest != neighbor(0) && dest != neighbor(1))
        || (src != -1 && src != neighbor(0) && src != neighbor(1))
        || (dest == -1 && send_bytes != 0) || (src == -1 && receive_bytes != 0)) {
        amrex::Abort("Channel transfer requires adjacent source and destination ranks");
    }
    if (dest == -1 && src == -1) {
        return;
    }
    std::array<Message,2> messages{};
    if (dest != -1) {
        auto& message = messages[dest < rank_ ? 0 : 1];
        message.sends = true;
        message.send = send;
        message.send_bytes = send_bytes;
    }
    if (src != -1) {
        auto& message = messages[src < rank_ ? 0 : 1];
        message.receives = true;
        message.receive = receive;
        message.receive_bytes = receive_bytes;
    }
    transfer(messages);
}

void ChannelSlab::transfer(const std::array<Message,2>& messages)
{
#ifdef AMREX_USE_MPI
    constexpr auto max_bytes = static_cast<std::size_t>(std::numeric_limits<int>::max());
    constexpr int data_tag = 0;
    [[maybe_unused]] constexpr int consumed_tag = 1;
    std::array<bool,2> shared_send{}, shared_receive{};
    std::array<int,2> send_sizes{}, receive_sizes{}, ready_sizes{};
    std::array<const void*,2> sends{};
    std::array<void*,2> receives{};
    bool staged_receive = false;
    [[maybe_unused]] bool shared_message = false;
#ifdef AMREX_USE_GPU
    const bool staged = !gpu_aware_mpi_;
#else
    constexpr bool staged = false;
#endif

    for (int d = 0; d < 2; ++d) {
        const auto& m = messages[d];
        if ((m.send_bytes && !m.send) || (m.receive_bytes && !m.receive)
            || m.send_bytes > max_bytes || m.receive_bytes > max_bytes) {
            amrex::Abort("Invalid channel transfer buffer or MPI byte count");
        }
        send_sizes[d] = static_cast<int>(m.send_bytes);
        receive_sizes[d] = static_cast<int>(m.receive_bytes);
        sends[d] = m.send;
        receives[d] = m.receive;
#if defined(AMREX_USE_CUDA)
        shared_send[d] = m.sends && shared_send_[d] && m.send_bytes <= shared_stride_;
        shared_receive[d] = m.receives && shared_receive_[d] && m.receive_bytes <= shared_stride_;
#endif
        shared_message = shared_message || shared_send[d] || shared_receive[d];
        if (staged && m.send_bytes != 0) {
            void* host = nullptr;
#if defined(AMREX_USE_CUDA)
            if (shared_send[d]) {
                host = shared_send_[d];
            } else
#endif
            {
                if (m.send_bytes > host_send_[d].size()) {
                    host_send_[d].resize(m.send_bytes);
                }
                host = host_send_[d].data();
            }
            stage_send(host,m.send,m.send_bytes);
            sends[d] = host;
        }
        if (staged && m.receive_bytes != 0) {
#if defined(AMREX_USE_CUDA)
            if (!shared_receive[d])
#endif
            {
                if (m.receive_bytes > host_receive_[d].size()) {
                    host_receive_[d].resize(m.receive_bytes);
                }
                receives[d] = host_receive_[d].data();
            }
            staged_receive = true;
        }
    }
    // MPI sends, including completion notifications for shared slots, must
    // follow the writes on the calling stream.
    amrex::Gpu::streamSynchronize();
#ifdef AMREX_USE_CUDA
    if (shared_message) {
        BL_MPI_REQUIRE(MPI_Win_sync(shared_window_));
    }
#endif

    std::array<MPI_Request,4> requests{MPI_REQUEST_NULL,MPI_REQUEST_NULL,MPI_REQUEST_NULL,MPI_REQUEST_NULL};
    std::array<MPI_Status,4> statuses;
    unsigned char empty_send = 0, empty_receive = 0;
    for (int d = 0; d < 2; ++d) {
        if (messages[d].receives) {
            if (shared_receive[d]) {
                BL_MPI_REQUIRE(MPI_Irecv(&ready_sizes[d],sizeof(int),MPI_BYTE,neighbor(d),data_tag,comm_,&requests[d]));
            } else {
                BL_MPI_REQUIRE(MPI_Irecv(receive_sizes[d] ? receives[d] : &empty_receive,
                                         receive_sizes[d],MPI_BYTE,neighbor(d),data_tag,comm_,&requests[d]));
            }
        }
        if (messages[d].sends) {
            if (shared_send[d]) {
                BL_MPI_REQUIRE(MPI_Isend(&send_sizes[d],sizeof(int),MPI_BYTE,neighbor(d),data_tag,comm_,&requests[d+2]));
            } else {
                BL_MPI_REQUIRE(MPI_Isend(send_sizes[d] ? sends[d] : &empty_send,
                                         send_sizes[d],MPI_BYTE,neighbor(d),data_tag,comm_,&requests[d+2]));
            }
        }
    }
    BL_MPI_REQUIRE(MPI_Waitall(static_cast<int>(requests.size()),requests.data(),statuses.data()));

#ifdef AMREX_USE_CUDA
    if (shared_message) {
        BL_MPI_REQUIRE(MPI_Win_sync(shared_window_));
    }
#endif
    for (int d = 0; d < 2; ++d) {
        const auto& m = messages[d];
        if (!m.receives) {
            continue;
        }
        int received = 0;
        BL_MPI_REQUIRE(MPI_Get_count(&statuses[d],MPI_BYTE,&received));
        if (shared_receive[d] ? (received != sizeof(int) || ready_sizes[d] != receive_sizes[d])
                             : received != receive_sizes[d]) {
            amrex::Abort("Channel transfer received a different number of bytes than expected");
        }
        if (staged && m.receive_bytes != 0) {
            const void* host = receives[d];
#ifdef AMREX_USE_CUDA
            if (shared_receive[d]) {
                host = shared_receive_[d];
            }
#endif
            stage_receive(m.receive,host,m.receive_bytes);
        }
    }
    if (gpu_aware_mpi_ && (receive_sizes[0] != 0 || receive_sizes[1] != 0)) {
        // MPI may complete device work on its own CUDA stream.
        amrex::Gpu::synchronize();
    } else if (staged_receive) {
        amrex::Gpu::streamSynchronize();
    }

#ifdef AMREX_USE_CUDA
    if (shared_message) {
        // A sender can reuse its slot only after the peer's H2D copy finishes.
        for (int d = 0; d < 2; ++d) {
            if (shared_send[d]) {
                BL_MPI_REQUIRE(MPI_Irecv(nullptr,0,MPI_BYTE,neighbor(d),consumed_tag,comm_,&requests[d]));
            }
            if (shared_receive[d]) {
                BL_MPI_REQUIRE(MPI_Isend(nullptr,0,MPI_BYTE,neighbor(d),consumed_tag,comm_,&requests[d+2]));
            }
        }
        BL_MPI_REQUIRE(MPI_Waitall(static_cast<int>(requests.size()),requests.data(),MPI_STATUSES_IGNORE));
    }
#endif
#else
    amrex::ignore_unused(messages);
    amrex::Abort("Channel transfer requires an MPI build");
#endif
}

void ChannelSlab::exchange_halos(amrex::FArrayBox& field, int first_component, int components,
                                  bool upper_only)
{
    if (!split()) {
        return;
    }
    const auto& box = field.box();
    const auto bytes = std::size_t(box.length(0))*box.length(2)*components*sizeof(Real);
    const int send_y[] = {begin_,end_-1};
    const int receive_y[] = {begin_-1,end_};
    std::array<Message,2> messages{};
    for (int d = 0; d < 2; ++d) {
        if (neighbor(d) < 0) {
            continue;
        }
        auto& message = messages[d];
        if (!upper_only || d == 0) {
            pack(plane_send_[d].data(),field,y_slice(box,send_y[d],send_y[d]),
                 first_component,components);
            message.sends = true;
            message.send = plane_send_[d].data();
            message.send_bytes = bytes;
        }
        if (!upper_only || d == 1) {
            message.receives = true;
            message.receive = plane_receive_[d].data();
            message.receive_bytes = bytes;
        }
    }
    transfer(messages);
    for (int d = 0; d < 2; ++d) {
        if (messages[d].receives) {
            unpack(field,plane_receive_[d].data(),y_slice(box,receive_y[d],receive_y[d]),
                   first_component,components);
        }
    }
}

} // namespace avwis::channel
