#include "AVWiSChannelSlab.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#if defined(AMREX_USE_CUDA) && defined(OPEN_MPI) && __has_include(<mpi-ext.h>)
#include <mpi-ext.h>
#endif

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <limits>
#include <string>

#if defined(AMREX_USE_MPI) && defined(AMREX_USE_CUDA)
#include <unistd.h>
#endif

namespace avwis::channel {
namespace {

amrex::Box y_slice(amrex::Box box, int first, int last)
{
    box.setSmall(1,first);
    box.setBig(1,last);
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

} // namespace

ChannelSlab::ChannelSlab(const Mesh& mesh)
    : end_(mesh.cells.length(1))
{
    const int ranks = amrex::ParallelDescriptor::NProcs();
    if (ranks == 1) {
        return;
    }
    if (ranks != 2 || end_ < 2 || mesh.cells.smallEnd(1) != 0) {
        amrex::Abort("Channel slabs require exactly two MPI ranks and a zero-based global y grid");
    }
#ifdef AMREX_USE_MPI
    const int rank = amrex::ParallelDescriptor::MyProc();
    const int middle = end_/2;
    peer_ = 1-rank;
    if (rank == 0) {
        end_ = middle;
    } else {
        begin_ = middle;
    }

    amrex::ParmParse parameters;
    int gpu_aware = 0, shared_pinned = 0;
    parameters.query("channel_gpu_aware_mpi",gpu_aware);
    parameters.query("channel_shared_pinned",shared_pinned);
    if (gpu_aware != 0 && gpu_aware != 1) {
        amrex::Abort("channel_gpu_aware_mpi must be 0 or 1");
    }
    if (shared_pinned != 0 && shared_pinned != 1) {
        amrex::Abort("channel_shared_pinned must be 0 or 1");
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

    // Reserve a separate message context because the driver and AMReX use the parent
    // communicator for their own communication.
    BL_MPI_REQUIRE(MPI_Comm_dup(amrex::ParallelDescriptor::Communicator(),&comm_));
    BL_MPI_REQUIRE(MPI_Comm_set_errhandler(comm_,MPI_ERRORS_RETURN));
    const int mode = gpu_aware+2*shared_pinned;
    int mode_sum = 0;
    BL_MPI_REQUIRE(MPI_Allreduce(&mode,&mode_sum,1,MPI_INT,MPI_SUM,comm_));
    if (mode_sum != ranks*mode) {
        amrex::Abort("Both channel ranks must select the same MPI transport");
    }
    const std::size_t halo_values = std::size_t(mesh.velocity_box.length(0))
        *mesh.velocity_box.length(2)*3;
    plane_send_.resize(halo_values);
    plane_receive_.resize(halo_values);
    const std::size_t halo_bytes = halo_values*sizeof(Real);
    if (shared_pinned) {
#ifdef AMREX_USE_CUDA
        // The pressure message combines one complex plane and the zero mode
        // from each row of the sending slab.
        const auto modes = std::size_t(mesh.cells.length(0)/2+1)*mesh.cells.length(2);
        const auto max_rows = mesh.cells.length(1)-middle;
        initialize_shared(std::max(halo_bytes,(modes+max_rows)*2*sizeof(Real)));
#else
        amrex::Abort("channel_shared_pinned=1 requires a CUDA build");
#endif
    } else if (!gpu_aware_mpi_) {
        host_send_.resize(halo_bytes);
        host_receive_.resize(halo_bytes);
    }
    const char* transport = shared_pinned ? "shared pinned host"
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
    // The driver reports exceptions and aborts MPI during failure handling.
    // Collective cleanup could wait on a peer already blocked in an exchange.
    if (!split() || std::uncaught_exceptions() != 0) {
        return;
    }
#ifdef AMREX_USE_CUDA
    if (shared_window_ != MPI_WIN_NULL) {
        amrex::Gpu::streamSynchronize();
        BL_MPI_REQUIRE(MPI_Win_unlock_all(shared_window_));
        AMREX_CUDA_SAFE_CALL(cudaHostUnregister(shared_buffer_));
        BL_MPI_REQUIRE(MPI_Win_free(&shared_window_));
    }
#endif
    BL_MPI_REQUIRE(MPI_Comm_free(&comm_));
#endif
}

#if defined(AMREX_USE_MPI) && defined(AMREX_USE_CUDA)
void ChannelSlab::initialize_shared(std::size_t capacity)
{
    MPI_Comm node_comm = MPI_COMM_NULL;
    const int rank = lower() ? 0 : 1;
    BL_MPI_REQUIRE(MPI_Comm_split_type(comm_,MPI_COMM_TYPE_SHARED,rank,MPI_INFO_NULL,&node_comm));
    BL_MPI_REQUIRE(MPI_Comm_set_errhandler(node_comm,MPI_ERRORS_RETURN));
    int node_ranks = 0;
    BL_MPI_REQUIRE(MPI_Comm_size(node_comm,&node_ranks));
    if (node_ranks != 2) {
        amrex::Abort("channel_shared_pinned=1 requires two ranks sharing host memory");
    }

    int device = -1, can_register = 0, both_can_register = 0;
    AMREX_CUDA_SAFE_CALL(cudaGetDevice(&device));
    AMREX_CUDA_SAFE_CALL(cudaDeviceGetAttribute(&can_register,cudaDevAttrHostRegisterSupported,device));
    BL_MPI_REQUIRE(MPI_Allreduce(&can_register,&both_can_register,1,MPI_INT,MPI_MIN,node_comm));
    if (!both_can_register) {
        amrex::Abort("channel_shared_pinned=1 requires cudaHostRegister support on both GPUs");
    }

    const long host_page_size = sysconf(_SC_PAGESIZE);
    if (host_page_size <= 0 || capacity > std::size_t(std::numeric_limits<int>::max())) {
        amrex::Abort("Invalid page size or exchange capacity for shared pinned channel transport");
    }
    const auto page_size = static_cast<std::size_t>(host_page_size);
    shared_stride_ = ((capacity+page_size-1)/page_size)*page_size;
    const std::size_t registered_bytes = 4*shared_stride_;
    const MPI_Aint allocation_bytes = static_cast<MPI_Aint>(registered_bytes+page_size-1);
    void* storage = nullptr;
    // Use one region so each CUDA context registers a single virtual range.
    BL_MPI_REQUIRE(MPI_Win_allocate_shared(lower() ? allocation_bytes : 0,1,MPI_INFO_NULL,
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
        amrex::Abort("Cannot align both mappings of the shared pinned channel window");
    }
    shared_buffer_ = static_cast<unsigned char*>(storage)+offset;

    // First touch each rank's send pages before registration can populate them.
    std::memset(shared_buffer_+2*rank*shared_stride_,0,2*shared_stride_);
    BL_MPI_REQUIRE(MPI_Barrier(node_comm));
    const auto registration = cudaHostRegister(shared_buffer_,registered_bytes,cudaHostRegisterDefault);
    const int local_error = static_cast<int>(registration);
    std::array<int,2> errors{};
    BL_MPI_REQUIRE(MPI_Allgather(&local_error,1,MPI_INT,errors.data(),1,MPI_INT,node_comm));
    BL_MPI_REQUIRE(MPI_Comm_free(&node_comm));
    if (errors[0] != cudaSuccess || errors[1] != cudaSuccess) {
        if (registration == cudaSuccess) {
            AMREX_CUDA_SAFE_CALL(cudaHostUnregister(shared_buffer_));
        }
        BL_MPI_REQUIRE(MPI_Win_free(&shared_window_));
        amrex::Abort(std::string("Shared pinned channel cudaHostRegister failed on rank 0/1: ")
                     +cudaGetErrorString(static_cast<cudaError_t>(errors[0]))+" / "
                     +cudaGetErrorString(static_cast<cudaError_t>(errors[1])));
    }
    BL_MPI_REQUIRE(MPI_Win_lock_all(MPI_MODE_NOCHECK,shared_window_));
}

void ChannelSlab::exchange_shared(const void* send, std::size_t send_bytes,
                                  void* receive, std::size_t receive_bytes)
{
    if (send_bytes > shared_stride_ || receive_bytes > shared_stride_) {
        amrex::Abort("Channel slab exchange exceeds the shared pinned slot capacity");
    }
    const auto slot = shared_epoch_%2;
    const int rank = lower() ? 0 : 1;
    auto* local_slot = shared_buffer_+(2*rank+slot)*shared_stride_;
    const auto* peer_slot = shared_buffer_+(2*peer_+slot)*shared_stride_;
    if (send_bytes != 0) {
        amrex::Gpu::dtoh_memcpy_async(local_slot,send,send_bytes);
    }
    amrex::Gpu::streamSynchronize();
    BL_MPI_REQUIRE(MPI_Win_sync(shared_window_));

    // At the next rendezvous the peer must have finished this receive, so
    // reusing this slot two exchanges later cannot race the peer's copy.
    const std::array<std::uint64_t,2> ready{shared_epoch_,send_bytes};
    std::array<std::uint64_t,2> peer_ready{};
    constexpr int ready_tag = 1;
    MPI_Status status;
    BL_MPI_REQUIRE(MPI_Sendrecv(ready.data(),2,MPI_UINT64_T,peer_,ready_tag,
                               peer_ready.data(),2,MPI_UINT64_T,peer_,ready_tag,comm_,&status));
    int received = 0;
    BL_MPI_REQUIRE(MPI_Get_count(&status,MPI_UINT64_T,&received));
    if (received != 2 || peer_ready[0] != shared_epoch_ || peer_ready[1] != receive_bytes) {
        amrex::Abort("Shared pinned channel exchange received an unexpected sequence or byte count");
    }

    if (receive_bytes != 0) {
        BL_MPI_REQUIRE(MPI_Win_sync(shared_window_));
        amrex::Gpu::htod_memcpy_async(receive,peer_slot,receive_bytes);
        amrex::Gpu::streamSynchronize();
    }
    ++shared_epoch_;
}
#endif

void ChannelSlab::exchange(const void* send, std::size_t send_bytes,
                           void* receive, std::size_t receive_bytes)
{
    exchange_impl(send,send_bytes,receive,receive_bytes,true);
}

void ChannelSlab::exchange_impl(const void* send, std::size_t send_bytes,
                                void* receive, std::size_t receive_bytes,
                                [[maybe_unused]] bool allow_shared)
{
#ifdef AMREX_USE_MPI
    constexpr auto max_bytes = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (!split() || (send_bytes && !send) || (receive_bytes && !receive)
        || send_bytes > max_bytes || receive_bytes > max_bytes) {
        amrex::Abort("Invalid channel slab exchange buffers or byte counts");
    }
#ifdef AMREX_USE_CUDA
    if (allow_shared && shared_window_ != MPI_WIN_NULL) {
        exchange_shared(send,send_bytes,receive,receive_bytes);
        return;
    }
#endif

    if (!gpu_aware_mpi_) {
        if (send_bytes > host_send_.size()) {
            host_send_.resize(send_bytes);
        }
        if (receive_bytes > host_receive_.size()) {
            host_receive_.resize(receive_bytes);
        }
        if (send_bytes != 0) {
            amrex::Gpu::dtoh_memcpy_async(host_send_.data(),send,send_bytes);
        }
    }
    // The staged host send and the device send both depend on the current stream.
    amrex::Gpu::streamSynchronize();

    unsigned char empty_send = 0, empty_receive = 0;
    const void* mpi_send = gpu_aware_mpi_ ? send : host_send_.data();
    void* mpi_receive = gpu_aware_mpi_ ? receive : host_receive_.data();
    MPI_Status status;
    constexpr int tag = 0;
    BL_MPI_REQUIRE(MPI_Sendrecv(send_bytes ? mpi_send : &empty_send,
                               static_cast<int>(send_bytes),MPI_BYTE,peer_,tag,
                               receive_bytes ? mpi_receive : &empty_receive,
                               static_cast<int>(receive_bytes),MPI_BYTE,peer_,tag,comm_,&status));
    int received = 0;
    BL_MPI_REQUIRE(MPI_Get_count(&status,MPI_BYTE,&received));
    if (received != static_cast<int>(receive_bytes)) {
        amrex::Abort("Channel slab exchange received a different number of bytes than expected");
    }

    if (receive_bytes != 0) {
        if (gpu_aware_mpi_) {
            // MPI may complete device work on its own CUDA stream.
            amrex::Gpu::synchronize();
        } else {
            amrex::Gpu::htod_memcpy_async(receive,host_receive_.data(),receive_bytes);
            amrex::Gpu::streamSynchronize();
        }
    }
#else
    amrex::ignore_unused(send,send_bytes,receive,receive_bytes);
    amrex::Abort("Channel slab exchange requires an MPI build");
#endif
}

void ChannelSlab::exchange_plane(amrex::FArrayBox& field, std::optional<int> send_y,
                                 std::optional<int> receive_y, int first_component,
                                 int components)
{
    const auto& box = field.box();
    const std::size_t values = std::size_t(box.length(0))*box.length(2)*components;
    const std::size_t bytes = values*sizeof(Real);
    const auto missing = [&](std::optional<int> j) {
        return j && (*j < box.smallEnd(1) || *j > box.bigEnd(1));
    };
    if (!split() || values > plane_send_.size() || values > plane_receive_.size()
        || missing(send_y) || missing(receive_y) || first_component < 0
        || components < 1 || components > field.nComp()-first_component) {
        amrex::Abort("Channel slab halo plane does not match the global field");
    }
    if (send_y) {
        pack(plane_send_.data(),field,y_slice(box,*send_y,*send_y),first_component,components);
    }

    exchange(send_y ? plane_send_.data() : nullptr,send_y ? bytes : 0,
             receive_y ? plane_receive_.data() : nullptr,receive_y ? bytes : 0);
    if (receive_y) {
        unpack(field,plane_receive_.data(),y_slice(box,*receive_y,*receive_y),
               first_component,components);
    }
}

void ChannelSlab::gather(amrex::FArrayBox& velocity, amrex::FArrayBox* budget, const Mesh& mesh)
{
    if (!split()) {
        return;
    }
    if (velocity.box() != mesh.velocity_box || velocity.nComp() != 3
        || (budget && (budget->box() != mesh.y_planes || budget->nComp() != 3))) {
        amrex::Abort("Channel slab checkpoint fields do not match the global mesh");
    }

    // Bound the staging workspace while retaining the native full field on rank zero.
    constexpr int batch_planes = 8;
    const int middle = lower() ? end_ : begin_;
    const int top = mesh.velocity_box.bigEnd(1);
    const std::size_t plane_values = std::size_t(mesh.velocity_box.length(0))
        *mesh.velocity_box.length(2)*velocity.nComp();
    amrex::Gpu::DeviceVector<Real> buffer(plane_values*std::min(batch_planes,top-middle+1));
    const auto gather_field = [&](amrex::FArrayBox& field) {
        for (int j = middle; j <= field.box().bigEnd(1); j += batch_planes) {
            const auto region = y_slice(field.box(),j,
                                        std::min(j+batch_planes-1,field.box().bigEnd(1)));
            const std::size_t bytes = std::size_t(region.numPts())*field.nComp()*sizeof(Real);
            if (lower()) {
                exchange_impl(nullptr,0,buffer.data(),bytes,false);
                unpack(field,buffer.data(),region,0,field.nComp());
            } else {
                pack(buffer.data(),field,region,0,field.nComp());
                exchange_impl(buffer.data(),bytes,nullptr,0,false);
            }
        }
    };
    gather_field(velocity);
    if (budget) {
        gather_field(*budget);
    }
    amrex::Gpu::streamSynchronize();
}

} // namespace avwis::channel
