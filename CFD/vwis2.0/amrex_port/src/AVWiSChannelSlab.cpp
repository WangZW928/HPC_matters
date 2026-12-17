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
#include <limits>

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

    int gpu_aware = 0;
    amrex::ParmParse{}.query("channel_gpu_aware_mpi",gpu_aware);
    if (gpu_aware != 0 && gpu_aware != 1) {
        amrex::Abort("channel_gpu_aware_mpi must be 0 or 1");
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
    const std::size_t halo_values = std::size_t(mesh.velocity_box.length(0))
        *mesh.velocity_box.length(2)*3;
    plane_send_.resize(halo_values);
    plane_receive_.resize(halo_values);
    if (!gpu_aware_mpi_) {
        host_send_.resize(halo_values*sizeof(Real));
        host_receive_.resize(halo_values*sizeof(Real));
    }
    amrex::Print() << "channel MPI transport: " << (gpu_aware_mpi_ ? "CUDA-aware" : "pinned host")
                   << " (channel_gpu_aware_mpi=" << gpu_aware << ")\n";
#else
    amrex::Abort("Channel slabs require an MPI build");
#endif
}

ChannelSlab::~ChannelSlab()
{
#ifdef AMREX_USE_MPI
    if (split()) {
        BL_MPI_REQUIRE(MPI_Comm_free(&comm_));
    }
#endif
}

void ChannelSlab::exchange(const void* send, std::size_t send_bytes,
                           void* receive, std::size_t receive_bytes)
{
#ifdef AMREX_USE_MPI
    constexpr auto max_bytes = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (!split() || (send_bytes && !send) || (receive_bytes && !receive)
        || send_bytes > max_bytes || receive_bytes > max_bytes) {
        amrex::Abort("Invalid channel slab exchange buffers or byte counts");
    }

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
                exchange(nullptr,0,buffer.data(),bytes);
                unpack(field,buffer.data(),region,0,field.nComp());
            } else {
                pack(buffer.data(),field,region,0,field.nComp());
                exchange(buffer.data(),bytes,nullptr,0);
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
