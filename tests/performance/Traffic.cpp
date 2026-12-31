// Optional counters for a separate re-link of the single-host-thread builds.
// Count submitted payloads, not bytes on the wire or time on the critical path.
#include <cstdio>

#ifdef AVWIS_COUNT_CUDA
#include <cuda_runtime_api.h>

namespace {
struct Traffic {
    long launches = 0;
    long syncs = 0;
    long copies[5]{};
    unsigned long long bytes[5]{};

    ~Traffic()
    {
        std::printf("traffic rank=0 launch=%ld stream_sync=%ld", launches, syncs);
        const char* labels[]{"h2h", "h2d", "d2h", "d2d", "default"};
        for (int i = 0; i < 5; ++i) {
            std::printf(" %s=%ld %s_bytes=%llu", labels[i], copies[i], labels[i], bytes[i]);
        }
        std::printf("\n");
    }
};
Traffic counts;
} // namespace

extern "C" {
decltype(cudaLaunchKernel) real_launch asm("__real_cudaLaunchKernel");
decltype(cudaLaunchKernel) count_launch asm("__wrap_cudaLaunchKernel");
decltype(cudaStreamSynchronize) real_sync asm("__real_cudaStreamSynchronize");
decltype(cudaStreamSynchronize) count_sync asm("__wrap_cudaStreamSynchronize");
decltype(cudaMemcpyAsync) real_copy asm("__real_cudaMemcpyAsync");
decltype(cudaMemcpyAsync) count_copy asm("__wrap_cudaMemcpyAsync");

cudaError_t count_launch(const void* kernel, dim3 grid, dim3 block, void** args, size_t shared,
                         cudaStream_t stream)
{
    ++counts.launches;
    return real_launch(kernel, grid, block, args, shared, stream);
}

cudaError_t count_sync(cudaStream_t stream)
{
    ++counts.syncs;
    return real_sync(stream);
}

cudaError_t count_copy(void* dst, const void* src, size_t size, cudaMemcpyKind kind,
                       cudaStream_t stream)
{
    if (kind >= cudaMemcpyHostToHost && kind <= cudaMemcpyDefault) {
        ++counts.copies[kind];
        counts.bytes[kind] += size;
    }
    return real_copy(dst, src, size, kind, stream);
}
}
#else
#include <mpi.h>

namespace {
long reductions = 0;
long broadcasts = 0;
long sends = 0;
unsigned long long bytes = 0;
} // namespace

extern "C" {
int MPI_Bcast(void* buffer, int count, MPI_Datatype type, int root, MPI_Comm comm)
{
    int size = 0;
    PMPI_Comm_size(comm, &size);
    if (size > 1) {
        ++broadcasts;
    }
    return PMPI_Bcast(buffer, count, type, root, comm);
}

int MPI_Allreduce(const void* src, void* dst, int count, MPI_Datatype type, MPI_Op op,
                  MPI_Comm comm)
{
    int size = 0;
    PMPI_Comm_size(comm, &size);
    if (size > 1) {
        ++reductions;
    }
    return PMPI_Allreduce(src, dst, count, type, op, comm);
}

int MPI_Isend(const void* buf, int count, MPI_Datatype type, int dest, int tag, MPI_Comm comm,
              MPI_Request* request)
{
    int rank = 0;
    PMPI_Comm_rank(comm, &rank);
    if (dest != rank && dest != MPI_PROC_NULL) {
        int width = 0;
        PMPI_Type_size(type, &width);
        ++sends;
        bytes += static_cast<unsigned long long>(count) * width;
    }
    return PMPI_Isend(buf, count, type, dest, tag, comm, request);
}

int MPI_Finalize()
{
    int rank = 0;
    PMPI_Comm_rank(MPI_COMM_WORLD, &rank);
    std::printf("traffic rank=%d allreduce=%ld bcast=%ld isend=%ld isend_bytes=%llu\n", rank,
                reductions, broadcasts, sends, bytes);
    return PMPI_Finalize();
}
}
#endif
