#include "AVWiSIBTensorPressure.H"

#ifdef AVWIS_USE_TENSOR_PRESSURE

#ifndef AMREX_USE_CUDA
#error "AVWIS_USE_TENSOR_PRESSURE requires CUDA AMReX"
#endif

#include <AMReX_Gpu.H>
#include <AMReX_ParallelDescriptor.H>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace avwis::ibm::detail {
namespace {

using amrex::MultiFab;
using amrex::Real;
using amrex::Gpu::NonManagedDeviceVector;
using Shape = std::array<int,3>;

static_assert(AMREX_SPACEDIM == 3 && std::is_same_v<Real,double>,
              "Tensor pressure requires three-dimensional, double-precision AMReX");

void check_cuda(cudaError_t status, char const* operation)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("IBM tensor pressure ") + operation +
                                 ": " + cudaGetErrorString(status));
    }
}

void check_blas(cublasStatus_t status, char const* operation)
{
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("IBM tensor pressure ") + operation +
                                 ": cuBLAS status " + std::to_string(status));
    }
}

Shape validate_layout(MultiFab const& rhs, MultiFab const& pressure)
{
    if (!amrex::Gpu::inLaunchRegion() || amrex::ParallelDescriptor::NProcs() != 1) {
        throw std::runtime_error("IBM tensor pressure requires one CUDA rank in a GPU launch region");
    }
    if (!rhs.isDefined() || !pressure.isDefined() || rhs.nComp() != 1 || pressure.nComp() != 1 ||
        rhs.nGrowVect() != amrex::IntVect(0) || pressure.nGrowVect() != amrex::IntVect(1)) {
        throw std::runtime_error("IBM tensor pressure requires scalar fields with zero and one halo");
    }
    auto const& boxes = rhs.boxArray();
    auto const& ranks = rhs.DistributionMap();
    if (boxes.size() != 1 || !boxes.ixType().cellCentered() || pressure.boxArray() != boxes ||
        pressure.DistributionMap() != ranks || ranks[0] != amrex::ParallelDescriptor::MyProc()) {
        throw std::runtime_error("IBM tensor pressure requires matching single-box local cell layouts");
    }

    Shape shape{};
    std::int64_t total = 1;
    auto const& box = boxes[0];
    constexpr auto limit = std::numeric_limits<int>::max();
    for (int d = 0; d < 3; ++d) {
        auto const low = static_cast<std::int64_t>(box.smallEnd(d));
        auto const high = static_cast<std::int64_t>(box.bigEnd(d));
        auto const length = high-low+1;
        // Check both the dense basis and all flattened GEMM dimensions before
        // computing products in the 32-bit cuBLAS interface. The pressure
        // accessor also needs one halo and an exclusive upper bound.
        if (length <= 0 || length > limit || length*length > limit || total*length > limit ||
            low <= std::numeric_limits<int>::min() || high > limit-2) {
            throw std::runtime_error("IBM tensor pressure box exceeds supported indexing range");
        }
        shape[d] = static_cast<int>(length);
        total *= length;
    }
    return shape;
}

void check_storage(Real const* pointer, int device)
{
    cudaPointerAttributes attributes{};
    check_cuda(cudaPointerGetAttributes(&attributes,pointer),"query field storage");
    if (attributes.type != cudaMemoryTypeManaged &&
        (attributes.type != cudaMemoryTypeDevice || attributes.device != device)) {
        throw std::runtime_error("IBM tensor pressure requires CUDA storage on the active device");
    }
}

struct AxisBasis {
    NonManagedDeviceVector<Real> vectors;
    NonManagedDeviceVector<Real> eigenvalues;
    Real minimum = 0;
    Real maximum = 0;

    void initialize(int axis, int length)
    {
        constexpr Real pi = 3.141592653589793238462643383279502884;
        std::vector<Real> vectors_host(static_cast<std::size_t>(length)*length);
        std::vector<Real> eigenvalues_host(length);
        Real const unit = std::sqrt(1.0/length);
        Real const paired = std::sqrt(2.0/length);
        bool const periodic = axis == 2;
        std::int64_t const denominator = (axis == 0 ? 4 : axis == 1 ? 2 : 1)*length;

        for (int mode = 0; mode < length; ++mode) {
            // X uses DCT-IV, Y uses DCT-II, and Z orders DC, alternating
            // cosine/sine pairs, then the Nyquist cosine for even lengths.
            int const wave = periodic ? (mode+1)/2 : mode;
            std::int64_t const step = axis == 0 ? 2*wave+1 : periodic ? 2*wave : wave;
            bool const nyquist = periodic && length%2 == 0 && mode == length-1;
            bool const use_sine = periodic && mode != 0 && !nyquist && mode%2 == 0;
            Real const scale = (axis != 0 && mode == 0) || nyquist ? unit : paired;
            Real const sine = std::sin((periodic ? 0.5 : 1.0)*pi*step/denominator);
            eigenvalues_host[mode] = 4*sine*sine;

            auto* column = vectors_host.data()+static_cast<std::size_t>(mode)*length;
            for (int cell = 0; cell < length; ++cell) {
                auto const sample = periodic ? cell : 2*cell+1;
                // Reduce the phase in integers before evaluating the basis.
                auto phase = (step*sample)%(2*denominator);
                if (phase > denominator) phase -= 2*denominator;
                Real const angle = pi*phase/denominator;
                column[cell] = scale*(use_sine ? std::sin(angle) : std::cos(angle));
            }
        }
        minimum = eigenvalues_host.front();
        maximum = eigenvalues_host.back();
        vectors.resize(vectors_host.size(),amrex::GrowthStrategy::Exact);
        eigenvalues.resize(eigenvalues_host.size(),amrex::GrowthStrategy::Exact);
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,vectors_host.begin(),vectors_host.end(),vectors.begin());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,eigenvalues_host.begin(),eigenvalues_host.end(),
                         eigenvalues.begin());
    }
};

} // namespace

struct TensorPressure::Plan {
    Shape const shape;
    int const device;
    int const plane_size;
    int const size;
    std::array<AxisBasis,3> axes;
    std::array<NonManagedDeviceVector<Real>,2> work;
    std::array<NonManagedDeviceVector<Real*>,2> work_planes;
    NonManagedDeviceVector<Real const*> y_bases;
    cublasHandle_t blas{};
    cudaStream_t stream{};
    bool bound = false;

    Plan(Shape const& lengths, int active_device)
        : shape(lengths), device(active_device), plane_size(shape[0]*shape[1]),
          size(plane_size*shape[2])
    {
        for (int d = 0; d < 3; ++d) {
            axes[d].initialize(d,shape[d]);
        }
        for (int buffer = 0; buffer < 2; ++buffer) {
            work[buffer].resize(size,amrex::GrowthStrategy::Exact);
            std::vector<Real*> planes(shape[2]);
            for (int k = 0; k < shape[2]; ++k) {
                planes[k] = work[buffer].data()+k*plane_size;
            }
            work_planes[buffer].resize(planes.size());
            amrex::Gpu::copy(amrex::Gpu::hostToDevice,planes.begin(),planes.end(),
                             work_planes[buffer].begin());
        }
        // One shared basis for all xy planes. The pointer-batched GEMM can
        // broadcast it without duplicating it or transposing the full field.
        std::vector<Real const*> bases(shape[2],axes[1].vectors.data());
        y_bases.resize(bases.size());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,bases.begin(),bases.end(),y_bases.begin());
        check_blas(cublasCreate(&blas),"create cuBLAS handle");
    }

    ~Plan()
    {
        // Calls on a stream may still be reading the cached workspaces.
        if (bound) cudaStreamSynchronize(stream);
        cublasDestroy(blas);
    }

    void finish()
    {
        if (bound) {
            check_cuda(cudaStreamSynchronize(stream),"finish work on previous stream");
            bound = false;
        }
    }

    void bind_stream()
    {
        auto const current = amrex::Gpu::gpuStream();
        if (bound && current == stream) return;
        finish();
        check_blas(cublasSetStream(blas,current),"bind cuBLAS stream");
        stream = current;
        bound = true;
    }

    void solve(Real const* rhs, amrex::Array4<Real> const& pressure, amrex::Box const& box,
               amrex::GpuArray<Real,3> const& conductance)
    {
        Real const smallest = conductance[0]*axes[0].minimum;
        Real const largest = conductance[0]*axes[0].maximum+conductance[1]*axes[1].maximum
                           + conductance[2]*axes[2].maximum;
        if (smallest <= 0 || !std::isfinite(largest)) {
            throw std::runtime_error("IBM tensor pressure has unrepresentable eigenvalues");
        }
        bind_stream();
        auto* a = work[0].data();
        auto* b = work[1].data();
        int const nx = shape[0], ny = shape[1], nz = shape[2];
        int const nxy = plane_size, nyz = ny*nz;
        auto const* qx = axes[0].vectors.data();
        auto const* qz = axes[2].vectors.data();
        auto const* lx = axes[0].eigenvalues.data();
        auto const* ly = axes[1].eigenvalues.data();
        auto const* lz = axes[2].eigenvalues.data();
        constexpr Real one = 1, zero = 0;

        // In column-major order tensor index (x,y,z) is x+nx*y+nxy*z.
        // Each basis stores an eigenvector per column. Transform X from the
        // left, and Y and Z from the right of their corresponding views.
        check_blas(cublasDgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,nx,nyz,nx,
                               &one,qx,nx,rhs,nx,&zero,a,nx),"forward X transform");
        check_blas(cublasDgemmBatched(blas,CUBLAS_OP_N,CUBLAS_OP_N,nx,ny,ny,
                                      &one,work_planes[0].data(),nx,y_bases.data(),ny,
                                      &zero,work_planes[1].data(),nx,nz),"forward Y transform");
        check_blas(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,nxy,nz,nz,
                               &one,b,nxy,qz,nz,&zero,a,nxy),"forward Z transform");

        amrex::ParallelFor(amrex::Long(size),[=] AMREX_GPU_DEVICE (amrex::Long cell) noexcept {
            int const index = static_cast<int>(cell);
            int const x = index%nx;
            int const y = index/nx%ny;
            int const z = index/nxy;
            a[index] /= conductance[0]*lx[x]+conductance[1]*ly[y]+conductance[2]*lz[z];
        });
        check_cuda(cudaPeekAtLastError(),"launch spectral division");

        check_blas(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_T,nxy,nz,nz,
                               &one,a,nxy,qz,nz,&zero,b,nxy),"inverse Z transform");
        check_blas(cublasDgemmBatched(blas,CUBLAS_OP_N,CUBLAS_OP_T,nx,ny,ny,
                                      &one,work_planes[1].data(),nx,y_bases.data(),ny,
                                      &zero,work_planes[0].data(),nx,nz),"inverse Y transform");
        check_blas(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,nx,nyz,nx,
                               &one,qx,nx,a,nx,&zero,b,nx),"inverse X transform");

        auto const origin = amrex::lbound(box);
        amrex::ParallelFor(box,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            pressure(i,j,k) = b[(i-origin.x)+nx*(j-origin.y)+nxy*(k-origin.z)];
        });
        check_cuda(cudaPeekAtLastError(),"launch pressure writeback");
    }
};

TensorPressure::TensorPressure() = default;
TensorPressure::~TensorPressure() = default;

void TensorPressure::solve(MultiFab const& rhs, MultiFab& pressure,
                           amrex::GpuArray<Real,3> const& conductance)
{
    auto const shape = validate_layout(rhs,pressure);
    for (Real coefficient : conductance) {
        if (!(coefficient > 0) || !std::isfinite(coefficient)) {
            throw std::runtime_error("IBM tensor pressure requires positive finite conductances");
        }
    }
    int device = 0;
    check_cuda(cudaGetDevice(&device),"query active device");
    auto const& box = rhs.boxArray()[0];
    auto const& rhs_fab = rhs[0];
    auto& pressure_fab = pressure[0];
    if (!rhs_fab.isAllocated() || !pressure_fab.isAllocated() || rhs_fab.box() != box ||
        pressure_fab.box() != amrex::grow(box,1)) {
        throw std::runtime_error("IBM tensor pressure requires allocated FABs matching the cell box");
    }
    auto const* rhs_data = rhs_fab.dataPtr();
    check_storage(rhs_data,device);
    check_storage(pressure_fab.dataPtr(),device);
    if (m_plan && device != m_plan->device) {
        throw std::runtime_error("IBM tensor pressure requires its original CUDA device");
    }
    if (m_plan && shape != m_plan->shape) {
        m_plan->finish();
        m_plan.reset();
    }
    if (!m_plan) {
        m_plan = std::make_unique<Plan>(shape,device);
    }
    m_plan->solve(rhs_data,pressure_fab.array(),box,conductance);
}

} // namespace avwis::ibm::detail

#endif
