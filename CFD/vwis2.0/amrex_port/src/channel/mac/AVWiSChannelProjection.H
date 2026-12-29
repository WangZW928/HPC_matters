#ifndef AVWIS_CHANNEL_PROJECTION_H_
#define AVWIS_CHANNEL_PROJECTION_H_

#include "AVWiSTurbulentChannel.H"

#include <cstddef>
#include <vector>

#ifdef AMREX_USE_CUDA
#include <cufft.h>
#else
#include <complex>
#endif

namespace avwis::channel {

class ChannelSlab;

// Projection for a single periodic x/z box and wall-normal Neumann
// conditions. The cached factorization is for the discrete MAC D G.
class ChannelProjection {
public:
    explicit ChannelProjection(const Mesh& mesh, ChannelSlab* slab = nullptr);
    ~ChannelProjection();

    ChannelProjection(const ChannelProjection&) = delete;
    ChannelProjection& operator=(const ChannelProjection&) = delete;

    // Updates the owned faces and refreshes boundaries. For a split channel,
    // the input velocity must already contain current slab ghosts.
    // On CUDA the plan and its callers use the stream active at construction.
    void project(amrex::FArrayBox& velocity, const Mesh& mesh);

private:
    void transform_forward(Real* physical);
    void transform_backward(Real* physical);
    void solve_slab_pressure(MeshView g);

    ChannelSlab* slab_;
    int nx_, ny_, nz_, modes_x_, modes_;
    int y_begin_, y_end_;
    std::size_t plane_size_, physical_offset_;
    amrex::Gpu::DeviceVector<Real> physical_;
    amrex::Gpu::DeviceVector<Real> inverse_diagonal_, scaled_upper_;
#ifdef AMREX_USE_CUDA
    using SpectralValue = cufftDoubleComplex;
    cudaStream_t stream_ = nullptr;
    cufftHandle forward_ = 0;
    cufftHandle backward_ = 0;
#else
    struct SpectralValue { Real x, y; };
    std::vector<std::complex<Real>> phase_x_, phase_z_, row_work_;
#endif
    amrex::Gpu::DeviceVector<SpectralValue> spectral_;
#ifdef AMREX_USE_MPI
    amrex::Gpu::DeviceVector<SpectralValue> interface_spectral_, zero_rhs_;
    amrex::Gpu::PinnedVector<SpectralValue> host_zero_rhs_;
    std::vector<int> zero_counts_, zero_displacements_;
#endif
};

} // namespace avwis::channel

#endif
