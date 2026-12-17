#ifndef AVWIS_CHANNEL_PROJECTION_H
#define AVWIS_CHANNEL_PROJECTION_H

#include "AVWiSTurbulentChannel.H"

#include <cstddef>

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

    ChannelSlab* slab_;
    int nx_, ny_, nz_, modes_x_, modes_;
    int y_begin_, y_end_;
    std::size_t plane_size_, physical_offset_;
    amrex::Gpu::DeviceVector<Real> physical_;
    amrex::Gpu::DeviceVector<Real> inverse_diagonal_, scaled_upper_;
#ifdef AMREX_USE_CUDA
    amrex::Gpu::DeviceVector<cufftDoubleComplex> spectral_, interface_spectral_;
    cudaStream_t stream_ = nullptr;
    cufftHandle forward_ = 0;
    cufftHandle backward_ = 0;
#else
    struct SpectralValue { Real x, y; };
    std::vector<SpectralValue> spectral_;
    std::vector<std::complex<Real>> phase_x_, phase_z_, row_work_;
#endif
};

} // namespace avwis::channel

#endif
