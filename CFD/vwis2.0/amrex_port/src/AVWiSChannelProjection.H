#ifndef AVWIS_CHANNEL_PROJECTION_H
#define AVWIS_CHANNEL_PROJECTION_H

#include "AVWiSTurbulentChannel.H"

#ifdef AMREX_USE_CUDA
#include <cufft.h>
#else
#include <complex>
#endif

namespace avwis::channel {

// Projection for a single periodic x/z box and wall-normal Neumann
// conditions. The cached factorization is for the discrete MAC D G.
class ChannelProjection {
public:
    explicit ChannelProjection(const Mesh& mesh);
    ~ChannelProjection();

    ChannelProjection(const ChannelProjection&) = delete;
    ChannelProjection& operator=(const ChannelProjection&) = delete;

    // Updates the unique faces in place and refreshes the boundary values.
    // On CUDA the plan and its callers use the stream active at construction.
    void project(amrex::FArrayBox& velocity, const Mesh& mesh);

private:
    void transform_forward();
    void transform_backward();

    int nx_, ny_, nz_, modes_x_, modes_;
    amrex::Gpu::DeviceVector<Real> physical_;
    amrex::Gpu::DeviceVector<Real> inverse_diagonal_, scaled_upper_;
#ifdef AMREX_USE_CUDA
    amrex::Gpu::DeviceVector<cufftDoubleComplex> spectral_;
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
