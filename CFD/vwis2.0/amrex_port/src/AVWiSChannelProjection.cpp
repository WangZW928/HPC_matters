#include "AVWiSChannelProjection.H"
#include "AVWiSChannelFlux.H"
#include "AVWiSChannelSlab.H"

#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace avwis::channel {
namespace {

static_assert(std::is_same_v<Real,double>,"Channel projection requires FP64 AMReX");

#ifdef AMREX_USE_CUDA
void check_cufft(cufftResult status, const char* operation)
{
    if (status != CUFFT_SUCCESS) {
        throw std::runtime_error(std::string(operation)+" failed with cuFFT status "
                                 +std::to_string(status));
    }
}
#else
std::vector<std::complex<Real>> dft_phase(int n)
{
    std::vector<std::complex<Real>> phase(std::size_t(n)*n);
    for (int m = 0; m < n; ++m) {
        for (int i = 0; i < n; ++i) {
            const Real angle = -2.0*pi*((std::int64_t(m)*i)%n)/n;
            phase[std::size_t(m)*n+i] = {std::cos(angle),std::sin(angle)};
        }
    }
    return phase;
}
#endif

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
std::ptrdiff_t physical_index(MeshView g, int i, int j, int k) noexcept
{
    return (std::ptrdiff_t(j)*g.nz+k)*g.nx+i;
}

template <typename Complex>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Complex zero_mode_rhs(const Complex* data, const Complex* remote_rhs,
                      int modes, int begin, int end, int j) noexcept
{
    if (j < begin) {
        return remote_rhs[j];
    }
    if (j >= end) {
        return remote_rhs[j-end];
    }
    return data[(j-begin)*modes];
}

template <typename Complex>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void solve_zero_mode(Complex* data, const Complex* remote_rhs, MeshView g,
                     int modes, int begin, int end) noexcept
{
    // Remove roundoff in the weighted compatibility condition. Both slabs
    // sum in global order, using the peer's unmodified zero-mode RHS.
    Complex mean{0.0,0.0};
    for (int j = 0; j < g.ny; ++j) {
        const Complex rhs = zero_mode_rhs(data,remote_rhs,modes,begin,end,j);
        mean.x += g.dy[j]*rhs.x/height;
        mean.y += g.dy[j]*rhs.y/height;
    }

    // The upper slab starts from the wall gauge as well, integrating through
    // the lower slab's zero mode to recover the original interface state.
    Complex gradient{0.0,0.0};
    Complex pressure{0.0,0.0};
    for (int j = 0; j < end; ++j) {
        const Complex rhs = zero_mode_rhs(data,remote_rhs,modes,begin,end,j);
        if (j >= begin) {
            data[(j-begin)*modes] = pressure;
        }
        gradient.x += g.dy[j]*(rhs.x-mean.x);
        gradient.y += g.dy[j]*(rhs.y-mean.y);
        pressure.x += gradient.x/g.inv_dc[j+1];
        pressure.y += gradient.y/g.inv_dc[j+1];
    }
}

template <typename Complex>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Complex eliminate_pressure_rows(Complex* data, const Real* inverse_diagonal, MeshView g,
                               int modes, int mode, int begin, int end,
                               Complex previous) noexcept
{
    for (int j = begin; j < end; ++j) {
        const int index = (j-begin)*modes+mode;
        const Real lower = j > 0 ? g.inv_dy[j]*g.inv_dc[j] : 0.0;
        const Real inverse = inverse_diagonal[index];
        const Complex rhs = data[index];
        previous = {(rhs.x-lower*previous.x)*inverse,(rhs.y-lower*previous.y)*inverse};
        data[index] = previous;
    }
    return previous;
}

template <typename Complex>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void substitute_pressure_rows(Complex* data, const Real* scaled_upper,
                              int modes, int mode, int rows, Complex previous) noexcept
{
    for (int j = rows-1; j >= 0; --j) {
        const int index = j*modes+mode;
        const Complex rhs = data[index];
        const Real upper = scaled_upper[index];
        previous = {rhs.x-upper*previous.x,rhs.y-upper*previous.y};
        data[index] = previous;
    }
}

template <typename Complex>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void solve_pressure_column(Complex* data, const Real* inverse_diagonal,
                           const Real* scaled_upper, MeshView g, int modes, int mode) noexcept
{
    if (mode == 0) {
        solve_zero_mode(data,static_cast<const Complex*>(nullptr),g,modes,0,g.ny);
        return;
    }

    const Complex last = eliminate_pressure_rows(data,inverse_diagonal,g,modes,mode,0,g.ny,
                                                 Complex{0.0,0.0});
    substitute_pressure_rows(data,scaled_upper,modes,mode,g.ny-1,last);
}

#ifdef AMREX_USE_CUDA
void solve_slab_pressure(ChannelSlab& slab, MeshView g, int modes,
                         cufftDoubleComplex* spectral, cufftDoubleComplex* received_plane,
                         const Real* inverse_diagonal, const Real* scaled_upper)
{
    const int begin = slab.begin();
    const int end = slab.end();
    const int rows = end-begin;
    const auto complex_bytes = sizeof(cufftDoubleComplex);
    auto* last_plane = spectral+(rows-1)*modes;
    auto* zero_rhs = spectral+rows*modes;
    auto* received_zero_rhs = received_plane+modes;
    const bool lower = slab.lower();

    // Start at the spectral tail so its forward values and the packed zero
    // mode are contiguous in the first message. Mode zero stays in the head.
    const int tail_modes = modes/2;
    const int head_modes = modes-tail_modes;
    const int work = lower ? std::max(tail_modes,rows) : rows;
    amrex::ParallelFor(work,[=] AMREX_GPU_DEVICE(int n) noexcept {
        if (n < rows) {
            zero_rhs[n] = spectral[n*modes];
        }
        if (lower && n < tail_modes) {
            eliminate_pressure_rows(spectral,inverse_diagonal,g,modes,head_modes+n,begin,end,
                                    cufftDoubleComplex{0.0,0.0});
        }
    });

    const int peer_rows = g.ny-rows;
    const auto tail_bytes = tail_modes*complex_bytes;
    const auto head_bytes = head_modes*complex_bytes;
    if (lower) {
        slab.exchange(last_plane+head_modes,tail_bytes+rows*complex_bytes,
                      received_zero_rhs,peer_rows*complex_bytes);
    } else {
        slab.exchange(zero_rhs,rows*complex_bytes,
                      received_plane+head_modes,tail_bytes+peer_rows*complex_bytes);
    }

    if (tail_modes == 0) {
        amrex::ParallelFor(1,[=] AMREX_GPU_DEVICE(int) noexcept {
            solve_zero_mode(spectral,received_zero_rhs,g,modes,begin,end);
        });
        return;
    }

    // While the upper slab solves the tail, the lower slab eliminates the
    // head. The next exchange hands off both results in a single round.
    // Each exchange makes the preceding work visible to the peer.
    if (lower) {
        amrex::ParallelFor(head_modes,[=] AMREX_GPU_DEVICE(int mode) noexcept {
            if (mode > 0) {
                eliminate_pressure_rows(spectral,inverse_diagonal,g,modes,mode,begin,end,
                                        cufftDoubleComplex{0.0,0.0});
            }
        });
        slab.exchange(last_plane,head_bytes,received_plane+head_modes,tail_bytes);

        // The lower tail back substitution now overlaps the upper head solve.
        amrex::ParallelFor(tail_modes,[=] AMREX_GPU_DEVICE(int n) noexcept {
            const int mode = head_modes+n;
            substitute_pressure_rows(spectral,scaled_upper,modes,mode,rows,received_plane[mode]);
        });
        slab.exchange(nullptr,0,received_plane,head_bytes);
        amrex::ParallelFor(head_modes,[=] AMREX_GPU_DEVICE(int mode) noexcept {
            if (mode == 0) {
                solve_zero_mode(spectral,received_zero_rhs,g,modes,begin,end);
            } else {
                substitute_pressure_rows(spectral,scaled_upper,modes,mode,rows,received_plane[mode]);
            }
        });
    } else {
        amrex::ParallelFor(tail_modes,[=] AMREX_GPU_DEVICE(int n) noexcept {
            const int mode = head_modes+n;
            const auto last = eliminate_pressure_rows(spectral,inverse_diagonal,g,modes,mode,
                                                      begin,end,received_plane[mode]);
            substitute_pressure_rows(spectral,scaled_upper,modes,mode,rows-1,last);
        });
        slab.exchange(spectral+head_modes,tail_bytes,received_plane,head_bytes);
        amrex::ParallelFor(head_modes,[=] AMREX_GPU_DEVICE(int mode) noexcept {
            if (mode == 0) {
                solve_zero_mode(spectral,received_zero_rhs,g,modes,begin,end);
            } else {
                const auto last = eliminate_pressure_rows(spectral,inverse_diagonal,g,modes,mode,
                                                          begin,end,received_plane[mode]);
                substitute_pressure_rows(spectral,scaled_upper,modes,mode,rows-1,last);
            }
        });
        slab.exchange(spectral,head_bytes,nullptr,0);
    }
}
#endif

} // namespace

ChannelProjection::ChannelProjection(const Mesh& mesh, ChannelSlab* slab)
    : slab_(slab != nullptr && slab->split() ? slab : nullptr),
      nx_(mesh.cells.length(x)), ny_(mesh.cells.length(y)), nz_(mesh.cells.length(z)),
#ifdef AMREX_USE_CUDA
      modes_x_(nx_/2+1),
#else
      modes_x_(nx_),
#endif
      modes_(modes_x_*nz_),
      y_begin_(slab_ != nullptr ? slab_->begin() : 0),
      y_end_(slab_ != nullptr ? slab_->end() : ny_),
      plane_size_(std::size_t(nx_)*nz_),
      // cuFFT requires 16-byte alignment for the real D2Z and Z2D pointers.
      physical_offset_(y_begin_ > 0 ? plane_size_+plane_size_%2 : 0),
      physical_(physical_offset_+plane_size_*(y_end_-y_begin_)),
      inverse_diagonal_(modes_*(y_end_-y_begin_)),
      scaled_upper_(modes_*(y_end_-y_begin_)),
#ifdef AMREX_USE_CUDA
      // Reserve space after the local FFT planes for the packed zero-mode RHS.
      spectral_((modes_+(slab_ != nullptr ? 1 : 0))*(y_end_-y_begin_)),
      interface_spectral_(slab_ != nullptr ? modes_+ny_-(y_end_-y_begin_) : 0)
#else
      spectral_(modes_*(y_end_-y_begin_))
#endif
{
#ifndef AMREX_USE_CUDA
    if (slab_ != nullptr) {
        throw std::runtime_error("Split channel projection requires CUDA");
    }
#endif
    const int rows = y_end_-y_begin_;
    std::vector<Real> diagonal(modes_*rows,0.0);
    std::vector<Real> upper_factor(modes_*rows,0.0);
    for (int mode = 1; mode < modes_; ++mode) {
        const int kx = mode%modes_x_;
        const int kz = mode/modes_x_;
        const Real lambda = -4.0*(square(std::sin(pi*kx/nx_)/mesh.dx)
                                 +square(std::sin(pi*kz/nz_)/mesh.dz));
        Real preceding_upper = 0.0;
        // The upper slab needs the pivots that elimination through the
        // lower slab produces. Store only the local rows of both factors.
        for (int j = 0; j < y_end_; ++j) {
            const Real lower = j > 0 ? mesh.inv_dy[j]*mesh.inv_dc[j] : 0.0;
            const Real upper = j+1 < ny_ ? mesh.inv_dy[j]*mesh.inv_dc[j+1] : 0.0;
            const Real pivot = lambda-lower-upper-lower*preceding_upper;
            const Real inverse = 1.0/pivot;
            preceding_upper = upper*inverse;
            if (j >= y_begin_) {
                const int index = (j-y_begin_)*modes_+mode;
                diagonal[index] = inverse;
                upper_factor[index] = preceding_upper;
            }
        }
    }
    amrex::Gpu::copy(amrex::Gpu::hostToDevice,diagonal.begin(),diagonal.end(),
                     inverse_diagonal_.begin());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice,upper_factor.begin(),upper_factor.end(),
                     scaled_upper_.begin());

#ifdef AMREX_USE_CUDA
    stream_ = amrex::Gpu::gpuStream();
    int shape[] = {nz_,nx_};
    int real_embed[] = {nz_,nx_};
    int spectral_embed[] = {nz_,modes_x_};
    try {
        check_cufft(cufftPlanMany(&forward_,2,shape,real_embed,1,nz_*nx_,
                                  spectral_embed,1,modes_,CUFFT_D2Z,rows),
                    "Forward channel plan");
        check_cufft(cufftPlanMany(&backward_,2,shape,spectral_embed,1,modes_,
                                  real_embed,1,nz_*nx_,CUFFT_Z2D,rows),
                    "Inverse channel plan");
        check_cufft(cufftSetStream(forward_,stream_),"Set forward stream");
        check_cufft(cufftSetStream(backward_,stream_),"Set inverse stream");
    } catch (...) {
        if (forward_ != 0) {
            cufftDestroy(forward_);
        }
        if (backward_ != 0) {
            cufftDestroy(backward_);
        }
        throw;
    }
#else
    phase_x_ = dft_phase(nx_);
    phase_z_ = dft_phase(nz_);
    row_work_.resize(modes_);
#endif
}

ChannelProjection::~ChannelProjection()
{
#ifdef AMREX_USE_CUDA
    amrex::Gpu::streamSynchronize(stream_);
    cufftDestroy(forward_);
    cufftDestroy(backward_);
#endif
}

void ChannelProjection::transform_forward(Real* physical)
{
#ifdef AMREX_USE_CUDA
    check_cufft(cufftExecD2Z(forward_,physical,spectral_.data()),"Channel FFT");
#else
    // Separable direct DFT for small, dependency-free CPU checks.
    for (int j = 0; j < ny_; ++j) {
        const auto* plane = physical+j*modes_;
        auto* transformed = spectral_.data()+j*modes_;
        for (int k = 0; k < nz_; ++k) {
            for (int mx = 0; mx < nx_; ++mx) {
                std::complex<Real> sum = 0.0;
                for (int i = 0; i < nx_; ++i) {
                    sum += plane[k*nx_+i]*phase_x_[std::size_t(mx)*nx_+i];
                }
                row_work_[k*nx_+mx] = sum;
            }
        }
        for (int mz = 0; mz < nz_; ++mz) {
            for (int mx = 0; mx < nx_; ++mx) {
                std::complex<Real> sum = 0.0;
                for (int k = 0; k < nz_; ++k) {
                    sum += row_work_[k*nx_+mx]*phase_z_[std::size_t(mz)*nz_+k];
                }
                transformed[mz*nx_+mx] = {sum.real(),sum.imag()};
            }
        }
    }
#endif
}

void ChannelProjection::transform_backward(Real* physical)
{
#ifdef AMREX_USE_CUDA
    check_cufft(cufftExecZ2D(backward_,spectral_.data(),physical),"Channel inverse FFT");
#else
    for (int j = 0; j < ny_; ++j) {
        auto* plane = physical+j*modes_;
        const auto* transformed = spectral_.data()+j*modes_;
        for (int k = 0; k < nz_; ++k) {
            for (int mx = 0; mx < nx_; ++mx) {
                std::complex<Real> sum = 0.0;
                for (int mz = 0; mz < nz_; ++mz) {
                    const auto value = transformed[mz*nx_+mx];
                    sum += std::complex<Real>(value.x,value.y)*std::conj(phase_z_[std::size_t(mz)*nz_+k]);
                }
                row_work_[k*nx_+mx] = sum;
            }
        }
        for (int k = 0; k < nz_; ++k) {
            for (int i = 0; i < nx_; ++i) {
                Real sum = 0.0;
                for (int mx = 0; mx < nx_; ++mx) {
                    sum += (row_work_[k*nx_+mx]*std::conj(phase_x_[std::size_t(mx)*nx_+i])).real();
                }
                plane[k*nx_+i] = sum;
            }
        }
    }
#endif
}

void ChannelProjection::project(amrex::FArrayBox& velocity, const Mesh& mesh)
{
#ifdef AMREX_USE_CUDA
    if (amrex::Gpu::gpuStream() != stream_) {
        throw std::runtime_error("Channel projection requires its original AMReX CUDA stream");
    }
#endif
    const auto g = mesh.view();
    const auto u = velocity.array();
    const int begin = y_begin_;
    // The upper slab's pressure halo ends immediately before this aligned plane.
    Real* physical = physical_.data()+physical_offset_;
    amrex::Box cells = mesh.cells;
    cells.setSmall(y,begin);
    cells.setBig(y,y_end_-1);
    amrex::ParallelFor(cells,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        physical[physical_index(g,i,j-begin,k)] = divergence(u,g,i,j,k);
    });
    transform_forward(physical);

#ifdef AMREX_USE_CUDA
    if (slab_ != nullptr) {
        solve_slab_pressure(*slab_,g,modes_,spectral_.data(),interface_spectral_.data(),
                            inverse_diagonal_.data(),scaled_upper_.data());
    } else
#endif
    {
        auto* spectral = spectral_.data();
        const Real* inverse_diagonal = inverse_diagonal_.data();
        const Real* scaled_upper = scaled_upper_.data();
        const int modes = modes_;
        amrex::ParallelFor(modes,[=] AMREX_GPU_DEVICE(int mode) noexcept {
            solve_pressure_column(spectral,inverse_diagonal,scaled_upper,g,modes,mode);
        });
    }
    transform_backward(physical);

#ifdef AMREX_USE_CUDA
    if (slab_ != nullptr) {
        const auto plane_bytes = plane_size_*sizeof(Real);
        if (slab_->lower()) {
            slab_->exchange(physical+plane_size_*(y_end_-begin-1),plane_bytes,nullptr,0);
        } else {
            slab_->exchange(nullptr,0,physical-plane_size_,plane_bytes);
        }
    }
#endif

    const Real scale = 1.0/(nx_*nz_);
    amrex::ParallelFor(cells,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        const int local_j = j-begin;
        const int im = i == 0 ? g.nx-1 : i-1;
        const int km = k == 0 ? g.nz-1 : k-1;
        const Real p = physical[physical_index(g,i,local_j,k)];
        const Real px = physical[physical_index(g,im,local_j,k)];
        const Real pz = physical[physical_index(g,i,local_j,km)];
        u(i,j,k,x) -= scale*g.inv_dx*(p-px);
        if (j > 0) {
            const Real py = physical[physical_index(g,i,local_j-1,k)];
            u(i,j,k,y) -= scale*g.inv_dc[j]*(p-py);
        }
        u(i,j,k,z) -= scale*g.inv_dz*(p-pz);
    });
#ifdef AMREX_USE_CUDA
    if (slab_ != nullptr) {
        fill_slab_boundary(velocity,mesh,*slab_);
        return;
    }
#endif
    fill_velocity_boundary(velocity,mesh);
}

} // namespace avwis::channel
