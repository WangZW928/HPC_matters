#include "AVWiSChannelProjection.H"
#include "AVWiSChannelFlux.H"

#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>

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
int physical_index(MeshView g, int i, int j, int k) noexcept
{
    return (j*g.nz+k)*g.nx+i;
}

template <typename Complex>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void solve_pressure_column(Complex* data, const Real* inverse_diagonal,
                           const Real* scaled_upper, MeshView g, int modes, int mode) noexcept
{
    if (mode == 0) {
        // Remove roundoff in the weighted compatibility condition. Integrate
        // the horizontally averaged gradient, using the first pressure as gauge.
        Complex mean{0.0,0.0};
        for (int j = 0; j < g.ny; ++j) {
            const Complex rhs = data[j*modes];
            mean.x += g.dy[j]*rhs.x/height;
            mean.y += g.dy[j]*rhs.y/height;
        }
        Complex gradient{0.0,0.0};
        Complex pressure{0.0,0.0};
        for (int j = 0; j < g.ny; ++j) {
            const int index = j*modes;
            const Complex rhs = data[index];
            data[index] = pressure;
            gradient.x += g.dy[j]*(rhs.x-mean.x);
            gradient.y += g.dy[j]*(rhs.y-mean.y);
            pressure.x += gradient.x/g.inv_dc[j+1];
            pressure.y += gradient.y/g.inv_dc[j+1];
        }
        return;
    }

    Complex previous{0.0,0.0};
    for (int j = 0; j < g.ny; ++j) {
        const int index = j*modes+mode;
        const Real lower = j > 0 ? g.inv_dy[j]*g.inv_dc[j] : 0.0;
        const Real inverse = inverse_diagonal[index];
        const Complex rhs = data[index];
        previous = {(rhs.x-lower*previous.x)*inverse,(rhs.y-lower*previous.y)*inverse};
        data[index] = previous;
    }
    for (int j = g.ny-2; j >= 0; --j) {
        const int index = j*modes+mode;
        const Complex rhs = data[index];
        const Real upper = scaled_upper[index];
        previous = {rhs.x-upper*previous.x,rhs.y-upper*previous.y};
        data[index] = previous;
    }
}

} // namespace

ChannelProjection::ChannelProjection(const Mesh& mesh)
    : nx_(mesh.cells.length(x)), ny_(mesh.cells.length(y)), nz_(mesh.cells.length(z)),
#ifdef AMREX_USE_CUDA
      modes_x_(nx_/2+1),
#else
      modes_x_(nx_),
#endif
      modes_(modes_x_*nz_), physical_(nx_*nz_*ny_), inverse_diagonal_(modes_*ny_),
      scaled_upper_(modes_*ny_), spectral_(modes_*ny_)
{
    std::vector<Real> diagonal(modes_*ny_,0.0);
    std::vector<Real> upper_factor(modes_*ny_,0.0);
    for (int mode = 1; mode < modes_; ++mode) {
        const int kx = mode%modes_x_;
        const int kz = mode/modes_x_;
        const Real lambda = -4.0*(square(std::sin(pi*kx/nx_)/mesh.dx)
                                 +square(std::sin(pi*kz/nz_)/mesh.dz));
        Real preceding_upper = 0.0;
        for (int j = 0; j < ny_; ++j) {
            const int index = j*modes_+mode;
            const Real lower = j > 0 ? mesh.inv_dy[j]*mesh.inv_dc[j] : 0.0;
            const Real upper = j+1 < ny_ ? mesh.inv_dy[j]*mesh.inv_dc[j+1] : 0.0;
            const Real pivot = lambda-lower-upper-lower*preceding_upper;
            diagonal[index] = 1.0/pivot;
            upper_factor[index] = upper*diagonal[index];
            preceding_upper = upper_factor[index];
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
                                  spectral_embed,1,modes_,CUFFT_D2Z,ny_),
                    "Forward channel plan");
        check_cufft(cufftPlanMany(&backward_,2,shape,spectral_embed,1,modes_,
                                  real_embed,1,nz_*nx_,CUFFT_Z2D,ny_),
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

void ChannelProjection::transform_forward()
{
#ifdef AMREX_USE_CUDA
    check_cufft(cufftExecD2Z(forward_,physical_.data(),spectral_.data()),"Channel FFT");
#else
    // Separable direct DFT for small, dependency-free CPU checks.
    for (int j = 0; j < ny_; ++j) {
        const auto* plane = physical_.data()+j*modes_;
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

void ChannelProjection::transform_backward()
{
#ifdef AMREX_USE_CUDA
    check_cufft(cufftExecZ2D(backward_,spectral_.data(),physical_.data()),"Channel inverse FFT");
#else
    for (int j = 0; j < ny_; ++j) {
        auto* plane = physical_.data()+j*modes_;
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
    Real* physical = physical_.data();
    amrex::ParallelFor(mesh.cells,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        physical[physical_index(g,i,j,k)] = divergence(u,g,i,j,k);
    });
    transform_forward();

    auto* spectral = spectral_.data();
    const Real* inverse_diagonal = inverse_diagonal_.data();
    const Real* scaled_upper = scaled_upper_.data();
    const int modes = modes_;
    amrex::ParallelFor(modes,[=] AMREX_GPU_DEVICE(int mode) noexcept {
        solve_pressure_column(spectral,inverse_diagonal,scaled_upper,g,modes,mode);
    });
    transform_backward();

    const Real scale = 1.0/(nx_*nz_);
    amrex::ParallelFor(mesh.cells,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        const int im = i == 0 ? g.nx-1 : i-1;
        const int km = k == 0 ? g.nz-1 : k-1;
        const Real p = physical[physical_index(g,i,j,k)];
        const Real px = physical[physical_index(g,im,j,k)];
        const Real pz = physical[physical_index(g,i,j,km)];
        u(i,j,k,x) -= scale*g.inv_dx*(p-px);
        if (j > 0) {
            const Real py = physical[physical_index(g,i,j-1,k)];
            u(i,j,k,y) -= scale*g.inv_dc[j]*(p-py);
        }
        u(i,j,k,z) -= scale*g.inv_dz*(p-pz);
    });
    fill_velocity_boundary(velocity,mesh);
}

} // namespace avwis::channel
