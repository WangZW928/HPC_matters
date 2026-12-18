#include "AVWiSChannelProjection.H"
#include "AVWiSChannelFlux.H"
#include "AVWiSChannelSlab.H"

#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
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
void solve_zero_mode(Complex* data, const Complex* global_rhs, MeshView g,
                     int modes, int begin, int end) noexcept
{
    // Remove roundoff in the compatibility condition in global row order.
    Complex mean{0.0,0.0};
    for (int j = 0; j < g.ny; ++j) {
        const Complex rhs = global_rhs ? global_rhs[j] : data[std::size_t(j)*modes];
        mean.x += g.dy[j]*rhs.x/height;
        mean.y += g.dy[j]*rhs.y/height;
    }

    // Start at the wall gauge even on a slab that stores only interior rows.
    Complex gradient{0.0,0.0};
    Complex pressure{0.0,0.0};
    for (int j = 0; j < end; ++j) {
        const Complex rhs = global_rhs ? global_rhs[j] : data[std::size_t(j)*modes];
        if (j >= begin) {
            data[std::size_t(j-begin)*modes] = pressure;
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
        const auto index = std::size_t(j-begin)*modes+mode;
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
        const auto index = std::size_t(j)*modes+mode;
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

#ifdef AMREX_USE_MPI
template <typename Complex>
void pack_zero_mode_rhs(const Complex* spectral, Complex* zero_rhs, int modes,
                        int begin, int end)
{
    amrex::ParallelFor(end-begin,[=] AMREX_GPU_DEVICE(int j) noexcept {
        zero_rhs[begin+j] = spectral[std::size_t(j)*modes];
    });
}

template <typename Complex>
void solve_slab_zero_mode(Complex* spectral, const Complex* zero_rhs, MeshView g,
                          int modes, int begin, int end)
{
    amrex::ParallelFor(1,[=] AMREX_GPU_DEVICE(int) noexcept {
        solve_zero_mode(spectral,zero_rhs,g,modes,begin,end);
    });
}

template <bool Forward, typename Complex>
void sweep_pressure_slabs(ChannelSlab& slab, MeshView g, int modes, int groups,
                          Complex* spectral, Complex* received,
                          const Real* inverse_diagonal, const Real* scaled_upper)
{
    const int begin = slab.begin();
    const int end = slab.end();
    const int rows = end-begin;
    const int lower = slab.lower() ? -1 : slab.rank()-1;
    const int upper = slab.upper() ? -1 : slab.rank()+1;
    const int source = Forward ? lower : upper;
    const int destination = Forward ? upper : lower;
    auto* last_plane = spectral+std::size_t(rows-1)*modes;
    const auto* send_plane = Forward ? last_plane : spectral;

    // Send the finished group while receiving the next one. Each message
    // contains one interface value per mode and follows the row dependency.
    int previous_first = 1;
    int first = 1;
    for (int group = 0; group <= groups; ++group) {
        const int past = group < groups
            ? 1+static_cast<int>(std::int64_t(group+1)*(modes-1)/groups) : first;
        const int send_count = destination >= 0 ? first-previous_first : 0;
        const int receive_count = source >= 0 ? past-first : 0;
        if (send_count > 0 || receive_count > 0) {
            slab.transfer(send_count > 0 ? destination : -1,
                          send_count > 0 ? send_plane+previous_first : nullptr,
                          send_count*sizeof(Complex),receive_count > 0 ? source : -1,
                          receive_count > 0 ? received+first : nullptr,
                          receive_count*sizeof(Complex));
        }

        if (group < groups && (Forward || source >= 0)) {
            amrex::ParallelFor(past-first,[=] AMREX_GPU_DEVICE(int i) noexcept {
                const int mode = first+i;
                // CUDA 11.8 requires an ordinary if for these lambda captures.
                if (Forward) {
                    const Complex previous = source >= 0 ? received[mode] : Complex{0.0,0.0};
                    const Complex last = eliminate_pressure_rows(spectral,inverse_diagonal,g,
                                                                 modes,mode,begin,end,previous);
                    if (destination < 0) {
                        // The top row is already solved after elimination.
                        substitute_pressure_rows(spectral,scaled_upper,modes,mode,rows-1,last);
                    }
                } else {
                    substitute_pressure_rows(spectral,scaled_upper,modes,mode,rows,received[mode]);
                }
            });
        }
        previous_first = first;
        first = past;
    }
}
#endif

} // namespace

ChannelProjection::ChannelProjection(const Mesh& mesh, ChannelSlab* slab)
    : slab_(slab),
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
      inverse_diagonal_(std::size_t(modes_)*(y_end_-y_begin_)),
      scaled_upper_(std::size_t(modes_)*(y_end_-y_begin_)),
      spectral_(std::size_t(modes_)*(y_end_-y_begin_))
{
#ifdef AMREX_USE_MPI
    if (slab_ != nullptr && slab_->split()) {
        if (std::size_t(ny_) > std::numeric_limits<int>::max()/sizeof(SpectralValue)) {
            throw std::runtime_error("Channel zero-mode gather exceeds the MPI byte count range");
        }
        interface_spectral_.resize(modes_);
        zero_rhs_.resize(ny_);
        host_zero_rhs_.resize(ny_);
        zero_counts_.resize(slab_->ranks());
        zero_displacements_.resize(slab_->ranks());
        for (int r = 0; r < slab_->ranks(); ++r) {
            const int begin = slab_->boundary(r);
            const int end = slab_->boundary(r+1);
            zero_counts_[r] = static_cast<int>((end-begin)*sizeof(SpectralValue));
            zero_displacements_[r] = static_cast<int>(begin*sizeof(SpectralValue));
        }
    }
#endif
    const int rows = y_end_-y_begin_;
    std::vector<Real> diagonal(std::size_t(modes_)*rows,0.0);
    std::vector<Real> upper_factor(std::size_t(modes_)*rows,0.0);
    for (int mode = 1; mode < modes_; ++mode) {
        const int kx = mode%modes_x_;
        const int kz = mode/modes_x_;
        const Real lambda = -4.0*(square(std::sin(pi*kx/nx_)/mesh.dx)
                                 +square(std::sin(pi*kz/nz_)/mesh.dz));
        Real preceding_upper = 0.0;
        // Compute pivots in global order and retain only the local factors.
        for (int j = 0; j < y_end_; ++j) {
            const Real lower = j > 0 ? mesh.inv_dy[j]*mesh.inv_dc[j] : 0.0;
            const Real upper = j+1 < ny_ ? mesh.inv_dy[j]*mesh.inv_dc[j+1] : 0.0;
            const Real pivot = lambda-lower-upper-lower*preceding_upper;
            const Real inverse = 1.0/pivot;
            preceding_upper = upper*inverse;
            if (j >= y_begin_) {
                const auto index = std::size_t(j-y_begin_)*modes_+mode;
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
    for (int j = 0; j < y_end_-y_begin_; ++j) {
        const auto* plane = physical+std::size_t(j)*plane_size_;
        auto* transformed = spectral_.data()+std::size_t(j)*modes_;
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
    for (int j = 0; j < y_end_-y_begin_; ++j) {
        auto* plane = physical+std::size_t(j)*plane_size_;
        const auto* transformed = spectral_.data()+std::size_t(j)*modes_;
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

void ChannelProjection::solve_slab_pressure(MeshView g)
{
#ifdef AMREX_USE_MPI
    auto* spectral = spectral_.data();
    auto* zero_rhs = zero_rhs_.data();
    const int begin = y_begin_;
    const int end = y_end_;
    const int modes = modes_;

    // Gather just the zero-mode RHS in global row order. Keep the other
    // modes in their own slabs throughout projection.
    pack_zero_mode_rhs(spectral,zero_rhs,modes,begin,end);
    amrex::Gpu::copy(amrex::Gpu::deviceToHost,zero_rhs_.begin()+begin,zero_rhs_.begin()+end,
                     host_zero_rhs_.begin()+begin);
    BL_MPI_REQUIRE(MPI_Allgatherv(MPI_IN_PLACE,0,MPI_BYTE,host_zero_rhs_.data(),
                                  zero_counts_.data(),zero_displacements_.data(),MPI_BYTE,
                                  amrex::ParallelDescriptor::Communicator()));
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice,host_zero_rhs_.begin(),host_zero_rhs_.end(),
                          zero_rhs_.begin());
    solve_slab_zero_mode(spectral,zero_rhs,g,modes,begin,end);

    if (modes > 1) {
        // Bound the message and launch count while pipelining enough modes
        // to let neighboring ranks perform elimination concurrently.
        const int groups = std::min({slab_->ranks(),4,modes-1});
        auto* interface_values = interface_spectral_.data();
        const auto* inverse_diagonal = inverse_diagonal_.data();
        const auto* scaled_upper = scaled_upper_.data();
        sweep_pressure_slabs<true>(*slab_,g,modes,groups,spectral,interface_values,
                                   inverse_diagonal,scaled_upper);
        sweep_pressure_slabs<false>(*slab_,g,modes,groups,spectral,interface_values,
                                    inverse_diagonal,scaled_upper);
    }
#else
    amrex::ignore_unused(g);
    amrex::Abort("Split channel projection requires MPI");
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
    // The lower-neighbor halo ends immediately before the aligned FFT buffer.
    Real* physical = physical_.data()+physical_offset_;
    amrex::Box cells = mesh.cells;
    cells.setSmall(y,begin);
    cells.setBig(y,y_end_-1);
    amrex::ParallelFor(cells,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        physical[physical_index(g,i,j-begin,k)] = divergence(u,g,i,j,k);
    });
    transform_forward(physical);

    const bool split = slab_ != nullptr && slab_->split();
    if (split) {
        solve_slab_pressure(g);
    } else {
        auto* spectral = spectral_.data();
        const Real* inverse_diagonal = inverse_diagonal_.data();
        const Real* scaled_upper = scaled_upper_.data();
        const int modes = modes_;
        amrex::ParallelFor(modes,[=] AMREX_GPU_DEVICE(int mode) noexcept {
            solve_pressure_column(spectral,inverse_diagonal,scaled_upper,g,modes,mode);
        });
    }
    transform_backward(physical);

    if (split) {
        const int lower = slab_->lower() ? -1 : slab_->rank()-1;
        const int upper = slab_->upper() ? -1 : slab_->rank()+1;
        const auto plane_bytes = plane_size_*sizeof(Real);
        slab_->transfer(upper,upper >= 0 ? physical+plane_size_*(y_end_-begin-1) : nullptr,
                        upper >= 0 ? plane_bytes : 0,
                        lower,lower >= 0 ? physical-plane_size_ : nullptr,
                        lower >= 0 ? plane_bytes : 0);
    }

    const Real scale = 1.0/plane_size_;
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
    if (slab_ != nullptr) {
        fill_slab_boundary(velocity,mesh,*slab_);
    } else {
        fill_velocity_boundary(velocity,mesh);
    }
}

} // namespace avwis::channel
