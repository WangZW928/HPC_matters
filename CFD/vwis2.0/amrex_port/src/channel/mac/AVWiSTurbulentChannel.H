#ifndef AVWIS_TURBULENT_CHANNEL_H_
#define AVWIS_TURBULENT_CHANNEL_H_

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_REAL.H>

#include <cstdint>
#include <string>
#include <vector>

namespace avwis::channel {

using amrex::Real;
using Velocity = amrex::Array4<Real const>;
using EddyViscosity = amrex::Array4<Real const>;

constexpr Real pi = 3.141592653589793238462643383279502884;
constexpr Real height = 2.0;
constexpr Real acceleration = 1.0;

struct Options {
    int nx = 96;
    int ny = 64;
    int nz = 64;
    Real lx = 2.0*pi;
    Real lz = pi;
    Real stretch = 1.8;
    Real retau = 182.088;
    Real cs = 0.1;
    Real dt = 0.0005;
    Real perturbation = 1.0;
    std::uint64_t seed = 42;

    // All steps, including the restart target, are absolute.
    int steps = 1000;
    int spinup = 0;
    int sample_interval = 100;
    int guard_interval = 32;
    int print_interval = 1000;
    int checkpoint_interval = 0;
    Real cfl_limit = 1.0;
    Real diffusion_limit = 0.5;
    Real divergence_limit = 1.e-8;
    bool laminar = false;
    bool integrate_budget = true;
    std::string report = "turbulent_channel.json";
    std::string samples;
    std::string checkpoint;
    std::string restart;
};

struct MeshView {
    int nx, ny, nz;
    Real dx, dz, inv_dx, inv_dz;
    Real nu, cs2;
    const Real* yf;
    const Real* yc;
    const Real* dy;
    const Real* inv_dy;
    const Real* inv_dc;
};

struct Mesh {
    explicit Mesh(const Options& options);
    MeshView view() const noexcept;

    amrex::Box cells;
    amrex::Box velocity_box;
    amrex::Box sgs_box;
    amrex::Box y_planes;

    // y = 0..2. The dual width at an interior y face is the distance
    // between adjacent cell centers. At a wall inv_dc uses a reflected
    // ghost center, twice the distance from the physical wall.
    std::vector<Real> yf, yc, dy, inv_dy, inv_dc;
    amrex::Gpu::DeviceVector<Real> metrics;
    Real dx, dz, nu, cs2;
};

// Unique periodic faces use the same array bounds as the cells in x and z.
// At index (i,j,k), u lives on the left x face, v on the lower y face and
// w on the lower z face. Velocity ghosts contain periodic x/z copies and
// odd tangential reflection at the stationary walls. v is exactly zero
// at y faces j = 0 and ny.
void fill_velocity_boundary(amrex::FArrayBox& velocity, const Mesh& mesh);
void initialize_velocity(amrex::FArrayBox& velocity, const Mesh& mesh,
                         const Options& options);
void compute_eddy_viscosity(amrex::FArrayBox& eddy, const amrex::FArrayBox& velocity,
                           const Mesh& mesh);
void initialize_laminar_profile(std::vector<Real>& u, const Mesh& mesh);

// All operations enqueue on the calling AMReX stream. The face budget,
// when present, receives weight times the stage's native plane fluxes:
// components are uv, molecular stress, SGS stress. Positive total
// shear is molecular + SGS - uv at the lower wall.
void channel_residual(amrex::FArrayBox& residual, amrex::FArrayBox* face_budget,
                      const amrex::FArrayBox& velocity, const amrex::FArrayBox& eddy,
                      const Mesh& mesh, Real carry, Real weight);
class ChannelProjection;
void advance_channel_step(amrex::FArrayBox& velocity, amrex::FArrayBox& residual,
                          amrex::FArrayBox& eddy, amrex::FArrayBox* face_budget,
                          ChannelProjection& pressure, const Mesh& mesh, Real dt);

} // namespace avwis::channel

#endif
