#ifndef AVWIS_CHANNEL_DIAGNOSTICS_H_
#define AVWIS_CHANNEL_DIAGNOSTICS_H_

#include "AVWiSTurbulentChannel.H"

#include <array>
#include <iosfwd>

namespace avwis::channel {

class ChannelSlab;

struct Statistics {
    // Plane averages, in growing y order across the full channel.
    std::array<std::vector<Real>,7> center; // u, v, w, uu, vv, ww, uv
    std::array<std::vector<Real>,3> face;   // uv, molecular stress, SGS stress
    std::array<std::vector<Real>,3> budget; // optional time-averaged native fluxes
    Real bulk_velocity = 0.0;
    Real kinetic_energy = 0.0;
    Real fluctuation_kinetic_energy = 0.0;
    Real mac_kinetic_energy = 0.0;
    Real l2_divergence = 0.0;
    Real max_abs_divergence = 0.0;
    Real cfl = 0.0;
    Real diffusive_cfl = 0.0;
    Real max_eddy_viscosity = 0.0;
    Real max_abs_wall_normal_velocity = 0.0;
    Real max_abs_wall_tangential_velocity = 0.0;
    bool finite = true;
};

struct CellDiagnosticPartial {
    Real moments[7];
    Real mac_energy, div2, max_div, cfl, diffusion, nut;
    int invalid;
};

struct FaceDiagnosticPartial {
    Real flux[3], integrated[3];
    Real wall_normal, wall_tangent;
    int invalid;
};

class ChannelDiagnostics {
public:
    explicit ChannelDiagnostics(const Mesh& mesh);

    // With a slab, all ranks call after exchanging velocity and eddy
    // halos. Each rank gets the same globally ordered statistics.
    Statistics measure(const amrex::FArrayBox& velocity, const amrex::FArrayBox& eddy,
                       const amrex::FArrayBox* budget, int budget_steps,
                       const Mesh& mesh, Real dt, const ChannelSlab* slab = nullptr);

private:
    int strips_;
    amrex::Gpu::DeviceVector<CellDiagnosticPartial> cell_device_;
    amrex::Gpu::DeviceVector<FaceDiagnosticPartial> face_device_;
    std::vector<CellDiagnosticPartial> cell_host_;
    std::vector<FaceDiagnosticPartial> face_host_;
};

void write_array(std::ostream& out, const std::vector<Real>& values);
void write_statistics(std::ostream& out, const Statistics& s, const Options& o,
                      std::uint64_t run_id, const char* kind, int step, int sample_index,
                      int window_start_step);

} // namespace avwis::channel

#endif
