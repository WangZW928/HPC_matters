#ifndef AVWIS_IB_SURFACE_STATS_H_
#define AVWIS_IB_SURFACE_STATS_H_

#include "AVWiSIBSurface.H"
#include "AVWiSIBWallFunction.H"

#include <AMReX_INT.H>

#include <memory>
#include <string>
#include <vector>

namespace avwis::ibm {

namespace detail { struct SurfaceObserver; }

// One locally owned forcing point, with fixed donor order and surface face.
// The contravariant vectors need not be normalized or mutually orthogonal.
struct SurfaceSite {
    int face = -1;
    double sb = 0, sc = 0;
    WallVector weights{};
    amrex::GpuArray<WallVector,3> basis{{{1,0,0},{0,1,0},{0,0,1}}};
};

struct DonorValue {
    WallVector velocity{};
    double pressure = 0;
};

using SurfaceDonors = amrex::GpuArray<DonorValue,3>;

struct SurfaceStatsOptions {
    double viscosity = 0.01;
    bool wallfunction = false;
    double roughness = 0;
};

struct FaceStatistics {
    double pressure = 0, shear = 0, mean_shear = 0;
    WallVector reynolds{}; // UV, VW, WU in the local contravariant basis.
    WallVector relative_velocity{};
};

struct SurfaceFrame {
    // Mean shear and Reynolds stresses use only previously accepted samples.
    // With no history those columns are zero and history_steps is zero.
    amrex::Long history_steps = 0;
    std::vector<double> area;
    std::vector<amrex::Long> count; // Global number of forcing points per triangle.
    std::vector<FaceStatistics> faces;
    // Optional comparison only: VWiS WriteOutput1 sums rank-local means
    // after dropping ranks with negligible local shear on that triangle.
    std::vector<FaceStatistics> native_writer;
};

enum class SurfaceFormat { csv, tecplot };

// Static, stationary triangle statistics. All ranks supply the same surface
// and options. The local site list is fixed, and may be empty on some ranks.
// A trial never updates history. Accept once per physical time level.
class SurfaceStatistics {
public:
    SurfaceStatistics(Surface const& surface, std::vector<SurfaceSite> const& sites,
                      SurfaceStatsOptions options);
    ~SurfaceStatistics();

    // The returned view expires at the next trial, accept or reject.
    SurfaceFrame const& trial(std::vector<SurfaceDonors> const& values, bool replay_native = false);
    void accept_trial();
    void reject_trial() noexcept;
    bool has_trial() const noexcept;
    amrex::Long history_steps() const noexcept;
    SurfaceFrame const& accepted_frame() const;

    // Collective. Write the accepted global face means once, after all
    // trials for this step have ended. Caller supplies a new file path and
    // increasing physical step and time. A failed write can be retried.
    void write_accepted(std::string const& path, amrex::Long step, double time, SurfaceFormat format);

private:
    friend struct detail::SurfaceObserver;
    SurfaceFrame const& trial_device(SurfaceDonors const* instantaneous, SurfaceDonors const* history,
                                     bool initialization, bool replay_native);
    struct State;
    std::unique_ptr<State> state;
};

} // namespace avwis::ibm
#endif
