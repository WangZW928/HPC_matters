#include "AVWiSIBSurfaceStats.H"
#include "AVWiSIBSurfaceOutput.H"

#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <optional>

namespace avwis::ibm {
namespace {

using amrex::Long;
using amrex::Gpu::DeviceVector;
namespace parallel = amrex::ParallelDescriptor;

struct Site {
    SurfaceSite input;
    WallVector normal;
};

struct Moments {
    WallVector sum, square, cross;
};

using History = amrex::GpuArray<Moments,3>;
using Record = amrex::GpuArray<double,9>;

AMREX_GPU_HOST_DEVICE
double dot(WallVector const& u, WallVector const& v) noexcept
{
    return u[0]*v[0]+u[1]*v[1]+u[2]*v[2];
}

AMREX_GPU_HOST_DEVICE
double project_stress(WallVector const& diagonal, WallVector const& off,
                      WallVector const& a, WallVector const& b) noexcept
{
    double stress = 0;
    for (int d = 0; d < 3; ++d) {
        int const next = (d+1)%3;
        stress += diagonal[d]*a[d]*b[d]+off[d]*(a[d]*b[next]+a[next]*b[d]);
    }
    return stress/(std::sqrt(dot(a,a))*std::sqrt(dot(b,b)));
}

AMREX_GPU_HOST_DEVICE
double shear(Site const& point, WallVector const& velocity,
             SurfaceStatsOptions const& options) noexcept
{
    auto const& normal = point.normal;
    if (options.wallfunction) {
        auto const profile = wall_function_s(options.viscosity,options.roughness,
                                              point.input.sc,point.input.sb,{},velocity,normal);
        return profile.valid ? profile.ustar*profile.ustar : -1;
    }
    auto const un = dot(velocity,normal);
    WallVector tangent;
    for (int d = 0; d < 3; ++d) tangent[d] = velocity[d]-un*normal[d];
    return options.viscosity*std::sqrt(dot(tangent,tangent))/point.input.sc;
}

AMREX_GPU_HOST_DEVICE
Record evaluate(Site const& point, SurfaceDonors const& donors, SurfaceDonors const& accepted,
                SurfaceStatsOptions const& options,
                History const& old, History& next, Long steps) noexcept
{
    double pressure = 0;
    WallVector velocity{}, mean{}, diagonal{}, off{};
    bool valid = true;
    for (int j = 0; j < 3; ++j) {
        auto const w = point.input.weights[j];
        auto const& u = accepted[j].velocity;
        pressure += w*donors[j].pressure;
        for (int d = 0; d < 3; ++d) {
            velocity[d] += w*donors[j].velocity[d];
            // Interpolate the donor moments before subtracting the mean
            // products. Squaring an interpolated instantaneous sample would
            // introduce cross products between different donor cells.
            mean[d] += w*old[j].sum[d];
            diagonal[d] += w*old[j].square[d];
            off[d] += w*old[j].cross[d];
            next[j].sum[d] = old[j].sum[d]+u[d];
            next[j].square[d] = old[j].square[d]+u[d]*u[d];
            next[j].cross[d] = old[j].cross[d]+u[d]*u[(d+1)%3];
            valid = valid && amrex::Math::isfinite(next[j].sum[d]) &&
                    amrex::Math::isfinite(next[j].square[d]) && amrex::Math::isfinite(next[j].cross[d]);
        }
    }
    Record result{pressure,valid ? shear(point,velocity,options) : -1,0,0,0,0,
                  velocity[0],velocity[1],velocity[2]};
    if (steps > 0) {
        for (int d = 0; d < 3; ++d) mean[d] /= double(steps);
        result[2] = shear(point,mean,options);
        for (int d = 0; d < 3; ++d) {
            diagonal[d] = diagonal[d]/double(steps)-mean[d]*mean[d];
            off[d] = off[d]/double(steps)-mean[d]*mean[(d+1)%3];
        }
        auto const& basis = point.input.basis;
        result[3] = project_stress(diagonal,off,basis[0],basis[1]);
        result[4] = project_stress(diagonal,off,basis[1],basis[2]);
        result[5] = project_stress(diagonal,off,basis[0],basis[2]);
    }
    return result;
}

// NVCC requires a non-private host function to enclose a device lambda.
void evaluate_sites(Long size, Site const* sites, SurfaceDonors const* input,
                    SurfaceDonors const* history, SurfaceStatsOptions options, Long steps,
                    History const* old, History* next, Record* output)
{
    amrex::ParallelFor(size,[=] AMREX_GPU_DEVICE(Long i) noexcept {
        output[i] = evaluate(sites[i],input[i],history[i],options,old[i],next[i],steps);
    });
}

bool valid_site(SurfaceSite const& site, int nfaces)
{
    if (site.face < 0 || site.face >= nfaces || !(site.sb >= 0 && site.sc > site.sb) ||
        !std::isfinite(site.sc)) return false;
    double sum = 0;
    for (int d = 0; d < 3; ++d) {
        auto const length2 = dot(site.basis[d],site.basis[d]);
        if (!std::isfinite(length2) || length2 <= 0 || site.weights[d] < -1.e-13) return false;
        sum += site.weights[d];
    }
    return std::abs(sum-1) < 1.e-12;
}

FaceStatistics unpack(double const* p)
{
    return {p[0],p[1],p[2],{p[3],p[4],p[5]},{p[6],p[7],p[8]}};
}

bool finite(std::vector<double> const& data)
{
    return std::all_of(data.begin(),data.end(),[](double value) { return std::isfinite(value); });
}

} // namespace

struct SurfaceStatistics::State {
    SurfaceStatsOptions options;
    std::vector<double> area;
    std::vector<int> face;
    DeviceVector<Site> sites;
    DeviceVector<History> accepted, candidate;
    DeviceVector<SurfaceDonors> input;
    DeviceVector<Record> samples;
    Long steps = 0;
    Surface mesh;
    std::optional<SurfaceFrame> frame, pending;
    Long frames = 0, written = -1, last_step = -1;
    bool initial = false;
    double last_time = -std::numeric_limits<double>::infinity();
};

SurfaceStatistics::SurfaceStatistics(Surface const& mesh, std::vector<SurfaceSite> const& sites,
                                     SurfaceStatsOptions options)
    : state(std::make_unique<State>())
{
    if (mesh.faces.empty() || mesh.faces.size() > std::numeric_limits<int>::max()/9 ||
        !std::isfinite(options.viscosity) || options.viscosity <= 0 ||
        !std::isfinite(options.roughness) || options.roughness < 0 ||
        (!options.wallfunction && options.roughness != 0)) {
        throw std::invalid_argument("Invalid stationary IBM statistics configuration");
    }
    auto& s = *state;
    s.options = options;
    s.mesh = mesh;
    std::vector<WallVector> normals;
    for (auto const& f : mesh.faces) {
        auto const& p = mesh.points.at(f[0]);
        auto const& q = mesh.points.at(f[1]);
        auto const& r = mesh.points.at(f[2]);
        WallVector n;
        for (int d = 0; d < 3; ++d) {
            int const a = (d+1)%3, b = (d+2)%3;
            n[d] = (q[a]-p[a])*(r[b]-p[b])-(q[b]-p[b])*(r[a]-p[a]);
        }
        double const length = std::sqrt(dot(n,n));
        if (!std::isfinite(length) || length <= 0) throw std::invalid_argument("Invalid statistics triangle");
        s.area.push_back(0.5*length);
        for (int d = 0; d < 3; ++d) n[d] /= length;
        normals.push_back(n);
    }
    std::vector<Site> host;
    int invalid = 0;
    for (auto const& site : sites) {
        if (!valid_site(site,int(normals.size()))) {
            invalid = 1;
            continue;
        }
        s.face.push_back(site.face);
        host.push_back({site,normals[site.face]});
    }
    parallel::ReduceIntMax(invalid);
    if (invalid) throw std::invalid_argument("Invalid stationary IBM surface site");
    s.sites.resize(host.size());
    s.accepted.resize(host.size(),History{});
    s.candidate.resize(host.size());
    s.samples.resize(host.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice,host.begin(),host.end(),s.sites.begin());
}

SurfaceStatistics::~SurfaceStatistics() = default;

SurfaceFrame const& SurfaceStatistics::trial(std::vector<SurfaceDonors> const& values, bool replay_native)
{
    auto& s = *state;
    s.pending.reset();
    int invalid = values.size() != s.face.size() || s.steps == std::numeric_limits<Long>::max();
    parallel::ReduceIntMax(invalid);
    if (invalid) throw std::invalid_argument("IBM statistics require a sample for each local site");

    s.input.resize(values.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice,values.begin(),values.end(),s.input.begin());
    return trial_device(s.input.data(),s.input.data(),false,replay_native);
}

SurfaceFrame const& SurfaceStatistics::trial_device(SurfaceDonors const* input,
                                                    SurfaceDonors const* history,
                                                    bool initialization, bool replay_native)
{
    auto& s = *state;
    s.pending.reset();
    if (s.frames == std::numeric_limits<Long>::max()) throw std::overflow_error("IBM frame overflow");
    s.initial = initialization;
    int invalid = 0;
    auto options = s.options;
    if (initialization) options.wallfunction = false;
    auto const steps = s.steps;
    evaluate_sites(Long(s.face.size()),s.sites.data(),input,history,options,steps,
                   s.accepted.data(),s.candidate.data(),s.samples.data());
    std::vector<Record> host(s.face.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost,s.samples.begin(),s.samples.end(),host.begin());

    SurfaceFrame frame;
    frame.history_steps = steps;
    frame.area = s.area;
    int const n = int(s.area.size());
    frame.count.resize(n,0);
    std::vector<double> sums(9*n,0);
    for (std::size_t i = 0; i < host.size(); ++i) {
        int const f = s.face[i];
        if (host[i][1] < 0 || host[i][2] < 0) invalid = 1;
        for (int k = 0; k < 9; ++k) sums[9*f+k] += host[i][k];
        ++frame.count[f];
    }
    parallel::ReduceIntMax(invalid);
    if (invalid) throw std::runtime_error("Invalid IBM surface sample or wall profile");
    if (replay_native) {
        // Preserve WriteOutput1 only for explicit comparisons. Its result
        // depends on rank ownership, and it drops zero-shear pressure data.
        std::vector<double> legacy(9*n,0);
        for (int f = 0; f < n; ++f) {
            auto const count = frame.count[f];
            if (!count || std::abs(sums[9*f+1]/count) <= 1.e-10) continue;
            for (int k = 0; k < 9; ++k) legacy[9*f+k] = sums[9*f+k]/count;
        }
        parallel::ReduceRealSum(legacy.data(),9*n);
        if (!finite(legacy)) throw std::runtime_error("Nonfinite native surface statistics");
        for (int f = 0; f < n; ++f) frame.native_writer.push_back(unpack(&legacy[9*f]));
    }
    parallel::ReduceLongSum(frame.count.data(),n);
    parallel::ReduceRealSum(sums.data(),9*n);
    if (!finite(sums)) throw std::runtime_error("Nonfinite IBM surface statistics");
    for (int f = 0; f < n; ++f) {
        if (frame.count[f]) {
            for (int k = 0; k < 9; ++k) sums[9*f+k] /= frame.count[f];
        }
        frame.faces.push_back(unpack(&sums[9*f]));
    }
    return s.pending.emplace(std::move(frame));
}

void SurfaceStatistics::accept_trial()
{
    if (!state->pending) throw std::logic_error("IBM statistics have no pending trial");
    if (!state->initial) {
        state->accepted.swap(state->candidate);
        ++state->steps;
    }
    state->frame = std::move(state->pending);
    state->pending.reset();
    ++state->frames;
}

void SurfaceStatistics::reject_trial() noexcept { state->pending.reset(); }
bool SurfaceStatistics::has_trial() const noexcept { return state->pending.has_value(); }
Long SurfaceStatistics::history_steps() const noexcept { return state->steps; }

SurfaceFrame const& SurfaceStatistics::accepted_frame() const
{
    if (!state->frame) throw std::logic_error("IBM statistics have no accepted frame");
    return *state->frame;
}

void SurfaceStatistics::write_accepted(std::string const& path, amrex::Long step, double time,
                                       SurfaceFormat format)
{
    auto& s = *state;
    if (s.pending || !s.frame) throw std::logic_error("IBM surface output requires an accepted step");
    if (s.written == s.frames) throw std::logic_error("IBM surface step already written");
    if (path.empty() || step <= s.last_step || !std::isfinite(time) || time <= s.last_time ||
        (format != SurfaceFormat::csv && format != SurfaceFormat::tecplot)) {
        throw std::invalid_argument("Invalid IBM surface output path, step, time or format");
    }
    detail::write_surface_frame(path,step,time,format,s.mesh,*s.frame);
    s.written = s.frames;
    s.last_step = step;
    s.last_time = time;
}

} // namespace avwis::ibm
