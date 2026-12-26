#include "AVWiSIBSurfaceStats.H"
#include "AVWiSIBSurfaceOutput.H"
#include "AVWiSIBSurfaceObserver.H"

#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>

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

namespace {

// Local parsing, transfers and allocation may fail on just one rank. Every
// rank must agree on success before the next collective or state commit.
template <class Operation>
void checkpoint_stage(char const* message, Operation const& operation)
{
    int failed = 0;
    try { operation(); } catch (...) { failed = 1; }
    parallel::ReduceIntMax(failed);
    if (failed) throw std::runtime_error(message);
}

void require_history(bool valid)
{
    if (!valid) throw std::runtime_error("Invalid IBM surface history");
}

template <class T>
std::vector<T> host_copy(DeviceVector<T> const& data)
{
    std::vector<T> result(data.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost,data.begin(),data.end(),result.begin());
    return result;
}

void write_frame(std::ostream& out, SurfaceFrame const& frame)
{
    for (std::size_t i = 0; i < frame.faces.size(); ++i) {
        auto const& f = frame.faces[i];
        out << frame.count[i] << ' ' << f.pressure << ' ' << f.shear << ' ' << f.mean_shear;
        for (int d = 0; d < 3; ++d) out << ' ' << f.reynolds[d];
        for (int d = 0; d < 3; ++d) out << ' ' << f.relative_velocity[d];
        out << '\n';
    }
}

void read_frame(std::istream& in, SurfaceFrame& frame)
{
    for (auto const expected : frame.count) {
        Long count;
        require_history((in >> count) && count == expected);
        Record values{};
        for (int j = 0; j < 9; ++j) {
            require_history((in >> values[j]) && std::isfinite(values[j]));
            if (!count || (!frame.history_steps && j >= 2 && j < 6)) require_history(values[j] == 0);
        }
        require_history(values[1] >= 0 && values[2] >= 0);
        frame.faces.push_back(unpack(values.data()));
    }
}

using SiteKey = std::array<int,3>;

void write_site(std::ostream& out, detail::DonorIndices const& index,
                SurfaceSite const& site, History const& history)
{
    for (int d = 0; d < 3; ++d) out << index.point[d] << ' ';
    out << site.face << ' ' << site.sb << ' ' << site.sc;
    for (int d = 0; d < 3; ++d) out << ' ' << site.weights[d];
    for (int j = 0; j < 3; ++j) {
        for (int d = 0; d < 3; ++d) out << ' ' << index.cells[j][d];
    }
    for (int j = 0; j < 3; ++j) {
        auto const& m = history[j];
        for (int d = 0; d < 3; ++d) out << ' ' << m.sum[d];
        for (int d = 0; d < 3; ++d) out << ' ' << m.square[d];
        for (int d = 0; d < 3; ++d) out << ' ' << m.cross[d];
    }
    out << '\n';
}

// Only the owning rank validates a site's geometry. Exactly the global
// number of records must consume every rank's distinct local key once.
void read_sites(std::istream& in, Long total, Long steps,
                std::vector<detail::DonorIndices> const& indices,
                std::vector<Site> const& sites, DeviceVector<History>& accepted)
{
    std::map<SiteKey,std::size_t> slots;
    for (std::size_t i = 0; i < indices.size(); ++i) {
        auto const& p = indices[i].point;
        require_history(slots.emplace(SiteKey{p[0],p[1],p[2]},i).second);
    }
    std::vector<History> history(indices.size());
    for (Long n = 0; n < total; ++n) {
        SiteKey key;
        int face, cells[3][3];
        double sb, sc, weights[3];
        in >> key[0] >> key[1] >> key[2] >> face >> sb >> sc;
        for (auto& w : weights) in >> w;
        for (auto& cell : cells) for (int& value : cell) in >> value;
        require_history(bool(in));
        auto const found = slots.find(key);
        if (found == slots.end()) {
            in.ignore(std::numeric_limits<std::streamsize>::max(),'\n');
            continue;
        }
        auto const i = found->second;
        slots.erase(found);
        auto const& site = sites[i].input;
        require_history(face == site.face && sb == site.sb && sc == site.sc);
        for (int j = 0; j < 3; ++j) {
            require_history(weights[j] == site.weights[j]);
            for (int d = 0; d < 3; ++d) require_history(cells[j][d] == indices[i].cells[j][d]);
            auto& m = history[i][j];
            for (int d = 0; d < 3; ++d) in >> m.sum[d];
            for (int d = 0; d < 3; ++d) in >> m.square[d];
            for (int d = 0; d < 3; ++d) in >> m.cross[d];
            require_history(bool(in));
            for (int d = 0; d < 3; ++d) {
                require_history(std::isfinite(m.sum[d]) && std::isfinite(m.square[d]) &&
                                std::isfinite(m.cross[d]) && m.square[d] >= 0);
                if (!steps) require_history(m.sum[d] == 0 && m.square[d] == 0 && m.cross[d] == 0);
            }
        }
        require_history(in.get() == '\n');
    }
    in >> std::ws;
    require_history(slots.empty() && in.eof());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice,history.begin(),history.end(),accepted.begin());
}

} // namespace

bool detail::SurfaceObserver::written(Long step, double time) const noexcept
{
    auto const& s = *statistics.state;
    return s.steps == step && s.written == s.frames && s.last_step == step && s.last_time == time;
}

std::string detail::SurfaceObserver::checkpoint() const
{
    auto const& s = *statistics.state;
    std::string local, result;
    std::vector<int> lengths, offsets;
    checkpoint_stage("Cannot encode IBM surface history",[&] {
        require_history(!s.pending && s.frame && s.frames == s.steps+1);
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::setprecision(std::numeric_limits<double>::max_digits10);
        if (parallel::IOProcessor()) {
            auto const& frame = *s.frame;
            Long const count = std::accumulate(frame.count.begin(),frame.count.end(),Long(0));
            out << "avwis-surface-v1 " << s.steps << ' ' << s.frames << ' ' << frame.history_steps
                << ' ' << s.written << ' ' << s.last_step << ' ' << (s.written < 0 ? 0 : s.last_time)
                << ' ' << s.area.size() << ' ' << count << '\n';
            write_frame(out,frame);
        }
        auto const sites = host_copy(s.sites);
        auto const donors = host_copy(indices);
        auto const history = host_copy(s.accepted);
        for (std::size_t i = 0; i < sites.size(); ++i) {
            write_site(out,donors[i],sites[i].input,history[i]);
        }
        local = out.str();
        require_history(out.good() && local.size() <= std::numeric_limits<int>::max());
        lengths.resize(parallel::NProcs());
        offsets.resize(lengths.size());
        lengths[parallel::MyProc()] = static_cast<int>(local.size());
    });
    if (parallel::NProcs() == 1) return local;
    parallel::ReduceIntSum(lengths.data(),parallel::NProcs());
    checkpoint_stage("Cannot allocate IBM surface history",[&] {
        Long total = 0;
        for (int n = 0; n < parallel::NProcs(); ++n) {
            int const rank = (parallel::IOProcessorNumber()+n)%parallel::NProcs();
            offsets[rank] = static_cast<int>(total);
            total += lengths[rank];
            require_history(total <= std::numeric_limits<int>::max());
        }
        if (parallel::IOProcessor()) result.resize(total);
    });
    parallel::Gatherv(local.data(),lengths[parallel::MyProc()],result.data(),lengths,offsets,
                      parallel::IOProcessorNumber());
    return result;
}

void detail::SurfaceObserver::restore(std::string const& payload)
{
    auto& s = *statistics.state;
    SurfaceFrame frame;
    checkpoint_stage("Cannot allocate IBM surface frame",[&] {
        frame.area = s.area;
        frame.count.resize(s.area.size());
        for (int face : s.face) ++frame.count[face];
    });
    parallel::ReduceLongSum(frame.count.data(),static_cast<int>(frame.count.size()));
    checkpoint_stage("Invalid IBM surface history",[&] {
        // Counts from the saved file never determine allocations or loop bounds.
        Long const total = std::accumulate(frame.count.begin(),frame.count.end(),Long(0));
        std::istringstream in(payload);
        in.imbue(std::locale::classic());
        std::string version;
        Long faces, count;
        in >> std::setw(32) >> version >> s.steps >> s.frames >> frame.history_steps
           >> s.written >> s.last_step >> s.last_time >> faces >> count;
        require_history(in && version == "avwis-surface-v1" && faces == Long(s.area.size()) &&
                        count == total && s.steps >= 0 && s.steps < std::numeric_limits<Long>::max() &&
                        s.frames == s.steps+1 && frame.history_steps == std::max(Long(0),s.steps-1));
        if (s.written == -1) {
            require_history(s.last_step == -1 && s.last_time == 0);
            s.last_time = -std::numeric_limits<double>::infinity();
        } else {
            require_history(s.last_step >= 0 && s.last_step <= s.steps &&
                            s.written == s.last_step+1 && std::isfinite(s.last_time));
        }
        read_frame(in,frame);
        read_sites(in,total,s.steps,host_copy(indices),host_copy(s.sites),s.accepted);
        s.frame.emplace(std::move(frame));
    });
}

} // namespace avwis::ibm
