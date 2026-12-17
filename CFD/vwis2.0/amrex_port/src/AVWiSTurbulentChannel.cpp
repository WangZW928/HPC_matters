#include "AVWiSChannelCheckpoint.H"
#include "AVWiSChannelDiagnostics.H"
#include "AVWiSChannelFlux.H"
#include "AVWiSChannelProjection.H"
#include "AVWiSChannelSlab.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace avwis::channel {
namespace {

#ifdef AMREX_USE_CUDA
constexpr const char* backend = "CUDA";
#else
constexpr const char* backend = "CPU";
#endif

constexpr char usage[] = R"(Usage
  avwis_turbulent_channel [inputs] [name=value ...]
  avwis_turbulent_channel [-h | --help]

MAC plane-channel LES with periodic x and z and no-slip y walls.
Single-rank execution is the default.
CUDA uses cuFFT. The CPU build uses a separable DFT for small checks.

Execution
  channel_gpus=2          Use two CUDA MPI ranks on one node, one GPU per rank
  channel_gpu_aware_mpi   With two GPUs, 0 stages transfers in pinned host memory (default)
                          and 1 uses CUDA-aware MPI
  channel_shared_pinned   With two GPUs, 1 uses shared pinned host buffers instead of MPI
                          payload transfers (default 0). Requires channel_gpu_aware_mpi=0

Grid and physics
  nx=96 ny=64 nz=64      Streamwise, wall-normal and spanwise cell counts
  lx lz stretch         Periodic lengths (2 pi and pi) and y stretching (1.8)
  retau=182.088 cs=0.1   Imposed-drive friction Reynolds number and Smagorinsky coefficient
  laminar=1             Start from the discrete laminar equilibrium with cs=0

Time advance and sampling
  dt=0.0005             Fixed time step
  steps=1000            Absolute final step, including on restart
  spinup=0              Absolute step at which averaging begins
  sample_interval=100   Steps between profiles. Set to 0 to disable sampling
  report                JSON report path (turbulent_channel.json by default)
  samples               JSON Lines profile path. Use none to disable the log

Restart
  checkpoint            Write a binary checkpoint at the final step
  checkpoint_interval   Also checkpoint on this step interval when positive
  restart               Read a checkpoint and continue to the absolute steps target

See CFD/vwis2.0/_Docs/06_湍流通道与DNS验证.md for input options and workflows.
)";

int read_gpu_count()
{
    amrex::ParmParse p;
    int gpus = 1;
    p.query("channel_gpus",gpus);
    const int ranks = amrex::ParallelDescriptor::NProcs();
    if (gpus != 1 && gpus != 2) {
        throw std::runtime_error("channel_gpus must be 1 or 2");
    }
    int gpu_aware_mpi = 0;
    p.query("channel_gpu_aware_mpi",gpu_aware_mpi);
    if (gpu_aware_mpi != 0 && gpu_aware_mpi != 1) {
        throw std::runtime_error("channel_gpu_aware_mpi must be 0 or 1");
    }
    if (gpu_aware_mpi == 1 && gpus != 2) {
        throw std::runtime_error("channel_gpu_aware_mpi=1 requires channel_gpus=2");
    }
    int shared_pinned = 0;
    p.query("channel_shared_pinned",shared_pinned);
    if (shared_pinned != 0 && shared_pinned != 1) {
        throw std::runtime_error("channel_shared_pinned must be 0 or 1");
    }
    if (shared_pinned == 1 && gpus != 2) {
        throw std::runtime_error("channel_shared_pinned=1 requires channel_gpus=2");
    }
    if (shared_pinned == 1 && gpu_aware_mpi == 1) {
        throw std::runtime_error("channel_shared_pinned=1 and channel_gpu_aware_mpi=1 are mutually exclusive");
    }
#if !defined(AMREX_USE_CUDA) || !defined(AMREX_USE_MPI)
    if (gpus == 2) {
        throw std::runtime_error("channel_gpus=2 requires a CUDA and MPI build");
    }
#endif
    if (gpus == 2 && ranks != 2) {
        throw std::runtime_error("channel_gpus=2 requires exactly two ranks");
    }
    if (gpus == 1 && ranks != 1) {
        throw std::runtime_error("The plane channel driver requires one AMReX rank "
                                 "unless channel_gpus=2 is specified");
    }
    return gpus;
}

#if defined(AMREX_USE_CUDA) && defined(AMREX_USE_MPI)
void check_gpu_bindings(int ny)
{
    const auto comm = amrex::ParallelDescriptor::Communicator();
    int host_length = 0;
    std::array<char,MPI_MAX_PROCESSOR_NAME> host{};
    BL_MPI_REQUIRE(MPI_Get_processor_name(host.data(),&host_length));
    std::array<decltype(host),2> hosts{};
    BL_MPI_REQUIRE(MPI_Allgather(host.data(),host.size(),MPI_CHAR,
                                 hosts.data(),host.size(),MPI_CHAR,comm));
    if (std::string_view(hosts[0].data()) != hosts[1].data()) {
        throw std::runtime_error("channel_gpus=2 requires both ranks on the same node");
    }

    int device = -1;
    cudaDeviceProp properties{};
    AMREX_CUDA_SAFE_CALL(cudaGetDevice(&device));
    AMREX_CUDA_SAFE_CALL(cudaGetDeviceProperties(&properties,device));
    const int uuid_bytes = sizeof(properties.uuid.bytes);
    std::array<cudaUUID_t,2> uuids{};
    BL_MPI_REQUIRE(MPI_Allgather(properties.uuid.bytes,uuid_bytes,MPI_BYTE,
                                 uuids.data(),uuid_bytes,MPI_BYTE,comm));
    if (std::equal(uuids[0].bytes,uuids[0].bytes+uuid_bytes,uuids[1].bytes)) {
        throw std::runtime_error("channel_gpus=2 requires distinct CUDA GPU UUIDs");
    }
    std::array<int,2> devices{};
    BL_MPI_REQUIRE(MPI_Allgather(&device,1,MPI_INT,devices.data(),1,MPI_INT,comm));

    std::ostringstream message;
    message << "Channel channel_gpus=2 host=" << hosts[0].data() << '\n';
    for (int rank = 0; rank < 2; ++rank) {
        message << "Channel rank=" << rank << " cuda_device=" << devices[rank]
                << " cuda_uuid=" << std::hex << std::setfill('0');
        for (unsigned char byte : uuids[rank].bytes) {
            message << std::setw(2) << static_cast<unsigned int>(byte);
        }
        message << std::dec << " y=[" << (rank == 0 ? 0 : ny/2) << ','
                << (rank == 0 ? ny/2 : ny) << ")\n";
    }
    amrex::Print() << message.str();
}
#endif

Options read_options()
{
    amrex::ParmParse p;
    std::string restart;
    p.query("restart",restart);
    Options o = restart.empty() ? Options{} : inspect_checkpoint(restart).options;
    o.restart = restart;
    p.query("nx",o.nx);
    p.query("ny",o.ny);
    p.query("nz",o.nz);
    p.query("lx",o.lx);
    p.query("lz",o.lz);
    p.query("stretch",o.stretch);
    p.query("retau",o.retau);
    const bool explicit_cs = p.query("cs",o.cs) != 0;
    p.query("dt",o.dt);
    p.query("perturbation",o.perturbation);
    std::string seed;
    if (p.query("seed",seed)) {
        const auto parsed = std::from_chars(seed.data(),seed.data()+seed.size(),o.seed);
        if (parsed.ec != std::errc{} || parsed.ptr != seed.data()+seed.size()) {
            throw std::runtime_error("Channel seed must be an unsigned 64-bit integer");
        }
    }
    p.query("steps",o.steps);
    p.query("spinup",o.spinup);
    p.query("sample_interval",o.sample_interval);
    p.query("guard_interval",o.guard_interval);
    p.query("print_interval",o.print_interval);
    p.query("checkpoint_interval",o.checkpoint_interval);
    p.query("cfl_limit",o.cfl_limit);
    p.query("diffusion_limit",o.diffusion_limit);
    p.query("divergence_limit",o.divergence_limit);
    p.query("laminar",o.laminar);
    const bool explicit_budget = p.query("integrate_budget",o.integrate_budget) != 0;
    p.query("report",o.report);
    p.query("samples",o.samples);
    p.query("checkpoint",o.checkpoint);
    if (o.restart.empty() && o.laminar && !explicit_cs) {
        o.cs = 0.0;
    }
    if (o.restart.empty() && o.sample_interval == 0 && !explicit_budget) {
        o.integrate_budget = false;
    }
    if (o.samples.empty()) {
        o.samples = o.report+".samples.jsonl";
    }
    return o;
}

std::filesystem::path resolved_path(const std::string& name)
{
    namespace fs = std::filesystem;
    fs::path candidate = fs::absolute(name);
    for (int depth = 0; fs::is_symlink(fs::symlink_status(candidate)); ++depth) {
        if (depth >= 40) {
            throw std::runtime_error("Too many symbolic links in channel path "+name);
        }
        const auto target = fs::read_symlink(candidate);
        candidate = target.is_absolute() ? target : candidate.parent_path()/target;
    }
    // weakly_canonical also resolves aliases in the existing parent path,
    // even when the final destination does not exist yet.
    return fs::weakly_canonical(candidate);
}

bool same_path(const std::string& first, const std::string& second)
{
    namespace fs = std::filesystem;
    if (first.empty() || second.empty()) {
        return false;
    }
    const auto a = resolved_path(first);
    const auto b = resolved_path(second);
    return a == b || (fs::exists(a) && fs::exists(b) && fs::equivalent(a,b));
}

void validate_options(const Options& o)
{
    const int max_index = std::numeric_limits<int>::max();
    if (o.nx < 4 || o.ny < 4 || o.nz < 4
        || o.nx > max_index-2 || o.ny > max_index-2 || o.nz > max_index-2
        || std::int64_t(o.nx)*o.nz > max_index/o.ny) {
        throw std::runtime_error("Channel dimensions require at least four cells per axis "
                                 "and a representable FFT grid");
    }
    const auto positive = [](Real a) { return std::isfinite(a) && a > 0.0; };
    const auto nonnegative = [](Real a) { return std::isfinite(a) && a >= 0.0; };
    const Real inverse_dx = o.nx/o.lx;
    const Real inverse_dz = o.nz/o.lz;
    if (!positive(o.lx/o.nx) || !positive(o.lz/o.nz) || !positive(height*o.lx*o.lz)
        || !positive(inverse_dx*inverse_dx) || !positive(inverse_dz*inverse_dz)
        || !positive(o.retau) || !positive(1.0/o.retau)
        || !positive(o.dt) || !nonnegative(o.stretch)
        || !nonnegative(o.cs) || !std::isfinite(o.cs*o.cs)
        || !nonnegative(o.perturbation) || (o.laminar && o.cs != 0.0)) {
        throw std::runtime_error("Invalid channel physics parameters (laminar requires cs=0)");
    }
    if (o.steps < 0 || o.spinup < 0 || o.sample_interval < 0 || o.guard_interval <= 0
        || o.print_interval < 0 || o.checkpoint_interval < 0 || o.report.empty()
        || (o.checkpoint_interval > 0 && o.checkpoint.empty())
        || (o.integrate_budget && o.sample_interval == 0) || !std::isfinite(o.steps*o.dt)
        || !positive(o.cfl_limit) || !positive(o.diffusion_limit)
        || !positive(o.divergence_limit)) {
        throw std::runtime_error("Invalid channel run controls or output paths");
    }

    const std::string samples = o.samples == "none" || o.sample_interval == 0
        ? std::string{} : o.samples;
    if (same_path(o.report,samples) || same_path(o.report,o.checkpoint)
        || same_path(o.report,o.restart) || same_path(samples,o.checkpoint)
        || same_path(samples,o.restart)) {
        throw std::runtime_error("Channel report, sample log and checkpoint need distinct paths");
    }
}

class SampleLog {
public:
    SampleLog(const Options& options, CheckpointState state)
    {
        if (options.samples == "none" || options.sample_interval == 0) {
            return;
        }
        namespace fs = std::filesystem;
        const auto& path = options.samples;
        const auto status = fs::symlink_status(path);
        const bool aliased = fs::is_symlink(status)
            || (fs::is_regular_file(status) && fs::hard_link_count(path) > 1);
        if (fs::exists(path) && fs::file_size(path) != 0) {
            if (options.restart.empty()) {
                throw std::runtime_error("Channel sample log already exists: "+path);
            }
            reconcile(path,options,state,aliased);
        } else if (aliased) {
            // Publish a private entry before appending to an empty linked path.
            publish_channel_file(path,[](std::ostream&) {});
        }
        output_.open(path,std::ios::out|std::ios::app|std::ios::binary);
        if (!output_) {
            throw std::runtime_error("Cannot open channel sample log "+path);
        }
        output_.exceptions(std::ios::failbit|std::ios::badbit);
        output_ << std::setprecision(std::numeric_limits<Real>::max_digits10);
    }

    void record(const Statistics& s, const Options& o, CheckpointState state,
                int window_start)
    {
        if (output_.is_open()) {
            write_statistics(output_,s,o,state.run_id,state.sample_index == 0 ? "anchor" : "sample",
                             state.step,state.sample_index,window_start);
            output_ << '\n';
            output_.flush();
        }
    }

private:
    static void reconcile(const std::string& path, const Options& o, CheckpointState state,
                          bool aliased)
    {
        std::ifstream previous(path,std::ios::binary);
        if (!previous) {
            throw std::runtime_error("Cannot read channel sample log "+path);
        }
        const std::string prefix = "{\"schema_version\":1,\"run_id\":\""
            +std::to_string(state.run_id)+"\",\"step\":";
        const auto length_on_disk = std::filesystem::file_size(path);
        std::uintmax_t committed_length = 0;
        int previous_step = -1;
        std::string row;
        while (std::getline(previous,row)) {
            const std::string_view text(row);
            // An interrupted record can end outside its newline delimiter.
            if (previous.eof()) {
                if (text.substr(0,prefix.size()) != prefix
                    && std::string_view(prefix).substr(0,text.size()) != text) {
                    throw std::runtime_error("Channel sample log has a different run ID or format");
                }
                break;
            }
            if (text.substr(0,prefix.size()) != prefix || row.back() != '}') {
                throw std::runtime_error("Channel sample log has a different run ID or format");
            }
            int step = -1;
            const auto separator = text.find(',',prefix.size());
            if (separator == std::string_view::npos) {
                throw std::runtime_error("Channel sample log has no step delimiter");
            }
            const char* delimiter = row.data()+separator;
            const auto parsed = std::from_chars(row.data()+prefix.size(),delimiter,step);
            if (parsed.ec != std::errc{} || parsed.ptr != delimiter || step < o.spinup
                || (step-o.spinup)%o.sample_interval != 0
                || (previous_step >= 0 && step-previous_step != o.sample_interval)) {
                throw std::runtime_error("Channel sample log has invalid step ordering");
            }
            if (step > state.sample_step) {
                break;
            }
            committed_length += row.size()+1;
            previous_step = step;
        }
        if (previous.bad()) {
            throw std::runtime_error("Error reading channel sample log "+path);
        }
        if (previous_step >= 0 && previous_step != state.sample_step) {
            throw std::runtime_error("Channel sample log ends before the checkpoint window; "
                                     "use a new samples path for this segment");
        }
        if (committed_length != length_on_disk) {
            const std::string backup = path+".before-restart."+std::to_string(new_channel_id());
            std::filesystem::copy_file(path,backup);
            amrex::Print() << "Preserved pre-restart sample log in " << backup << '\n';
        }
        if (aliased || committed_length != length_on_disk) {
            previous.clear();
            previous.seekg(0);
            publish_channel_file(path,[&](std::ostream& out) {
                char block[8192];
                for (std::uintmax_t left = committed_length; left > 0;) {
                    const auto count = std::min<std::uintmax_t>(left,sizeof(block));
                    previous.read(block,static_cast<std::streamsize>(count));
                    if (!previous) {
                        throw std::runtime_error("Sample log changed while restoring the checkpoint");
                    }
                    out.write(block,static_cast<std::streamsize>(count));
                    left -= count;
                }
            });
        }
    }

    std::ofstream output_;
};

struct GuardSummary {
    int checks = 0;
    Real max_cfl = 0.0;
    Real max_diffusive_cfl = 0.0;
    Real max_abs_divergence = 0.0;
    Real max_abs_wall_normal_velocity = 0.0;
    Real max_abs_wall_tangential_velocity = 0.0;

    void check(const Statistics& s, const Options& o, int step)
    {
        if (!s.finite || s.cfl > o.cfl_limit || s.diffusive_cfl > o.diffusion_limit
            || s.max_abs_divergence > o.divergence_limit || s.max_abs_wall_normal_velocity != 0.0
            || s.max_abs_wall_tangential_velocity != 0.0) {
            std::ostringstream message;
            message << "Channel guard failed at step " << step << " (finite=" << s.finite
                    << ", CFL=" << s.cfl << ", diffusion=" << s.diffusive_cfl
                    << ", divergence=" << s.max_abs_divergence
                    << ", wall normal velocity=" << s.max_abs_wall_normal_velocity
                    << ", wall tangential velocity=" << s.max_abs_wall_tangential_velocity << ')';
            throw std::runtime_error(message.str());
        }
        ++checks;
        max_cfl = std::max(max_cfl,s.cfl);
        max_diffusive_cfl = std::max(max_diffusive_cfl,s.diffusive_cfl);
        max_abs_divergence = std::max(max_abs_divergence,s.max_abs_divergence);
        max_abs_wall_normal_velocity = std::max(max_abs_wall_normal_velocity,
                                                 s.max_abs_wall_normal_velocity);
        max_abs_wall_tangential_velocity = std::max(max_abs_wall_tangential_velocity,
                                                     s.max_abs_wall_tangential_velocity);
    }
};

void reset_budget(amrex::FArrayBox* budget, const Mesh& mesh, const ChannelSlab* slab)
{
    if (budget != nullptr) {
        auto planes = mesh.y_planes;
        if (slab != nullptr) {
            planes.setSmall(y,slab->begin());
            planes.setBig(y,slab->end()-(slab->lower() ? 1 : 0));
        }
        const auto data = budget->array();
        amrex::ParallelFor(planes,3,[=] AMREX_GPU_DEVICE(int i, int j, int k, int m) noexcept {
            data(i,j,k,m) = 0.0;
        });
    }
}


struct LaminarCheck {
    Real discrete_velocity_error = 0.0;
    Real continuum_velocity_error = 0.0;
    Real shear_error = 0.0;
};

LaminarCheck check_laminar(const Statistics& s, const Mesh& mesh)
{
    LaminarCheck result;
    std::vector<Real> profile;
    initialize_laminar_profile(profile,mesh);
    for (std::size_t j = 0; j < profile.size(); ++j) {
        const Real center = mesh.yc[j];
        const Real continuum = 0.5*center*(height-center)/mesh.nu;
        result.discrete_velocity_error = std::max(result.discrete_velocity_error,
                                                   std::abs(s.center[0][j]-profile[j]));
        result.continuum_velocity_error = std::max(result.continuum_velocity_error,
                                                    std::abs(s.center[0][j]-continuum));
    }
    for (std::size_t j = 0; j < mesh.yf.size(); ++j) {
        result.shear_error = std::max(result.shear_error,
                                      std::abs(s.face[1][j]-(1.0-mesh.yf[j])));
    }
    const Real scale = std::max(1.0,*std::max_element(profile.begin(),profile.end()));
    if (result.discrete_velocity_error > 1.e-10*scale || result.shear_error > 1.e-10
        || s.fluctuation_kinetic_energy > 1.e-12*scale*scale) {
        throw std::runtime_error("Channel laminar discrete equilibrium check failed");
    }
    return result;
}

void write_report(const Options& o, const Mesh& mesh, CheckpointState state,
                  const Statistics& initial, const Statistics& final, int start_step,
                  int window_start, GuardSummary summary, Real elapsed)
{
    const LaminarCheck laminar = o.laminar ? check_laminar(final,mesh) : LaminarCheck{};
    publish_channel_file(o.report,[&](std::ostream& out) {
        const int advanced = state.step-start_step;
        out << std::setprecision(std::numeric_limits<Real>::max_digits10);
        out << "{\n\"schema_version\":1,\"run_id\":\"" << state.run_id
            << "\",\"backend\":\"" << backend << "\",\"nx\":" << o.nx << ",\"ny\":" << o.ny
            << ",\"nz\":" << o.nz << ",\"lx\":" << o.lx << ",\"lz\":" << o.lz
            << ",\"stretch\":" << o.stretch << ",\"retau\":" << o.retau
            << ",\"nu\":" << mesh.nu << ",\"cs\":" << o.cs << ",\"dt\":" << o.dt
            << ",\"seed\":" << o.seed << ",\"perturbation\":" << o.perturbation
            << ",\"laminar\":" << (o.laminar ? "true" : "false")
            << ",\"integrate_budget\":" << (o.integrate_budget ? "true" : "false")
            << ",\"spinup\":" << o.spinup << ",\"sample_interval\":" << o.sample_interval
            << ",\"guard_interval\":" << o.guard_interval
            << ",\"start_step\":" << start_step << ",\"step\":" << state.step
            << ",\"sample_index\":" << state.sample_index << ",\"sample_step\":" << state.sample_step
            << ",\"time\":" << state.step*o.dt
            << ",\"half_height\":1,\"density\":1,\"acceleration\":" << acceleration
            << ",\"volume\":" << height*o.lx*o.lz
            << ",\"cfl_limit\":" << o.cfl_limit << ",\"diffusion_limit\":" << o.diffusion_limit
            << ",\"divergence_limit\":" << o.divergence_limit
            << ",\"guard_passed\":true,\"guard_checks\":" << summary.checks
            << ",\"max_cfl\":" << summary.max_cfl
            << ",\"max_diffusive_cfl\":" << summary.max_diffusive_cfl
            << ",\"max_abs_divergence\":" << summary.max_abs_divergence
            << ",\"max_abs_wall_normal_velocity\":" << summary.max_abs_wall_normal_velocity
            << ",\"max_abs_wall_tangential_velocity\":" << summary.max_abs_wall_tangential_velocity
            << ",\"advance_seconds\":" << elapsed
            << ",\"milliseconds_per_step\":" << (advanced > 0 ? 1000.0*elapsed/advanced : 0.0);
        if (o.laminar) {
            out << ",\"laminar_max_discrete_velocity_error\":" << laminar.discrete_velocity_error
                << ",\"laminar_max_continuum_velocity_error\":" << laminar.continuum_velocity_error
                << ",\"laminar_max_shear_error\":" << laminar.shear_error;
        }
        out << ",\n\"y_face\":";
        write_array(out,mesh.yf);
        out << ",\n\"y_center\":";
        write_array(out,mesh.yc);
        out << ",\n\"dy\":";
        write_array(out,mesh.dy);
        out << ",\n\"initial\":";
        const int initial_sample_index = o.sample_interval > 0 && start_step >= o.spinup
            ? (start_step-o.spinup)/o.sample_interval : -1;
        const int initial_window = initial_sample_index >= 0
            ? o.spinup+initial_sample_index*o.sample_interval : start_step;
        write_statistics(out,initial,o,state.run_id,"initial",start_step,initial_sample_index,
                         initial_window);
        out << ",\n\"final\":";
        write_statistics(out,final,o,state.run_id,"final",state.step,state.sample_index,
                         window_start);
        out << "\n}\n";
    });
}

void print_progress(const Options& o, CheckpointState state, const Statistics& stats)
{
    amrex::Print() << "Channel step " << state.step << " time " << state.step*o.dt
                   << " Ub " << stats.bulk_velocity << " k_fluc " << stats.fluctuation_kinetic_energy
                   << " tau [" << stats.face[1].front() << ',' << stats.face[1].back()
                   << "] CFL " << stats.cfl << " diffusion " << stats.diffusive_cfl
                   << " max_div " << stats.max_abs_divergence << '\n';
}

void run_channel()
{
    const int gpus = read_gpu_count();
    const bool writer = amrex::ParallelDescriptor::IOProcessor();
#ifdef AMREX_USE_CUDA
    if (!amrex::Gpu::inLaunchRegion()) {
        throw std::runtime_error("The CUDA plane channel driver requires device execution");
    }
#endif
    const Options o = read_options();
    validate_options(o);
#if defined(AMREX_USE_CUDA) && defined(AMREX_USE_MPI)
    if (gpus == 2) {
        check_gpu_bindings(o.ny);
    }
#endif
    const Mesh mesh(o);
    std::unique_ptr<ChannelSlab> slab;
    if (gpus == 2) {
        slab = std::make_unique<ChannelSlab>(mesh);
    }
    amrex::FArrayBox velocity(mesh.velocity_box,3,amrex::The_Device_Arena());
    amrex::FArrayBox residual(mesh.cells,3,amrex::The_Device_Arena());
    amrex::FArrayBox eddy(mesh.sgs_box,1,amrex::The_Device_Arena());
    std::unique_ptr<amrex::FArrayBox> budget;
    if (o.integrate_budget) {
        budget = std::make_unique<amrex::FArrayBox>(mesh.y_planes,3,amrex::The_Device_Arena());
    }

    CheckpointState state;
    if (!o.restart.empty()) {
        state = read_checkpoint(o.restart,o,velocity,budget.get());
        if (state.step > o.steps) {
            throw std::runtime_error("The absolute steps target precedes the channel checkpoint");
        }
    } else {
        if (writer) {
            state.run_id = new_channel_id();
        }
        reset_budget(budget.get(),mesh,slab.get());
        initialize_velocity(velocity,mesh,o);
    }
#ifdef AMREX_USE_MPI
    if (slab != nullptr) {
        const std::array<std::uint64_t,4> local = {state.run_id,std::uint64_t(state.step),
            std::uint64_t(state.sample_step),std::uint64_t(state.sample_index)};
        auto primary = local;
        BL_MPI_REQUIRE(MPI_Bcast(primary.data(),primary.size(),MPI_UINT64_T,
                                  amrex::ParallelDescriptor::IOProcessorNumber(),
                                  amrex::ParallelDescriptor::Communicator()));
        if (!o.restart.empty() && local != primary) {
            throw std::runtime_error("Channel ranks read different checkpoint states");
        }
        state.run_id = primary[0];
    }
#endif

    ChannelProjection pressure(mesh,slab.get());
    if (o.restart.empty()) {
        pressure.project(velocity,mesh);
    }
    const int start_step = state.step;
    std::optional<SampleLog> log;
    if (writer) {
        log.emplace(o,state);
    }
    ChannelDiagnostics diagnostics(mesh);
    GuardSummary guards;
    Statistics statistics;
    int window_start = state.step;
    auto observe = [&](bool sample_due) {
        window_start = state.sample_step >= 0 ? state.sample_step : state.step;
        if (slab != nullptr) {
            compute_slab_eddy(eddy,velocity,mesh,*slab);
        } else {
            compute_eddy_viscosity(eddy,velocity,mesh);
        }
        statistics = diagnostics.measure(velocity,eddy,budget.get(),state.step-window_start,
                                         mesh,o.dt,slab.get());
        guards.check(statistics,o,state.step);
        if (sample_due) {
            state.sample_step = state.step;
            state.sample_index = (state.step-o.spinup)/o.sample_interval;
            if (writer) {
                log->record(statistics,o,state,window_start);
            }
            reset_budget(budget.get(),mesh,slab.get());
        }
    };
    const auto save = [&]() {
        if (slab != nullptr) {
            slab->gather(velocity,budget.get(),mesh);
        }
        if (writer) {
            write_checkpoint(o.checkpoint,o,state,velocity,budget.get());
        }
    };

    const bool anchor = o.restart.empty() && state.step == o.spinup && o.sample_interval > 0;
    observe(anchor);
    const Statistics initial = statistics;
    if (writer) {
        print_progress(o,state,statistics);
    }

    std::optional<amrex::FArrayBox> next_velocity;
    if (slab != nullptr && state.step < o.steps) {
        next_velocity.emplace(mesh.velocity_box,3,amrex::The_Device_Arena());
    }
    const auto start = std::chrono::steady_clock::now();
    while (state.step < o.steps) {
        ++state.step;
        auto* active_budget = state.step > o.spinup ? budget.get() : nullptr;
        if (slab != nullptr) {
            advance_channel_slab_step(velocity,*next_velocity,residual,eddy,active_budget,
                                      pressure,mesh,o.dt,*slab);
        } else {
            advance_channel_step(velocity,residual,eddy,active_budget,pressure,mesh,o.dt);
        }

        const bool sample_due = o.sample_interval > 0 && state.step >= o.spinup
            && (state.step-o.spinup)%o.sample_interval == 0;
        const bool print_due = o.print_interval > 0 && state.step%o.print_interval == 0;
        const bool checkpoint_due = o.checkpoint_interval > 0 && state.step < o.steps
            && state.step%o.checkpoint_interval == 0;
        if (sample_due || print_due || checkpoint_due || state.step == o.steps
            || state.step%o.guard_interval == 0) {
            observe(sample_due);
        }
        if (writer && (print_due || state.step == o.steps)) {
            print_progress(o,state,statistics);
        }
        if (checkpoint_due) {
            save();
        }
    }
    amrex::Gpu::streamSynchronize();
    Real elapsed = std::chrono::duration<Real>(std::chrono::steady_clock::now()-start).count();
    if (slab != nullptr) {
        amrex::ParallelDescriptor::ReduceRealMax(elapsed);
    }
    if (writer && o.laminar) {
        check_laminar(statistics,mesh);
    }
    if (!o.checkpoint.empty()) {
        save();
    }
    if (writer) {
        write_report(o,mesh,state,initial,statistics,start_step,window_start,guards,elapsed);
        amrex::Print() << "Channel advanced " << state.step-start_step << " steps in " << elapsed
                       << " s. Report " << o.report << '\n';
    }
    if (slab != nullptr) {
        amrex::ParallelDescriptor::Barrier();
    }
}

} // namespace
} // namespace avwis::channel

int main(int argc, char* argv[])
{
    for (int i = 1; i < argc; ++i) {
        const std::string_view argument(argv[i]);
        if (argument == "-h" || argument == "--help") {
            std::cout << avwis::channel::usage;
            return 0;
        }
    }

    amrex::Initialize(argc,argv);
    int code = 0;
    try {
        avwis::channel::run_channel();
    } catch (const std::exception& error) {
        if (amrex::ParallelDescriptor::NProcs() > 1) {
            // A peer may already be waiting for an exchange or final output.
            std::cerr << "Channel rank " << amrex::ParallelDescriptor::MyProc()
                      << ": " << error.what() << std::endl;
            amrex::ParallelDescriptor::Abort(1,false);
        }
        amrex::Print() << error.what() << '\n';
        code = 1;
    }
    amrex::Finalize();
    return code;
}
