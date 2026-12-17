#include "VWiSTurbulentChannelCheckpoint.H"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <system_error>

#ifdef __linux__
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace vwis_channel {
namespace {
namespace fs = std::filesystem;
constexpr char version_v1[] = "avwis-vwis-turbulent-channel-checkpoint-v1";
constexpr char version_v2[] = "avwis-vwis-turbulent-channel-checkpoint-v2";

std::ifstream open_metadata(fs::path const& path)
{
    // These fixed-format records contain scalar metadata, independent of
    // the mesh extent. Do not read unbounded strings from a damaged record.
    constexpr std::uintmax_t max_metadata_bytes = 4096;
    if (!fs::is_regular_file(path) || fs::file_size(path) > max_metadata_bytes) {
        throw std::runtime_error("invalid native channel checkpoint metadata file: " + path.string());
    }
    return std::ifstream(path);
}

std::string contract_text(NativeContract const& contract)
{
    auto const& grid = contract.mac.grid;
    auto const& origin = contract.mac;
    bool const damped = contract.wall_damping == WallDamping::VanDriest;
    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<amrex::Real>::max_digits10)
        << (damped ? version_v2 : version_v1) << ' ' << contract.run_id << ' '
        << grid.nx << ' ' << grid.ny << ' ' << grid.nz << ' '
        << grid.lx << ' ' << grid.lz << ' ' << grid.stretch << ' '
        << grid.retau << ' ' << grid.cs << ' ' << grid.dt << ' '
        << origin.state.run_id << ' ' << origin.state.step << ' '
        << origin.max_divergence << ' ' << origin.bulk_velocity << ' ' << origin.kinetic_energy << ' '
        << origin.plane_error << ' ' << origin.shear_error << ' '
        << contract.dt << ' ' << contract.time_scheme << ' ' << contract.les_model << ' '
        << contract.les_filter << ' ' << contract.les_average << ' '
        << contract.cs2 << ' ' << contract.max_cs2 << ' ' << contract.epsilon;
    if (damped) out << " van_driest " << van_driest_a_plus;
    return out.str();
}

void publish_directory(fs::path const& staging, fs::path const& target)
{
#ifdef __linux__
    if (::syscall(SYS_renameat2, AT_FDCWD, staging.c_str(), AT_FDCWD, target.c_str(),
                  RENAME_NOREPLACE) != 0) {
        throw std::system_error(errno, std::generic_category(), "cannot publish native channel checkpoint");
    }
#else
    if (fs::exists(target)) throw std::runtime_error("native channel checkpoint already exists");
    fs::rename(staging, target);
#endif
}
} // namespace

NativeContract read_native_contract(std::string const& directory)
{
    auto input = open_metadata(fs::path(directory) / "Channel");
    NativeContract contract;
    auto& origin = contract.mac;
    auto& grid = origin.grid;
    std::string schema;
    if (!(input >> schema >> contract.run_id >> grid.nx >> grid.ny >> grid.nz
                >> grid.lx >> grid.lz >> grid.stretch >> grid.retau >> grid.cs >> grid.dt
                >> origin.state.run_id >> origin.state.step
                >> origin.max_divergence >> origin.bulk_velocity >> origin.kinetic_energy
                >> origin.plane_error >> origin.shear_error
                >> contract.dt >> contract.time_scheme >> contract.les_model
                >> contract.les_filter >> contract.les_average
                >> contract.cs2 >> contract.max_cs2 >> contract.epsilon) ||
        (schema != version_v1 && schema != version_v2) ||
        contract.run_id == 0 || origin.state.run_id == 0 || origin.state.step < 0) {
        throw std::runtime_error("invalid native turbulent-channel checkpoint contract");
    }
    if (schema == version_v2) {
        std::string damping;
        int a_plus = 0;
        if (!(input >> damping >> a_plus) || damping != "van_driest" || a_plus != van_driest_a_plus) {
            throw std::runtime_error("invalid native channel checkpoint wall damping controls");
        }
        contract.wall_damping = WallDamping::VanDriest;
    }
    input >> std::ws;
    if (!input.eof()) throw std::runtime_error("unexpected native turbulent-channel checkpoint metadata");
    for (auto const value : {origin.max_divergence, origin.kinetic_energy,
                             origin.plane_error, origin.shear_error}) {
        if (!std::isfinite(value) || value < 0) {
            throw std::runtime_error("invalid native channel checkpoint source diagnostics");
        }
    }
    if (!std::isfinite(origin.bulk_velocity)) {
        throw std::runtime_error("invalid native channel checkpoint source diagnostics");
    }
    return contract;
}

void check_native_checkpoint_before_allocation(std::string const& directory,
    NativeContract const& contract, GeneralTimeMethod method, int stop_after)
{
    auto const state = fs::path(directory) / "State";
    auto header = open_metadata(state / "Header");
    std::string version_line, method_line, ignored;
    std::getline(header, version_line);
    std::getline(header, method_line);
    // GeneralCheckpoint v4 places LES, treatments, metric and precision
    // metadata before the quoted mapping and bound channel contract.
    for (int line = 0; line < 4; ++line) std::getline(header, ignored);
    std::string mapping, stored_contract, stored_method;
    std::istringstream scheme_stream(method_line);
    scheme_stream >> stored_method;
    int nx = 0, ny = 0, nz = 0, px = 0, py = 0, pz = 0;
    auto const& grid = contract.mac.grid;
    if (version_line != "avwis-general-checkpoint-v4" || stored_method != time_method_name(method) ||
        !(header >> std::quoted(mapping) >> std::quoted(stored_contract) >> nx >> px >> ny >> py >> nz >> pz) ||
        stored_contract != contract_text(contract) ||
        nx != grid.nx || ny != grid.ny || nz != grid.nz || px != 1 || py != 0 || pz != 1) {
        throw std::runtime_error("native channel checkpoint contract mismatch between Channel and State/Header");
    }

    std::getline(header, ignored); // Remainder of the grid line.
    std::getline(header, ignored); // Velocity boundary identity.
    amrex::Real dt = 0, viscosity = 0, sample_time = 0, time = 0, pressure_time = 0;
    int step = 0;
    if (!(header >> dt >> viscosity >> sample_time >> step >> time >> pressure_time) ||
        dt != contract.dt || viscosity != amrex::Real(1)/grid.retau || sample_time != -1 ||
        step < 1 || !std::isfinite(step*dt)) {
        throw std::runtime_error("invalid physical controls or accepted time in native channel State/Header");
    }
    if (step > stop_after) throw std::runtime_error("restart step is beyond the requested stop");
    auto const slop = std::min(dt/8, 8*std::numeric_limits<amrex::Real>::epsilon()*step*(step*dt));
    if (!(std::abs(time-step*dt) <= slop &&
          std::abs(pressure_time-accepted_pressure_time(method, step, dt)) <= slop)) {
        throw std::runtime_error("inconsistent accepted pressure time in native channel State/Header");
    }

    // Even AMReX's smallest supported VisMF encoding needs a byte per
    // scalar pressure cell. Check the payload extent before defining fields.
    // The full reader still validates checksums, file shapes and history.
    auto missing = std::uintmax_t(nx)*ny*nz;
    for (auto const& entry : fs::directory_iterator(state)) {
        if (entry.path().filename().string().rfind("P_D_", 0) != 0) continue;
        if (entry.is_symlink() || !entry.is_regular_file()) {
            throw std::runtime_error("invalid native channel pressure payload entry");
        }
        missing -= std::min(missing, entry.file_size());
    }
    if (missing != 0) throw std::runtime_error("native channel pressure payload is too short for its grid");
}

GeneralCheckpointIdentity native_identity(NativeContract const& contract,
    std::string const& mapping, GeneralTimeMethod method, GeneralAdvanceOptions const& options)
{
    auto const& grid = contract.mac.grid;
    return {mapping, contract_text(contract), {grid.nx, grid.ny, grid.nz}, {1,0,1},
        {"periodic","periodic","stationary-no-slip/derived-neumann",
         "stationary-no-slip/derived-neumann","periodic","periodic"},
        options.dt, options.viscosity, -1, false, false, method, true, false, false, false, false, options.les};
}

void write_native_checkpoint(std::string const& directory, NativeContract const& contract,
    GeneralCheckpointIdentity const& identity, GeneralAdvanceState const& state,
    VWiSIncrementalHistory const& history)
{
    if (fs::exists(directory)) throw std::runtime_error("native channel checkpoint already exists");
    std::string name = directory + ".staging-XXXXXX";
    if (::mkdtemp(name.data()) == nullptr) {
        throw std::system_error(errno, std::generic_category(), "cannot create native channel checkpoint staging");
    }
    fs::path const staging(name);
    try {
        // The nested GeneralCheckpoint validates and preserves face flux and
        // BDF2 history. Its identity binds the surrounding channel metadata.
        write_general_checkpoint((staging / "State").string(), identity, state, {}, amrex::MultiFab{}, &history);
        std::ofstream output;
        output.exceptions(std::ios::failbit | std::ios::badbit);
        output.open(staging / "Channel");
        output << contract_text(contract) << '\n';
        output.close();
        publish_directory(staging, fs::path(directory));
    } catch (...) {
        std::error_code ignored;
        fs::remove_all(staging, ignored);
        throw;
    }
}
} // namespace vwis_channel
