#include "AVWiSGeneralCheckpoint.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_VisMF.H>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace {
namespace fs = std::filesystem;
using amrex::MultiFab;
using amrex::Real;
using amrex::ParallelDescriptor::IOProcessor;
using amrex::ParallelDescriptor::IOProcessorNumber;
constexpr char magic[] = "avwis-general-checkpoint-v1";
constexpr char scheme[] = "general-crank-nicolson-full-midpoint-v1";
constexpr char compatible_scheme[] = "compatible-cell-implicit-midpoint-v1";
constexpr amrex::Array<char const*, 6> names{"Fx", "Fy", "Fz", "Ucat", "P", "P_sample"};
constexpr amrex::Array<int, 6> components{1, 1, 1, 3, 1, 1};

void require(bool okay, std::string const& reason)
{
    if (!okay) throw std::runtime_error("general checkpoint: " + reason);
}

void broadcast(std::string& text)
{
    int size = static_cast<int>(text.size());
    amrex::ParallelDescriptor::Bcast(&size, 1, IOProcessorNumber());
    text.resize(size);
    if (size) amrex::ParallelDescriptor::Bcast(text.data(), size, IOProcessorNumber());
}

template<class Operation>
std::string on_io_rank(Operation const& operation)
{
    std::string value, error;
    if (IOProcessor()) {
        try {
            value = operation();
        } catch (std::exception const& failure) {
            error = failure.what();
        }
    }
    broadcast(error);
    if (!error.empty()) throw std::runtime_error(error);
    broadcast(value);
    return value;
}

std::string read_text(fs::path const& path)
{
    std::ifstream file(path, std::ios::binary);
    require(bool(file), "missing " + path.filename().string());
    std::ostringstream result;
    result << file.rdbuf();
    require(file.good() && result.good(), "cannot read " + path.filename().string());
    return result.str();
}

void write_text(fs::path const& path, std::string const& text)
{
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file << text;
    file.close();
    require(bool(file), "cannot write " + path.filename().string());
}

// The manifest detects accidental damage before VisMF parses a header or
// reads any binary payload. The checksum is not an authentication primitive.
std::string manifest(fs::path const& root)
{
    std::vector<std::string> files;
    for (auto const& entry : fs::directory_iterator(root)) {
        require(entry.is_regular_file() && !entry.is_symlink(), "unexpected checkpoint entry");
        auto const name = entry.path().filename().string();
        if (name != "Manifest") files.push_back(name);
    }
    std::sort(files.begin(), files.end());
    std::ostringstream result;
    for (auto const& name : files) {
        std::ifstream file(root / name, std::ios::binary);
        require(bool(file), "cannot checksum " + name);
        std::uint64_t checksum = UINT64_C(14695981039346656037), size = 0;
        char bytes[65536];
        while (file) {
            file.read(bytes, sizeof(bytes));
            auto const count = file.gcount();
            size += count;
            for (std::streamsize i = 0; i < count; ++i) {
                checksum ^= static_cast<unsigned char>(bytes[i]);
                checksum *= UINT64_C(1099511628211);
            }
        }
        require(file.eof() && !file.bad(), "cannot checksum " + name);
        result << std::quoted(name) << ' ' << size << ' ' << std::hex << checksum << std::dec << '\n';
    }
    return result.str();
}

void publish(fs::path const& staged, fs::path const& path)
{
    // The staging directory is a sibling so publishing requires one atomic
    // namespace operation, independent of the MPI write distribution.
#ifdef __linux__
    if (syscall(SYS_renameat2, AT_FDCWD, staged.c_str(), AT_FDCWD, path.c_str(), RENAME_NOREPLACE))
        throw std::system_error(errno, std::generic_category(), "cannot publish general checkpoint");
#else
    require(!fs::exists(path), "destination already exists");
    fs::rename(staged, path);
#endif
}

std::string contract(GeneralCheckpointIdentity const& id)
{
    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<Real>::max_digits10)
        << magic << '\n' << (id.local_conservation ? compatible_scheme : scheme);
    if (id.energy_constraint) out << "+midpoint-energy-v1";
    out << '\n' << MetricData::discretization_version << '\n'
        << std::quoted(amrex::Version()) << ' ' << AMREX_SPACEDIM << ' ' << sizeof(Real)
        << ' ' << std::numeric_limits<Real>::digits << '\n'
        << std::quoted(id.mapping) << ' ' << std::quoted(id.grid_fingerprint) << '\n';
    for (int d = 0; d < 3; ++d) out << id.cells[d] << ' ' << id.periodic[d] << ' ';
    out << '\n';
    for (auto const& side : id.boundaries) out << std::quoted(side) << ' ';
    out << '\n' << id.dt << ' ' << id.viscosity << ' ' << id.requested_pressure_sample << '\n';
    return out.str();
}

void check_timestamps(GeneralCheckpointIdentity const& identity, int step, Real time,
                      Real pressure_time, GeneralPressureSample const& sample)
{
    require(step > 0 && std::isfinite(time) && std::isfinite(pressure_time) && time > 0,
            "invalid accepted time or step");
    auto const slop = std::min(identity.dt / 8, 8 * std::numeric_limits<Real>::epsilon() *
                               step * (step * identity.dt));
    require(std::abs(time - step * identity.dt) <= slop &&
            std::abs(pressure_time - (time - identity.dt / 2)) <= slop,
            "inconsistent accepted pressure midpoint");
    if (sample.ready) {
        auto const target = identity.requested_pressure_sample < 0 ?
                            pressure_time : identity.requested_pressure_sample;
        require(std::isfinite(sample.lower_time) && std::isfinite(sample.upper_time) &&
                sample.lower_time >= identity.dt / 2 - slop &&
                sample.lower_time <= target + slop && target <= sample.upper_time + slop &&
                sample.upper_time <= pressure_time + slop &&
                sample.upper_time - sample.lower_time <= identity.dt + slop,
                "invalid pressure sample bracket");
    } else {
        require(sample.lower_time == -1 && sample.upper_time == -1,
                "unexpected bracket for a pending pressure sample");
        require(identity.requested_pressure_sample < 0 ||
                identity.requested_pressure_sample > pressure_time - slop,
                "missed pressure sample before checkpoint");
    }
}
}

void write_general_checkpoint(
    std::string const& path, GeneralCheckpointIdentity const& id,
    GeneralAdvanceState const& state, GeneralPressureSample const& sample,
    MultiFab const& sampled_pressure)
{
    check_timestamps(id, state.step, state.time, state.pressure_time, sample);
    amrex::Array<MultiFab const*, 6> const fields{
        state.flux[0], state.flux[1], state.flux[2], &state.velocity, &state.pressure, &sampled_pressure};
    for (std::size_t i = 0; i < fields.size(); ++i)
        require(fields[i]->is_finite(0, components[i], 0), std::string("nonfinite ") + names[i]);
    auto const staging = fs::path(on_io_rank([&] {
        require(!fs::exists(path), "destination already exists: " + path);
        auto pattern = path + ".staging-XXXXXX";
        require(::mkdtemp(pattern.data()) != nullptr, "cannot create sibling staging directory");
        return pattern;
    }));
    try {
        for (std::size_t i = 0; i < fields.size(); ++i) {
            auto const& field = *fields[i];
            MultiFab valid(field.boxArray(), field.DistributionMap(), components[i], 0);
            MultiFab::Copy(valid, field, 0, 0, components[i], 0);
            amrex::Gpu::streamSynchronize();
            amrex::VisMF::Write(valid, (staging / names[i]).string());
        }
        amrex::ParallelDescriptor::Barrier();
        on_io_rank([&] {
            std::ostringstream header;
            header << contract(id) << std::setprecision(std::numeric_limits<Real>::max_digits10)
                   << state.step << ' ' << state.time << ' ' << state.pressure_time << '\n'
                   << sample.ready << ' ' << sample.lower_time << ' ' << sample.upper_time << '\n';
            write_text(staging / "Header", header.str());
            write_text(staging / "Manifest", manifest(staging));
            publish(staging, path);
            return std::string{};
        });
    } catch (...) {
        if (IOProcessor()) {
            std::error_code ignored;
            fs::remove_all(staging, ignored);
        }
        throw;
    }
}

GeneralPressureSample read_general_checkpoint(
    std::string const& path, GeneralCheckpointIdentity const& id,
    amrex::Geometry const& geometry, GeneralAdvanceState& state, MultiFab& sampled_pressure)
{
    fs::path const root(path);
    auto const header = on_io_rank([&] {
        require(read_text(root / "Manifest") == manifest(root), "integrity mismatch");
        return read_text(root / "Header");
    });
    auto const prefix = contract(id);
    require(header.compare(0, prefix.size(), prefix) == 0,
            "geometry, boundary, precision, or advance contract mismatch");
    std::istringstream data(header.substr(prefix.size()));
    int step = 0;
    Real time = 0, pressure_time = 0;
    GeneralPressureSample sample;
    require(bool(data >> step >> time >> pressure_time >> sample.ready >>
                 sample.lower_time >> sample.upper_time), "malformed accepted metadata");
    data >> std::ws;
    require(data.eof(), "unexpected accepted metadata");
    check_timestamps(id, step, time, pressure_time, sample);

    amrex::Array<MultiFab*, 6> const fields{
        state.flux[0], state.flux[1], state.flux[2], &state.velocity, &state.pressure, &sampled_pressure};
    amrex::VisMF const pressure_header((root / "P").string());
    auto const boxes = pressure_header.boxArray();
    auto const domain = geometry.Domain();
    require(boxes.ixType() == domain.ixType() && boxes.isDisjoint() &&
            boxes.numPts() == domain.numPts() && domain.contains(boxes.minimalBox()),
            "saved cell boxes do not cover the accepted domain");
    for (std::size_t i = 0; i < fields.size(); ++i) {
        amrex::VisMF const disk((root / names[i]).string());
        require(disk.boxArray() == amrex::convert(boxes, fields[i]->ixType()) &&
                disk.nComp() == components[i] && disk.nGrowVect() == amrex::IntVect(0),
                std::string("invalid payload shape for ") + names[i]);
    }
    // Complete all validation in detached storage before publishing any field.
    amrex::Array<MultiFab, 6> restored;
    for (std::size_t i = 0; i < fields.size(); ++i) {
        MultiFab disk;
        amrex::VisMF::Read(disk, (root / names[i]).string());
        auto const& field = *fields[i];
        restored[i].define(field.boxArray(), field.DistributionMap(), components[i], 0);
        restored[i].ParallelCopy(disk);
        require(restored[i].is_finite(0, components[i], 0), std::string("nonfinite ") + names[i]);
    }
    for (std::size_t i = 0; i < fields.size(); ++i)
        MultiFab::Copy(*fields[i], restored[i], 0, 0, components[i], 0);
    amrex::Gpu::streamSynchronize();
    state.step = step;
    state.time = time;
    state.pressure_time = pressure_time;
    return sample;
}
