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
constexpr char magic_v1[] = "avwis-general-checkpoint-v1";
constexpr char magic_v2[] = "avwis-general-checkpoint-v2";
constexpr char magic_v3[] = "avwis-general-checkpoint-v3";
constexpr char magic_v4[] = "avwis-general-checkpoint-v4";
constexpr char scheme[] = "general-crank-nicolson-full-midpoint-v1";
constexpr char compatible_scheme[] = "compatible-cell-implicit-midpoint-v1";
constexpr char const* flux_names[]{"Fx", "Fy", "Fz"};
constexpr char const* previous_flux_names[]{"Fx_previous", "Fy_previous", "Fz_previous"};

bool native(GeneralCheckpointIdentity const& id)
{
    return id.time_method != GeneralTimeMethod::CoupledCN;
}

bool use_v1(GeneralCheckpointIdentity const& id)
{
    return id.les.model == LESModel::None && !native(id) && !id.vwis_stencil &&
           id.stores_pressure_sample;
}

template<class Field>
struct SavedField {
    char const* name;
    Field* field;
    Field const* layout;
    int components;
};

template<class Field, class History>
std::vector<SavedField<Field>> fields_for(GeneralCheckpointIdentity const& id,
    GeneralAdvanceState const& state, Field& sampled_pressure, History* history)
{
    std::vector<SavedField<Field>> fields;
    for (int d = 0; d < 3; ++d)
        fields.push_back({flux_names[d], state.flux[d], state.flux[d], 1});
    fields.push_back({"Ucat", &state.velocity, &state.velocity, 3});
    fields.push_back({"P", &state.pressure, &state.pressure, 1});
    if (id.stores_pressure_sample)
        fields.push_back({"P_sample", &sampled_pressure, &sampled_pressure, 1});
    if (id.inlet_history)
        fields.push_back({"Ucat_previous", &history->previous_velocity, &state.velocity, 3});
    if (id.time_method == GeneralTimeMethod::VWiSBDF2) {
        for (int d = 0; d < 3; ++d)
            fields.push_back({previous_flux_names[d], &history->previous_flux[d], state.flux[d], 1});
    }
    return fields;
}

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
    char const* version = magic_v2;
    if (has_opt_in_les_treatment(id.les)) version = magic_v4;
    else if (id.les.model != LESModel::None) version = magic_v3;
    else if (use_v1(id)) version = magic_v1;
    out << std::setprecision(std::numeric_limits<Real>::max_digits10) << version << '\n';
    if (use_v1(id)) {
        out << (id.local_conservation ? compatible_scheme : scheme);
        if (id.energy_constraint) out << "+midpoint-energy-v1";
    } else {
        out << time_method_name(id.time_method) << ' ' << id.vwis_stencil << ' '
            << id.inlet_history << ' ' << id.zero_padded_restart << ' ' << id.stores_pressure_sample
            << ' ' << id.zero_padded_outlet_corners;
    }
    if (id.les.model != LESModel::None) {
        out << '\n' << les_model_name(id.les.model) << ' ' << les_filter_name(id.les.filter) << ' '
            << les_average_name(id.les.average) << ' ' << id.les.cs2 << ' ' << id.les.max_cs2
            << ' ' << id.les.epsilon;
        // Ucat and inlet history were reconstructed with this face arithmetic.
        if (id.vwis_stencil) out << " vwis-reconstruction-area-v1";
        if (has_opt_in_les_treatment(id.les)) {
            out << '\n' << les_time_name(id.les.time_treatment) << ' '
                << les_wall_name(id.les.wall_treatment);
        }
    }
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
            std::abs(pressure_time - accepted_pressure_time(identity.time_method, step, identity.dt)) <= slop,
            "inconsistent accepted pressure time");
    if (sample.ready) {
        auto const target = identity.requested_pressure_sample < 0 ?
                            pressure_time : identity.requested_pressure_sample;
        auto const pressure_step = [&](Real stamp) {
            if (!std::isfinite(stamp) || stamp < identity.dt/2-slop || stamp > pressure_time+slop)
                return 0;
            if (identity.time_method == GeneralTimeMethod::VWiSBDF2 &&
                std::abs(stamp-identity.dt/2) <= slop) return 1;
            auto const index = std::round(stamp/identity.dt +
                (identity.time_method == GeneralTimeMethod::VWiSBDF2 ? Real(0) : Real(0.5)));
            if (index < 1 || index > step) return 0;
            return std::abs(stamp-accepted_pressure_time(identity.time_method, static_cast<int>(index),
                            identity.dt)) <= slop ? static_cast<int>(index) : 0;
        };
        int const lower = pressure_step(sample.lower_time), upper = pressure_step(sample.upper_time);
        require(identity.stores_pressure_sample && lower > 0 && upper >= lower && upper-lower <= 1 &&
                sample.lower_time <= target + slop && target <= sample.upper_time + slop &&
                (identity.requested_pressure_sample >= 0 || (lower == step && upper == step)),
                "invalid pressure sample bracket");
    } else {
        require(sample.lower_time == -1 && sample.upper_time == -1,
                "unexpected bracket for a pending pressure sample");
        require(identity.requested_pressure_sample < 0 ||
                identity.requested_pressure_sample > pressure_time - slop,
                "missed pressure sample before checkpoint");
    }
}
void check_history_contract(GeneralCheckpointIdentity const& id,
                            VWiSIncrementalHistory const* history)
{
    validate_les_options(id.les);
    require(id.les.model == LESModel::None || !(id.local_conservation || id.energy_constraint),
            "invalid LES advance contract");
    require(bool(history) == native(id) && (!id.inlet_history || history) &&
            (!id.zero_padded_outlet_corners || (history && !id.zero_padded_restart)) &&
            (!history || (history->zero_padded_restart == id.zero_padded_restart &&
                          history->zero_padded_outlet_corners == id.zero_padded_outlet_corners)),
            "invalid native history contract");
}

void check_face_copies(MultiFab const& field, amrex::Geometry const& geometry, char const* name)
{
    if (field.ixType().cellCentered()) return;
    MultiFab synced(field.boxArray(), field.DistributionMap(), 1, 0);
    MultiFab::Copy(synced, field, 0, 0, 1, 0);
    synced.OverrideSync(geometry.periodicity());
    MultiFab::Subtract(synced, field, 0, 0, 1, 0);
    require(synced.norm0(0) == 0, std::string("unsynchronized ") + name);
}

}

void write_general_checkpoint(
    std::string const& path, GeneralCheckpointIdentity const& id,
    GeneralAdvanceState const& state, GeneralPressureSample const& sample,
    MultiFab const& sampled_pressure, VWiSIncrementalHistory const* history)
{
    check_history_contract(id, history);
    check_timestamps(id, state.step, state.time, state.pressure_time, sample);
    if (history) {
        require(history->previous_velocity.isDefined() == id.inlet_history,
                "unexpected or missing previous velocity");
        bool const needs_flux = id.time_method == GeneralTimeMethod::VWiSBDF2;
        for (auto const& previous : history->previous_flux)
            require(previous.isDefined() == needs_flux &&
                    (!needs_flux || previous.nGrowVect() == amrex::IntVect(0)),
                    "unexpected or invalid previous flux history");
        require(needs_flux || (history->previous_step == -1 && history->previous_time == 0 &&
                               history->previous_dt == 0), "unexpected previous flux time");
    }
    if (id.time_method == GeneralTimeMethod::VWiSBDF2) {
        require(history->previous_step == state.step-1 && history->previous_dt == id.dt &&
                history->previous_time + id.dt == state.time, "invalid previous endpoint time");
    }
    auto const fields = fields_for(id, state, sampled_pressure, history);
    for (auto const& saved : fields) {
        auto const& field = *saved.field;
        require(field.isDefined() && field.boxArray() == saved.layout->boxArray() &&
                field.DistributionMap() == saved.layout->DistributionMap() &&
                field.nComp() == saved.components, std::string("invalid field layout for ") + saved.name);
        require(field.is_finite(0, saved.components, 0), std::string("nonfinite ") + saved.name);
    }
    auto const staging = fs::path(on_io_rank([&] {
        require(!fs::exists(path), "destination already exists: " + path);
        auto pattern = path + ".staging-XXXXXX";
        require(::mkdtemp(pattern.data()) != nullptr, "cannot create sibling staging directory");
        return pattern;
    }));
    try {
        for (auto const& saved : fields) {
            auto const& field = *saved.field;
            MultiFab valid(field.boxArray(), field.DistributionMap(), saved.components, 0);
            MultiFab::Copy(valid, field, 0, 0, saved.components, 0);
            amrex::Gpu::streamSynchronize();
            amrex::VisMF::Write(valid, (staging / saved.name).string());
        }
        amrex::ParallelDescriptor::Barrier();
        on_io_rank([&] {
            std::ostringstream header;
            header << contract(id) << std::setprecision(std::numeric_limits<Real>::max_digits10)
                   << state.step << ' ' << state.time << ' ' << state.pressure_time << '\n'
                   << sample.ready << ' ' << sample.lower_time << ' ' << sample.upper_time << '\n';
            if (id.inlet_history || id.time_method == GeneralTimeMethod::VWiSBDF2)
                header << state.step-1 << ' ' << (id.time_method == GeneralTimeMethod::VWiSBDF2 ?
                    history->previous_time : (state.step-1)*id.dt) << '\n';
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
    amrex::Geometry const& geometry, GeneralAdvanceState& state, MultiFab& sampled_pressure,
    VWiSIncrementalHistory* history, int stop_after)
{
    check_history_contract(id, history);
    fs::path const root(path);
    auto const header = on_io_rank([&] {
        require(read_text(root / "Manifest") == manifest(root), "integrity mismatch");
        return read_text(root / "Header");
    });
    auto const prefix = contract(id);
    if (header.compare(0, prefix.size(), prefix) != 0) {
        bool const les_contract = id.les.model != LESModel::None ||
            header.rfind(magic_v3, 0) == 0 || header.rfind(magic_v4, 0) == 0;
        require(false, les_contract ?
                "geometry, boundary, precision, or advance contract mismatch (including LES controls)" :
                "geometry, boundary, precision, or advance contract mismatch");
    }
    std::istringstream data(header.substr(prefix.size()));
    int step = 0;
    Real time = 0, pressure_time = 0;
    GeneralPressureSample sample;
    require(bool(data >> step >> time >> pressure_time >> sample.ready >>
                 sample.lower_time >> sample.upper_time), "malformed accepted metadata");
    check_timestamps(id, step, time, pressure_time, sample);
    require(step <= stop_after, "restart step is beyond the requested stop");
    VWiSIncrementalHistory incoming_history;
    incoming_history.zero_padded_restart = id.zero_padded_restart;
    incoming_history.zero_padded_outlet_corners = id.zero_padded_outlet_corners;
    if (id.inlet_history || id.time_method == GeneralTimeMethod::VWiSBDF2) {
        int previous_step = 0;
        Real previous_time = 0;
        require(bool(data >> previous_step >> previous_time) && previous_step == step-1 &&
                std::isfinite(previous_time) && previous_time >= 0, "invalid previous endpoint time");
        if (id.time_method == GeneralTimeMethod::VWiSBDF2) {
            require(previous_time + id.dt == time && (previous_step != 0 || previous_time == 0),
                    "invalid previous endpoint time");
            require(pressure_time == (step == 1 ? previous_time + id.dt/2 : time),
                    "inconsistent accepted pressure time");
            incoming_history.previous_step = previous_step;
            incoming_history.previous_time = previous_time;
            incoming_history.previous_dt = id.dt;
        } else {
            require(previous_time == previous_step*id.dt, "invalid previous endpoint time");
        }
    }
    data >> std::ws;
    require(data.eof(), "unexpected accepted metadata");

    auto const fields = fields_for(id, state, sampled_pressure, &incoming_history);
    on_io_rank([&] {
        for (auto const& saved : fields)
            require(fs::is_regular_file(root / (std::string(saved.name) + "_H")),
                    std::string("missing payload for ") + saved.name);
        if (use_v1(id)) return std::string{};
        std::vector<bool> has_data(fields.size(), false);
        for (auto const& entry : fs::directory_iterator(root)) {
            auto const name = entry.path().filename().string();
            if (name == "Header" || name == "Manifest") continue;
            std::size_t i = 0;
            for (; i < fields.size(); ++i) {
                std::string const base = fields[i].name;
                if (name == base + "_H") break;
                if (name.rfind(base + "_D_", 0) == 0) {
                    has_data[i] = true;
                    break;
                }
            }
            require(i != fields.size(), "unexpected payload " + name);
        }
        for (std::size_t i = 0; i < fields.size(); ++i)
            require(has_data[i], std::string("missing data for ") + fields[i].name);
        return std::string{};
    });
    amrex::VisMF const pressure_header((root / "P").string());
    auto const boxes = pressure_header.boxArray();
    auto const domain = geometry.Domain();
    require(boxes.ixType() == domain.ixType() && boxes.isDisjoint() &&
            boxes.numPts() == domain.numPts() && domain.contains(boxes.minimalBox()),
            "saved cell boxes do not cover the accepted domain");
    for (auto const& saved : fields) {
        amrex::VisMF const disk((root / saved.name).string());
        require(disk.boxArray() == amrex::convert(boxes, saved.layout->ixType()) &&
                disk.nComp() == saved.components && disk.nGrowVect() == amrex::IntVect(0),
                std::string("invalid payload shape for ") + saved.name);
    }

    // Validate the source layout before reboxing can discard a bad coincident face.
    std::vector<MultiFab> restored(fields.size());
    for (std::size_t i = 0; i < fields.size(); ++i) {
        auto const& saved = fields[i];
        MultiFab disk;
        amrex::VisMF::Read(disk, (root / saved.name).string());
        require(disk.is_finite(0, saved.components, 0), std::string("nonfinite ") + saved.name);
        if (!use_v1(id)) check_face_copies(disk, geometry, saved.name);
        restored[i].define(saved.layout->boxArray(), saved.layout->DistributionMap(), saved.components, 0);
        restored[i].ParallelCopy(disk);
    }
    for (std::size_t i = 0; i < fields.size(); ++i) {
        auto const& saved = fields[i];
        if (saved.field->isDefined()) {
            MultiFab::Copy(*saved.field, restored[i], 0, 0, saved.components, 0);
        } else {
            *saved.field = std::move(restored[i]);
        }
    }
    amrex::Gpu::streamSynchronize();
    if (history) *history = std::move(incoming_history);
    state.step = step;
    state.time = time;
    state.pressure_time = pressure_time;
    return sample;
}
