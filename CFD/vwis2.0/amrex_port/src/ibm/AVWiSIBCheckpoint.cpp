#include "AVWiSIBCheckpoint.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_VisMF.H>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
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

namespace avwis::ibm::detail {
namespace {

namespace fs = std::filesystem;
using amrex::MultiFab;
using amrex::Real;
using amrex::ParallelDescriptor::IOProcessor;
using amrex::ParallelDescriptor::IOProcessorNumber;

constexpr std::array<char const*,6> names{"Velocity","Pressure","Fx","Fy","Fz","Friction"};

void require(bool valid, std::string const& reason)
{
    if (!valid) throw std::runtime_error("IBM checkpoint: " + reason);
}

void broadcast(std::string& text)
{
    int size = text.size() > std::numeric_limits<int>::max() ? -1 : static_cast<int>(text.size());
    amrex::ParallelDescriptor::Bcast(&size,1,IOProcessorNumber());
    require(size >= 0,"metadata too large to broadcast");
    int failed = 0;
    try { text.resize(size); } catch (...) { failed = 1; }
    amrex::ParallelDescriptor::ReduceIntMax(failed);
    require(!failed,"cannot allocate broadcast buffer");
    if (size) amrex::ParallelDescriptor::Bcast(text.data(),size,IOProcessorNumber());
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

void require_agreement(std::string const& value)
{
    if (amrex::ParallelDescriptor::NProcs() == 1) return;
    auto root = value;
    broadcast(root);
    int mismatch = root != value;
    amrex::ParallelDescriptor::ReduceIntMax(mismatch);
    require(!mismatch,"ranks disagree on path, configuration, or accepted motion");
}

std::string read_text(fs::path const& path)
{
    require(fs::file_size(path) <= std::numeric_limits<int>::max(),"oversized metadata");
    std::ifstream file(path,std::ios::binary);
    std::ostringstream result;
    result << file.rdbuf();
    require(file.good() && result.good(),"cannot read " + path.filename().string());
    return result.str();
}

void write_text(fs::path const& path, std::string const& text)
{
    require(text.size() <= std::numeric_limits<int>::max(),"oversized metadata");
    std::ofstream file(path,std::ios::binary | std::ios::trunc);
    file << text;
    file.close();
    require(bool(file),"cannot write " + path.filename().string());
}

// VisMF directory convention from AVWiSGeneralCheckpoint.cpp. Check all
// files for accidental damage before giving any binary payload to VisMF.
struct Checksum {
    std::uint64_t value = UINT64_C(14695981039346656037);

    void append(void const* data, std::size_t size)
    {
        auto bytes = static_cast<unsigned char const*>(data);
        for (std::size_t i = 0; i < size; ++i) {
            value ^= bytes[i];
            value *= UINT64_C(1099511628211);
        }
    }
};

std::string manifest(fs::path const& root)
{
    std::vector<std::string> files;
    for (auto const& entry : fs::directory_iterator(root)) {
        require(entry.is_regular_file() && !entry.is_symlink(),"unexpected checkpoint entry");
        auto const name = entry.path().filename().string();
        if (name != "Manifest") files.push_back(name);
    }
    std::sort(files.begin(),files.end());
    std::ostringstream result;
    result.imbue(std::locale::classic());
    for (auto const& name : files) {
        std::ifstream file(root / name,std::ios::binary);
        require(bool(file),"cannot open " + name);
        Checksum checksum;
        std::uint64_t size = 0;
        char bytes[65536];
        while (file) {
            file.read(bytes,sizeof(bytes));
            size += file.gcount();
            checksum.append(bytes,file.gcount());
        }
        require(file.eof() && !file.bad(),"cannot checksum " + name);
        result << std::quoted(name) << ' ' << size << ' ' << checksum.value << '\n';
    }
    return result.str();
}

void publish(fs::path const& staged, fs::path const& path)
{
#ifdef __linux__
    if (syscall(SYS_renameat2,AT_FDCWD,staged.c_str(),AT_FDCWD,path.c_str(),RENAME_NOREPLACE)) {
        throw std::system_error(errno,std::generic_category(),"cannot publish IBM checkpoint");
    }
#else
    require(!fs::exists(path),"destination already exists");
    fs::rename(staged,path);
#endif
}

std::string contract(amrex::Geometry const& grid, std::vector<Body> const& bodies,
                     AdvanceOptions const& options, std::string const& signature)
{
    // Keep the original singleton byte layout. Version two identifies
    // each mesh instance in order, even when two bodies share a search.
    bool const thin = std::any_of(bodies.begin(),bodies.end(),[](Body const& body) { return body.thin; });
    bool const singleton = !thin && bodies.size() == 1 && bodies.front().id == "body";
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10)
        << (thin ? "avwis-ibm-checkpoint-v3 " :
            (singleton ? "avwis-ibm-checkpoint-v1 " : "avwis-ibm-checkpoint-v2 "))
        << std::quoted(amrex::Version()) << ' ' << AMREX_SPACEDIM << ' ' << sizeof(Real) << '\n';
    if (!singleton) out << bodies.size() << '\n';
    for (auto const& body : bodies) {
        auto const& surface = body.surface->surface();
        Checksum mesh;
        for (auto const& p : surface.points) mesh.append(p.data(),p.size()*sizeof(double));
        for (auto const& f : surface.faces) mesh.append(f.data(),f.size()*sizeof(int));
        if (!singleton) out << std::quoted(body.id) << ' ';
        if (thin) out << body.thin << ' ';
        out << surface.points.size() << ' ' << surface.faces.size() << ' ' << mesh.value << '\n';
    }
    for (int d = 0; d < 3; ++d) {
        out << grid.Domain().smallEnd(d) << ' ' << grid.Domain().bigEnd(d) << ' '
            << grid.ProbLo(d) << ' ' << grid.ProbHi(d) << ' ' << grid.isPeriodic(d) << '\n';
    }
    out << options.inlet_velocity << ' ' << options.viscosity << ' '
        << options.projection_tolerance << ' ' << options.projection_max_iterations << ' '
        << options.stationary_increment << ' ' << options.persistent_increment;
    // Keep the no-slip v1 and v2 contract byte-for-byte compatible.
    if (options.wallfunction) out << " wall_function_s " << options.roughness_size;
    if (options.surface_statistics) out << " surface-statistics-v1";
    if (options.mirror_remap) out << " mirror-remap-v1";
    if (options.wall_extrapolation) out << " wall-extrapolation-v1";
    if (options.open_sweep) out << " open-sweep-v1";
    if (options.legacy_cn) {
        out << " legacy-cn-v1 " << options.momentum_tolerance << ' ' << options.momentum_max_iterations;
    }
    if (options.regular_refresh) out << " regular-refresh-v1";
    if (options.regular_symmetry) out << " regular-symmetry-v1";
    if (options.regular_les) out << " regular-les-v1";
    if (options.regular_wall == RegularWallModel::Integral) out << " regular-integral-v1";
    if (options.regular_wall == RegularWallModel::Power) out << " regular-power-v1";
    if (options.limited_advection) out << " mc-advection-v1";
    if (options.tensor_pressure) out << " tensor-pressure-v1";
    if (options.regular_translation == RegularTranslation::MovingWall) out << " regular-moving-wall-v1";
    if (options.regular_translation == RegularTranslation::NativeReplay) out << " regular-native-replay-v1";
    if (options.legacy_regular) {
        out << " legacy-regular-v1 " << (options.projected_regular_start ? "projected" : "uniform");
        if (options.legacy_imm != 1) out << " legacy-imm-v1 " << options.legacy_imm;
    }
    out << '\n' << std::quoted(signature) << '\n';
    return out.str();
}

std::string encode(CheckpointMotion const& state, bool cn)
{
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (auto const& motion : state.motions) {
        auto const& rotor = motion.rotor;
        for (double x : motion.displacement) out << x << ' ';
        for (double x : motion.wall_velocity) out << x << ' ';
        for (double x : rotor.center) out << x << ' ';
        out << rotor.enabled << ' ' << rotor.axis << ' ' << rotor.angle << ' ' << rotor.omega << '\n';
    }
    if (cn) out << state.cn_seed << '\n';
    out << std::quoted(state.extra) << '\n';
    return out.str();
}

CheckpointMotion decode(std::string const& text, std::size_t count, bool cn)
{
    std::istringstream in(text);
    in.imbue(std::locale::classic());
    CheckpointMotion state{};
    state.motions.resize(count);
    for (auto& motion : state.motions) {
        auto& rotor = motion.rotor;
        for (double& x : motion.displacement) in >> x;
        for (double& x : motion.wall_velocity) in >> x;
        for (double& x : rotor.center) in >> x;
        require(bool(in >> rotor.enabled >> rotor.axis >> rotor.angle >> rotor.omega),
                "invalid accepted motion");
        rotor.validate();
    }
    if (cn) require(bool(in >> state.cn_seed),"invalid legacy_cn startup state");
    require(bool(in >> std::quoted(state.extra)),"invalid structure history");
    in >> std::ws;
    require(in.eof(),"trailing motion data");
    return state;
}

void check_field(MultiFab const& field, amrex::Geometry const& grid, std::string const& name)
{
    require(field.is_finite(0,field.nComp(),0),"nonfinite " + name);
    if (field.ixType().cellCentered()) return;
    // ParallelCopy can discard a duplicate face on a change of layout.
    // Check all duplicates and the periodic seam before redistributing.
    MultiFab synced(field.boxArray(),field.DistributionMap(),1,0);
    MultiFab::Copy(synced,field,0,0,1,0);
    synced.OverrideSync(grid.periodicity());
    MultiFab::Subtract(synced,field,0,0,1,0);
    require(synced.norm0(0) == 0,"inconsistent shared faces in " + name);
}

// The old momentum RHS reads the previous reflected inlet, which cannot
// be reconstructed from the new valid cells. Persist just this ghost slab.
amrex::Box inlet_slab(amrex::Geometry const& geometry)
{
    auto box = geometry.Domain();
    int const inlet = box.smallEnd(0)-1;
    box.setSmall(0,inlet);
    box.setBig(0,inlet);
    return box;
}

} // namespace

void write_checkpoint(std::string const& path, std::string const& signature,
                      CheckpointMotion const& motion, amrex::Geometry const& geometry,
                      std::vector<Body> const& bodies, AdvanceOptions const& options,
                      MultiFab const& velocity, MultiFab const& pressure,
                      amrex::Array<MultiFab,3> const& flux, MultiFab const* friction,
                      std::string const* surface)
{
    std::string const header = contract(geometry,bodies,options,signature) + encode(motion,options.legacy_cn);
    require_agreement(path);
    require_agreement(header);
    require(bool(friction) == (options.regular_wall != RegularWallModel::Disabled),
            "inconsistent wall history");
    require(bool(surface) == options.surface_statistics,"inconsistent surface history");
    std::array<MultiFab const*,6> fields{&velocity,&pressure,&flux[0],&flux[1],&flux[2],friction};
    auto const count = friction ? names.size() : names.size()-1;
    auto const staging = fs::path(on_io_rank([&] {
        require(!path.empty() && !fs::exists(path),"invalid or existing destination " + path);
        auto pattern = path + ".staging-XXXXXX";
        require(::mkdtemp(pattern.data()) != nullptr,"cannot create sibling staging directory");
        return pattern;
    }));
    try {
        for (std::size_t i = 0; i < count; ++i) {
            auto const& field = *fields[i];
            check_field(field,geometry,names[i]);
            MultiFab valid(field.boxArray(),field.DistributionMap(),field.nComp(),0);
            MultiFab::Copy(valid,field,0,0,field.nComp(),0);
            amrex::Gpu::streamSynchronize();
            amrex::VisMF::Write(valid,(staging / names[i]).string());
        }
        if (options.legacy_cn) {
            amrex::BoxArray slab(inlet_slab(geometry));
            slab.maxSize(64);
            MultiFab history(slab,amrex::DistributionMapping(slab),3,0);
            history.ParallelCopy(velocity,0,0,3,1,0);
            check_field(history,geometry,"Inlet");
            amrex::VisMF::Write(history,(staging / "Inlet").string());
        }
        amrex::ParallelDescriptor::Barrier();
        on_io_rank([&] {
            if (surface) write_text(staging / "SurfaceHistory",*surface);
            write_text(staging / "Header",header);
            write_text(staging / "Manifest",manifest(staging));
            publish(staging,path);
            return std::string{};
        });
    } catch (...) {
        if (IOProcessor()) {
            std::error_code ignored;
            fs::remove_all(staging,ignored);
        }
        throw;
    }
}

CheckpointMotion read_checkpoint(std::string const& path, std::string const& signature,
                                 amrex::Geometry const& geometry, std::vector<Body> const& bodies,
                                 AdvanceOptions const& options, MultiFab& velocity,
                                 MultiFab& pressure, amrex::Array<MultiFab,3>& flux,
                                 MultiFab* friction, std::string* surface)
{
    auto const expected = contract(geometry,bodies,options,signature);
    require_agreement(path);
    require_agreement(expected);
    require(bool(friction) == (options.regular_wall != RegularWallModel::Disabled),
            "inconsistent wall history");
    auto const count = friction ? names.size() : names.size()-1;
    require(bool(surface) == options.surface_statistics,"inconsistent surface history");
    fs::path const root(path);
    auto const header = on_io_rank([&] {
        // Bound allocations by the mesh and at most one site per grid cell.
        // Up to 25 bytes per binary64 value, 12 per integer and a short header.
        auto const history = root / "SurfaceHistory";
        if (fs::exists(history)) {
            require(!bodies.empty(),"unexpected surface history");
            auto const cells = std::min<amrex::Long>(geometry.Domain().numPts(),std::numeric_limits<int>::max());
            auto const limit = 1024ULL + 384ULL*bodies.front().surface->surface().faces.size() + 1024ULL*cells;
            require(fs::is_regular_file(history) && fs::file_size(history) <= limit,"oversized surface history");
        }
        require(read_text(root / "Manifest") == manifest(root),"integrity mismatch");
        for (std::size_t i = 0; i < count; ++i) {
            auto const* name = names[i];
            require(fs::is_regular_file(root / (std::string(name) + "_H")),
                    std::string("missing payload for ") + name);
        }
        return read_text(root / "Header");
    });
    require(header.compare(0,expected.size(),expected) == 0,
            "incompatible format, geometry, surface or configuration");
    auto metadata = decode(header.substr(expected.size()),bodies.size(),options.legacy_cn);
    auto payload = on_io_rank([&] {
        auto const history = root / "SurfaceHistory";
        require(fs::is_regular_file(history) == bool(surface),"missing or unexpected surface history");
        return surface ? read_text(history) : std::string{};
    });
    if (surface) *surface = std::move(payload);

    std::array<MultiFab*,6> fields{&velocity,&pressure,&flux[0],&flux[1],&flux[2],friction};
    auto const boxes = amrex::VisMF((root / names[0]).string()).boxArray();
    auto const& domain = geometry.Domain();
    require(boxes.ixType() == domain.ixType() && boxes.isDisjoint() &&
            boxes.numPts() == domain.numPts() && domain.contains(boxes.minimalBox()),
            "saved cells do not cover the domain");
    for (std::size_t i = 0; i < count; ++i) {
        auto const file = (root / names[i]).string();
        auto& field = *fields[i];
        amrex::VisMF const info(file);
        require(info.boxArray() == amrex::convert(boxes,field.ixType()) &&
                info.nComp() == field.nComp() && info.nGrowVect() == amrex::IntVect(0),
                std::string("invalid payload shape for ") + names[i]);
        MultiFab disk;
        amrex::VisMF::Read(disk,file);
        check_field(disk,geometry,names[i]);
        field.ParallelCopy(disk,0,0,field.nComp(),0,0);
    }
    if (options.legacy_cn) {
        on_io_rank([&] {
            require(fs::is_regular_file(root / "Inlet_H"),"missing legacy_cn inlet history");
            return std::string{};
        });
        auto const file = (root / "Inlet").string();
        amrex::VisMF const info(file);
        auto const box = inlet_slab(geometry);
        auto const& slab = info.boxArray();
        require(info.nComp() == 3 && info.nGrowVect() == amrex::IntVect(0) &&
                slab.isDisjoint() && slab.minimalBox() == box && slab.numPts() == box.numPts(),
                "invalid legacy_cn inlet history");
        MultiFab history;
        amrex::VisMF::Read(history,file);
        check_field(history,geometry,"Inlet");
        velocity.ParallelCopy(history,0,0,3,0,1,geometry.periodicity());
    }
    amrex::Gpu::streamSynchronize();
    return metadata;
}

} // namespace avwis::ibm::detail
