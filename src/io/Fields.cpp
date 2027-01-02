#include "io/Fields.H"
#include "conditions/Profiles.H"
#include "execution/Collective.H"
#include "RunProfile.H"
#include <AMReX_Utility.H>
#include <hdf5.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <new>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <vector>

namespace avwis {
namespace {

namespace pd = amrex::ParallelDescriptor;
using Shape = std::array<hsize_t, 3>;

class Handle {
public:
    Handle(hid_t id, herr_t (*release)(hid_t)) : id_(id), release_(release) {}
    ~Handle() { close(); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    operator hid_t() const { return id_; }
    bool close()
    {
        if (id_ < 0) {
            return true;
        }
        const auto status = release_(id_);
        id_ = -1;
        return status >= 0;
    }

private:
    hid_t id_;
    herr_t (*release_)(hid_t);
};

// All ranks leave the parallel file scope before formatting a diagnostic.
struct FileError {
    const char* context;
    const char* dataset = nullptr;

    [[noreturn]] void report() const
    {
        if (dataset) {
            throw CollectiveError(std::string(context) + dataset);
        }
        throw CollectiveError(std::string("HDF5 ") + context);
    }
};

void require_all(bool success, const char* context)
{
    int failed = success ? 0 : 1;
    pd::ReduceIntMax(failed);
    if (failed) {
        throw FileError{context};
    }
}

// Only local operations are allowed here. Never catch an exception from
// a collective and try to rendezvous with ranks still inside it.
template <typename F> void prepare_all(const char* context, F prepare)
{
    bool ready = false;
    try {
        ready = prepare();
    } catch (const std::bad_alloc&) {
        ready = false;
    } catch (const std::length_error&) {
        ready = false;
    }
    require_all(ready, context);
}

hid_t open_file(const std::string& path, bool writing)
{
    Handle access(H5Pcreate(H5P_FILE_ACCESS), H5Pclose);
    require_all(access >= 0, "file access");
#ifdef AMREX_USE_MPI
    require_all(H5Pset_fapl_mpio(access, pd::Communicator(), MPI_INFO_NULL) >= 0, "MPI access");
#endif
    const hid_t id = writing ? H5Fcreate(path.c_str(), H5F_ACC_EXCL, H5P_DEFAULT, access)
                             : H5Fopen(path.c_str(), H5F_ACC_RDONLY, access);
    require_all(id >= 0, "open file");
    return id;
}

hid_t dataset(hid_t file, const char* name, hid_t type, int rank, const hsize_t* shape,
              bool writing)
{
    Handle space(H5Screate_simple(rank, shape, nullptr), H5Sclose);
    require_all(space >= 0, "dataspace");
    const hid_t id =
        writing ? H5Dcreate2(file, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)
                : H5Dopen2(file, name, H5P_DEFAULT);
    require_all(id >= 0, name);
    if (!writing) {
        Handle disk(H5Dget_space(id), H5Sclose);
        Handle stored(H5Dget_type(id), H5Tclose);
        int bad = disk < 0 || stored < 0 || H5Sextent_equal(space, disk) <= 0
                  || H5Tequal(type, stored) <= 0;
        pd::ReduceIntMax(bad);
        if (bad) {
            H5Dclose(id);
            throw FileError{"incompatible HDF5 dataset ", name};
        }
    }
    return id;
}

template <typename T>
void record(hid_t file, const char* name, hid_t stored, hid_t native, T* values, hsize_t size,
            bool writing)
{
    Handle data(dataset(file, name, stored, 1, &size, writing), H5Dclose);
    bool ok = true;
    if (pd::IOProcessor()) {
        ok = writing ? H5Dwrite(data, native, H5S_ALL, H5S_ALL, H5P_DEFAULT, values) >= 0
                     : H5Dread(data, native, H5S_ALL, H5S_ALL, H5P_DEFAULT, values) >= 0;
    }
    require_all(ok, name);
    if (!writing) {
        pd::Bcast(reinterpret_cast<char*>(values), int(size * sizeof(T)), pd::IOProcessorNumber());
    }
    require_all(data.close(), "record close");
}

// The profile version covers the compiled initial, boundary and body force laws.
// Linear solver tolerances, iteration budgets and output cadence may change on restart.
std::string signature(Integrator method, bool checkpoint)
{
    return std::string("avwis-") + integrator_name(method)
           + (method == Integrator::euler ? "-v2 " : "-v1 ")
           + (checkpoint ? "checkpoint " : "snapshot ");
}

// Continuation compares space-separated tokens. Do not let an experiment
// introduce a second token that the provenance filter could discard.
bool valid_experiment(const std::string& name)
{
    return name.find_first_of(" \t\r\n\v\f") == std::string::npos;
}

std::string metadata(const Inputs& in, const std::string& experiment)
{
    const auto& run = in.run;
    std::ostringstream os;
    os.exceptions(std::ios::badbit);
    os << (in.boundary[5].kind == BoundaryKind::pressure
               ? "kji SI pressure-midpoint-outlet profiles="
               : "kji SI pressure-midpoint-mean-zero profiles=")
       << profiles::version << " initial=" << static_cast<int>(run.initial) << std::hexfloat
       << " bulk=" << run.bulk << " nu=" << run.viscosity << " dt=" << run.dt;
    os << " user_source=" << run.user_source;
    if (run.initial == Initial::user || run.user_source) {
        os << " udf=" << AVWIS_USER_REVISION;
    }
    if (in.grid_format == "grid" || in.grid_format == "binary") {
        os << " grid=nodes-v1 reference_length=" << in.reference_length;
    } else if (in.grid_format == "xyz") {
        os << " grid=xyz";
    } else if (in.origin != Point{} || in.length != Point{1, 1, 1}) {
        for (int d = 0; d < 3; ++d) {
            os << " origin=" << in.origin[d] << " length=" << in.length[d];
        }
    }
    for (int d = 0; d < 3; ++d) {
        os << " axis=" << d << " n=" << in.cells[d] << " periodic=" << in.periodic[d]
           << " stretch=" << in.stretch[d] << " velocity=" << in.velocity[d]
           << " force=" << run.force[d] << " rate=" << run.rate[d];
    }
    for (const auto& side : in.boundary) {
        os << " bc=" << static_cast<int>(side.kind)
           << " parabolic=" << static_cast<int>(side.profile)
           << " pressure=" << side.value.pressure;
        for (const double u : side.value.velocity) {
            os << " u=" << u;
        }
    }
    if (!experiment.empty()) {
        os << " experiment=" << experiment;
    }
    return os.str();
}

// Keep v2 provenance on disk. Only data that affect subsequent steps belong
// in the comparison. Prescribed velocities are separate "u=" boundary fields.
std::string continuation(const std::string& metadata, bool user_source)
{
    std::istringstream stream(metadata);
    stream.exceptions(std::ios::badbit);
    std::string key;
    for (std::string token; stream >> token;) {
        if (token.rfind("initial=", 0) == 0 || token.rfind("bulk=", 0) == 0
            || token.rfind("velocity=", 0) == 0 || (!user_source && token.rfind("udf=", 0) == 0)) {
            continue;
        }
        key += " " + token;
    }
    return key;
}

void header(hid_t file, const Hierarchy& mesh, const Inputs& in, bool writing, Clock& clock,
            std::string& actual, const std::string& experiment)
{
    if (!writing) {
        Handle data(H5Dopen2(file, "metadata", H5P_DEFAULT), H5Dclose);
        require_all(data >= 0, "metadata");
        Handle space(H5Dget_space(data), H5Sclose);
        const auto length = space >= 0 ? H5Sget_simple_extent_npoints(space) : -1;
        prepare_all("metadata size or allocation", [&] {
            if (length <= 0 || length > 16384) {
                return false;
            }
            actual.resize(length);
            return true;
        });
    }
    record(file, "metadata", H5T_STD_U8LE, H5T_NATIVE_UCHAR, actual.data(), actual.size(), writing);
    if (!writing) {
        prepare_all("metadata mismatch", [&] {
            const auto prefix = signature(in.run.integrator, true);
            if (!valid_experiment(experiment) || actual.rfind(prefix, 0) != 0) {
                return false;
            }
            actual.erase(0, prefix.size());
            return continuation(actual, in.run.user_source)
                   == continuation(metadata(in, experiment), in.run.user_source);
        });
    }
    if (in.grid_format == "xyz") {
        const char* names[]{"x_nodes", "y_nodes", "z_nodes"};
        for (int d = 0; d < 3; ++d) {
            const auto& axis = mesh.metrics(0).axis(d);
            amrex::Vector<double> nodes;
            prepare_all("coordinate allocation", [&] {
                nodes = axis;
                return true;
            });
            record(file, names[d], H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, nodes.data(), nodes.size(),
                   writing);
            require_all(nodes == axis, "coordinate mismatch");
        }
    }
    double times[]{double(clock.step), clock.time, clock.dt, clock.pressure_time};
    record(file, "clock", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, times, 4, writing);
    if (!writing) {
        const double step = times[0];
        const double dt = in.run.dt;
        require_all(step >= 1 && step <= in.run.steps && std::floor(step) == step && times[2] == dt
                        && std::isfinite(times[1]) && std::isfinite(times[3])
                        && times[1] == step * dt && times[3] == (step - 0.5) * dt,
                    "clock mismatch");
        clock = {static_cast<amrex::Long>(step), times[1], dt, times[3]};
    }
}

Shape kji(const amrex::IntVect& v)
{
    return {hsize_t(v[2]), hsize_t(v[1]), hsize_t(v[0])};
}

// A layout-independent check over the unique points in the file. Include the
// global offset, so exchanging two equally sized subdomains changes the sum.
std::uint64_t contribution(double value, std::uint64_t offset)
{
    std::uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits * (2 * offset + 1) + (bits >> 32) * (offset + 1);
}

// Shared faces and nodes belong to the adjacent Box on their high side.
// Periodic fluxes omit the last alias. Coordinates keep both physical endpoints.
amrex::Box owned_box(amrex::Box box, const amrex::Box& domain, bool periodic)
{
    for (int d = 0; d < 3; ++d) {
        if (box.ixType().nodeCentered(d) && (periodic || box.bigEnd(d) != domain.bigEnd(d))) {
            box.growHi(d, -1);
        }
    }
    return box;
}

struct Row {
    amrex::Long file;
    std::size_t order;
    int length;
};

class FieldTransfer {
public:
    FieldTransfer() : dxpl_(H5Pcreate(H5P_DATASET_XFER), H5Pclose)
    {
        require_all(dxpl_ >= 0, "field transfer");
#ifdef AMREX_USE_MPI
        require_all(H5Pset_dxpl_mpio(dxpl_, H5FD_MPIO_COLLECTIVE) >= 0, "collective I/O");
#endif
    }

    void select(hid_t space, const amrex::MultiFab& values, const amrex::Box& domain, bool periodic)
    {
        prepare_all("field selection or allocation", [&] {
            return prepare(space, values, domain, periodic);
        });
    }

private:
    bool prepare(hid_t space, const amrex::MultiFab& values, const amrex::Box& domain,
                 bool periodic)
    {
        bool ok = H5Sselect_none(space) >= 0;
        rows_.clear();
        constexpr Shape one{1, 1, 1};
        for (amrex::MFIter it(values); it.isValid(); ++it) {
            const auto box = owned_box(it.validbox(), domain, periodic);
#ifdef AMREX_USE_GPU
            buffer_.reserve(it.fabbox().numPts());
#endif
            const auto start = kji(box.smallEnd());
            const auto block = kji(box.length());
            ok = ok
                 && H5Sselect_hyperslab(
                        space, H5S_SELECT_OR, start.data(), nullptr, one.data(), block.data())
                        >= 0;
            for (int k = box.smallEnd(2); k <= box.bigEnd(2); ++k) {
                for (int j = box.smallEnd(1); j <= box.bigEnd(1); ++j) {
                    const amrex::IntVect first(box.smallEnd(0), j, k);
                    rows_.push_back({domain.index(first), rows_.size(), box.length(0)});
                }
            }
        }
        // HDF5 traverses the union in global k,j,i order, not Box order.
        std::sort(rows_.begin(), rows_.end(), [](const Row& a, const Row& b) {
            return a.file < b.file;
        });
        offsets_.resize(rows_.size());
        size_ = 0;
        for (const auto& row : rows_) {
            offsets_[row.order] = size_;
            size_ += row.length;
        }
        packed_.resize(std::max<hsize_t>(1, size_));
        return ok && H5Sget_select_npoints(space) == static_cast<hssize_t>(size_);
    }

public:
    void transfer(hid_t data, hid_t space, bool writing)
    {
        const hsize_t capacity = packed_.size();
        Handle memory(H5Screate_simple(1, &capacity, nullptr), H5Sclose);
        require_all(memory >= 0 && (size_ || H5Sselect_none(memory) >= 0), "field memory");
        const auto status =
            writing ? H5Dwrite(data, H5T_NATIVE_DOUBLE, memory, space, dxpl_, packed_.data())
                    : H5Dread(data, H5T_NATIVE_DOUBLE, memory, space, dxpl_, packed_.data());
        require_all(status >= 0, "field transfer");
    }

    void copy(const amrex::MultiFab& values, amrex::MultiFab* dst, int component,
              const amrex::Box& domain, bool periodic, bool compare = false)
    {
        std::size_t row = 0;
        bool match = true;
        for (amrex::MFIter it(values); it.isValid(); ++it) {
            const auto box = owned_box(it.validbox(), domain, periodic);
            const auto storage = it.fabbox();
#ifdef AMREX_USE_GPU
            buffer_.resize(storage.numPts());
            if (!dst) {
                amrex::Gpu::dtoh_memcpy(
                    buffer_.data(), values[it].dataPtr(component), buffer_.size() * sizeof(double));
            }
            const auto* input = buffer_.data();
            auto* output = buffer_.data();
#else
            const auto* input = values[it].dataPtr(component);
            auto* output = dst ? (*dst)[it].dataPtr(component) : nullptr;
#endif
            if (dst) {
                std::fill_n(output, storage.numPts(), 0.0);
            }
            for (int k = box.smallEnd(2); k <= box.bigEnd(2); ++k) {
                for (int j = box.smallEnd(1); j <= box.bigEnd(1); ++j) {
                    const auto start = storage.index(amrex::IntVect(box.smallEnd(0), j, k));
                    auto* packed = packed_.data() + offsets_[row++];
                    if (dst) {
                        std::copy_n(packed, box.length(0), output + start);
                    } else if (compare) {
                        match = match
                                && std::equal(input + start, input + start + box.length(0), packed);
                    } else {
                        std::copy_n(input + start, box.length(0), packed);
                    }
                }
            }
#ifdef AMREX_USE_GPU
            if (dst) {
                amrex::Gpu::htod_memcpy(
                    (*dst)[it].dataPtr(component), output, buffer_.size() * sizeof(double));
            }
#endif
        }
        if (compare) {
            require_all(match, "coordinate mismatch");
        }
    }

    std::uint64_t checksum() const
    {
        std::uint64_t sum = 0;
        bool ok = true;
        const auto* value = packed_.data();
        for (const auto& row : rows_) {
            for (int i = 0; i < row.length; ++i, ++value) {
                ok = ok && std::isfinite(*value);
                sum += contribution(*value, row.file + i);
            }
        }
        require_all(ok, "invalid field or transfer failure");
#ifdef AMREX_USE_MPI
        MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_UINT64_T, MPI_SUM, pd::Communicator());
#endif
        return sum;
    }

private:
    Handle dxpl_;
    hsize_t size_ = 0;
    std::vector<Row> rows_;
    std::vector<hsize_t> offsets_;
    std::vector<double> packed_;
#ifdef AMREX_USE_GPU
    amrex::Gpu::PinnedVector<double> buffer_;
#endif
};

std::uint64_t field(FieldTransfer& io, hid_t file, const char* name, const amrex::Geometry& geom,
                    const amrex::MultiFab* src, amrex::MultiFab* dst, int face = -1,
                    int component = 0)
{
    const bool writing = src != nullptr;
    const auto& values = writing ? *src : *dst;
    const bool periodic = face >= 0 && geom.isPeriodic(face);
    auto domain = geom.Domain();
    if (face >= 0) {
        domain.surroundingNodes(face);
        if (periodic) {
            domain.growHi(face, -1);
        }
    }
    const auto shape = kji(domain.length());
    Handle data(dataset(file, name, H5T_IEEE_F64LE, 3, shape.data(), writing), H5Dclose);
    Handle space(H5Dget_space(data), H5Sclose);
    require_all(space >= 0, "field space");
    io.select(space, values, domain, periodic);
    if (writing) {
        io.copy(values, nullptr, component, domain, periodic);
    }
    io.transfer(data, space, writing);
    require_all(data.close(), "field close");
    const auto sum = io.checksum();
    if (!writing) {
        io.copy(values, dst, component, domain, periodic);
        if (face >= 0) {
            // Nonowners were zeroed. Reconstruct both interior and periodic
            // aliases from the unique valid contribution, excluding ghosts.
            dst->SumBoundary(0, 1, amrex::IntVect(0), amrex::IntVect(0), geom.periodicity());
        }
    }
    return sum;
}

void coordinates(FieldTransfer& io, hid_t file, const Hierarchy& mesh, bool writing)
{
    if (!mesh.metrics(0).has_nodes()) {
        return;
    }
    const auto& nodes = mesh.metrics(0).nodes();
    const auto domain = amrex::surroundingNodes(mesh.Geom(0).Domain());
    const auto shape = kji(domain.length());
    const char* names[]{"x_nodes", "y_nodes", "z_nodes"};
    for (int d = 0; d < 3; ++d) {
        Handle data(dataset(file, names[d], H5T_IEEE_F64LE, 3, shape.data(), writing), H5Dclose);
        Handle space(H5Dget_space(data), H5Sclose);
        require_all(space >= 0, "node space");
        io.select(space, nodes, domain, false);
        if (writing) {
            io.copy(nodes, nullptr, d, domain, false);
        }
        io.transfer(data, space, writing);
        if (!writing) {
            io.copy(nodes, nullptr, d, domain, false, true);
        }
        require_all(data.close(), "node close");
    }
}

void primary(FieldTransfer& io, hid_t file, const amrex::Geometry& geom, const Clock& clock,
             const LevelFields* src, LevelFields* dst)
{
    std::array<std::uint64_t, 4> sums{};
    sums[0] = field(
        io, file, "pressure", geom, src ? &src->pressure : nullptr, dst ? &dst->pressure : nullptr);
    const char* names[]{"qx", "qy", "qz"};
    for (int d = 0; d < 3; ++d) {
        sums[d + 1] = field(io, file, names[d], geom, src ? &src->flux[d] : nullptr,
                            dst ? &dst->flux[d] : nullptr, d);
    }
    // The fixed step number determines both timestamps exactly with the
    // validated dt. Bind it to each field to catch a swapped valid clock.
    for (auto& value : sums) {
        value += static_cast<std::uint64_t>(clock.step);
    }
    auto stored = sums;
    record(file, "checksums", H5T_STD_U64LE, H5T_NATIVE_UINT64, stored.data(), stored.size(),
           src != nullptr);
    require_all(stored == sums, "invalid field checksum");
}

} // namespace

void FieldIO::save_fields(const Hierarchy& mesh, const FlowState& state, const Inputs& in,
                          const std::string& prefix, bool checkpoint) const
{
    // Direct callers must also agree before choosing the datasets to write.
    int checkpoints = checkpoint ? 1 : 0;
    pd::ReduceIntSum(checkpoints);
    if (checkpoints != 0 && checkpoints != pd::NProcs()) {
        throw CollectiveError("inconsistent field output mode");
    }
    // The checkpoint describes the configured boundary, not a time callback.
    if (checkpoint && state.has_boundary_callback()) {
        throw CollectiveError("cannot checkpoint a boundary callback");
    }
    auto clock = state.current().clock();
    std::string tmp;
    bool created = false;
    try {
        std::string actual;
        std::string agreed;
        std::string path;
        prepare_all("output metadata or path allocation", [&] {
            actual = signature(in.run.integrator, checkpoint)
                     + (provenance_.empty() ? metadata(in, experiment_) : provenance_);
            agreed = actual;
            path = prefix + "." + std::to_string(clock.step) + ".h5";
            if (pd::IOProcessor()) {
                tmp = path + ".partial." + amrex::UniqueString();
            }
            return true;
        });
        require_all(
            valid_experiment(experiment_) && actual.size() <= 16384, "invalid field metadata");
        amrex::BroadcastString(agreed, pd::MyProc(), pd::IOProcessorNumber(), pd::Communicator());
        require_all(agreed == actual, "inconsistent field metadata");
        amrex::BroadcastString(tmp, pd::MyProc(), pd::IOProcessorNumber(), pd::Communicator());
        Handle file(open_file(tmp, true), H5Fclose);
        created = true;
        header(file, mesh, in, true, clock, actual, experiment_);
        FieldTransfer io;
        coordinates(io, file, mesh, true);
        primary(io, file, mesh.Geom(0), clock, &state.current().level(0), nullptr);
        if (!checkpoint) {
            const char* names[]{"u", "v", "w"};
            for (int d = 0; d < 3; ++d) {
                field(io, file, names[d], mesh.Geom(0), &state.velocity(0), nullptr, -1, d);
            }
        }
        require_all(H5Fflush(file, H5F_SCOPE_GLOBAL) >= 0, "file flush");
        require_all(file.close(), "file close");
        prepare_all("cannot publish output (path exists or filesystem error)", [&] {
            std::error_code error;
            if (pd::IOProcessor()) {
                // Atomic publication without replacing a previous completed file.
                std::filesystem::create_hard_link(tmp, path, error);
            }
            return !error;
        });
    } catch (const FileError& error) {
        if (created) {
            if (pd::IOProcessor()) {
                std::remove(tmp.c_str());
            }
            // A second allocation failure in report() can abort all peers.
            pd::Barrier();
        }
        error.report();
    }
    if (pd::IOProcessor()) {
        std::remove(tmp.c_str());
    }
}

void FieldIO::load_checkpoint(const Hierarchy& mesh, LevelFields& fields, Clock& clock,
                              const Inputs& in)
{
    try {
        Handle file(open_file(in.run.restart, false), H5Fclose);
        std::string actual;
        header(file, mesh, in, false, clock, actual, experiment_);
        FieldTransfer io;
        coordinates(io, file, mesh, false);
        primary(io, file, mesh.Geom(0), clock, nullptr, &fields);
        require_all(file.close(), "file close");
        provenance_ = std::move(actual);
    } catch (const FileError& error) {
        error.report();
    }
}

} // namespace avwis
