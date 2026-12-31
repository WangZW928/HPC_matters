#include "io/Fields.H"
#include "conditions/Profiles.H"
#include "execution/Collective.H"
#include "RunProfile.H"
#include <AMReX_Utility.H>
#include <hdf5.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <sstream>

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

void require_all(bool success, const char* context)
{
    reject_if_any(success ? std::string{} : std::string("HDF5 ") + context);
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
            throw CollectiveError(std::string("incompatible HDF5 dataset ") + name);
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
std::string metadata(const Inputs& in, bool checkpoint)
{
    const auto& run = in.run;
    std::ostringstream os;
    os << "avwis-euler-v2 " << (checkpoint ? "checkpoint" : "snapshot")
       << " kji SI pressure-midpoint-mean-zero profiles=" << profiles::version
       << " initial=" << static_cast<int>(run.initial) << std::hexfloat << " bulk=" << run.bulk
       << " nu=" << run.viscosity << " dt=" << run.dt;
    os << " user_source=" << run.user_source;
    if (run.initial == Initial::user || run.user_source) {
        os << " udf=" << AVWIS_USER_REVISION;
    }
    for (int d = 0; d < 3; ++d) {
        os << " axis=" << d << " n=" << in.cells[d] << " periodic=" << in.periodic[d]
           << " stretch=" << in.stretch[d] << " velocity=" << in.velocity[d]
           << " force=" << run.force[d] << " rate=" << run.rate[d];
    }
    for (const auto& side : in.boundary) {
        os << " bc=" << static_cast<int>(side.kind)
           << " parabolic=" << (side.profile == VelocityProfile::parabolic_y)
           << " pressure=" << side.value.pressure;
        for (const double u : side.value.velocity) {
            os << " u=" << u;
        }
    }
    return os.str();
}

void header(hid_t file, const Inputs& in, bool writing, bool checkpoint, Clock& clock)
{
    const auto expected = metadata(in, checkpoint);
    auto actual = expected;
    record(file, "metadata", H5T_STD_U8LE, H5T_NATIVE_UCHAR, actual.data(), actual.size(), writing);
    require_all(actual == expected, "metadata mismatch");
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

bool select(hid_t space, const amrex::IntVect& start, const Shape& count)
{
    return H5Sselect_hyperslab(
               space, H5S_SELECT_SET, kji(start).data(), nullptr, count.data(), nullptr)
           >= 0;
}

// A layout-independent check over the unique points in the file. Include the
// global offset, so exchanging two equally sized subdomains changes the sum.
std::uint64_t contribution(double value, std::uint64_t offset)
{
    std::uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits * (2 * offset + 1) + (bits >> 32) * (offset + 1);
}

// All ranks call H5Dread or H5Dwrite the same number of times per dataset.
// A rank that runs out of Boxes (or detects a local error) drains the remaining
// calls with empty selections before the collective error check.
class FieldTransfer {
public:
    FieldTransfer()
        : dxpl_(H5Pcreate(H5P_DATASET_XFER), H5Pclose), empty_(H5Screate(H5S_SCALAR), H5Sclose)
    {
        require_all(dxpl_ >= 0 && empty_ >= 0 && H5Sselect_none(empty_) >= 0, "field transfer");
#ifdef AMREX_USE_MPI
        require_all(H5Pset_dxpl_mpio(dxpl_, H5FD_MPIO_COLLECTIVE) >= 0, "collective I/O");
#endif
    }

    void begin(const amrex::MultiFab& values, int periodic_face, const amrex::Box& domain)
    {
        remaining_ = values.local_size();
        if (periodic_face >= 0) {
            for (int index : values.IndexArray()) {
                if (values.boxArray()[index].bigEnd(periodic_face) > domain.bigEnd(periodic_face)) {
                    ++remaining_;
                }
            }
        }
        pd::ReduceIntMax(remaining_);
    }

    bool transfer(hid_t data, hid_t memory, hid_t space, const double* src, double* dst)
    {
        --remaining_;
        return src ? H5Dwrite(data, H5T_NATIVE_DOUBLE, memory, space, dxpl_, src) >= 0
                   : H5Dread(data, H5T_NATIVE_DOUBLE, memory, space, dxpl_, dst) >= 0;
    }

    bool finish(hid_t data, hid_t space, bool writing)
    {
        double unused = 0.0;
        bool ok = H5Sselect_none(space) >= 0;
        while (remaining_ > 0) {
            ok = transfer(data, empty_, space, writing ? &unused : nullptr, &unused) && ok;
        }
        return ok;
    }

    amrex::Gpu::PinnedVector<double> buffer;

private:
    Handle dxpl_;
    Handle empty_;
    int remaining_ = 0;
};

bool transfer_box(hid_t data, hid_t space, const amrex::Box& box, const amrex::Box& storage,
                  const amrex::Box& domain, const amrex::Box& owned, const double* src, double* dst,
                  std::uint64_t& sum, FieldTransfer& io)
{
    const auto shape = kji(storage.length());
    Handle memory(H5Screate_simple(3, shape.data(), nullptr), H5Sclose);
    if (memory < 0) {
        return false;
    }
    // Host fields already have the memory layout of the HDF5 selection.
    // Only GPU builds stage the current Box, reusing capacity across Boxes.
#ifdef AMREX_USE_GPU
    auto& buffer = io.buffer;
    buffer.resize(storage.numPts());
    if (src) {
        amrex::Gpu::dtoh_memcpy(buffer.data(), src, buffer.size() * sizeof(double));
    } else {
        // The hyperslab fills valid points only. Never restore stale halo bytes.
        std::fill_n(buffer.data(), buffer.size(), 0.0);
    }
    const double* host = buffer.data();
    double* target = buffer.data();
#else
    const double* host = src ? src : dst;
    double* target = dst;
#endif
    const auto region = box & domain;
    const auto count = kji(region.length());
    if (!select(memory, region.smallEnd() - storage.smallEnd(), count)
        || !select(space, region.smallEnd(), count)) {
        return false;
    }
    if (!io.transfer(data, memory, space, src ? host : nullptr, target)) {
        return false;
    }
    for (int k = owned.smallEnd(2); k <= owned.bigEnd(2); ++k) {
        for (int j = owned.smallEnd(1); j <= owned.bigEnd(1); ++j) {
            for (int i = owned.smallEnd(0); i <= owned.bigEnd(0); ++i) {
                const amrex::IntVect cell(i, j, k);
                const double value = host[storage.index(cell)];
                if (!std::isfinite(value)) {
                    return false;
                }
                sum += contribution(value, domain.index(cell));
            }
        }
    }
    if (dst) {
        // Periodic upper faces are aliases of the plane at index zero.
        for (int d = 0; d < 3; ++d) {
            if (box.bigEnd(d) > domain.bigEnd(d)) {
                auto plane = box;
                plane.setSmall(d, box.bigEnd(d));
                auto lo = plane.smallEnd();
                lo[d] = 0;
                const auto slab = kji(plane.length());
                if (!select(memory, plane.smallEnd() - storage.smallEnd(), slab)
                    || !select(space, lo, slab)
                    || !io.transfer(data, memory, space, nullptr, target)) {
                    return false;
                }
            }
        }
#ifdef AMREX_USE_GPU
        amrex::Gpu::htod_memcpy(dst, target, buffer.size() * sizeof(double));
#endif
    }
    return true;
}

std::uint64_t field(FieldTransfer& io, hid_t file, const char* name, const amrex::Geometry& geom,
                    const amrex::MultiFab* src, amrex::MultiFab* dst, int face = -1,
                    int component = 0)
{
    const bool writing = src != nullptr;
    const auto& values = writing ? *src : *dst;
    auto domain = geom.Domain();
    if (face >= 0) {
        domain.surroundingNodes(face);
        if (geom.isPeriodic(face)) {
            domain.growHi(face, -1);
        }
    }
    const auto shape = kji(domain.length());
    Handle data(dataset(file, name, H5T_IEEE_F64LE, 3, shape.data(), writing), H5Dclose);
    Handle space(H5Dget_space(data), H5Sclose);
    require_all(space >= 0, "field space");
    std::uint64_t sum = 0;
    bool ok = true;
    const bool read_aliases = !writing && face >= 0 && geom.isPeriodic(face);
    io.begin(values, read_aliases ? face : -1, domain);
    for (amrex::MFIter it(values); it.isValid(); ++it) {
        auto owned = it.validbox();
        // Assign each low face to its cell, plus the physical high boundary.
        if (face >= 0 && (geom.isPeriodic(face) || owned.bigEnd(face) != domain.bigEnd(face))) {
            owned.growHi(face, -1);
        }
        const double* input = writing ? (*src)[it].dataPtr(component) : nullptr;
        double* output = writing ? nullptr : (*dst)[it].dataPtr(component);
        if (!transfer_box(data, space, writing ? owned : it.validbox(), it.fabbox(), domain, owned,
                          input, output, sum, io)) {
            ok = false;
            break;
        }
    }
    require_all(io.finish(data, space, writing) && ok, "invalid field or transfer failure");
    require_all(data.close(), "field close");
#ifdef AMREX_USE_MPI
    MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_UINT64_T, MPI_SUM, pd::Communicator());
#endif
    return sum;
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

void save_fields(const Hierarchy& mesh, const FlowState& state, const Inputs& in,
                 const std::string& prefix, bool checkpoint)
{
    auto clock = state.current().clock();
    const auto path = prefix + "." + std::to_string(clock.step) + ".h5";
    std::string tmp;
    if (pd::IOProcessor()) {
        tmp = path + ".partial." + amrex::UniqueString();
    }
    amrex::BroadcastString(tmp, pd::MyProc(), pd::IOProcessorNumber(), pd::Communicator());
    Handle file(open_file(tmp, true), H5Fclose);
    try {
        header(file, in, true, checkpoint, clock);
        FieldTransfer io;
        primary(io, file, mesh.Geom(0), clock, &state.current().level(0), nullptr);
        if (!checkpoint) {
            const char* names[]{"u", "v", "w"};
            for (int d = 0; d < 3; ++d) {
                field(io, file, names[d], mesh.Geom(0), &state.velocity(0), nullptr, -1, d);
            }
        }
        require_all(H5Fflush(file, H5F_SCOPE_GLOBAL) >= 0, "file flush");
        require_all(file.close(), "file close");
        std::error_code error;
        if (pd::IOProcessor()) {
            // Atomic publication without replacing a previous completed file.
            std::filesystem::create_hard_link(tmp, path, error);
        }
        require_all(!error, "cannot publish output (path exists or filesystem error)");
    } catch (const CollectiveError&) {
        file.close();
        if (pd::IOProcessor()) {
            std::error_code ignored;
            std::filesystem::remove(tmp, ignored);
        }
        throw;
    }
    if (pd::IOProcessor()) {
        std::error_code ignored;
        std::filesystem::remove(tmp, ignored);
    }
}

void load_checkpoint(const Hierarchy& mesh, LevelFields& fields, Clock& clock, const Inputs& in)
{
    Handle file(open_file(in.run.restart, false), H5Fclose);
    header(file, in, false, true, clock);
    FieldTransfer io;
    primary(io, file, mesh.Geom(0), clock, nullptr, &fields);
    require_all(file.close(), "file close");
}

} // namespace avwis
