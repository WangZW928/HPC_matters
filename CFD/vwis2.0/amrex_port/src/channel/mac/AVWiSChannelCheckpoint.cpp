#include "AVWiSChannelCheckpoint.H"
#include "AVWiSChannelFlux.H"
#include "AVWiSChannelSlab.H"

#include <AMReX_Gpu.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <array>
#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace avwis::channel {
namespace {

constexpr std::array<char,8> magic{'A','V','W','C','H','A','N','1'};
constexpr std::uint32_t endian_marker = 0x01020304;
constexpr std::uint64_t hash_offset = 14695981039346656037ull;
constexpr std::uint64_t hash_prime = 1099511628211ull;

static_assert(sizeof(int) == 4 && sizeof(Real) == 8
              && std::numeric_limits<Real>::is_iec559,
              "Channel checkpoint requires 32-bit int and IEEE binary64 Real");

std::uint64_t add_hash(std::uint64_t hash, const void* data, std::size_t bytes)
{
    const auto* value = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
        hash = (hash^value[i])*hash_prime;
    }
    return hash;
}

struct BinaryInput {
    std::istream& file;
    std::uint64_t checksum = hash_offset;

    void data(void* value, std::size_t bytes)
    {
        file.read(static_cast<char*>(value),static_cast<std::streamsize>(bytes));
        if (!file) {
            throw std::runtime_error("Truncated channel checkpoint");
        }
        checksum = add_hash(checksum,value,bytes);
    }

    template <typename T> void operator()(T& value) { data(&value,sizeof(value)); }
};

struct BinaryOutput {
    std::ostream& file;
    std::uint64_t checksum = hash_offset;

    void data(const void* value, std::size_t bytes)
    {
        file.write(static_cast<const char*>(value),static_cast<std::streamsize>(bytes));
        checksum = add_hash(checksum,value,bytes);
    }

    template <typename T> void operator()(const T& value) { data(&value,sizeof(value)); }
};

template <typename IO>
void transfer_header(IO& io, CheckpointInfo& info, std::uint64_t& velocity_count,
                     std::uint64_t& budget_count)
{
    auto signature = magic;
    auto byte_order = endian_marker;
    io(signature);
    io(byte_order);
    if (signature != magic || byte_order != endian_marker) {
        throw std::runtime_error("Unsupported channel checkpoint format or byte order");
    }

    auto& o = info.options;
    auto& s = info.state;
    io(o.nx);
    io(o.ny);
    io(o.nz);
    io(o.lx);
    io(o.lz);
    io(o.stretch);
    io(o.retau);
    io(o.cs);
    io(o.dt);
    io(o.perturbation);
    io(o.seed);
    io(o.spinup);
    io(o.sample_interval);
    std::uint32_t flags = (o.laminar ? 1u : 0u) | (o.integrate_budget ? 2u : 0u);
    io(flags);
    o.laminar = (flags&1u) != 0;
    o.integrate_budget = (flags&2u) != 0;
    io(s.run_id);
    io(s.step);
    io(s.sample_step);
    io(s.sample_index);
    io(velocity_count);
    io(budget_count);

    if (flags > 3u || s.run_id == 0 || s.step < 0
        || o.sample_interval < 0 || o.spinup < 0
        || (o.integrate_budget && o.sample_interval == 0)) {
        throw std::runtime_error("Invalid channel checkpoint header");
    }
    const int max_dimension = std::numeric_limits<int>::max()-2;
    if (o.nx < 4 || o.ny < 4 || o.nz < 4
        || o.nx > max_dimension || o.ny > max_dimension || o.nz > max_dimension
        || std::uint64_t(o.nx)*o.nz > std::uint64_t(std::numeric_limits<int>::max()/o.ny)) {
        throw std::runtime_error("Invalid channel checkpoint dimensions");
    }
    const std::uint64_t expected_velocity = 3*std::uint64_t(o.nx+2)*(o.ny+2)*(o.nz+2);
    const std::uint64_t expected_budget = o.integrate_budget ? 3*std::uint64_t(o.nx)*(o.ny+1)*o.nz : 0;
    if (velocity_count != expected_velocity || budget_count != expected_budget) {
        throw std::runtime_error("Channel checkpoint payload count disagrees with its dimensions");
    }
    const int index = o.sample_interval > 0 && s.step >= o.spinup
        ? (s.step-o.spinup)/o.sample_interval : -1;
    const int sample_step = index >= 0 ? o.spinup+index*o.sample_interval : -1;
    if (s.sample_index != index || s.sample_step != sample_step) {
        throw std::runtime_error("Inconsistent sample window in channel checkpoint");
    }
}

bool matching_options(const Options& a, const Options& b)
{
    return a.nx == b.nx && a.ny == b.ny && a.nz == b.nz
        && a.lx == b.lx && a.lz == b.lz && a.stretch == b.stretch
        && a.retau == b.retau && a.cs == b.cs && a.dt == b.dt
        && a.perturbation == b.perturbation && a.seed == b.seed
        && a.spinup == b.spinup && a.sample_interval == b.sample_interval
        && a.laminar == b.laminar && a.integrate_budget == b.integrate_budget;
}

void require_readable(std::ifstream& file, const std::string& path)
{
    if (!file) {
        throw std::runtime_error("Cannot open channel checkpoint "+path);
    }
}

void validate_payload_size(std::ifstream& file, std::uint64_t count)
{
    const auto begin = file.tellg();
    file.seekg(0,std::ios::end);
    const auto end = file.tellg();
    if (!file || begin < 0 || end < begin
        || std::uint64_t(end-begin) != count*sizeof(Real)+sizeof(std::uint64_t)) {
        throw std::runtime_error("Invalid channel checkpoint payload size");
    }
    file.seekg(begin);
}

void skip_field(BinaryInput& in, std::uint64_t count)
{
    std::array<Real,8192> scratch;
    while (count > 0) {
        const std::uint64_t chunk = std::min<std::uint64_t>(count,scratch.size());
        in.data(scratch.data(),chunk*sizeof(Real));
        count -= chunk;
    }
}

void write_field(BinaryOutput& out, std::vector<Real>& host, const amrex::FArrayBox& fab)
{
    const auto* field = fab.dataPtr();
    host.resize(fab.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost,field,field+fab.size(),host.begin());
    out.data(host.data(),host.size()*sizeof(Real));
}

class PendingChannelFile {
public:
    explicit PendingChannelFile(const std::string& path)
        : path_(path), temporary_(path+".tmp."+std::to_string(new_channel_id())),
          file_(temporary_,std::ios::out|std::ios::binary)
    {
        if (!file_) {
            throw std::runtime_error("Cannot create channel output "+temporary_);
        }
        file_.exceptions(std::ios::failbit|std::ios::badbit);
    }

    ~PendingChannelFile()
    {
        if (!published_) {
            std::error_code ignored;
            std::filesystem::remove(temporary_,ignored);
        }
    }

    std::ostream& stream() { return file_; }

    void publish()
    {
        file_.close();
        std::filesystem::rename(temporary_,path_);
        published_ = true;
    }

private:
    std::string path_, temporary_;
    std::ofstream file_;
    bool published_ = false;
};

template <typename Function>
void capture_io_error(std::exception_ptr& failure, Function&& operation)
{
    if (amrex::ParallelDescriptor::IOProcessor() && !failure) {
        try {
            operation();
        } catch (...) {
            failure = std::current_exception();
        }
    }
}

void check_io_error(const std::exception_ptr& failure)
{
#ifdef AMREX_USE_MPI
    const auto comm = amrex::ParallelDescriptor::Communicator();
    const int writer = amrex::ParallelDescriptor::IOProcessorNumber();
    int failed = failure ? 1 : 0;
    BL_MPI_REQUIRE(MPI_Bcast(&failed,1,MPI_INT,writer,comm));
    if (failed) {
        std::array<char,1024> message{};
        if (failure) {
            try {
                std::rethrow_exception(failure);
            } catch (const std::exception& error) {
                const std::string_view details(error.what());
                std::copy_n(details.data(),std::min(details.size(),message.size()-1),
                            message.data());
            } catch (...) {
                constexpr std::string_view details = "Channel checkpoint I/O failure";
                std::copy(details.begin(),details.end(),message.begin());
            }
        }
        BL_MPI_REQUIRE(MPI_Bcast(message.data(),message.size(),MPI_CHAR,writer,comm));
        throw std::runtime_error(message.data());
    }
#else
    if (failure) {
        std::rethrow_exception(failure);
    }
#endif
}

struct Payload {
    CheckpointInfo info;
    std::uint64_t velocity_count = 0;
    std::uint64_t budget_count = 0;
};

Payload read_slab_header(const std::string& path, std::ifstream& file, BinaryInput& in)
{
    // Fixed AVWCHAN1 representation, including signature and trailing counts.
    constexpr auto bytes = magic.size()+10*sizeof(std::uint32_t)+7*sizeof(Real)
        +4*sizeof(std::uint64_t);
    std::array<char,bytes> header{};
    std::exception_ptr failure;
    capture_io_error(failure,[&]() {
        file.open(path,std::ios::binary);
        require_readable(file,path);
        in.data(header.data(),header.size());
    });
    check_io_error(failure);
#ifdef AMREX_USE_MPI
    BL_MPI_REQUIRE(MPI_Bcast(header.data(),header.size(),MPI_BYTE,
                              amrex::ParallelDescriptor::IOProcessorNumber(),
                              amrex::ParallelDescriptor::Communicator()));
#endif
    std::istringstream stream(std::string(header.data(),header.size()));
    BinaryInput serialized{stream};
    Payload payload;
    transfer_header(serialized,payload.info,payload.velocity_count,payload.budget_count);
    capture_io_error(failure,[&]() {
        validate_payload_size(file,payload.velocity_count+payload.budget_count);
    });
    check_io_error(failure);
    return payload;
}

struct SlabSlice {
    std::int64_t offset;
    int owner;
    int length;
    int rank_offset;
};

template <typename IO, typename Fab>
void transfer_slab_field(IO& io, Fab& fab, const Options& options, const ChannelSlab& slab,
                         bool velocity)
{
    constexpr bool reading = std::is_same_v<IO,BinaryInput>;
    // Counts and displacements are in Real elements and stay below MPI's int
    // limit even when a checkpoint's component or plane exceeds that limit.
    constexpr int block_capacity = 1024*1024;
    const int width = options.nx+(velocity ? 2 : 0);
    const int y_length = options.ny+(velocity ? 2 : 1);
    const int z_length = options.nz+(velocity ? 2 : 0);
    const int first = velocity ? -1 : 0;
    const std::int64_t plane = std::int64_t(width)*y_length;
    const std::int64_t component = plane*z_length;
    const int capacity = static_cast<int>(std::min<std::int64_t>(component,block_capacity));

    const int rank = slab.rank();
    const int ranks = slab.ranks();
    const bool writer = amrex::ParallelDescriptor::IOProcessor();
    std::vector<std::int64_t> rank_starts(ranks+1,0);
    for (int r = 1; r < ranks; ++r) {
        rank_starts[r] = std::int64_t(slab.boundary(r)-first)*width;
    }
    rank_starts.back() = plane;
    const auto& box = fab.box();
    const int first_owned = static_cast<int>(rank_starts[rank]/width)+first;
    const int end_owned = static_cast<int>(rank_starts[rank+1]/width)+first;
    if (fab.nComp() != 3 || box.length(x) != width || box.length(z) != z_length
        || box.smallEnd(x) != first || box.smallEnd(z) != first
        || box.smallEnd(y) > first_owned || box.bigEnd(y) < end_owned-1) {
        throw std::runtime_error("Channel checkpoint slab size differs from its mesh");
    }

    std::vector<int> lengths(ranks), displacements(ranks);
    std::vector<SlabSlice> slices;
    amrex::Gpu::PinnedVector<Real> local;
    std::vector<Real> packed(writer && slab.split() ? capacity : 0);
    std::vector<Real> ordered(writer && slab.split() ? capacity : 0);
    std::exception_ptr failure;
    for (int c = 0; c < 3; ++c) {
        auto* field = fab.dataPtr(c);
        for (std::int64_t start = 0; start < component; start += capacity) {
            const auto end = std::min(start+capacity,component);
            std::fill(lengths.begin(),lengths.end(),0);
            slices.clear();
            // The file is z-major, then y and x within each z plane. MPI
            // transfers the same slices grouped by their owning y slab.
            for (auto offset = start; offset < end;) {
                const auto in_plane = offset%plane;
                const int owner = static_cast<int>(std::upper_bound(rank_starts.begin(),
                    rank_starts.end(),in_plane)-rank_starts.begin()-1);
                const int length = static_cast<int>(std::min(end-offset,
                                                             rank_starts[owner+1]-in_plane));
                slices.push_back({offset,owner,length,lengths[owner]});
                lengths[owner] += length;
                offset += length;
            }
            for (int r = 1; r < ranks; ++r) {
                displacements[r] = displacements[r-1]+lengths[r-1];
            }
            local.resize(lengths[rank]);
            const auto bytes = static_cast<std::size_t>(end-start)*sizeof(Real);

            if constexpr (reading) {
                capture_io_error(failure,[&]() {
                    if (slab.split()) {
                        io.data(ordered.data(),bytes);
                        for (const auto& slice : slices) {
                            std::copy_n(ordered.data()+(slice.offset-start),slice.length,
                                        packed.data()+displacements[slice.owner]+slice.rank_offset);
                        }
                    } else {
                        io.data(local.data(),bytes);
                    }
                });
#ifdef AMREX_USE_MPI
                if (slab.split()) {
                    BL_MPI_REQUIRE(MPI_Scatterv(packed.data(),lengths.data(),displacements.data(),
                        MPI_DOUBLE,local.data(),lengths[rank],MPI_DOUBLE,
                        amrex::ParallelDescriptor::IOProcessorNumber(),
                        amrex::ParallelDescriptor::Communicator()));
                }
#endif
            }

            for (const auto& slice : slices) {
                if (slice.owner != rank) {
                    continue;
                }
                const auto z_index = slice.offset/plane;
                const auto y_base = z_index*box.length(y)+first-box.smallEnd(y);
                const auto local_offset = y_base*width+slice.offset%plane;
                auto* data = field+local_offset;
                auto* host = local.data()+slice.rank_offset;
                if constexpr (reading) {
                    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice,host,host+slice.length,data);
                } else {
                    amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost,data,data+slice.length,host);
                }
            }
            amrex::Gpu::streamSynchronize();

            if constexpr (!reading) {
#ifdef AMREX_USE_MPI
                if (slab.split()) {
                    BL_MPI_REQUIRE(MPI_Gatherv(local.data(),lengths[rank],MPI_DOUBLE,
                        packed.data(),lengths.data(),displacements.data(),MPI_DOUBLE,
                        amrex::ParallelDescriptor::IOProcessorNumber(),
                        amrex::ParallelDescriptor::Communicator()));
                }
#endif
                capture_io_error(failure,[&]() {
                    if (slab.split()) {
                        for (const auto& slice : slices) {
                            std::copy_n(packed.data()+displacements[slice.owner]+slice.rank_offset,
                                        slice.length,ordered.data()+(slice.offset-start));
                        }
                        io.data(ordered.data(),bytes);
                    } else {
                        io.data(local.data(),bytes);
                    }
                });
            }
        }
    }
    // Finish the transfers even after a file error so no peer is stranded
    // inside a scatter or gather before the failure becomes collective.
    check_io_error(failure);
}

} // namespace

std::uint64_t new_channel_id()
{
    std::random_device random;
    const auto clock = std::chrono::system_clock::now().time_since_epoch().count();
    const std::uint64_t id = (std::uint64_t{random()} << 32)^random()^std::uint64_t(clock);
    return id == 0 ? 1 : id;
}

void publish_channel_file(const std::string& path,
                          const std::function<void(std::ostream&)>& write)
{
    PendingChannelFile file(path);
    write(file.stream());
    file.publish();
}

CheckpointInfo inspect_checkpoint(const std::string& path)
{
    std::ifstream file(path,std::ios::binary);
    require_readable(file,path);

    BinaryInput in{file};
    CheckpointInfo info;
    std::uint64_t velocity_count = 0;
    std::uint64_t budget_count = 0;
    transfer_header(in,info,velocity_count,budget_count);
    validate_payload_size(file,velocity_count+budget_count);
    return info;
}

CheckpointState read_checkpoint(const std::string& path, const Options& expected,
                                amrex::FArrayBox& velocity, amrex::FArrayBox* budget)
{
    std::ifstream file(path,std::ios::binary);
    require_readable(file,path);
    BinaryInput in{file};
    CheckpointInfo info;
    std::uint64_t velocity_count = 0;
    std::uint64_t budget_count = 0;
    transfer_header(in,info,velocity_count,budget_count);
    validate_payload_size(file,velocity_count+budget_count);

    if (!matching_options(expected,info.options)) {
        throw std::runtime_error("Restart configuration differs from channel checkpoint");
    }
    const amrex::Box velocity_box({-1,-1,-1},{expected.nx,expected.ny,expected.nz});
    const amrex::Box budget_box({0,0,0},{expected.nx-1,expected.ny,expected.nz-1});
    const std::uint64_t expected_budget = expected.integrate_budget
        ? 3*std::uint64_t(budget_box.numPts()) : 0;
    if (velocity.box() != velocity_box || velocity.nComp() != 3
        || velocity_count != std::uint64_t(velocity.size())
        || budget_count != expected_budget
        || (budget != nullptr && (budget->box() != budget_box || budget->nComp() != 3
                                 || budget_count != std::uint64_t(budget->size())))) {
        throw std::runtime_error("Channel checkpoint size differs from its mesh");
    }

    std::vector<Real> velocity_host(velocity_count);
    in.data(velocity_host.data(),velocity_count*sizeof(Real));
    std::vector<Real> budget_host;
    if (budget_count > 0) {
        if (budget == nullptr) {
            skip_field(in,budget_count);
        } else {
            budget_host.resize(budget_count);
            in.data(budget_host.data(),budget_count*sizeof(Real));
        }
    }
    std::uint64_t saved_checksum = 0;
    file.read(reinterpret_cast<char*>(&saved_checksum),sizeof(saved_checksum));
    if (!file || saved_checksum != in.checksum) {
        throw std::runtime_error("Invalid channel checkpoint checksum");
    }

    amrex::Gpu::copy(amrex::Gpu::hostToDevice,velocity_host.begin(),velocity_host.end(),
                     velocity.dataPtr());
    if (budget != nullptr) {
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,budget_host.begin(),budget_host.end(),
                         budget->dataPtr());
    }
    return info.state;
}

void write_checkpoint(const std::string& path, const Options& options, CheckpointState state,
                      const amrex::FArrayBox& velocity, const amrex::FArrayBox* budget)
{
    publish_channel_file(path,[&](std::ostream& file) {
        BinaryOutput out{file};
        CheckpointInfo info{options,state};
        std::uint64_t velocity_count = velocity.size();
        std::uint64_t budget_count = budget == nullptr ? 0 : budget->size();
        transfer_header(out,info,velocity_count,budget_count);
        std::vector<Real> host;
        write_field(out,host,velocity);
        if (budget != nullptr) {
            write_field(out,host,*budget);
        }
        file.write(reinterpret_cast<const char*>(&out.checksum),sizeof(out.checksum));
    });
}

CheckpointInfo inspect_slab_checkpoint(const std::string& path)
{
    std::ifstream file;
    BinaryInput in{file};
    return read_slab_header(path,file,in).info;
}

CheckpointState read_slab_checkpoint(const std::string& path, const Options& expected,
                                     ChannelSlab& slab)
{
    std::ifstream file;
    BinaryInput in{file};
    const auto payload = read_slab_header(path,file,in);
    if (!matching_options(expected,payload.info.options)) {
        throw std::runtime_error("Restart configuration differs from channel checkpoint");
    }
    if ((slab.budget() != nullptr) != expected.integrate_budget) {
        throw std::runtime_error("Restart budget allocation differs from channel checkpoint");
    }

    transfer_slab_field(in,slab.velocity(),expected,slab,true);
    if (slab.budget() != nullptr) {
        transfer_slab_field(in,*slab.budget(),expected,slab,false);
    }

    std::exception_ptr failure;
    capture_io_error(failure,[&]() {
        std::uint64_t saved_checksum = 0;
        file.read(reinterpret_cast<char*>(&saved_checksum),sizeof(saved_checksum));
        if (!file || saved_checksum != in.checksum) {
            throw std::runtime_error("Invalid channel checkpoint checksum");
        }
    });
    check_io_error(failure);
    return payload.info.state;
}

void write_slab_checkpoint(const std::string& path, const Options& options,
                           CheckpointState state, ChannelSlab& slab)
{
    if ((slab.budget() != nullptr) != options.integrate_budget) {
        throw std::runtime_error("Checkpoint budget allocation differs from channel options");
    }

    std::optional<PendingChannelFile> file;
    std::exception_ptr failure;
    capture_io_error(failure,[&]() { file.emplace(path); });
    check_io_error(failure);
    std::ostream unused(nullptr);
    BinaryOutput out{file ? file->stream() : unused};
    capture_io_error(failure,[&]() {
        CheckpointInfo info{options,state};
        std::uint64_t velocity_count = 3*std::uint64_t(options.nx+2)*(options.ny+2)*(options.nz+2);
        std::uint64_t budget_count = options.integrate_budget
            ? 3*std::uint64_t(options.nx)*(options.ny+1)*options.nz : 0;
        transfer_header(out,info,velocity_count,budget_count);
    });
    check_io_error(failure);

    transfer_slab_field(out,slab.velocity(),options,slab,true);
    if (slab.budget() != nullptr) {
        transfer_slab_field(out,*slab.budget(),options,slab,false);
    }
    capture_io_error(failure,[&]() {
        out.file.write(reinterpret_cast<const char*>(&out.checksum),sizeof(out.checksum));
        file->publish();
    });
    check_io_error(failure);
}

} // namespace avwis::channel
