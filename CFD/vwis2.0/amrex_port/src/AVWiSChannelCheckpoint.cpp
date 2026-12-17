#include "AVWiSChannelCheckpoint.H"

#include <AMReX_Gpu.H>

#include <array>
#include <chrono>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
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
    const std::string temporary = path+".tmp."+std::to_string(new_channel_id());
    std::ofstream file(temporary,std::ios::out|std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot create channel output "+temporary);
    }
    file.exceptions(std::ios::failbit|std::ios::badbit);
    write(file);
    file.close();
    std::filesystem::rename(temporary,path);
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

} // namespace avwis::channel
