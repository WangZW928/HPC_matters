#include "AVWiSLegacyGrid.H"
#include "AVWiSPlot3DGrid.H"

#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {
using amrex::Real;
using Index = amrex::GpuArray<int,3>;
using Translation = amrex::GpuArray<amrex::GpuArray<Real,3>,3>;

std::size_t node_count(amrex::Array<int,3> const& counts)
{
    std::size_t n = 1;
    for (int count : counts) {
        if (count < 2 || count >= std::numeric_limits<int>::max()-1 ||
            n > std::vector<Real>().max_size()/3/static_cast<std::size_t>(count)) {
            throw std::runtime_error("invalid legacy node counts");
        }
        n *= count;
    }
    return n;
}

template<class T>
T read(std::istream& input, bool binary)
{
    T value{};
    if (binary) input.read(reinterpret_cast<char*>(&value),sizeof(T));
    else input >> value;
    if (!input) throw std::runtime_error("truncated or malformed legacy grid");
    return value;
}

std::vector<Real> read_nodes(std::string const& path, LegacyGridFormat format, Real length,
                             amrex::Array<int,3>& counts)
{
    static_assert(sizeof(std::int32_t) == 4 && sizeof(double) == 8, "legacy binary uses 32-bit integers and 64-bit doubles");
    if (format != LegacyGridFormat::Text && format != LegacyGridFormat::NativeBinary &&
        format != LegacyGridFormat::SeparableXYZ) {
        throw std::runtime_error("unknown legacy grid format");
    }
    if (!(length > 0) || !std::isfinite(length)) throw std::runtime_error("invalid characteristic length");
    bool const binary = format == LegacyGridFormat::NativeBinary;
    bool const xyz = format == LegacyGridFormat::SeparableXYZ;
    std::ifstream input(path,binary ? std::ios::binary : std::ios::in);
    if (!input) throw std::runtime_error("cannot open legacy grid");
    if (!xyz && read<std::int32_t>(input,binary) != 1) {
        throw std::runtime_error("legacy grid must contain exactly one block");
    }
    for (int& value : counts) value = read<std::int32_t>(input,binary);
    auto const n = node_count(counts);
    auto const payload = input.tellg();
    input.seekg(0,std::ios::end);
    auto const end = input.tellg();
    input.seekg(payload);
    if (payload < 0 || end < payload || !input) {
        throw std::runtime_error("cannot determine legacy grid payload size");
    }
    auto const bytes = static_cast<std::uintmax_t>(end-payload);
    auto const tokens = xyz ? 3*(static_cast<std::uintmax_t>(counts[0])+counts[1]+counts[2]) : 3*n;
    // Text tokens require at least one byte each and separators. Native
    // binary values have a fixed width. Check before allocating node storage.
    if (tokens > (binary ? bytes/sizeof(double) : bytes/2+bytes%2)) {
        throw std::runtime_error("legacy grid payload is too short for declared node counts");
    }
    auto const coordinate = [&]() {
        Real const value = read<double>(input,binary)/length;
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite legacy grid coordinate");
        return value == 0 ? Real(0) : value;
    };

    std::vector<Real> nodes;
    if (xyz) {
        nodes.reserve(static_cast<std::size_t>(counts[0])+counts[1]+counts[2]);
        for (int d = 0; d < 3; ++d) {
            for (int i = 0; i < counts[d]; ++i) {
                for (int c = 0; c < 3; ++c) {
                    Real const value = coordinate();
                    if (d == c) nodes.push_back(value);
                }
            }
        }
    } else {
        nodes.resize(3*n);
        for (Real& value : nodes) value = coordinate();
    }
    if (!binary) input >> std::ws;
    if (input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("unexpected trailing data in legacy grid");
    }
    return nodes;
}

template<class T>
void broadcast(T* data, std::size_t count, int root)
{
    constexpr std::size_t maximum = std::numeric_limits<int>::max()-1;
    for (std::size_t offset = 0; offset < count;) {
        auto const amount = std::min(maximum,count-offset);
        amrex::ParallelDescriptor::Bcast(data+offset,amount,root);
        offset += amount;
    }
}

std::string identity(amrex::Array<int,3> const& counts, std::vector<Real> const& nodes, bool separable,
                     std::vector<LegacyGridBlock> const& blocks)
{
    // FNV-1a over a fixed byte order and normalized IEEE double coordinates.
    std::uint64_t hash = 14695981039346656037ULL;
    auto const append = [&](std::uint64_t value) {
        for (int byte = 0; byte < 8; ++byte) {
            hash ^= value & 0xff;
            hash *= 1099511628211ULL;
            value >>= 8;
        }
    };
    for (int count : counts) append(count);
    auto const append_coordinate = [&](Real value) {
        double const coordinate = value;
        std::uint64_t bits;
        std::memcpy(&bits,&coordinate,sizeof(bits));
        append(bits);
    };
    if (separable) {
        std::size_t begin = 0;
        for (int c = 0; c < 3; ++c) {
            for (int k = 0; k < counts[2]; ++k) {
                for (int j = 0; j < counts[1]; ++j) {
                    for (int i = 0; i < counts[0]; ++i) {
                        int const index[]{i,j,k};
                        append_coordinate(nodes[begin+index[c]]);
                    }
                }
            }
            begin += counts[c];
        }
    } else {
        for (Real value : nodes) append_coordinate(value);
    }
    if (!blocks.empty()) {
        append(blocks.size());
        for (auto const& block : blocks) {
            for (int n : block.node_counts) append(n);
            for (int n : block.lower) append(n);
            for (int axis : block.axes) append(static_cast<std::uint64_t>(axis));
        }
    }
    std::ostringstream output;
    output << "vwis-node-fnv1a64-" << std::hex << std::setw(16) << std::setfill('0') << hash;
    return output.str();
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
std::size_t offset(Index const& i, Index const& counts)
{
    return i[0]+static_cast<std::size_t>(counts[0])*(i[1]+static_cast<std::size_t>(counts[1])*i[2]);
}

Translation periodic_translation(std::vector<Real> const& nodes, Index const& counts, Index const& periodic)
{
    std::size_t const n = static_cast<std::size_t>(counts[0])*counts[1]*counts[2];
    Real span = 0;
    for (int c = 0; c < 3; ++c) {
        auto const first = nodes.begin()+c*n;
        auto const extremes = std::minmax_element(first,first+n);
        span = std::max(span,*extremes.second-*extremes.first);
    }
    Translation shift{};
    for (int d = 0; d < 3; ++d) {
        if (!periodic[d]) continue;
        Index end{};
        end[d] = counts[d]-1;
        auto const high = offset(end,counts);
        for (int c = 0; c < 3; ++c) shift[d][c] = nodes[c*n+high]-nodes[c*n];
        for (int k = 0; k < counts[2]; ++k) {
            for (int j = 0; j < counts[1]; ++j) {
                for (int i = 0; i < counts[0]; ++i) {
                    Index const low{i,j,k};
                    if (low[d] != 0) continue;
                    auto upper = low;
                    upper[d] = end[d];
                    auto const lo = offset(low,counts);
                    auto const hi = offset(upper,counts);
                    for (int c = 0; c < 3; ++c) {
                        Real const a = nodes[c*n+lo], b = nodes[c*n+hi];
                        Real const tolerance = 1e-10*span + 32*std::numeric_limits<Real>::epsilon()*
                            std::max(std::abs(a),std::abs(b));
                        if (std::abs((b-a)-shift[d][c]) > tolerance) {
                            throw std::runtime_error("legacy grid periodic node planes are not translations");
                        }
                    }
                }
            }
        }
    }
    return shift;
}

struct Extension {
    int low, next, periods;
    Real weight;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Extension extension(int i, int last, bool periodic)
{
    if (i >= 0 && i <= last) return {i,i,0,0};
    if (periodic) {
        int wrap = i%last;
        if (wrap < 0) wrap += last;
        return {wrap,wrap,(i-wrap)/last,0};
    }
    return i < 0 ? Extension{0,1,0,Real(i)} :
                   Extension{last,last-1,0,Real(last-i)};
}
}

LegacyGridMapping::LegacyGridMapping(std::string const& path, LegacyGridFormat format, Real length,
                                     std::string const& topology_path)
{
    auto const root = amrex::ParallelDescriptor::IOProcessorNumber();
    int separable = format == LegacyGridFormat::SeparableXYZ;
    broadcast(&separable,1,root);
    m_separable = separable != 0;
    std::string error;
    if (amrex::ParallelDescriptor::IOProcessor()) {
        try {
            bool const multiblock = format == LegacyGridFormat::Plot3DText ||
                                    format == LegacyGridFormat::Plot3DFortran;
            if (multiblock != !topology_path.empty()) {
                throw std::runtime_error("Plot3D requires a topology file and legacy single-block formats do not use one");
            }
            m_nodes = multiblock ? assemble_plot3d_grid(path,topology_path,format,length,m_counts,m_blocks) :
                                   read_nodes(path,format,length,m_counts);
        } catch (std::exception const& failure) {
            error = path+": "+failure.what();
        }
    }
    int error_size = static_cast<int>(error.size());
    broadcast(&error_size,1,root);
    if (error_size) {
        error.resize(error_size);
        broadcast(error.data(),error.size(),root);
        throw std::runtime_error(error);
    }
    broadcast(m_counts.data(),m_counts.size(),root);
    auto block_count = static_cast<int>(m_blocks.size());
    broadcast(&block_count,1,root);
    int allocation_failed = 0;
    if (!amrex::ParallelDescriptor::IOProcessor()) {
        try {
            auto const compact_size = static_cast<std::size_t>(m_counts[0])+m_counts[1]+m_counts[2];
            m_nodes.resize(m_separable ? compact_size : 3*node_count(m_counts));
            m_blocks.resize(block_count);
        } catch (std::exception const&) {
            allocation_failed = 1;
        }
    }
    amrex::ParallelDescriptor::ReduceIntMax(allocation_failed);
    if (allocation_failed) throw std::runtime_error("cannot allocate legacy grid on every rank");
    broadcast(m_nodes.data(),m_nodes.size(),root);
    for (auto& block : m_blocks) {
        broadcast(block.node_counts.data(),block.node_counts.size(),root);
        broadcast(block.lower.data(),block.lower.size(),root);
        broadcast(block.axes.data(),block.axes.size(),root);
    }
    m_fingerprint = identity(m_counts,m_nodes,m_separable,m_blocks);
}

amrex::IntVect LegacyGridMapping::cell_counts() const
{
    return {m_counts[0]-1,m_counts[1]-1,m_counts[2]-1};
}

std::string LegacyGridMapping::id() const
{
    return m_blocks.empty() ? "legacy_grid" : "legacy_plot3d";
}

void LegacyGridMapping::fill_nodes(amrex::MultiFab& target, LogicalGrid const& logical) const
{
    if (logical.cell_domain.length() != cell_counts() || target.nComp() != 3 ||
        !target.ixType().nodeCentered() ||
        target.boxArray().minimalBox() != amrex::surroundingNodes(logical.cell_domain)) {
        throw std::invalid_argument("legacy grid node counts do not match the logical domain and node layout");
    }
    Index const counts{m_counts[0],m_counts[1],m_counts[2]};
    Index const low{logical.cell_domain.smallEnd(0),logical.cell_domain.smallEnd(1),logical.cell_domain.smallEnd(2)};
    Index const periodic{logical.periodic[0],logical.periodic[1],logical.periodic[2]};
    bool const separable = m_separable;
    Translation shift{};
    if (separable) {
        std::size_t begin = 0;
        for (int d = 0; d < 3; ++d) {
            if (periodic[d]) shift[d][d] = m_nodes[begin+counts[d]-1]-m_nodes[begin];
            begin += counts[d];
        }
    } else {
        shift = periodic_translation(m_nodes,counts,periodic);
    }
    std::size_t const n = static_cast<std::size_t>(counts[0])*counts[1]*counts[2];
    amrex::GpuArray<std::size_t,3> const axes{0,static_cast<std::size_t>(counts[0]),
        static_cast<std::size_t>(counts[0])+counts[1]};
    amrex::Gpu::DeviceVector<Real> device;
    auto const* coords = m_nodes.data();
    if (amrex::Gpu::inLaunchRegion()) {
        device.resize(m_nodes.size());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,m_nodes.begin(),m_nodes.end(),device.begin());
        coords = device.data();
    }
    for (amrex::MFIter mfi(target); mfi.isValid(); ++mfi) {
        auto const output = target.array(mfi);
        amrex::ParallelFor(mfi.fabbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            Extension const e[]{extension(i-low[0],counts[0]-1,periodic[0]),
                                extension(j-low[1],counts[1]-1,periodic[1]),
                                extension(k-low[2],counts[2]-1,periodic[2])};
            for (int c = 0; c < 3; ++c) {
                Real value = 0;
                if (separable) {
                    value = coords[axes[c]+e[c].low]*(1-e[c].weight)+coords[axes[c]+e[c].next]*e[c].weight;
                }
                for (int corner = 0; !separable && corner < 8; ++corner) {
                    Index at{};
                    Real weight = 1;
                    for (int d = 0; d < 3; ++d) {
                        bool const next = (corner & (1<<d)) != 0;
                        at[d] = next ? e[d].next : e[d].low;
                        weight *= next ? e[d].weight : 1-e[d].weight;
                    }
                    if (weight != 0) value += weight*coords[c*n+offset(at,counts)];
                }
                for (int d = 0; d < 3; ++d) value += e[d].periods*shift[d][c];
                output(i,j,k,c) = value;
            }
        });
    }
    amrex::Gpu::streamSynchronize();
}
