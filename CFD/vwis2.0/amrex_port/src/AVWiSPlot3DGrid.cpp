#include "AVWiSPlot3DGrid.H"

#include <AMReX_BoxArray.H>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace {
using Index = amrex::Array<int,3>;
using Real = amrex::Real;
using Size = std::size_t;

Size checked_product(Index const& dimensions)
{
    Size count = 1;
    for (int length : dimensions) {
        if (length < 1 || count > std::vector<Real>().max_size()/3/static_cast<Size>(length)) {
            throw std::runtime_error("invalid or oversized Plot3D dimensions");
        }
        count *= length;
    }
    return count;
}

Size index(Index const& p, Index const& n)
{
    return p[0]+static_cast<Size>(n[0])*(p[1]+static_cast<Size>(n[1])*p[2]);
}

int axis(int signed_axis)
{
    if (signed_axis == 0 || signed_axis < -3 || signed_axis > 3) {
        throw std::runtime_error("Plot3D topology axes must be signed 1-based indices");
    }
    return std::abs(signed_axis)-1;
}

class Plot3DInput {
public:
    Plot3DInput(std::string const& path, bool binary)
        : m_stream(path,binary ? std::ios::binary : std::ios::in), m_binary(binary)
    {
        if (!m_stream) throw std::runtime_error("cannot open Plot3D grid");
        m_stream.seekg(0,std::ios::end);
        m_total_bytes = m_stream.tellg();
        m_stream.seekg(0);
        if (!m_stream || m_total_bytes < 0) throw std::runtime_error("cannot determine Plot3D size");
        if (m_binary) {
            auto const first = raw<std::uint32_t>();
            m_swap = first != sizeof(std::uint32_t);
            m_stream.seekg(0);
            begin_record(sizeof(std::uint32_t));
        }
    }

    int integer()
    {
        int value{};
        if (m_binary) value = raw<std::int32_t>();
        else if (!(m_stream >> value)) throw std::runtime_error("truncated Plot3D integer");
        return value;
    }

    double coordinate(Size precision)
    {
        if (m_binary) {
            if (precision == sizeof(float)) return raw<float>();
            return raw<double>();
        }
        std::string token;
        if (!(m_stream >> token)) throw std::runtime_error("truncated Plot3D coordinates");
        for (char& c : token) if (c == 'D' || c == 'd') c = 'E';
        Size used = 0;
        double const value = std::stod(token,&used);
        if (used != token.size()) throw std::runtime_error("malformed Plot3D coordinate");
        return value;
    }

    void begin_record(Size bytes)
    {
        if (m_binary && raw<std::uint32_t>() != bytes) {
            throw std::runtime_error("unexpected Plot3D Fortran record header");
        }
    }

    void finish_record(Size bytes) { begin_record(bytes); }

    Size begin_coordinates(Size coordinate_count)
    {
        if (!m_binary) return sizeof(double);
        auto const bytes = raw<std::uint32_t>();
        if (bytes%coordinate_count != 0) throw std::runtime_error("incorrect Plot3D coordinate record length");
        auto const width = bytes/coordinate_count;
        if (width != sizeof(float) && width != sizeof(double)) {
            throw std::runtime_error("unsupported Plot3D coordinate record (requires contiguous XYZ without IBlank)");
        }
        return width;
    }

    Size remaining()
    {
        auto const pos = m_stream.tellg();
        if (pos < 0 || pos > m_total_bytes) throw std::runtime_error("truncated Plot3D file");
        return static_cast<Size>(m_total_bytes-pos);
    }

    void require_finished()
    {
        if (!m_binary) m_stream >> std::ws;
        if (m_stream.peek() != std::char_traits<char>::eof()) {
            throw std::runtime_error("trailing data in Plot3D grid");
        }
    }

private:
    template<class T>
    T raw()
    {
        char bytes[sizeof(T)];
        if (!m_stream.read(bytes,sizeof(bytes))) throw std::runtime_error("truncated Plot3D binary record");
        if (m_swap) std::reverse(bytes,bytes+sizeof(bytes));
        T value;
        std::memcpy(&value,bytes,sizeof(value));
        return value;
    }

    std::ifstream m_stream;
    std::streampos m_total_bytes{};
    bool m_binary;
    bool m_swap = false;
};

void read_topology(std::string const& path, std::vector<LegacyGridBlock>& blocks)
{
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open Plot3D block topology");
    Size count = 0;
    if (!(input >> count) || count != blocks.size()) {
        throw std::runtime_error("Plot3D topology block count mismatch");
    }
    for (auto& block : blocks) {
        for (int& v : block.lower) {
            if (!(input >> v) || v < 0) throw std::runtime_error("invalid Plot3D topology lower index");
        }
        Index seen{};
        for (int& v : block.axes) {
            if (!(input >> v)) throw std::runtime_error("missing Plot3D topology axis");
            if (seen[axis(v)]++) throw std::runtime_error("Plot3D topology axes are not a permutation");
        }
    }
    input >> std::ws;
    if (input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("trailing data in Plot3D topology");
    }
}

void validate_tiling(std::vector<LegacyGridBlock> const& blocks, Index& nodes)
{
    Index high{};
    amrex::Vector<amrex::Box> boxes;
    Size total_cells = 0;
    for (auto const& block : blocks) {
        Index end{};
        Index counts{};
        for (int d = 0; d < 3; ++d) {
            int const g = axis(block.axes[d]);
            int const cells = block.node_counts[d]-1;
            if (cells <= 0 || block.lower[g] > std::numeric_limits<int>::max()-2-cells) {
                throw std::runtime_error("invalid Plot3D block extent");
            }
            end[g] = block.lower[g]+cells;
            counts[g] = cells;
            high[g] = std::max(high[g],end[g]);
        }
        auto const cells = checked_product(counts);
        if (cells > std::numeric_limits<Size>::max()-total_cells) {
            throw std::runtime_error("oversized Plot3D block tiling");
        }
        total_cells += cells;
        boxes.emplace_back(amrex::IntVect(block.lower[0],block.lower[1],block.lower[2]),
                           amrex::IntVect(end[0]-1,end[1]-1,end[2]-1));
    }
    amrex::BoxArray const layout(boxes.data(),static_cast<int>(boxes.size()));
    if (!layout.isDisjoint()) throw std::runtime_error("overlapping Plot3D block cells");
    if (total_cells != checked_product(high)) throw std::runtime_error("gap in Plot3D Cartesian block tiling");
    nodes = {high[0]+1,high[1]+1,high[2]+1};
}

Index global_index(Index const& local, LegacyGridBlock const& block)
{
    auto global = block.lower;
    for (int d = 0; d < 3; ++d) {
        int const g = axis(block.axes[d]);
        global[g] += block.axes[d]>0 ? local[d] : block.node_counts[d]-1-local[d];
    }
    return global;
}
}

std::vector<Real> assemble_plot3d_grid(
    std::string const& path, std::string const& topology_path, LegacyGridFormat format, Real length,
    Index& nodes, std::vector<LegacyGridBlock>& blocks)
{
    if (!(length > 0) || !std::isfinite(length)) throw std::runtime_error("invalid Plot3D characteristic length");
    bool const binary = format == LegacyGridFormat::Plot3DFortran;
    Plot3DInput input(path,binary);
    int const count = input.integer();
    input.finish_record(sizeof(std::int32_t));
    Size const dimension_bytes = count > 0 ? static_cast<Size>(count)*3*sizeof(std::int32_t) : 0;
    if (count < 1 || static_cast<Size>(count) > input.remaining()/(binary ? 12 : 6)) {
        throw std::runtime_error("invalid Plot3D block count");
    }
    blocks.resize(count);
    input.begin_record(dimension_bytes);
    Size total_nodes = 0;
    for (auto& block : blocks) {
        for (int& n : block.node_counts) {
            n = input.integer();
            if (n < 2) throw std::runtime_error("Plot3D volume block needs at least two nodes per axis");
        }
        auto const n = checked_product(block.node_counts);
        if (n > std::vector<Real>().max_size()/3-total_nodes) throw std::runtime_error("oversized Plot3D mesh");
        total_nodes += n;
    }
    input.finish_record(dimension_bytes);
    if (total_nodes > input.remaining()/(binary ? 3*sizeof(float) : 6)) {
        throw std::runtime_error("Plot3D coordinate payload does not match the declared node counts");
    }
    read_topology(topology_path,blocks);
    validate_tiling(blocks,nodes);

    auto const size = checked_product(nodes);
    auto const missing = std::numeric_limits<Real>::quiet_NaN();
    std::vector<Real> assembled(3*size,missing);
    amrex::Array<Real,3> minimum, maximum, mismatches{};
    minimum.fill(std::numeric_limits<Real>::infinity());
    maximum.fill(-std::numeric_limits<Real>::infinity());
    amrex::Array<Index,3> mismatch_node{};
    Index mismatch_block{};

    for (int b = 0; b < count; ++b) {
        auto const& block = blocks[b];
        auto const n = checked_product(block.node_counts);
        auto const precision = input.begin_coordinates(3*n);
        for (int c = 0; c < 3; ++c) {
            for (int k = 0; k < block.node_counts[2]; ++k) {
                for (int j = 0; j < block.node_counts[1]; ++j) {
                    for (int i = 0; i < block.node_counts[0]; ++i) {
                        auto const point = global_index({i,j,k},block);
                        Real const value = input.coordinate(precision)/length;
                        if (!std::isfinite(value)) throw std::runtime_error("nonfinite Plot3D node");
                        minimum[c] = std::min(minimum[c],value);
                        maximum[c] = std::max(maximum[c],value);
                        auto& saved = assembled[c*size+index(point,nodes)];
                        if (std::isnan(saved)) {
                            saved = value == 0 ? Real(0) : value;
                        } else if (std::abs(saved-value) > mismatches[c]) {
                            mismatches[c] = std::abs(saved-value);
                            mismatch_node[c] = point;
                            mismatch_block[c] = b+1;
                        }
                    }
                }
            }
        }
        input.finish_record(3*n*precision);
    }
    input.require_finished();
    for (int c = 0; c < 3; ++c) {
        Real const span = maximum[c]-minimum[c];
        Real const translation_roundoff = 32*std::numeric_limits<Real>::epsilon()*
            std::max(std::abs(minimum[c]),std::abs(maximum[c]));
        if (!std::isfinite(span) || mismatches[c] > 2e-12*span+translation_roundoff) {
            auto const point = mismatch_node[c];
            throw std::runtime_error("nonconformal Plot3D interface at block "+std::to_string(mismatch_block[c])+
                " global node ("+std::to_string(point[0])+","+std::to_string(point[1])+","+
                std::to_string(point[2])+")");
        }
    }
    return assembled;
}
