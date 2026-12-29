#ifndef AVWIS_LEGACY_GRID_H_
#define AVWIS_LEGACY_GRID_H_

#include "AVWiSCoordinateMapping.H"

#include <vector>

enum class LegacyGridFormat { Text, NativeBinary, SeparableXYZ, Plot3DText, Plot3DFortran };

struct LegacyGridBlock {
    amrex::Array<int,3> node_counts;  // in original file local index order
    amrex::Array<int,3> lower;        // lowest global node in the block
    amrex::Array<int,3> axes;         // signed 1-based global axes, in local order
};

/** Legacy CurvGrid or structured Plot3D nodes, read collectively on the AMReX I/O rank.
 *
 * Grid files use one block count, three node counts, then X/Y/Z planes with
 * i as the fastest index. NativeBinary represents the legacy native-endian
 * int32/double format. SeparableXYZ reads the alternate xyz.dat triples.
 * Coordinates are divided by characteristic_length as in CurvGrid::ReadGrid.
 * This initial reader replicates the compact host node table across ranks.
 *
 * Periodicity comes from LogicalGrid. Periodic node planes must differ by a
 * constant translation. Outlying periodic nodes use that translation;
 * physical halos extrapolate the nearest two node planes linearly along
 * each exterior axis, including tensor-product corner extrapolation.
 */
class LegacyGridMapping final : public CoordinateMapping {
public:
    // Plot3D requires a topology file: count followed by one row per block
    // with three global lower indices and three signed global axes.
    LegacyGridMapping(std::string const& path, LegacyGridFormat format = LegacyGridFormat::Text,
                      amrex::Real characteristic_length = 1, std::string const& topology_path = {});
    amrex::IntVect cell_counts() const;
    void fill_nodes(amrex::MultiFab& nodes, LogicalGrid const& logical) const override;
    std::string id() const override;
    // Identity of normalized coordinates, counts and any original block topology. Periodicity and
    // logical spacing belong to the caller's separate topology metadata.
    std::string const& fingerprint() const noexcept { return m_fingerprint; }

    std::vector<LegacyGridBlock> const& blocks() const noexcept { return m_blocks; }

private:
    std::vector<LegacyGridBlock> m_blocks;
    amrex::Array<int,3> m_counts{};
    std::vector<amrex::Real> m_nodes;
    bool m_separable = false;
    std::string m_fingerprint;
};

#endif
