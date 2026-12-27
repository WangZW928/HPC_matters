#ifndef AVWIS_IB_SURFACE_H_
#define AVWIS_IB_SURFACE_H_

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace avwis::ibm {

using Vec = std::array<double, 3>;
using Triangle = std::array<int, 3>;

struct Surface {
    std::vector<Vec> points;
    std::vector<Triangle> faces;
};

struct Hit {
    Vec point;
    Vec normal;
    Vec barycentric;
    double distance;
    int face;
};

// ReadUCD uses grid_xyz = file_xyz / char_length + offset, without an
// axis permutation. Apply the translation in grid units after scaling.
struct UcdTransform {
    double char_length = 1;
    Vec offset{};
};

/** Read ASCII AVS UCD triangle records, including the legacy VWiS preamble.
 *  SurfaceSearch checks the resulting geometry before building the BVH. */
Surface read_ucd(std::string const& path, UcdTransform const& transform = {});

class SurfaceSearch {
public:
    /** Own and index a triangulated manifold with embedded, disjoint components. */
    explicit SurfaceSearch(Surface surface);

    /** Coordinates and face indices are preserved. Face winding is made consistent. */
    Surface const& surface() const { return m_surface; }
    bool closed() const { return m_closed; }
    // Open and contained in a single plane, regardless of winding.
    bool planar_sheet() const { return m_planar_sheet; }

    /**
     * Find the nearest point in either direction. Barycentric coordinates refer
     * to surface().faces[hit.face]. The unit face normal points out of the
     * volume enclosed by its shell, or follows the winding for open components.
     */
    Hit nearest(Vec const& q) const;

    // True for a transverse triangle intersection strictly between the
    // endpoints. Triangle edges and vertices count, coplanar segments do not.
    // Unlike an inside/outside parity test this detects two crossings too.
    // Optionally include only intersections in a closed subinterval of the
    // segment, given by fractions in [0,1] measured from a toward b.
    bool crosses(Vec const& a, Vec const& b, double first = 0, double last = 1) const;

    /**
     * Use odd parity for closed shells, including points on their boundaries.
     * Throws std::logic_error if any shell is open.
     */
    bool inside(Vec const& q) const;

private:
    struct Box {
        Vec lower;
        Vec upper;

        long double distance_squared(Vec const& q) const;
    };

    struct Node {
        Box box;
        std::size_t begin;
        std::size_t end;
        std::size_t left;
        std::size_t right;
    };

    std::size_t build_tree(std::size_t begin, std::size_t end,
                           std::vector<Box> const& face_boxes);
    void find_nearest(std::size_t node, Vec const& q, Hit& hit,
                      long double& distance_squared) const;
    bool ray_parity(std::size_t node, Vec const& q) const;
    bool segment_crosses(std::size_t node, Vec const& a, Vec const& b,
                         double first, double last) const;

    Surface m_surface;
    bool m_closed = true;
    bool m_planar_sheet = false;
    std::vector<Vec> m_normals;
    std::vector<int> m_face_order;
    std::vector<Node> m_nodes;
};

} // namespace avwis::ibm

#endif
