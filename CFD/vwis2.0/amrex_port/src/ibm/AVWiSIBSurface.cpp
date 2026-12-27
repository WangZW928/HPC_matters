#include "AVWiSIBSurface.H"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <locale>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace avwis::ibm {
namespace {

using WideVec = std::array<long double, 3>;
constexpr std::size_t leaf_capacity = 8;

WideVec difference(Vec const& a, Vec const& b)
{
    return {static_cast<long double>(a[0]) - b[0],
            static_cast<long double>(a[1]) - b[1],
            static_cast<long double>(a[2]) - b[2]};
}

long double dot(WideVec const& a, WideVec const& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

WideVec cross(WideVec const& a, WideVec const& b)
{
    return {a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
}

bool finite(Vec const& point)
{
    return std::all_of(point.begin(), point.end(),
                       [](double coordinate) { return std::isfinite(coordinate); });
}

bool read_record(std::istream& input, std::string& line)
{
    while (std::getline(input, line)) {
        line = line.substr(0, line.find('#'));
        if (line.find_first_not_of(" \t\r") != std::string::npos) {
            return true;
        }
    }
    return false;
}

Surface parse_ucd(std::istream& input, std::string const& path, UcdTransform const& transform)
{
    auto invalid = [&path](std::string const& message) {
        return std::runtime_error("UCD " + path + ": " + message);
    };

    int point_count = 0;
    int face_count = 0;
    std::string line;
    std::string extra;
    bool have_counts = false;
    for (int preamble = 0; preamble <= 3 && read_record(input, line); ++preamble) {
        std::istringstream counts(line);
        counts.imbue(std::locale::classic());
        int point_data, face_data, model_data;
        if (counts >> point_count >> face_count >> point_data >> face_data >> model_data
            && !(counts >> extra)) {
            if (point_count <= 0 || face_count <= 0
                || point_data < 0 || face_data < 0 || model_data < 0) {
                throw invalid("invalid geometry or data counts");
            }
            have_counts = true;
            break;
        }
    }
    if (!have_counts) {
        throw invalid("expected five geometry and data counts");
    }

    Surface surface;
    std::map<long long, int> point_ids;
    std::set<long long> face_ids;
    for (int point = 0; point < point_count; ++point) {
        if (!read_record(input, line)) {
            throw invalid("incomplete node records");
        }
        std::istringstream record(line);
        record.imbue(std::locale::classic());
        long long id;
        Vec position;
        if (!(record >> id >> position[0] >> position[1] >> position[2]) || id <= 0
            || !finite(position) || (record >> extra)) {
            throw invalid("invalid node record " + std::to_string(point + 1));
        }
        if (!point_ids.emplace(id, point).second) {
            throw invalid("duplicate node ID " + std::to_string(id));
        }
        for (int d = 0; d < 3; ++d) {
            position[d] = position[d]/transform.char_length + transform.offset[d];
        }
        if (!finite(position)) {
            throw invalid("non-finite transformed node " + std::to_string(id));
        }
        surface.points.push_back(position);
    }

    for (int face = 0; face < face_count; ++face) {
        if (!read_record(input, line)) {
            throw invalid("incomplete triangle records");
        }
        std::istringstream record(line);
        record.imbue(std::locale::classic());
        long long id, material;
        std::string cell_type;
        std::array<long long, 3> ids;
        if (!(record >> id >> material >> cell_type >> ids[0] >> ids[1] >> ids[2])
            || id <= 0 || cell_type != "tri" || (record >> extra)) {
            throw invalid("invalid triangle record " + std::to_string(face + 1));
        }
        if (!face_ids.insert(id).second) {
            throw invalid("duplicate cell ID " + std::to_string(id));
        }
        Triangle triangle;
        for (int vertex = 0; vertex < 3; ++vertex) {
            auto const point = point_ids.find(ids[vertex]);
            if (point == point_ids.end()) {
                throw invalid("unknown node ID " + std::to_string(ids[vertex])
                              + " in cell " + std::to_string(id));
            }
            triangle[vertex] = point->second;
        }
        surface.faces.push_back(triangle);
    }
    return surface;
}

struct Neighbor {
    int face = -1;
    bool same_direction = false;
};

std::size_t vertex_fan_root(std::vector<std::size_t>& links, std::size_t corner)
{
    while (links[corner] != corner) {
        links[corner] = links[links[corner]];
        corner = links[corner];
    }
    return corner;
}

bool orient_surface(Surface& surface)
{
    constexpr auto max_index = static_cast<std::size_t>(std::numeric_limits<int>::max());
    auto const face_count = surface.faces.size();
    if (surface.points.empty() || face_count == 0
        || surface.points.size() > max_index || face_count > max_index
        || face_count > std::numeric_limits<std::size_t>::max() / 3) {
        throw std::invalid_argument("IBM surface has invalid node or face counts");
    }
    {
        std::set<Vec> coordinates;
        for (Vec const& point : surface.points) {
            if (!finite(point) || !coordinates.insert(point).second) {
                throw std::invalid_argument("IBM surface has non-finite or duplicate nodes");
            }
        }
    }

    std::vector<std::array<Neighbor, 3>> neighbors(face_count);
    {
        std::set<Triangle> triangles;
        std::map<std::array<int, 2>, std::array<int, 2>> edges;
        std::vector<std::size_t> fan_links(3 * face_count);
        std::iota(fan_links.begin(), fan_links.end(), std::size_t{0});

        for (int face = 0; face < static_cast<int>(face_count); ++face) {
            Triangle const& triangle = surface.faces[face];
            Triangle key = triangle;
            std::sort(key.begin(), key.end());
            if (key[0] < 0 || static_cast<std::size_t>(key[2]) >= surface.points.size()) {
                throw std::invalid_argument("IBM surface has an invalid triangle index");
            }
            if (key[0] == key[1] || key[1] == key[2] || !triangles.insert(key).second) {
                throw std::invalid_argument("IBM surface has a repeated vertex or triangle");
            }
            Vec const& a = surface.points[triangle[0]];
            WideVec const normal = cross(difference(surface.points[triangle[1]], a),
                                         difference(surface.points[triangle[2]], a));
            auto const area_squared = dot(normal, normal);
            if (!(area_squared > 0) || !std::isfinite(area_squared)) {
                throw std::invalid_argument("IBM surface has a degenerate triangle");
            }

            for (int edge = 0; edge < 3; ++edge) {
                int const next = (edge + 1) % 3;
                int const a_id = triangle[edge];
                int const b_id = triangle[next];
                std::array<int, 2> const endpoints{std::min(a_id, b_id), std::max(a_id, b_id)};
                auto const [entry, inserted] = edges.emplace(endpoints, std::array<int, 2>{face, edge});
                if (inserted) {
                    continue;
                }
                auto const [other_face, other_edge] = entry->second;
                if (neighbors[other_face][other_edge].face >= 0) {
                    throw std::invalid_argument("IBM surface has a non-manifold edge");
                }
                bool const same = surface.faces[other_face][other_edge] == a_id;
                neighbors[face][edge] = {other_face, same};
                neighbors[other_face][other_edge] = {face, same};

                int const other_next = (other_edge + 1) % 3;
                auto const base = 3 * static_cast<std::size_t>(face);
                auto const other_base = 3 * static_cast<std::size_t>(other_face);
                auto const first = vertex_fan_root(fan_links, base + edge);
                auto const second = vertex_fan_root(fan_links, base + next);
                auto const other_first = vertex_fan_root(fan_links, other_base + other_edge);
                auto const other_second = vertex_fan_root(fan_links, other_base + other_next);
                fan_links[first] = same ? other_first : other_second;
                fan_links[second] = same ? other_second : other_first;
            }
        }

        // Edge degrees alone would accept two disjoint fans touching at one vertex.
        auto const none = fan_links.size();
        std::vector<std::size_t> vertex_fans(surface.points.size(), none);
        for (std::size_t face = 0; face < face_count; ++face) {
            for (int vertex = 0; vertex < 3; ++vertex) {
                auto const root = vertex_fan_root(fan_links, 3 * face + vertex);
                auto& first = vertex_fans[surface.faces[face][vertex]];
                if (first != none && first != root) {
                    throw std::invalid_argument("IBM surface has a non-manifold vertex");
                }
                first = root;
            }
        }
    }

    bool closed = true;
    std::vector<int> orientation(face_count, 0);
    std::vector<int> component;
    for (int seed = 0; seed < static_cast<int>(face_count); ++seed) {
        if (orientation[seed] != 0) {
            continue;
        }
        bool component_closed = true;
        component.clear();
        component.push_back(seed);
        orientation[seed] = 1;
        for (std::size_t index = 0; index < component.size(); ++index) {
            int const face = component[index];
            for (auto const& neighbor : neighbors[face]) {
                if (neighbor.face < 0) {
                    component_closed = false;
                    continue;
                }
                int const sign = neighbor.same_direction ? -orientation[face] : orientation[face];
                if (orientation[neighbor.face] == 0) {
                    orientation[neighbor.face] = sign;
                    component.push_back(neighbor.face);
                } else if (orientation[neighbor.face] != sign) {
                    throw std::invalid_argument("IBM surface is not orientable");
                }
            }
        }

        // The signed volume of a closed shell fixes the orientation independently
        // of its location and of the input winding of any individual face.
        bool reverse = false;
        if (component_closed) {
            Vec const& origin = surface.points[surface.faces[seed][0]];
            long double volume = 0;
            long double absolute_volume = 0;
            for (int face : component) {
                auto const& t = surface.faces[face];
                auto const a = difference(surface.points[t[0]], origin);
                auto const b = difference(surface.points[t[1]], origin);
                auto const c = difference(surface.points[t[2]], origin);
                auto const contribution = orientation[face] * dot(a, cross(b, c));
                volume += contribution;
                absolute_volume += std::abs(contribution);
            }
            if (std::abs(volume) <= std::numeric_limits<long double>::epsilon() * absolute_volume) {
                throw std::invalid_argument("IBM closed surface has indeterminate enclosed volume");
            }
            reverse = volume < 0;
        }
        closed = closed && component_closed;
        for (int face : component) {
            if ((orientation[face] < 0) != reverse) {
                std::swap(surface.faces[face][1], surface.faces[face][2]);
            }
        }
    }
    return closed;
}

long double closest_on_triangle(Vec const& q, Vec const& a, Vec const& b, Vec const& c,
                                WideVec& weights, WideVec& point)
{
    auto const ab = difference(b, a);
    auto const ac = difference(c, a);
    auto const aq = difference(q, a);
    auto const normal = cross(ab, ac);
    auto const area_squared = dot(normal, normal);
    auto const wb = dot(cross(aq, ac), normal) / area_squared;
    auto const wc = dot(cross(ab, aq), normal) / area_squared;
    auto const wa = dot(cross(difference(c, b), difference(q, b)), normal) / area_squared;

    if (wa >= 0 && wb >= 0 && wc >= 0) {
        // Normalize independently computed weights near triangle edges.
        auto const sum = wa + wb + wc;
        weights = {wa / sum, wb / sum, wc / sum};
    } else {
        std::array<Vec const*, 3> const vertex{&a, &b, &c};
        long double edge_distance = std::numeric_limits<long double>::infinity();
        for (int i = 0; i < 3; ++i) {
            int const j = (i + 1) % 3;
            auto const edge = difference(*vertex[j], *vertex[i]);
            auto const offset = difference(q, *vertex[i]);
            auto const fraction = std::clamp(dot(offset, edge) / dot(edge, edge), 0.0L, 1.0L);
            WideVec const delta{offset[0] - fraction * edge[0],
                                offset[1] - fraction * edge[1],
                                offset[2] - fraction * edge[2]};
            auto const square = dot(delta, delta);
            if (square < edge_distance) {
                edge_distance = square;
                weights = {};
                weights[i] = 1 - fraction;
                weights[j] = fraction;
            }
        }
    }

    // Use the largest-weight vertex as origin to keep small displacements local.
    auto const i = static_cast<int>(std::max_element(weights.begin(), weights.end()) - weights.begin());
    int const j = (i + 1) % 3;
    int const k = (i + 2) % 3;
    std::array<Vec const*, 3> const vertex{&a, &b, &c};
    auto const ij = difference(*vertex[j], *vertex[i]);
    auto const ik = difference(*vertex[k], *vertex[i]);
    auto const iq = difference(*vertex[i], q);
    WideVec delta;
    for (int axis = 0; axis < 3; ++axis) {
        auto const offset = weights[j] * ij[axis] + weights[k] * ik[axis];
        point[axis] = (*vertex[i])[axis] + offset;
        delta[axis] = iq[axis] + offset;
    }
    return dot(delta, delta);
}

int projected_edge_sign(Surface const& surface, Vec const& q, int first, int last)
{
    // Evaluate a shared edge in the same vertex order in both incident faces.
    bool const reverse = first > last;
    auto const& a = surface.points[std::min(first, last)];
    auto const& b = surface.points[std::max(first, last)];
    auto const edge = difference(b, a);
    auto const offset = difference(q, a);
    long double sign = edge[1] * offset[2] - edge[2] * offset[1];
    if (sign == 0) {
        // Symbolically shift the ray to (y + e, z + e^2) as e tends to zero.
        // This assigns projected edges and vertices to a consistent half-open set.
        sign = edge[2] == 0 ? edge[1] : -edge[2];
    }
    return ((sign > 0) - (sign < 0)) * (reverse ? -1 : 1);
}

bool ray_crosses(Surface const& surface, Triangle const& triangle, Vec const& q)
{
    auto const& a = surface.points[triangle[0]];
    auto const& b = surface.points[triangle[1]];
    auto const& c = surface.points[triangle[2]];
    auto const normal = cross(difference(b, a), difference(c, a));
    if (normal[0] == 0) {
        return false;
    }
    int const sign = normal[0] > 0 ? 1 : -1;
    auto const numerator = dot(normal, difference(a, q));
    return sign * numerator > 0
        && projected_edge_sign(surface, q, triangle[0], triangle[1]) == sign
        && projected_edge_sign(surface, q, triangle[1], triangle[2]) == sign
        && projected_edge_sign(surface, q, triangle[2], triangle[0]) == sign;
}

// The original ISLineTriangleIntp uses strict opposite-side endpoints.
// Test inclusion in projection along the segment by oriented volumes,
// avoiding divisions and a rounded intersection point at shared edges.
bool transverse_intersection(Surface const& mesh, Triangle const& triangle,
                             Vec const& start, Vec const& end, double first, double last)
{
    auto const& a = mesh.points[triangle[0]];
    auto const& b = mesh.points[triangle[1]];
    auto const& c = mesh.points[triangle[2]];
    auto const normal = cross(difference(b,a),difference(c,a));
    long double const from = dot(normal,difference(start,a));
    long double const to = dot(normal,difference(end,a));
    if (!((from < 0 && to > 0) || (from > 0 && to < 0))) return false;
    if (first != 0 || last != 1) {
        auto const fraction = from/(from-to);
        if (fraction < first || fraction > last) return false;
    }
    auto const direction = difference(end,start);
    auto const u = difference(a,start), v = difference(b,start), w = difference(c,start);
    auto const ab = dot(direction,cross(u,v));
    auto const bc = dot(direction,cross(v,w));
    auto const ca = dot(direction,cross(w,u));
    return (ab >= 0 && bc >= 0 && ca >= 0) || (ab <= 0 && bc <= 0 && ca <= 0);
}

Vec narrow(WideVec const& point)
{
    return {static_cast<double>(point[0]), static_cast<double>(point[1]),
            static_cast<double>(point[2])};
}

} // namespace

Surface read_ucd(std::string const& path, UcdTransform const& transform)
{
    if (!std::isfinite(transform.char_length) || transform.char_length <= 0 || !finite(transform.offset)) {
        throw std::invalid_argument("UCD requires finite positive char_length_ibm and finite offset");
    }
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open UCD surface " + path);
    }
    return parse_ucd(input, path, transform);
}

SurfaceSearch::SurfaceSearch(Surface surface)
    : m_surface(std::move(surface))
{
    m_closed = orient_surface(m_surface);
    m_normals.reserve(m_surface.faces.size());
    std::vector<Box> face_boxes;
    face_boxes.reserve(m_surface.faces.size());
    for (Triangle const& triangle : m_surface.faces) {
        Vec const& a = m_surface.points[triangle[0]];
        Vec const& b = m_surface.points[triangle[1]];
        Vec const& c = m_surface.points[triangle[2]];
        auto const normal = cross(difference(b, a), difference(c, a));
        auto const length = std::sqrt(dot(normal, normal));
        m_normals.push_back(narrow({normal[0] / length, normal[1] / length, normal[2] / length}));
        Box box;
        for (int axis = 0; axis < 3; ++axis) {
            box.lower[axis] = std::min({a[axis], b[axis], c[axis]});
            box.upper[axis] = std::max({a[axis], b[axis], c[axis]});
        }
        face_boxes.push_back(box);
    }
    m_face_order.resize(m_surface.faces.size());
    std::iota(m_face_order.begin(), m_face_order.end(), 0);
    build_tree(0, m_face_order.size(), face_boxes);
    if (!m_closed) {
        auto const& box = m_nodes.front().box;
        auto const extent = difference(box.upper,box.lower);
        auto const scale = *std::max_element(extent.begin(),extent.end());
        long double const tolerance = 64*std::numeric_limits<double>::epsilon()*scale;
        Vec const& origin = m_surface.points[m_surface.faces.front()[0]];
        auto const normal = difference(m_normals.front(),Vec{});
        m_planar_sheet = std::all_of(m_surface.points.begin(),m_surface.points.end(),
            [&](Vec const& p) { return std::abs(dot(normal,difference(p,origin))) <= tolerance; });
    }
}

long double SurfaceSearch::Box::distance_squared(Vec const& q) const
{
    auto const below = difference(lower, q);
    auto const above = difference(q, upper);
    long double distance = 0;
    for (int axis = 0; axis < 3; ++axis) {
        auto const gap = std::max({below[axis], above[axis], 0.0L});
        distance += gap * gap;
    }
    return distance;
}

std::size_t SurfaceSearch::build_tree(std::size_t begin, std::size_t end,
                                      std::vector<Box> const& face_boxes)
{
    Box box = face_boxes[m_face_order[begin]];
    for (std::size_t i = begin + 1; i < end; ++i) {
        Box const& face = face_boxes[m_face_order[i]];
        for (int axis = 0; axis < 3; ++axis) {
            box.lower[axis] = std::min(box.lower[axis], face.lower[axis]);
            box.upper[axis] = std::max(box.upper[axis], face.upper[axis]);
        }
    }

    auto const node = m_nodes.size();
    m_nodes.push_back({box, begin, end, 0, 0});
    if (end - begin > leaf_capacity) {
        auto const span = difference(box.upper, box.lower);
        auto const axis = std::max_element(span.begin(), span.end()) - span.begin();
        auto const middle = begin + (end - begin) / 2;
        std::nth_element(m_face_order.begin() + begin, m_face_order.begin() + middle,
                         m_face_order.begin() + end, [&](int lhs, int rhs) {
            auto center_twice = [&](int face) {
                Box const& bounds = face_boxes[face];
                return static_cast<long double>(bounds.lower[axis]) + bounds.upper[axis];
            };
            auto const a = center_twice(lhs);
            auto const b = center_twice(rhs);
            return a == b ? lhs < rhs : a < b;
        });
        auto const left = build_tree(begin, middle, face_boxes);
        auto const right = build_tree(middle, end, face_boxes);
        m_nodes[node].left = left;
        m_nodes[node].right = right;
    }
    return node;
}

void SurfaceSearch::find_nearest(std::size_t index, Vec const& q, Hit& hit,
                                 long double& distance_squared) const
{
    Node const& node = m_nodes[index];
    if (node.box.distance_squared(q) > distance_squared) {
        return;
    }
    if (node.left != 0) {
        std::size_t first = node.left;
        std::size_t second = node.right;
        if (m_nodes[first].box.distance_squared(q) > m_nodes[second].box.distance_squared(q)) {
            std::swap(first, second);
        }
        find_nearest(first, q, hit, distance_squared);
        find_nearest(second, q, hit, distance_squared);
        return;
    }

    for (std::size_t i = node.begin; i < node.end; ++i) {
        int const face = m_face_order[i];
        Triangle const& triangle = m_surface.faces[face];
        WideVec weights, point;
        auto const square = closest_on_triangle(q, m_surface.points[triangle[0]],
                                                m_surface.points[triangle[1]],
                                                m_surface.points[triangle[2]], weights, point);
        if (square < distance_squared || (square == distance_squared && face < hit.face)) {
            distance_squared = square;
            hit.face = face;
            hit.point = narrow(point);
            hit.barycentric = narrow(weights);
        }
    }
}

Hit SurfaceSearch::nearest(Vec const& q) const
{
    if (!finite(q)) {
        throw std::invalid_argument("IBM query point must be finite");
    }
    Hit hit{};
    hit.face = -1;
    long double distance_squared = std::numeric_limits<long double>::infinity();
    find_nearest(0, q, hit, distance_squared);
    if (hit.face < 0) {
        throw std::overflow_error("IBM nearest distance is outside the working range");
    }
    auto const distance = std::sqrt(distance_squared);
    if (distance > std::numeric_limits<double>::max()) {
        throw std::overflow_error("IBM nearest distance cannot be represented");
    }
    hit.distance = static_cast<double>(distance);
    hit.normal = m_normals[hit.face];
    return hit;
}

bool SurfaceSearch::ray_parity(std::size_t index, Vec const& q) const
{
    Node const& node = m_nodes[index];
    if (q[0] >= node.box.upper[0]
        || q[1] < node.box.lower[1] || q[1] > node.box.upper[1]
        || q[2] < node.box.lower[2] || q[2] > node.box.upper[2]) {
        return false;
    }
    if (node.left != 0) {
        return ray_parity(node.left, q) != ray_parity(node.right, q);
    }
    bool odd = false;
    for (auto i = node.begin; i < node.end; ++i) {
        odd = odd != ray_crosses(m_surface, m_surface.faces[m_face_order[i]], q);
    }
    return odd;
}

bool SurfaceSearch::segment_crosses(std::size_t index, Vec const& a, Vec const& b,
                                    double first, double last) const
{
    Node const& node = m_nodes[index];
    for (int d = 0; d < 3; ++d) {
        if (std::max(a[d],b[d]) < node.box.lower[d] ||
            std::min(a[d],b[d]) > node.box.upper[d]) return false;
    }
    if (node.left != 0) {
        return segment_crosses(node.left,a,b,first,last) ||
               segment_crosses(node.right,a,b,first,last);
    }
    for (auto i = node.begin; i < node.end; ++i) {
        if (transverse_intersection(m_surface,m_surface.faces[m_face_order[i]],a,b,first,last)) {
            return true;
        }
    }
    return false;
}

bool SurfaceSearch::crosses(Vec const& a, Vec const& b, double first, double last) const
{
    if (!finite(a) || !finite(b)) throw std::invalid_argument("IBM segment endpoints must be finite");
    if (!(first >= 0 && first <= last && last <= 1)) {
        throw std::invalid_argument("IBM segment query requires an ordered interval within [0,1]");
    }
    return segment_crosses(0,a,b,first,last);
}

bool SurfaceSearch::inside(Vec const& q) const
{
    if (!m_closed) {
        throw std::logic_error("IBM inside query requires a closed surface");
    }
    if (!finite(q)) {
        throw std::invalid_argument("IBM query point must be finite");
    }

    constexpr auto roundoff = 16 * std::numeric_limits<double>::epsilon();
    Box const& bounds = m_nodes.front().box;
    auto const extent = difference(bounds.upper, bounds.lower);
    auto const threshold = roundoff * *std::max_element(extent.begin(), extent.end());
    if (bounds.distance_squared(q) > threshold * threshold) {
        return false;
    }

    Hit const hit = nearest(q);
    Triangle const& triangle = m_surface.faces[hit.face];
    auto const ab = difference(m_surface.points[triangle[1]], m_surface.points[triangle[0]]);
    auto const ac = difference(m_surface.points[triangle[2]], m_surface.points[triangle[0]]);
    auto const bc = difference(m_surface.points[triangle[2]], m_surface.points[triangle[1]]);
    auto const face_scale_squared = std::max({dot(ab, ab), dot(ac, ac), dot(bc, bc)});
    auto const distance = static_cast<long double>(hit.distance);
    return distance * distance <= roundoff * roundoff * face_scale_squared || ray_parity(0, q);
}

} // namespace avwis::ibm
