#include "AVWiSIBSurface.H"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include <unistd.h>

namespace {

using avwis::ibm::Hit;
using avwis::ibm::Surface;
using avwis::ibm::SurfaceSearch;
using avwis::ibm::Triangle;
using avwis::ibm::Vec;
using avwis::ibm::read_ucd;

void check(bool condition, char const* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Error, typename Function>
void check_throws(Function operation, char const* message)
{
    try {
        operation();
    } catch (Error const&) {
        return;
    }
    throw std::runtime_error(message);
}

bool close(double first, double second)
{
    return std::abs(first - second) < 1.0e-12;
}

bool close(Vec const& first, Vec const& second)
{
    return close(first[0], second[0]) && close(first[1], second[1]) && close(first[2], second[2]);
}

void check_weights(SurfaceSearch const& search, Hit const& hit)
{
    check(hit.face >= 0 && static_cast<std::size_t>(hit.face) < search.surface().faces.size(),
          "nearest face index");
    Triangle const& triangle = search.surface().faces[hit.face];
    Vec reconstructed{};
    double sum = 0;
    for (int vertex = 0; vertex < 3; ++vertex) {
        auto const weight = hit.barycentric[vertex];
        check(weight >= 0 && weight <= 1, "barycentric coordinate is out of range");
        sum += weight;
        for (int axis = 0; axis < 3; ++axis) {
            reconstructed[axis] += weight * search.surface().points[triangle[vertex]][axis];
        }
    }
    check(close(sum, 1.0) && close(reconstructed, hit.point), "barycentric reconstruction");
}

Surface plate()
{
    return {{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}, {{0, 1, 2}, {0, 3, 2}}};
}

Surface sphere()
{
    Surface result{{{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}, {}};
    std::map<std::pair<int, int>, int> midpoints;
    auto midpoint = [&](int a, int b) {
        auto const [entry, inserted] = midpoints.emplace(std::minmax(a, b),
                                                          static_cast<int>(result.points.size()));
        if (inserted) {
            double const scale = 1 / std::sqrt(2.0);
            Vec point;
            for (int axis = 0; axis < 3; ++axis) {
                point[axis] = scale * (result.points[a][axis] + result.points[b][axis]);
            }
            result.points.push_back(point);
        }
        return entry->second;
    };
    for (int a = 0; a < 2; ++a) {
        for (int b = 2; b < 4; ++b) {
            for (int c = 4; c < 6; ++c) {
                int const ab = midpoint(a, b);
                int const bc = midpoint(b, c);
                int const ca = midpoint(c, a);
                result.faces.insert(result.faces.end(),
                                    {{a, ab, ca}, {b, ab, bc}, {c, bc, ca}, {ab, bc, ca}});
            }
        }
    }
    return result;
}

void test_plate()
{
    SurfaceSearch const search(plate());
    check(!search.closed(), "plate should be open");
    check_throws<std::logic_error>([&] { search.inside({0.25, 0.25, 0}); },
                                   "inside accepted an open plate");

    Hit const interior = search.nearest({0.75, 0.25, 2});
    check(interior.face == 0, "plate face index");
    check(close(interior.point, {0.75, 0.25, 0}) && close(interior.distance, 2),
          "plate interior closest point");
    check(close(interior.normal, {0, 0, 1}), "plate face normal");
    check(close(interior.barycentric, {0.25, 0.5, 0.25}), "plate interior barycentric coordinates");
    check_weights(search, interior);

    Hit const below = search.nearest({0.25, 0.75, -1});
    check(below.face == 1 && close(below.distance, 1) && close(below.normal, {0, 0, 1}),
          "plate reverse side and repaired winding");
    check_weights(search, below);

    Hit const edge = search.nearest({1.5, 0.5, 2});
    check(close(edge.point, {1, 0.5, 0}) && close(edge.distance, std::sqrt(4.25)),
          "plate edge closest point");
    check_weights(search, edge);

    Hit const vertex = search.nearest({-0.5, -0.5, 0});
    check(vertex.face == 0 && close(vertex.point, {0, 0, 0}), "plate vertex closest point");
    check_weights(search, vertex);
    check(search.nearest({0.5, 0.5, 1}).face == 0, "shared diagonal nearest face tie");
}

void test_sphere()
{
    auto const mesh = sphere();
    SurfaceSearch const search(mesh);
    check(search.closed(), "triangulated sphere should be closed");
    check(search.surface().points == mesh.points, "surface coordinates changed");

    double const centroid = std::sqrt(2.0) / 3;
    double const direction = 1 / std::sqrt(3.0);
    double const exterior = centroid + 0.25 * direction;
    Hit const hit = search.nearest({exterior, exterior, exterior});
    check(close(hit.point, {centroid, centroid, centroid}) && close(hit.distance, 0.25),
          "sphere face closest point");
    check(close(hit.normal, {direction, direction, direction}), "closed face normal points outward");
    check(close(hit.barycentric, {1.0 / 3, 1.0 / 3, 1.0 / 3}), "sphere face barycentric coordinates");
    check_weights(search, hit);

    for (int iteration = 0; iteration < 4; ++iteration) {
        check(search.inside({0.1, 0.2, 0.3}), "sphere interior");
        check(!search.inside({0.8, 0.8, 0.8}), "sphere exterior inside the bounding box");
        check(search.inside({0, 0.25, 0}), "ray through a shared edge");
        check(!search.inside({-0.1, 1, 0}), "tangent ray through the upper vertex");
        check(search.inside({0, 0, 0}), "ray through the axial vertex");
        check(!search.inside({-0.1, -1, 0}), "tangent ray through the lower vertex");
        check(search.inside({centroid, centroid, centroid}), "sphere boundary face");
        check(search.inside(mesh.points[6]), "sphere boundary edge vertex");
        check(search.inside({1, 0, 0}), "sphere boundary axial vertex");
        check(!search.inside({2, 0, 0}), "sphere bounding-box rejection");
    }

    auto moving = mesh;
    for (Vec& point : moving.points) {
        point[0] += 5;
        point[1] -= 3;
        point[2] += 2;
    }
    SurfaceSearch const shifted(std::move(moving));
    check(shifted.inside({5, -3, 2}) && !shifted.inside({5.8, -2.2, 2.8}),
          "translated sphere classification");
    check(close(shifted.nearest({6.5, -3, 2}).point, {6, -3, 2}),
          "translated sphere nearest point");
}

void test_invalid_geometry()
{
    check_throws<std::invalid_argument>([] { SurfaceSearch search(Surface{}); },
                                       "accepted empty surface");
    auto invalid = plate();
    invalid.faces[0][2] = 4;
    check_throws<std::invalid_argument>([&] { SurfaceSearch search(invalid); },
                                       "accepted out-of-range triangle index");
    invalid.faces[0][2] = -1;
    check_throws<std::invalid_argument>([&] { SurfaceSearch search(invalid); },
                                       "accepted negative triangle index");

    invalid = plate();
    invalid.faces[0][2] = 1;
    check_throws<std::invalid_argument>([&] { SurfaceSearch search(invalid); },
                                       "accepted repeated vertex ID");
    invalid = plate();
    invalid.faces.push_back({2, 1, 0});
    check_throws<std::invalid_argument>([&] { SurfaceSearch search(invalid); },
                                       "accepted duplicate triangle");
    invalid = plate();
    invalid.points[2] = {2, 0, 0};
    check_throws<std::invalid_argument>([&] { SurfaceSearch search(invalid); },
                                       "accepted collinear triangle");
    invalid.points[2] = invalid.points[1];
    check_throws<std::invalid_argument>([&] { SurfaceSearch search(invalid); },
                                       "accepted coincident node positions");
    invalid.points[2][0] = std::numeric_limits<double>::quiet_NaN();
    check_throws<std::invalid_argument>([&] { SurfaceSearch search(invalid); },
                                       "accepted non-finite node position");

    invalid = plate();
    invalid.points.push_back({0, 0, 1});
    invalid.faces[1] = {1, 0, 3};
    invalid.faces.push_back({0, 1, 4});
    check_throws<std::invalid_argument>([&] { SurfaceSearch search(invalid); },
                                       "accepted non-manifold edge");
    invalid.faces = {{0, 1, 2}, {0, 3, 4}};
    check_throws<std::invalid_argument>([&] { SurfaceSearch search(invalid); },
                                       "accepted two fans with no common edge at a vertex");

    SurfaceSearch const search(sphere());
    Vec const non_finite{std::numeric_limits<double>::infinity(), 0, 0};
    check_throws<std::invalid_argument>([&] { search.nearest(non_finite); },
                                       "nearest accepted non-finite query");
    check_throws<std::invalid_argument>([&] { search.inside(non_finite); },
                                       "inside accepted non-finite query");
}

class UcdFixture {
public:
    UcdFixture()
    {
        check(::mkdtemp(m_directory) != nullptr, "create private UCD fixture directory");
        std::snprintf(m_path, sizeof(m_path), "%s/surface.ucd", m_directory);
    }

    UcdFixture(UcdFixture const&) = delete;
    UcdFixture& operator=(UcdFixture const&) = delete;

    ~UcdFixture()
    {
        std::remove(m_path);
        ::rmdir(m_directory);
    }

    Surface read(std::string const& data, avwis::ibm::UcdTransform const& transform = {}) const
    {
        std::ofstream output(m_path);
        output << data;
        output.close();
        check(static_cast<bool>(output), "write UCD fixture");
        return read_ucd(m_path,transform);
    }

private:
    char m_directory[sizeof("avwis-surface-test-XXXXXX")] = "avwis-surface-test-XXXXXX";
    char m_path[sizeof("avwis-surface-test-XXXXXX/surface.ucd")]{};
};

void test_ucd()
{
    UcdFixture const fixture{};
    std::string const nodes = "40 0 0 0\n2 1 0 0\n900 1 1 0\n117 0 1 0\n";
    std::string const cells = "12 1 tri 40 2 900\n80 2 tri 40 117 900\n";
    Surface const standard = fixture.read("# AVS UCD\n4 2 1 0 0\n" + nodes + cells
                                         + "1 1\nscalar, unit\n40 0\n2 0\n900 0\n117 0\n");
    check(standard.points == plate().points && standard.faces == plate().faces,
          "standard UCD geometry and arbitrary node IDs");
    Surface const legacy = fixture.read("VWiS surface\nExported plate\ntriangular mesh\n4 2 0 0 0\n"
                                        + nodes + cells);
    check(legacy.points == standard.points && legacy.faces == standard.faces,
          "VWiS UCD preamble");

    std::string const header = "4 2 0 0 0\n";
    auto const data = header + nodes + cells;
    auto const scaled = fixture.read(data,{2,{1,-3,0.25}});
    check(scaled.faces == standard.faces && scaled.points.front() == Vec{1,-3,0.25} &&
          scaled.points[2] == Vec{1.5,-2.5,0.25},"UCD scale then world translation");
    SurfaceSearch const indexed(scaled);
    auto const hit = indexed.nearest({1.25,-2.75,2});
    check(close(hit.point,{1.25,-2.75,0.25}) && close(hit.distance,1.75) &&
          close(std::abs(hit.normal[2]),1),"BVH did not use transformed UCD coordinates");
    auto const inf = std::numeric_limits<double>::infinity();
    for (double length : {0.,-1.,inf,std::numeric_limits<double>::quiet_NaN()}) {
        check_throws<std::invalid_argument>([&] { fixture.read(data,{length,{}}); },
                                            "UCD accepted invalid characteristic length");
    }
    check_throws<std::invalid_argument>([&] { fixture.read(data,{1,{0,inf,0}}); },
                                        "UCD accepted nonfinite offset");
    check_throws<std::runtime_error>([&] { fixture.read(data,{1.e-307,{1.79e308,0,0}}); },
                                     "UCD accepted overflow after translation");
    check_throws<std::invalid_argument>(
        [&] { SurfaceSearch invalid(fixture.read(data,{1.e20,{1,1,1}})); },
        "UCD accepted points that collapse after scaling");
    check_throws<std::runtime_error>([&] { fixture.read("4 -2 0 0 0\n" + nodes + cells); },
                                     "UCD accepted negative face count");
    check_throws<std::runtime_error>([&] { fixture.read(header + nodes); },
                                     "UCD accepted truncated cells");
    check_throws<std::runtime_error>(
        [&] { fixture.read(header + nodes + "12 1 tri 40 2 900\n80 2 tri 40 117 999\n"); },
        "UCD accepted unknown node ID");
    check_throws<std::runtime_error>(
        [&] { fixture.read(header + nodes + "12 1 tri 40 2 900\n12 2 tri 40 117 900\n"); },
        "UCD accepted duplicate cell ID");
    check_throws<std::runtime_error>(
        [&] { fixture.read(header + "40 0 0 0\n2 1 0 0\n2 1 1 0\n117 0 1 0\n" + cells); },
        "UCD accepted duplicate node ID");
    check_throws<std::runtime_error>(
        [&] { fixture.read(header + nodes + "12 1 quad 40 2 900 117\n" + cells); },
        "UCD accepted a quad cell");
}

} // namespace

int main()
{
    try {
        test_plate();
        test_sphere();
        test_invalid_geometry();
        test_ucd();
    } catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
