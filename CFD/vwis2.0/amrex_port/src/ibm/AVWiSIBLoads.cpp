#include "AVWiSIBLoads.H"
#include "AVWiSIBMappedLoads.H"

#include <AMReX_Array4.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_Geometry.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace avwis::ibm {
namespace {

static_assert(AMREX_SPACEDIM == 3, "IBM loads require a three-dimensional grid");

Vec subtract(Vec const& a, Vec const& b)
{
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

Vec cross(Vec const& a, Vec const& b)
{
    return {a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
}

double dot(Vec const& a, Vec const& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

bool finite(Vec const& value)
{
    return std::all_of(value.begin(), value.end(), [](double x) { return std::isfinite(x); });
}

struct Stencil {
    int lower[3];
    int local_box;
    double fraction[3];
};

struct SampleValue {
    double pressure;
    double velocity[3];
    int fluid;
};

struct Contribution {
    Vec normal;
    Vec arm;
    Vec rigid_velocity;
    double area;
    double pressure_weight;
    double shear_weight;
};

struct SampleRequest {
    Stencil stencil;
    Contribution contribution;
};

// The map also fixes the host summation order by global box index.
using SamplePlan = std::map<int, std::vector<SampleRequest>>;

struct LoadBody {
    SurfaceSearch const& search;
    Vec const& displacement;
    Vec const& wall_velocity;
    Vec const& moment_center;
    Rotor const& rotor;
    bool two_sided;
};

struct LoadFields {
    amrex::MultiFab const& tags;
    amrex::MultiFab const& velocity;
    amrex::MultiFab const& pressure;
};

// At this magnitude a double still resolves steps of one sixteenth of a cell.
constexpr double resolved_z_cells = 0x1p48;
// A long path on a highly anisotropic grid can overlap arbitrarily many copies.
constexpr std::int64_t max_images_per_path = 4096;

void require_resolved_z(double logical)
{
    if (!(std::abs(logical) <= resolved_z_cells)) {
        throw std::runtime_error("IBM load Z coordinates exceed the periodic projection range");
    }
}

void require_z_projection(amrex::Geometry const& grid, double lower, double upper, double shift)
{
    double const h = grid.CellSize(2);
    double const z_lo = grid.ProbLo(2);
    require_resolved_z(lower / h);
    require_resolved_z(upper / h);
    require_resolved_z((lower - z_lo) / h);
    require_resolved_z((upper - z_lo) / h);
    require_resolved_z(shift / h);
}

AMREX_GPU_HOST_DEVICE
SampleValue sample_fields(Stencil const& stencil,
                          amrex::Array4<amrex::Real const> const& tags,
                          amrex::Array4<amrex::Real const> const& velocity,
                          amrex::Array4<amrex::Real const> const& pressure) noexcept
{
    SampleValue sample{};
    sample.fluid = 1;
    for (int k = 0; k <= 1; ++k) {
        double const wz = k == 0 ? 1 - stencil.fraction[2] : stencil.fraction[2];
        int const z = stencil.lower[2] + k;
        for (int j = 0; j <= 1; ++j) {
            double const wy = j == 0 ? 1 - stencil.fraction[1] : stencil.fraction[1];
            int const y = stencil.lower[1] + j;
            for (int i = 0; i <= 1; ++i) {
                double const wx = i == 0 ? 1 - stencil.fraction[0] : stencil.fraction[0];
                int const x = stencil.lower[0] + i;
                double const weight = wx * wy * wz;
                if (weight == 0) {
                    continue;
                }
                auto const tag = tags(x, y, z);
                if (tag != 0 && tag != 1) {
                    sample.fluid = 0;
                    return sample;
                }
                sample.pressure += weight * pressure(x, y, z);
                for (int component = 0; component < 3; ++component) {
                    sample.velocity[component] += weight * velocity(x, y, z, component);
                }
            }
        }
    }
    return sample;
}

Stencil locate_stencil(amrex::Geometry const& geometry, Vec const& q, amrex::IntVect& owner,
                       detail::MappedLoadGrid const* line)
{
    auto const& domain = geometry.Domain();
    Stencil stencil{};
    for (int axis = 0; axis < 3; ++axis) {
        if (line && axis == 1) {
            line->locate(q[axis], domain.smallEnd(axis), owner[axis],
                         stencil.lower[axis], stencil.fraction[axis]);
            continue;
        }
        auto const count = domain.length(axis);
        double logical = (q[axis] - geometry.ProbLo(axis)) / geometry.CellSize(axis);
        if (!std::isfinite(logical)) {
            throw std::runtime_error("Non-finite IBM load sample");
        }
        if (axis == 2) {
            require_resolved_z(logical);
            logical = std::fmod(logical, static_cast<double>(count));
            if (logical < 0) {
                logical += count;
            }
            if (logical >= count) {
                logical = 0;
            }
        } else if (logical < 0 || logical >= count) {
            throw std::runtime_error("IBM load sample is outside the XY domain");
        }

        int const cell = static_cast<int>(logical);
        owner[axis] = domain.smallEnd(axis) + cell;
        double const centered = logical - cell - 0.5;
        stencil.lower[axis] = owner[axis] - (centered < 0);
        stencil.fraction[axis] = centered < 0 ? centered + 1 : centered;
        if (axis < 2 && (stencil.lower[axis] < domain.smallEnd(axis)
                         || (stencil.lower[axis] == domain.bigEnd(axis)
                             && stencil.fraction[axis] > 0))) {
            throw std::runtime_error("IBM load stencil uses a cell outside the XY domain");
        }
    }
    // Interpolation indices are left in the owner's halo, including at a Z seam.
    return stencil;
}

// A sample's normal offset controls interpolation on a nonperiodic
// grid. Also check the nearest periodic image of every nonzero donor.
void check_sheet_side(amrex::Geometry const& grid, Stencil const& stencil,
                      Vec const& point, Vec const& outward)
{
    for (int n = 0; n < 8; ++n) {
        Vec offset;
        double weight = 1;
        for (int d = 0; d < 3; ++d) {
            int const high = (n >> d) & 1;
            int const index = stencil.lower[d] + high - grid.Domain().smallEnd(d);
            offset[d] = grid.ProbLo(d) + (index + 0.5) * grid.CellSize(d) - point[d];
            weight *= high ? stencil.fraction[d] : 1 - stencil.fraction[d];
        }
        if (weight == 0) {
            continue;
        }
        offset[2] = std::remainder(offset[2], grid.ProbLength(2));
        if (!finite(offset) || dot(offset, outward) <= 0) {
            throw std::runtime_error("IBM load sample crosses a periodic sheet image");
        }
    }
}

// A stretched-grid stencil can reach behind a tangent plane even when
// its sample is outside. Reject occluded donors, including periodic images.
void check_mapped_side(amrex::Geometry const& grid, detail::MappedLoadGrid const& line,
                       SurfaceSearch const& surface, Stencil const& stencil,
                       Vec const& point, Vec const& location, Vec const& normal)
{
    Vec origin = point;
    double const scale = std::max({grid.ProbLength(0),grid.ProbLength(1),grid.ProbLength(2)});
    for (int d = 0; d < 3; ++d) {
        origin[d] += 128*std::numeric_limits<double>::epsilon()*scale*normal[d];
    }
    double const period = grid.ProbLength(2);
    for (int n = 0; n < 8; ++n) {
        double weight = 1;
        int index[3];
        for (int d = 0; d < 3; ++d) {
            int const high = (n>>d)&1;
            index[d] = stencil.lower[d]+high-grid.Domain().smallEnd(d);
            weight *= high ? stencil.fraction[d] : 1-stencil.fraction[d];
        }
        if (weight == 0) continue;
        Vec donor{grid.ProbLo(0)+(index[0]+0.5)*grid.CellSize(0),line.center(index[1]),
                  grid.ProbLo(2)+(index[2]+0.5)*grid.CellSize(2)};
        donor[2] = location[2] + std::remainder(donor[2] - location[2], period);
        if (!finite(donor) || std::abs(donor[2] - point[2]) >= 0.5 * period
            || dot(subtract(donor, point), normal) <= 0 || surface.crosses(origin, donor)) {
            throw std::runtime_error("Mapped IBM load donor is occluded or beyond the local periodic image");
        }
    }
}

struct PeriodicImages {
    std::int64_t first, last;

    bool empty() const { return first > last; }
};

PeriodicImages overlapping_images(double start, double end, double lower, double upper,
                                  double period)
{
    double const first = std::ceil((start - upper) / period);
    double const last = std::floor((end - lower) / period);
    // The image number must round-trip through double to form its Z shift.
    constexpr double image_limit = 0x1p52;
    if (!(std::abs(first) <= image_limit && std::abs(last) <= image_limit)) {
        throw std::runtime_error("IBM load periodic image index exceeds the projection range");
    }
    return {static_cast<std::int64_t>(first), static_cast<std::int64_t>(last)};
}

struct LoadVisibility {
    SurfaceSearch const& surface;
    detail::Pose pose;
    Vec lower, upper;
    double period;
    bool spans_period;

    bool crosses(Vec a, Vec b) const
    {
        for (int d = 0; d < 2; ++d) {
            if (std::max(a[d], b[d]) < lower[d] || std::min(a[d], b[d]) > upper[d]) {
                return false;
            }
        }
        if (a[2] > b[2]) {
            std::swap(a, b);
        }
        auto const images = overlapping_images(a[2], b[2], lower[2], upper[2], period);
        double const length = b[2] - a[2];
        if (!std::isfinite(length) || images.last - images.first >= max_images_per_path) {
            throw std::runtime_error("IBM load path spans too many periodic images");
        }
        for (auto image = images.first; image <= images.last; ++image) {
            double const z_shift = static_cast<double>(image) * period;
            if (!std::isfinite(z_shift)) {
                throw std::runtime_error("IBM load periodic image shift is non-finite");
            }
            double first = 0;
            double last = 1;
            if (spans_period && length > 0) {
                // Clip the intersection interval so a crossing at a seam stays visible.
                double const slab_lower = lower[2] + z_shift;
                double const slab_upper = upper[2] + z_shift;
                if (!std::isfinite(slab_lower) || !std::isfinite(slab_upper)) {
                    throw std::runtime_error("IBM load periodic slab bounds are non-finite");
                }
                first = std::max(0., (slab_lower - a[2]) / length);
                last = std::min(1., (slab_upper - a[2]) / length);
                if (first > last) {
                    continue;
                }
            }
            auto from = subtract(a, pose.shift);
            auto to = subtract(b, pose.shift);
            from[2] -= z_shift;
            to[2] -= z_shift;
            if (pose.rotating) {
                from = pose.reference(from);
                to = pose.reference(to);
            }
            if (surface.crosses(from, to, first, last)) {
                return true;
            }
        }
        return false;
    }
};

struct VisibilityChecks {
    LoadVisibility self;
    std::vector<LoadVisibility> occluders;
    double wall_offset;
    bool check_self;

    void check(amrex::Geometry const& grid, Stencil const& stencil, Vec const& point,
               Vec const& location, Vec const& outward) const
    {
        Vec origin = point;
        for (int d = 0; d < 3; ++d) {
            origin[d] += wall_offset * outward[d];
        }

        auto check_path = [&](Vec const& target, char const* failure) {
            if (!finite(target)) {
                throw std::runtime_error("IBM load visibility path has a non-finite endpoint");
            }
            if (check_self && self.crosses(origin, target)) {
                throw std::runtime_error(std::string(failure) + " the immersed surface");
            }
            for (auto const& other : occluders) {
                if (other.crosses(origin, target)) {
                    throw std::runtime_error(std::string(failure) + " another immersed body");
                }
            }
        };

        check_path(location, "IBM load sample path is occluded by");
        for (int n = 0; n < 8; ++n) {
            Vec donor;
            double weight = 1;
            for (int d = 0; d < 3; ++d) {
                int const high = (n >> d) & 1;
                double const fraction = stencil.fraction[d];
                // Center coordinates in the same continuous image as the sample.
                donor[d] = location[d] + (high - fraction) * grid.CellSize(d);
                weight *= high ? fraction : 1 - fraction;
            }
            if (weight != 0) {
                check_path(donor, "IBM load donor path is occluded by");
            }
        }
    }
};

std::vector<LoadVisibility> select_occluders(amrex::Geometry const& grid,
                                            LoadVisibility const& current, double wall_offset,
                                            double load_offset,
                                            std::vector<detail::PlacedLoadSurface> const& surfaces,
                                            std::size_t body)
{
    if (surfaces.size() <= 1) {
        return {};
    }
    auto const h = grid.CellSizeArray();
    double const max_distance = (load_offset + 1) * std::hypot(double(h[0]), double(h[1]), double(h[2]))
                              + wall_offset;
    Vec reach_lo, reach_hi;
    for (int d = 0; d < 3; ++d) {
        // Normal displacement plus at most one cell of donor offset.
        double const reach = max_distance + h[d];
        reach_lo[d] = current.lower[d] - reach;
        reach_hi[d] = current.upper[d] + reach;
    }

    std::vector<LoadVisibility> occluders;
    for (std::size_t id = 0; id < surfaces.size(); ++id) {
        if (id == body) {
            continue;
        }
        auto const& other = surfaces[id];
        if (other.upper[0] < reach_lo[0] || other.lower[0] > reach_hi[0]
            || other.upper[1] < reach_lo[1] || other.lower[1] > reach_hi[1]) {
            continue;
        }
        Vec lower = other.lower;
        Vec upper = other.upper;
        if (other.spans_period) {
            lower[2] = grid.ProbLo(2);
            upper[2] = grid.ProbHi(2);
        }
        require_z_projection(grid, lower[2], upper[2], other.displacement[2]);
        if (overlapping_images(reach_lo[2], reach_hi[2], lower[2], upper[2],
                               current.period).empty()) {
            continue;
        }
        occluders.push_back({other.search, detail::Pose(other.displacement, other.rotor),
                            lower, upper, current.period, other.spans_period});
    }
    return occluders;
}

std::vector<Vec> clip_z(std::vector<Vec> const& polygon, double plane, bool keep_above)
{
    std::vector<Vec> result;
    if (polygon.empty()) {
        return result;
    }
    auto keep = [plane, keep_above](double z) {
        return keep_above ? z >= plane : z <= plane;
    };
    Vec previous = polygon.back();
    for (Vec const& current : polygon) {
        if (keep(previous[2]) != keep(current[2])) {
            double const fraction = (plane - previous[2]) / (current[2] - previous[2]);
            result.push_back({previous[0] + fraction * (current[0] - previous[0]),
                              previous[1] + fraction * (current[1] - previous[1]), plane});
        }
        if (keep(current[2])) {
            result.push_back(current);
        }
        previous = current;
    }
    return result;
}

void validate_inputs(amrex::Geometry const& geometry, LoadBody const& body,
                     LoadFields const& fields, double viscosity)
{
    if (geometry.Coord() != 0 || !geometry.Domain().ok() || !geometry.isPeriodic(2)
        || geometry.isPeriodic(0) || geometry.isPeriodic(1)) {
        throw std::invalid_argument("IBM loads require Cartesian geometry periodic only in Z");
    }
    if (!(body.two_sided ? body.search.planar_sheet() : body.search.closed())) {
        throw std::invalid_argument("Invalid surface for single-sided or two-sided IBM loads");
    }
    if (!finite(body.displacement) || !finite(body.wall_velocity)
        || !finite(body.moment_center) || !std::isfinite(viscosity) || viscosity < 0) {
        throw std::invalid_argument("IBM loads require a valid wall state");
    }
    auto const& tags = fields.tags;
    auto const& velocity = fields.velocity;
    auto const& pressure = fields.pressure;
    if (tags.nComp() != 1 || pressure.nComp() != 1 || velocity.nComp() != 3
        || !tags.ixType().cellCentered() || tags.boxArray() != velocity.boxArray()
        || tags.boxArray() != pressure.boxArray() || tags.DistributionMap() != velocity.DistributionMap()
        || tags.DistributionMap() != pressure.DistributionMap()) {
        throw std::invalid_argument("IBM load fields must share a cell-centered layout");
    }
    for (int axis = 0; axis < 3; ++axis) {
        double const length = double(geometry.ProbHi(axis)) - double(geometry.ProbLo(axis));
        if (tags.nGrow(axis) < 1 || velocity.nGrow(axis) < 1 || pressure.nGrow(axis) < 1
            || !(geometry.CellSize(axis) > 0) || !std::isfinite(geometry.CellSize(axis))
            || !(length > 0) || !std::isfinite(length)) {
            throw std::invalid_argument("IBM load fields require one halo and a finite Cartesian grid");
        }
    }
}

struct SamplePlanner {
    amrex::Geometry const& geometry;
    LoadBody const& body;
    amrex::BoxArray const& boxes;
    amrex::DistributionMapping const& distribution;
    int rank;
    ShearScheme shear_scheme;
    double load_offset;
    detail::MappedLoadGrid const* line;
    VisibilityChecks const& visibility;
    SamplePlan plan;
    std::vector<std::pair<int, amrex::Box>> owners;

    void collect(Vec const& point, Vec const& normal, double area)
    {
        auto const arm = subtract(point, body.moment_center);
        double h = 0;
        for (int axis = 0; axis < 3; ++axis) {
            double const width = line && axis == 1 ? line->width(point[1]) : geometry.CellSize(axis);
            h += std::abs(normal[axis]) * width;
        }
        // The projected cell width bounds the stencil reach toward the tangent plane.
        std::array<double, 2> const distance{load_offset * h, (load_offset + 1) * h};
        std::array<double, 2> const pressure_weight{load_offset + 1, -load_offset};
        double const norm_squared = distance[0] * distance[0] + distance[1] * distance[1];

        std::array<double, 2> quadratic_weight{};
        if (shear_scheme == ShearScheme::Quadratic) {
            // Derivative at zero of the interpolant through the wall and both samples.
            double const delta = distance[1] - distance[0];
            quadratic_weight = {distance[1] / (distance[0] * delta),
                               -distance[0] / (distance[1] * delta)};
        }

        // Reversing the winding of a sheet swaps the two independent traces.
        for (int request = 0; request < (body.two_sided ? 4 : 2); ++request) {
            int const sample = request % 2;
            Vec location, outward;
            for (int axis = 0; axis < 3; ++axis) {
                outward[axis] = request < 2 ? normal[axis] : -normal[axis];
                location[axis] = point[axis] + distance[sample] * outward[axis];
            }
            amrex::IntVect owner;
            auto const stencil = locate_stencil(geometry, location, owner, line);
            if (line) {
                check_mapped_side(geometry, *line, body.search, stencil, point, location, outward);
            }
            if (body.two_sided) {
                check_sheet_side(geometry, stencil, point, outward);
            }
            boxes.intersections(amrex::Box(owner, owner), owners);
            if (owners.size() != 1) {
                throw std::runtime_error("IBM load sample requires one valid owning box");
            }
            int const box = owners.front().first;
            if (distribution[box] != rank) {
                continue;
            }
            if (!line && (visibility.check_self || !visibility.occluders.empty())) {
                visibility.check(geometry, stencil, point, location, outward);
            }

            double const sample_area = area / 3;
            double const derivative_weight = shear_scheme == ShearScheme::Quadratic
                ? sample_area * quadratic_weight[sample]
                : sample_area * distance[sample] / norm_squared;
            // Subtract the rigid rotation at the sample before fitting the derivative.
            Vec rigid = body.wall_velocity;
            if (body.rotor.enabled) {
                int const a = body.rotor.first(), b = body.rotor.second();
                rigid[a] -= body.rotor.omega * (location[b] - body.rotor.center[b]);
                rigid[b] += body.rotor.omega * (location[a] - body.rotor.center[a]);
            }
            plan[box].push_back({stencil, {outward, arm, rigid, sample == 0 ? sample_area : 0,
                                         sample_area * pressure_weight[sample], derivative_weight}});
        }
    }
};

SamplePlan plan_samples(amrex::Geometry const& geometry, LoadBody const& body,
                        amrex::MultiFab const& tags, ShearScheme shear_scheme, double load_offset,
                        detail::MappedLoadGrid const* line,
                        std::vector<detail::PlacedLoadSurface> const& surfaces, std::size_t body_id)
{
    auto const& surface = body.search.surface();
    detail::Pose const pose(body.displacement, body.rotor);
    std::vector<Vec> points = surface.points;
    if (body.rotor.enabled) {
        for (Vec& point : points) {
            point = pose.world(point);
        }
    }
    // Rotors are validated to have zero translation.
    auto const& oriented = body.rotor.enabled ? points : surface.points;
    Vec lower = points.front();
    for (int d = 0; d < 3; ++d) {
        lower[d] += body.displacement[d];
    }
    Vec upper = lower;
    for (Vec& point : points) {
        for (int axis = 0; axis < 3; ++axis) {
            point[axis] += body.displacement[axis];
            lower[axis] = std::min(lower[axis], point[axis]);
            upper[axis] = std::max(upper[axis], point[axis]);
        }
        if (!finite(point) || point[0] < geometry.ProbLo(0) || point[0] > geometry.ProbHi(0)
            || point[1] < geometry.ProbLo(1) || point[1] > geometry.ProbHi(1)) {
            throw std::runtime_error("IBM surface is outside the XY domain or non-finite");
        }
    }
    auto const z_limits = std::minmax_element(oriented.begin(), oriented.end(),
        [](Vec const& a, Vec const& b) { return a[2] < b[2]; });
    double const z_lo = geometry.ProbLo(2);
    double const z_hi = geometry.ProbHi(2);
    double const period = z_hi - z_lo;
    double const extent = (*z_limits.second)[2] - (*z_limits.first)[2];
    if (!std::isfinite(extent)) {
        throw std::runtime_error("IBM load surface Z extent is non-finite");
    }
    bool const spans_period = extent >= period;
    if (spans_period) {
        double const body_lo = (*z_limits.first)[2] + body.displacement[2];
        double const body_hi = (*z_limits.second)[2] + body.displacement[2];
        if (body_lo >= z_lo || body_hi <= z_hi) {
            throw std::runtime_error("Spanning IBM load surface must extend beyond both Z boundaries");
        }
        lower[2] = z_lo;
        upper[2] = z_hi;
    }
    require_z_projection(geometry, lower[2], upper[2], body.displacement[2]);

    LoadVisibility const self{body.search, pose, lower, upper, period, spans_period};
    double const scale = std::max({double(geometry.ProbLength(0)),
                                  double(geometry.ProbLength(1)), period});
    double const wall_offset = 128 * std::numeric_limits<double>::epsilon() * scale;
    VisibilityChecks const visibility{
        self, select_occluders(geometry, self, wall_offset, load_offset, surfaces, body_id),
        wall_offset, !body.two_sided};

    BL_PROFILE("ibm::plan_samples");
    SamplePlanner planner{geometry, body, tags.boxArray(), tags.DistributionMap(),
                          amrex::ParallelDescriptor::MyProc(), shear_scheme, load_offset, line, visibility, {}, {}};
    for (Triangle const& face : surface.faces) {
        std::vector<Vec> polygon{points[face[0]], points[face[1]], points[face[2]]};
        if (spans_period) {
            polygon = clip_z(clip_z(polygon, z_lo, true), z_hi, false);
        }
        if (polygon.size() < 3) {
            continue;
        }

        Vec const& origin = oriented[face[0]];
        auto const face_cross = cross(subtract(oriented[face[1]], origin),
                                      subtract(oriented[face[2]], origin));
        double const twice_area = std::sqrt(dot(face_cross, face_cross));
        if (!(twice_area > 0) || !std::isfinite(twice_area)) {
            throw std::runtime_error("Invalid IBM load face area");
        }
        Vec normal;
        for (int axis = 0; axis < 3; ++axis) {
            normal[axis] = face_cross[axis] / twice_area;
        }

        for (std::size_t fan = 1; fan + 1 < polygon.size(); ++fan) {
            std::array<Vec, 3> const triangle{polygon[0], polygon[fan], polygon[fan + 1]};
            auto const area_vector = cross(subtract(triangle[1], triangle[0]),
                                           subtract(triangle[2], triangle[0]));
            double const area = 0.5 * std::sqrt(dot(area_vector, area_vector));
            if (area == 0) {
                continue;
            }

            // A degree-two rule integrates both affine pressure force and its moment.
            for (int vertex = 0; vertex < 3; ++vertex) {
                Vec point;
                for (int axis = 0; axis < 3; ++axis) {
                    point[axis] = (4 * triangle[vertex][axis] + triangle[(vertex + 1) % 3][axis]
                                   + triangle[(vertex + 2) % 3][axis]) / 6;
                }
                planner.collect(point, normal, area);
            }
        }
    }
    return std::move(planner.plan);
}

void accumulate(std::array<double, 13>& sums, Contribution const& contribution,
                SampleValue const& value, double viscosity)
{
    auto const& normal = contribution.normal;
    Vec const relative = subtract({value.velocity[0], value.velocity[1], value.velocity[2]},
                                  contribution.rigid_velocity);
    double const normal_velocity = dot(relative, normal);
    Vec pressure_force;
    Vec viscous_force;
    for (int axis = 0; axis < 3; ++axis) {
        pressure_force[axis] = -contribution.pressure_weight * value.pressure * normal[axis];
        // The derivative weights apply to wall-relative tangential velocity.
        double const tangent = relative[axis] - normal_velocity * normal[axis];
        viscous_force[axis] = viscosity * contribution.shear_weight * tangent;
    }
    auto const pressure_moment = cross(contribution.arm, pressure_force);
    auto const viscous_moment = cross(contribution.arm, viscous_force);
    for (int axis = 0; axis < 3; ++axis) {
        sums[axis] += pressure_force[axis];
        sums[axis + 3] += viscous_force[axis];
        sums[axis + 6] += pressure_moment[axis];
        sums[axis + 9] += viscous_moment[axis];
    }
    sums[12] += contribution.area;
}

#ifdef AMREX_USE_GPU
// A cursor identifies a position in the immutable plan. Packing the stencils and
// merging the returned values consume the same range in the same order.
class SampleCursor {
public:
    explicit SampleCursor(SamplePlan const& plan) : next_box(plan.begin()), end(plan.end()) {}

    bool done() const { return next_box == end; }

    template<class Consume>
    std::size_t take(std::size_t limit, Consume const& consume)
    {
        std::size_t taken = 0;
        while (taken < limit && !done()) {
            auto const& requests = next_box->second;
            auto const count = std::min(limit - taken, requests.size() - offset);
            consume(next_box->first, requests.data() + offset, count, taken);
            taken += count;
            offset += count;
            if (offset == requests.size()) {
                ++next_box;
                offset = 0;
            }
        }
        return taken;
    }

private:
    SamplePlan::const_iterator next_box, end;
    std::size_t offset = 0;
};
#endif

int sample_plan(SamplePlan const& plan, LoadFields const& fields, double viscosity,
                std::array<double, 13>& sums)
{
    BL_PROFILE("ibm::sample_loads");
    if (plan.empty()) {
        return 0;
    }
    int failed = 0;
    auto const add = [&](Contribution const& contribution, SampleValue const& value) {
        if (!value.fluid || !std::isfinite(value.pressure)
            || !finite({value.velocity[0], value.velocity[1], value.velocity[2]})) {
            failed = 1;
        } else {
            accumulate(sums, contribution, value, viscosity);
        }
    };

#ifdef AMREX_USE_GPU
    // Use one transfer in each direction even when a batch spans several boxes.
    constexpr std::size_t batch_limit = 32768;
    std::size_t capacity = 0;
    for (auto const& entry : plan) {
        capacity += std::min(batch_limit - capacity, entry.second.size());
        if (capacity == batch_limit) {
            break;
        }
    }
    amrex::Gpu::HostVector<Stencil> packed(capacity);
    amrex::Gpu::HostVector<SampleValue> sampled(capacity);
    amrex::Gpu::DeviceVector<Stencil> device_stencils(capacity);
    amrex::Gpu::DeviceVector<SampleValue> device_values(capacity);
    auto const tag = fields.tags.const_arrays();
    auto const vel = fields.velocity.const_arrays();
    auto const p = fields.pressure.const_arrays();
    auto const pack = [&](int box, SampleRequest const* requests, std::size_t count,
                          std::size_t batch_offset) {
        int const local_box = fields.tags.localindex(box);
        for (std::size_t i = 0; i < count; ++i) {
            packed[batch_offset + i] = requests[i].stencil;
            packed[batch_offset + i].local_box = local_box;
        }
    };
    auto const merge = [&](int, SampleRequest const* requests, std::size_t count,
                           std::size_t batch_offset) {
        for (std::size_t i = 0; i < count; ++i) {
            add(requests[i].contribution, sampled[batch_offset + i]);
        }
    };

    SampleCursor next(plan);
    while (!next.done()) {
        BL_PROFILE("ibm::sample_batch");
        auto batch = next;
        auto const count = next.take(capacity, pack);
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, packed.begin(), packed.begin() + count,
                         device_stencils.begin());
        auto const* stencils = device_stencils.data();
        auto* values = device_values.data();
        amrex::ParallelFor(static_cast<amrex::Long>(count),
                           [=] AMREX_GPU_DEVICE(amrex::Long i) noexcept {
            auto const& stencil = stencils[i];
            int const box = stencil.local_box;
            values[i] = sample_fields(stencil, tag[box], vel[box], p[box]);
        });
        // The blocking copy also completes the kernel before host merging and reuse.
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, device_values.begin(), device_values.begin() + count,
                         sampled.begin());
        batch.take(count, merge);
    }
#else
    for (auto const& [box, requests] : plan) {
        auto const tag = fields.tags.const_array(box);
        auto const vel = fields.velocity.const_array(box);
        auto const p = fields.pressure.const_array(box);
        for (auto const& request : requests) {
            add(request.contribution, sample_fields(request.stencil, tag, vel, p));
        }
    }
#endif
    return failed;
}

Loads integrate(amrex::Geometry const& geometry, LoadBody const& body,
                LoadFields const& fields, double viscosity, ShearScheme shear_scheme,
                detail::MappedLoadGrid const* line, double load_offset,
                std::vector<detail::PlacedLoadSurface> const& surfaces = {}, std::size_t body_id = 0)
{
    SamplePlan plan;
    std::string error;
    try {
        body.rotor.validate();
        if (body.rotor.enabled && (body.displacement != Vec{} || body.wall_velocity != Vec{})) {
            throw std::invalid_argument("IBM rotor loads require zero translation");
        }
        validate_inputs(geometry, body, fields, viscosity);
        if (shear_scheme != ShearScheme::LinearFit && shear_scheme != ShearScheme::Quadratic) {
            throw std::invalid_argument("Unknown IBM shear reconstruction");
        }
        if (!std::isfinite(load_offset) || load_offset < 1 || load_offset > 2) {
            throw std::invalid_argument("IBM load_offset must be finite and in [1, 2]");
        }
        if (load_offset != default_load_offset && (line || body.two_sided)) {
            throw std::invalid_argument("Non-default IBM load_offset requires uniform-grid closed-surface triangle loads");
        }
        if (line) {
            line->require_layout(geometry, fields.tags);
        }
        plan = plan_samples(geometry, body, fields.tags, shear_scheme, load_offset, line, surfaces, body_id);
    } catch (std::exception const& failure) {
        error = failure.what();
    }
    int failed = !error.empty();
    amrex::ParallelDescriptor::ReduceIntMax(failed);
    if (failed) {
        throw std::runtime_error(error.empty() ? "IBM load sampling plan failed on another rank" : error);
    }

    std::array<double, 13> sums{};
    failed = sample_plan(plan, fields, viscosity, sums);
    BL_PROFILE("ibm::reduce_loads");
    amrex::ParallelDescriptor::ReduceIntMax(failed);
    if (failed) {
        throw std::runtime_error("IBM load stencil contains solid, invalid tags or non-finite fields");
    }
    amrex::ParallelDescriptor::ReduceRealSum(sums.data(), static_cast<int>(sums.size()));
    if (!std::all_of(sums.begin(), sums.end(), [](double x) { return std::isfinite(x); })) {
        throw std::runtime_error("IBM load integration produced a non-finite result");
    }
    return {{sums[0], sums[1], sums[2]}, {sums[3], sums[4], sums[5]},
            {sums[6], sums[7], sums[8]}, {sums[9], sums[10], sums[11]}, sums[12]};
}

} // namespace

Loads integrate_loads(amrex::Geometry const& geometry, SurfaceSearch const& search,
                      Vec const& displacement, Vec const& wall_velocity,
                      Vec const& moment_center, amrex::MultiFab const& tags,
                      amrex::MultiFab const& velocity, amrex::MultiFab const& pressure,
                      double viscosity, ShearScheme shear_scheme, Rotor const& rotor, bool two_sided,
                      double load_offset)
{
    return integrate(geometry, {search, displacement, wall_velocity, moment_center, rotor, two_sided},
                     {tags, velocity, pressure}, viscosity, shear_scheme, nullptr, load_offset);
}

Loads detail::integrate_loads(amrex::Geometry const& geometry,
                              std::vector<PlacedLoadSurface> const& surfaces, std::size_t body,
                              Vec const& wall_velocity, Vec const& moment_center, amrex::MultiFab const& tags,
                              amrex::MultiFab const& velocity, amrex::MultiFab const& pressure,
                              double viscosity, ShearScheme shear_scheme, double load_offset)
{
    auto const& current = surfaces.at(body);
    return integrate(geometry, {current.search, current.displacement, wall_velocity, moment_center,
                                current.rotor, current.search.planar_sheet()},
                     {tags, velocity, pressure}, viscosity, shear_scheme, nullptr, load_offset, surfaces, body);
}

Loads detail::integrate_mapped_loads(amrex::Geometry const& geometry, MappedLoadGrid const& line,
                                     SurfaceSearch const& search, Vec const& center,
                                     amrex::MultiFab const& tags, amrex::MultiFab const& velocity,
                                     amrex::MultiFab const& pressure, double viscosity, ShearScheme scheme)
{
    return integrate(geometry, {search, {}, {}, center, {}, false}, {tags, velocity, pressure},
                     viscosity, scheme, &line, default_load_offset);
}

} // namespace avwis::ibm
