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
#include <map>
#include <limits>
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

struct BoxSamples {
    std::vector<Stencil> stencils;
    std::vector<Contribution> contributions;
};

using SamplePlan = std::map<int, BoxSamples>;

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
            line->locate(q[axis],domain.smallEnd(axis),owner[axis],
                         stencil.lower[axis],stencil.fraction[axis]);
            continue;
        }
        auto const count = domain.length(axis);
        double logical = (q[axis] - geometry.ProbLo(axis)) / geometry.CellSize(axis);
        if (!std::isfinite(logical)) {
            throw std::runtime_error("Non-finite IBM load sample");
        }
        if (axis == 2) {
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
            int const high = (n>>d)&1;
            int const index = stencil.lower[d]+high-grid.Domain().smallEnd(d);
            offset[d] = grid.ProbLo(d)+(index+0.5)*grid.CellSize(d)-point[d];
            weight *= high ? stencil.fraction[d] : 1-stencil.fraction[d];
        }
        offset[2] = std::remainder(offset[2],grid.ProbLength(2));
        if (weight && dot(offset,outward) <= 0) {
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
        donor[2] = location[2]+std::remainder(donor[2]-location[2],period);
        if (std::abs(donor[2]-point[2]) >= 0.5*period ||
            dot(subtract(donor,point),normal) <= 0 || surface.crosses(origin,donor)) {
            throw std::runtime_error("Mapped IBM load donor is occluded or beyond the local periodic image");
        }
    }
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
            if (std::max(a[d],b[d]) < lower[d] || std::min(a[d],b[d]) > upper[d]) return false;
        }
        if (a[2] > b[2]) std::swap(a,b);
        double const first_image = std::ceil((a[2]-upper[2])/period);
        double const last_image = std::floor((b[2]-lower[2])/period);
        double const length = b[2]-a[2];
        for (double image = first_image; image <= last_image; ++image) {
            double const z_shift = image*period;
            double first = 0, last = 1;
            if (spans_period && length > 0) {
                // Only the part of each image in the physical slab is present.
                // Restrict the intersection rather than splitting the segment at
                // the seam, which would exclude crossings at split endpoints.
                first = std::max(0.,((lower[2]+z_shift)-a[2])/length);
                last = std::min(1.,((upper[2]+z_shift)-a[2])/length);
                if (first > last) continue;
            }
            auto from = subtract(a,pose.shift), to = subtract(b,pose.shift);
            from[2] -= z_shift;
            to[2] -= z_shift;
            if (pose.rotating) {
                from = pose.reference(from);
                to = pose.reference(to);
            }
            if (surface.crosses(from,to,first,last)) return true;
        }
        return false;
    }
};

void check_visibility(amrex::Geometry const& grid, Stencil const& stencil, Vec const& point,
                      Vec const& location, Vec const& normal, double wall_offset,
                      LoadVisibility const& self, bool check_self,
                      std::vector<LoadVisibility> const& occluders)
{
    Vec origin = point;
    for (int d = 0; d < 3; ++d) {
        origin[d] += wall_offset*normal[d];
    }

    auto check_path = [&](Vec const& target, char const* failure) {
        if (check_self && self.crosses(origin,target)) {
            throw std::runtime_error(std::string(failure)+" the immersed surface");
        }
        for (auto const& other : occluders) {
            if (other.crosses(origin,target)) {
                throw std::runtime_error(std::string(failure)+" another immersed body");
            }
        }
    };

    check_path(location,"IBM load sample path is occluded by");
    for (int n = 0; n < 8; ++n) {
        Vec donor;
        double weight = 1;
        for (int d = 0; d < 3; ++d) {
            int const high = (n>>d)&1;
            double const fraction = stencil.fraction[d];
            // Center coordinates in the same continuous image as the sample.
            donor[d] = location[d]+(high-fraction)*grid.CellSize(d);
            weight *= high ? fraction : 1-fraction;
        }
        if (weight != 0) check_path(donor,"IBM load donor path is occluded by");
    }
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

void validate_inputs(amrex::Geometry const& geometry, SurfaceSearch const& search,
                     Vec const& displacement, Vec const& wall_velocity,
                     Vec const& moment_center, amrex::MultiFab const& tags,
                     amrex::MultiFab const& velocity, amrex::MultiFab const& pressure,
                     double viscosity, bool two_sided)
{
    if (geometry.Coord() != 0 || !geometry.Domain().ok() || !geometry.isPeriodic(2)
        || geometry.isPeriodic(0) || geometry.isPeriodic(1)) {
        throw std::invalid_argument("IBM loads require Cartesian geometry periodic only in Z");
    }
    if (!(two_sided ? search.planar_sheet() : search.closed())) {
        throw std::invalid_argument("Invalid surface for single-sided or two-sided IBM loads");
    }
    if (!finite(displacement) || !finite(wall_velocity)
        || !finite(moment_center) || !std::isfinite(viscosity) || viscosity < 0) {
        throw std::invalid_argument("IBM loads require a valid wall state");
    }
    if (tags.nComp() != 1 || pressure.nComp() != 1 || velocity.nComp() != 3
        || !tags.ixType().cellCentered() || tags.boxArray() != velocity.boxArray()
        || tags.boxArray() != pressure.boxArray() || tags.DistributionMap() != velocity.DistributionMap()
        || tags.DistributionMap() != pressure.DistributionMap()) {
        throw std::invalid_argument("IBM load fields must share a cell-centered layout");
    }
    for (int axis = 0; axis < 3; ++axis) {
        if (tags.nGrow(axis) < 1 || velocity.nGrow(axis) < 1 || pressure.nGrow(axis) < 1
            || !(geometry.CellSize(axis) > 0) || !std::isfinite(geometry.CellSize(axis))) {
            throw std::invalid_argument("IBM load fields require one halo and positive cell sizes");
        }
    }
}

SamplePlan plan_samples(amrex::Geometry const& geometry, SurfaceSearch const& search,
                        Vec const& displacement, Vec const& moment_center,
                        amrex::MultiFab const& tags, ShearScheme shear_scheme,
                        Vec const& wall_velocity, Rotor const& rotor, bool two_sided,
                        detail::MappedLoadGrid const* line,
                        std::vector<detail::PlacedLoadSurface> const& surfaces, std::size_t body)
{
    auto const& surface = search.surface();
    detail::Pose const pose(displacement,rotor);
    std::vector<Vec> points = surface.points;
    if (rotor.enabled) {
        for (Vec& point : points) point = pose.world(point);
    }
    auto const& oriented = rotor.enabled ? points : surface.points;
    Vec lower = points.front();
    for (int d = 0; d < 3; ++d) lower[d] += displacement[d];
    Vec upper = lower;
    for (Vec& point : points) {
        for (int axis = 0; axis < 3; ++axis) {
            point[axis] += displacement[axis];
            lower[axis] = std::min(lower[axis],point[axis]);
            upper[axis] = std::max(upper[axis],point[axis]);
        }
        if (!finite(point) || point[0] < geometry.ProbLo(0) || point[0] > geometry.ProbHi(0)
            || point[1] < geometry.ProbLo(1) || point[1] > geometry.ProbHi(1)) {
            throw std::runtime_error("IBM surface is outside the XY domain or non-finite");
        }
    }

    auto const z_limits = std::minmax_element(
        oriented.begin(), oriented.end(),
        [](Vec const& a, Vec const& b) { return a[2] < b[2]; });
    double const z_lo = geometry.ProbLo(2);
    double const z_hi = geometry.ProbHi(2);
    bool const spans_period = (*z_limits.second)[2] - (*z_limits.first)[2] >= z_hi - z_lo;
    double const body_lo = (*z_limits.first)[2]+displacement[2];
    double const body_hi = (*z_limits.second)[2]+displacement[2];
    if (spans_period && (body_lo >= z_lo || body_hi <= z_hi)) {
        throw std::runtime_error("Spanning IBM load surface must extend beyond both Z boundaries");
    }
    double const period = z_hi-z_lo;
    if (spans_period) {
        lower[2] = z_lo;
        upper[2] = z_hi;
    }
    LoadVisibility const visibility{search,pose,lower,upper,period,spans_period};
    double const scale = std::max({double(geometry.ProbLength(0)),
                                   double(geometry.ProbLength(1)),period});
    double const wall_offset = 128*std::numeric_limits<double>::epsilon()*scale;

    std::vector<LoadVisibility> occluders;
    if (surfaces.size() > 1) {
        auto const h = geometry.CellSizeArray();
        double const max_distance = 2.5*std::hypot(double(h[0]),double(h[1]),double(h[2]))
                                   + wall_offset;
        Vec reach_lo, reach_hi;
        for (int d = 0; d < 3; ++d) {
            // Normal displacement plus at most one cell of donor offset.
            double const reach = max_distance+h[d];
            reach_lo[d] = lower[d]-reach;
            reach_hi[d] = upper[d]+reach;
        }
        for (std::size_t id = 0; id < surfaces.size(); ++id) {
            if (id == body) continue;
            auto const& other = surfaces[id];
            if (other.upper[0] < reach_lo[0] || other.lower[0] > reach_hi[0] ||
                other.upper[1] < reach_lo[1] || other.lower[1] > reach_hi[1]) continue;
            Vec other_lo = other.lower, other_hi = other.upper;
            if (other.spans_period) {
                other_lo[2] = z_lo;
                other_hi[2] = z_hi;
            }
            if (std::ceil((reach_lo[2]-other_hi[2])/period) >
                std::floor((reach_hi[2]-other_lo[2])/period)) continue;
            occluders.push_back({other.search,detail::Pose(other.displacement,other.rotor),
                                other_lo,other_hi,period,other.spans_period});
        }
    }

    BL_PROFILE("ibm::plan_samples");
    SamplePlan plan;
    auto const rank = amrex::ParallelDescriptor::MyProc();
    auto const& boxes = tags.boxArray();
    auto const& distribution = tags.DistributionMap();
    std::vector<std::pair<int, amrex::Box>> owners;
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
                auto const arm = subtract(point, moment_center);
                double h = 0;
                for (int axis = 0; axis < 3; ++axis) {
                    double const width = line && axis == 1 ? line->width(point[1])
                                                           : geometry.CellSize(axis);
                    h += std::abs(normal[axis])*width;
                }
                // The projected cell width bounds the stencil reach toward the local tangent plane.
                std::array<double, 2> const distance{1.5 * h, 2.5 * h};
                std::array<double, 2> const pressure_weight{2.5, -1.5};
                double const norm_squared = distance[0] * distance[0] + distance[1] * distance[1];

                std::array<double, 2> quadratic_weight{};
                if (shear_scheme == ShearScheme::Quadratic) {
                    // Derivative at zero of the interpolant through the wall and both samples.
                    double const delta = distance[1] - distance[0];
                    quadratic_weight = {distance[1] / (distance[0] * delta),
                                    -distance[0] / (distance[1] * delta)};
                }
                // Each side has its own pressure trace and tangential
                // derivative. Reversing the sheet winding swaps these pairs.
                for (int request = 0; request < (two_sided ? 4 : 2); ++request) {
                    int const sample = request%2;
                    Vec location, outward;
                    for (int axis = 0; axis < 3; ++axis) {
                        outward[axis] = request < 2 ? normal[axis] : -normal[axis];
                        location[axis] = point[axis] + distance[sample]*outward[axis];
                    }
                    amrex::IntVect owner;
                    auto const stencil = locate_stencil(geometry, location, owner,line);
                    if (line) check_mapped_side(geometry,*line,search,stencil,point,location,outward);
                    if (two_sided) check_sheet_side(geometry,stencil,point,outward);
                    boxes.intersections(amrex::Box(owner, owner), owners);
                    if (owners.size() != 1) {
                        throw std::runtime_error("IBM load sample requires one valid owning box");
                    }
                    int const box = owners.front().first;
                    if (distribution[box] == rank) {
                        if (!line && (!two_sided || !occluders.empty())) {
                            check_visibility(geometry,stencil,point,location,outward,wall_offset,
                                             visibility,!two_sided,occluders);
                        }
                        double const sample_area = area / 3;
                        double const derivative_weight = shear_scheme == ShearScheme::Quadratic
                            ? sample_area * quadratic_weight[sample]
                            : sample_area * distance[sample] / norm_squared;
                        auto& requests = plan[box];
                        requests.stencils.push_back(stencil);
                        // A rigid rotation has zero strain. Subtract it at the sample
                        // (not just the wall) before fitting the normal derivative.
                        Vec rigid = wall_velocity;
                        if (rotor.enabled) {
                            int const a = rotor.first(), b = rotor.second();
                            rigid[a] -= rotor.omega * (location[b]-rotor.center[b]);
                            rigid[b] += rotor.omega * (location[a]-rotor.center[a]);
                        }
                        requests.contributions.push_back({outward, arm, rigid, sample == 0 ? sample_area : 0,
                                                          sample_area * pressure_weight[sample],
                                                          derivative_weight});
                    }
                }
            }
        }
    }
    return plan;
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

// Preserve the host summation order across boxes. The plan only contains
// local boxes and the three input fields use the same distribution.
int sample_plan(SamplePlan const& plan, amrex::MultiFab const& tags,
                amrex::MultiFab const& velocity, amrex::MultiFab const& pressure,
                double viscosity, std::array<double,13>& sums)
{
    BL_PROFILE("ibm::sample_loads");
    if (plan.empty()) return 0;
    int failed = 0;
    auto const add = [&](Contribution const& contribution, SampleValue const& value) {
        if (!value.fluid || !std::isfinite(value.pressure) ||
            !finite({value.velocity[0],value.velocity[1],value.velocity[2]})) {
            failed = 1;
        } else {
            accumulate(sums,contribution,value,viscosity);
        }
    };

#ifdef AMREX_USE_GPU
    // Bound scratch space independently of surface resolution. One transfer
    // in each direction per batch, including batches spanning several boxes.
    constexpr std::size_t batch_limit = 32768;
    std::size_t capacity = 0;
    for (auto const& entry : plan) {
        capacity += std::min(batch_limit-capacity,entry.second.stencils.size());
    }
    amrex::Gpu::HostVector<Stencil> packed(capacity);
    amrex::Gpu::HostVector<SampleValue> sampled(capacity);
    amrex::Gpu::DeviceVector<Stencil> device_stencils(capacity);
    amrex::Gpu::DeviceVector<SampleValue> device_values(capacity);
    std::vector<Contribution const*> contributions(capacity);
    auto const tag = tags.const_arrays();
    auto const vel = velocity.const_arrays();
    auto const p = pressure.const_arrays();
    std::size_t count = 0;
    auto const flush = [&]() {
        BL_PROFILE("ibm::sample_batch");
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,packed.begin(),packed.begin()+count,
                         device_stencils.begin());
        auto const* stencils = device_stencils.data();
        auto* values = device_values.data();
        amrex::ParallelFor(static_cast<amrex::Long>(count),
                           [=] AMREX_GPU_DEVICE(amrex::Long i) noexcept {
            auto const& stencil = stencils[i];
            int const box = stencil.local_box;
            values[i] = sample_fields(stencil,tag[box],vel[box],p[box]);
        });
        amrex::Gpu::copy(amrex::Gpu::deviceToHost,device_values.begin(),device_values.begin()+count,
                         sampled.begin());
        for (std::size_t i = 0; i < count; ++i) add(*contributions[i],sampled[i]);
        count = 0;
    };
    for (auto const& entry : plan) {
        int const box = tags.localindex(entry.first);
        auto const& requests = entry.second;
        for (std::size_t i = 0; i < requests.stencils.size(); ++i) {
            packed[count] = requests.stencils[i];
            packed[count].local_box = box;
            contributions[count++] = &requests.contributions[i];
            if (count == capacity) flush();
        }
    }
    if (count != 0) flush();
#else
    for (auto const& entry : plan) {
        int const box = entry.first;
        auto const tag = tags.const_array(box);
        auto const vel = velocity.const_array(box);
        auto const p = pressure.const_array(box);
        auto const& requests = entry.second;
        for (std::size_t i = 0; i < requests.stencils.size(); ++i) {
            add(requests.contributions[i],sample_fields(requests.stencils[i],tag,vel,p));
        }
    }
#endif
    return failed;
}

Loads integrate(amrex::Geometry const& geometry, SurfaceSearch const& search,
                      Vec const& displacement, Vec const& wall_velocity,
                      Vec const& moment_center, amrex::MultiFab const& tags,
                      amrex::MultiFab const& velocity, amrex::MultiFab const& pressure,
                      double viscosity, ShearScheme shear_scheme, Rotor const& rotor, bool two_sided,
                      detail::MappedLoadGrid const* line,
                      std::vector<detail::PlacedLoadSurface> const& surfaces = {}, std::size_t body = 0)
{
    SamplePlan plan;
    std::string error;
    try {
        rotor.validate();
        if (rotor.enabled && (displacement != Vec{} || wall_velocity != Vec{})) {
            throw std::invalid_argument("IBM rotor loads require zero translation");
        }
        validate_inputs(geometry, search, displacement, wall_velocity, moment_center,
                        tags, velocity, pressure, viscosity,two_sided);
        if (shear_scheme != ShearScheme::LinearFit && shear_scheme != ShearScheme::Quadratic) {
            throw std::invalid_argument("Unknown IBM shear reconstruction");
        }
        if (line) line->require_layout(geometry,tags);
        plan = plan_samples(geometry, search, displacement, moment_center, tags,
                            shear_scheme,wall_velocity,rotor,two_sided,line,surfaces,body);
    } catch (std::exception const& failure) {
        error = failure.what();
    }
    int failed = !error.empty();
    amrex::ParallelDescriptor::ReduceIntMax(failed);
    if (failed) {
        throw std::runtime_error(error.empty() ? "IBM load sampling plan failed on another rank" : error);
    }

    std::array<double, 13> sums{};
    failed = sample_plan(plan,tags,velocity,pressure,viscosity,sums);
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
                      double viscosity, ShearScheme shear_scheme, Rotor const& rotor, bool two_sided)
{
    return integrate(geometry,search,displacement,wall_velocity,moment_center,tags,
                     velocity,pressure,viscosity,shear_scheme,rotor,two_sided,nullptr);
}

Loads detail::integrate_loads(amrex::Geometry const& geometry,
                              std::vector<PlacedLoadSurface> const& surfaces, std::size_t body,
                              Vec const& wall_velocity, Vec const& moment_center, amrex::MultiFab const& tags,
                              amrex::MultiFab const& velocity, amrex::MultiFab const& pressure,
                              double viscosity, ShearScheme shear_scheme)
{
    auto const& current = surfaces.at(body);
    return integrate(geometry,current.search,current.displacement,wall_velocity,moment_center,tags,
                     velocity,pressure,viscosity,shear_scheme,current.rotor,current.search.planar_sheet(),
                     nullptr,surfaces,body);
}

Loads detail::integrate_mapped_loads(amrex::Geometry const& geometry, MappedLoadGrid const& line,
                                     SurfaceSearch const& search, Vec const& center,
                                     amrex::MultiFab const& tags, amrex::MultiFab const& velocity,
                                     amrex::MultiFab const& pressure, double viscosity, ShearScheme scheme)
{
    return integrate(geometry,search,{},{},center,tags,velocity,pressure,viscosity,
                     scheme,{},false,&line);
}

} // namespace avwis::ibm
