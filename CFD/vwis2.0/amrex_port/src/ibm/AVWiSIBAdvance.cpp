#include "AVWiSIBAdvance.H"

#include "AVWiSIBCheckpoint.H"
#include "AVWiSIBInterpolation.H"
#include "AVWiSIBLegacyForce.H"
#include "AVWiSIBWall.H"

#include <AMReX_Arena.H>
#include <AMReX_BaseFab.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace avwis::ibm {
namespace {

static_assert(AMREX_SPACEDIM == 3, "IBM advance requires three dimensions");

using amrex::IntVect;
using amrex::MultiFab;
using amrex::Real;
using detail::WallTable;
using Motions = std::vector<BodyMotion>;
using FaceFlux = amrex::Array<MultiFab,3>;
using Vector = amrex::GpuArray<Real,3>;
using FaceViews = amrex::GpuArray<amrex::Array4<Real const>,3>;

constexpr int no_owner = -1;
constexpr int unavailable_cell = -2;

struct Bounds {
    Vec lower, upper;
};

struct Placement {
    int id;
    Bounds const& bounds;
    detail::Pose pose;
    double radius;
};

struct Interpolation {
    IntVect cell;
    ImageStencil stencil;
    Real arm_a, arm_b;
    int body;
};

struct TilePlan {
    // Component zero stores the tag. Component one identifies a solid or
    // forcing cell's owner, including the old solid for recovery on retry.
    amrex::BaseFab<int> host_tags;
    amrex::Gpu::DeviceVector<Interpolation> forced;
};

using Recovery = amrex::Gpu::DeviceVector<Interpolation>;

struct GeometryPlan {
    GeometryPlan(amrex::BoxArray const& cells, amrex::DistributionMapping const& mapping,
                 bool multiple)
        : tags(cells,mapping,1,1), tiles(tags.local_size())
    {
        if (multiple) {
            owner = std::make_unique<amrex::iMultiFab>(cells,mapping,1,1);
            owner->setVal(no_owner);
        }
    }

    MultiFab tags;
    std::unique_ptr<amrex::iMultiFab> owner;
    std::vector<TilePlan> tiles;
    AdvanceReport counts;
};

struct Trial {
    // Null if the trial uses the accepted pose and its immutable stencils.
    std::unique_ptr<GeometryPlan> updated;
    Motions motions;
    std::vector<double> radii;
};

struct State {
    void define(amrex::BoxArray const& cells, amrex::DistributionMapping const& mapping)
    {
        velocity.define(cells,mapping,3,image_radius);
        pressure.define(cells,mapping,1,1);
        for (int d = 0; d < 3; ++d) {
            flux[d].define(amrex::convert(cells,IntVect::TheDimensionVector(d)),mapping,1,1);
        }
    }

    MultiFab velocity;
    MultiFab pressure;
    FaceFlux flux;
};

FaceViews face_views(FaceFlux const& flux, amrex::MFIter const& mfi)
{
    return {flux[0].const_array(mfi),flux[1].const_array(mfi),flux[2].const_array(mfi)};
}

void upload(std::vector<Interpolation> const& host, amrex::Gpu::DeviceVector<Interpolation>& device)
{
    device.resize(host.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice,host.begin(),host.end(),device.begin());
}

// Reject a shared forcing layer instead of overwriting it in body order.
int neighboring_body(IntVect const& p, amrex::Array4<int const> const& solid)
{
    int owner = no_owner;
    for (int k = p[2] - 1; k <= p[2] + 1; ++k) {
        for (int j = p[1] - 1; j <= p[1] + 1; ++j) {
            for (int i = p[0] - 1; i <= p[0] + 1; ++i) {
                int const body = solid(i,j,k);
                if (body < 0) continue;
                if (owner >= 0 && owner != body) {
                    throw std::invalid_argument("Two IBM bodies share a forcing neighborhood");
                }
                owner = body;
            }
        }
    }
    return owner;
}

void apply_interpolation(MultiFab& destination, MultiFab const& source,
                         amrex::MFIter const& mfi, Recovery const& stencils, detail::WallView walls)
{
    if (stencils.empty()) {
        return;
    }
    const auto* entries = stencils.data();
    const auto input = source.const_array(mfi);
    const auto output = destination.array(mfi);
    amrex::ParallelFor(amrex::Long(stencils.size()),[=] AMREX_GPU_DEVICE(amrex::Long s) noexcept {
        auto const& entry = entries[s];
        auto const& wall = walls.by_id(entry.body);
        for (int n = 0; n < 3; ++n) {
            output(entry.cell,n) = entry.stencil.velocity(input,n,wall.trace(n,entry.arm_a,entry.arm_b));
        }
    });
}

void fill_velocity_halos(amrex::Geometry const& geometry, MultiFab& velocity, Real inlet)
{
    velocity.FillBoundary(geometry.periodicity(),false);
    const auto lo = geometry.Domain().smallEnd();
    const auto hi = geometry.Domain().bigEnd();
    for (amrex::MFIter mfi(velocity); mfi.isValid(); ++mfi) {
        const auto u = velocity.array(mfi);
        amrex::ParallelFor(mfi.fabbox(),3,[=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
            const bool inflow = i < lo[0];
            const bool slip = j < lo[1] || j > hi[1];
            if (!inflow && i <= hi[0] && !slip) {
                return;
            }
            const int a = inflow ? 2*lo[0] - i - 1 : (i > hi[0] ? hi[0] : i);
            const int b = j < lo[1] ? 2*lo[1] - j - 1 : (j > hi[1] ? 2*hi[1] - j + 1 : j);
            const Real reflected = u(a,b,k,n);
            const Real x_value = inflow ? (n == 0 ? 2*inlet : Real(0)) - reflected : reflected;
            u(i,j,k,n) = slip && n == 1 ? -x_value : x_value;
        });
    }
}

void fill_pressure_halos(amrex::Geometry const& geometry, MultiFab& pressure)
{
    pressure.FillBoundary(geometry.periodicity(),false);
    const auto lo = geometry.Domain().smallEnd();
    const auto hi = geometry.Domain().bigEnd();
    for (amrex::MFIter mfi(pressure); mfi.isValid(); ++mfi) {
        const auto p = pressure.array(mfi);
        amrex::ParallelFor(mfi.fabbox(),[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const bool outlet = i > hi[0];
            if (i < lo[0] || outlet || j < lo[1] || j > hi[1]) {
                const int a = i < lo[0] ? lo[0] : (outlet ? hi[0] : i);
                const int b = j < lo[1] ? lo[1] : (j > hi[1] ? hi[1] : j);
                p(i,j,k) = outlet ? -p(a,b,k) : p(a,b,k);
            }
        });
    }
}

void fill_flux_halos(amrex::Geometry const& geometry, FaceFlux& flux,
                     Real inlet, Vector const& area)
{
    for (int d = 0; d < 3; ++d) {
        flux[d].FillBoundary(geometry.periodicity(),false);
        const auto lo = geometry.Domain().smallEnd();
        const auto face_domain = amrex::surroundingNodes(geometry.Domain(),d);
        const auto hi = face_domain.bigEnd();
        const Real inlet_flux = d == 0 ? inlet*area[0] : Real(0);
        for (amrex::MFIter mfi(flux[d]); mfi.isValid(); ++mfi) {
            const auto f = flux[d].array(mfi);
            amrex::ParallelFor(mfi.fabbox(),[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const bool inflow = i < lo[0];
                const bool slip = j < lo[1] || j > hi[1];
                if (!inflow && i <= hi[0] && !slip) {
                    return;
                }
                const int a = inflow ? 2*lo[0] - i - (d != 0) : (i > hi[0] ? hi[0] : i);
                const int b = j < lo[1] ? 2*lo[1] - j - (d != 1)
                            : (j > hi[1] ? 2*hi[1] - j + (d != 1) : j);
                const Real reflected = f(a,b,k);
                const Real x_value = inflow ? 2*inlet_flux - reflected : reflected;
                f(i,j,k) = slip && d == 1 ? -x_value : x_value;
            });
        }
    }
}

} // namespace

// NVCC's extended device lambdas require an accessible enclosing type.
struct detail::AdvanceImpl {
    AdvanceImpl(amrex::Geometry const& geometry, amrex::BoxArray const& cells,
                amrex::DistributionMapping const& mapping, std::vector<Body> const& surfaces,
                AdvanceOptions const& options);

    Vec reference_point(IntVect const& cell, Placement const& body) const;
    bool active_box(amrex::Box const& box, Placement const& body) const;
    void classify_tile(TilePlan& tile, amrex::Box const& valid,
                       std::vector<Placement const*> const& active) const;
    Interpolation image(IntVect const& cell, Placement const& body,
                        amrex::Array4<int const> const& donors) const;
    std::unique_ptr<GeometryPlan> make_geometry(Motions const& motions,
                                               std::vector<double> const& radii,
                                               std::vector<Recovery>& recovery,
                                               amrex::Long& recovery_fallbacks) const;
    void prepare_velocity(GeometryPlan const& geometry_plan, std::vector<Recovery> const& recovery,
                          WallTable const& walls);
    void predict_momentum(GeometryPlan const& geometry_plan, WallTable const& walls, Real dt);
    void provisional_flux(GeometryPlan const& geometry_plan, WallTable const& walls, Real dt);
    void reconstruct(GeometryPlan const& geometry_plan, WallTable const& walls);
    void require_initialized() const;
    void require_trial() const;
    BodyMotion const& single_motion() const;
    std::vector<Vec> projected_areas(GeometryPlan const& geometry_plan) const;
    double validate_motion(std::size_t id, BodyMotion const& motion) const;
    Trial prepare_trial(Motions const& motions, std::vector<Recovery>& recovery,
                        amrex::Long& recovery_fallbacks) const;
    AdvanceReport step(bool initialize, double dt, Motions motions);
    std::vector<Loads> loads(Motions const& motions, MultiFab const& tags,
                             State const& state, std::vector<Vec> const& reference_centers,
                             ShearScheme scheme) const;

    amrex::Geometry geometry;
    std::vector<Body> bodies;
    std::vector<Bounds> bounds;
    AdvanceOptions options;
    Vec spacing;
    Vector inv_spacing;
    Vector area;
    State accepted;
    State candidate;
    MultiFab start;
    MultiFab predicted;
    std::unique_ptr<GeometryPlan> plan;
    std::optional<Trial> pending;
    Motions accepted_motions;
    std::vector<double> accepted_radii;
};

detail::AdvanceImpl::AdvanceImpl(amrex::Geometry const& grid, amrex::BoxArray const& cells,
                    amrex::DistributionMapping const& mapping, std::vector<Body> const& surfaces,
                    AdvanceOptions const& parameters)
    : geometry(grid), bodies(surfaces), options(parameters)
{
    auto const& domain = geometry.Domain();
    if (!domain.ok() || domain.length(0) < image_radius || domain.length(1) < image_radius
        || !geometry.IsCartesian() || geometry.isPeriodic(0) || geometry.isPeriodic(1)
        || !geometry.isPeriodic(2) || cells.empty() || !cells.ixType().cellCentered()
        || !cells.isDisjoint() || cells.minimalBox() != domain || cells.numPts() != domain.numPts()
        || mapping.size() != cells.size()) {
        throw std::invalid_argument("IBM advance requires a complete Cartesian level with periodic z");
    }
    if (!std::isfinite(options.inlet_velocity) || options.inlet_velocity <= 0
        || !std::isfinite(options.viscosity) || options.viscosity < 0
        || !std::isfinite(options.projection_tolerance) || options.projection_tolerance <= 0
        || options.projection_max_iterations < 1) {
        throw std::invalid_argument("Invalid IBM advance options");
    }
    if (options.stationary_increment && options.persistent_increment) {
        throw std::invalid_argument("IBM increment modes are mutually exclusive");
    }
    if (bodies.empty() || bodies.size() > (std::numeric_limits<int>::max()-8)/3) {
        throw std::invalid_argument("Invalid IBM body count");
    }
    std::set<std::string> ids;
    for (auto const& body : bodies) {
        if (body.id.empty() || !ids.insert(body.id).second || !body.surface || !body.surface->closed()) {
            throw std::invalid_argument("IBM bodies need unique nonempty IDs and closed surfaces");
        }
        auto& box = bounds.emplace_back();
        box.lower.fill(std::numeric_limits<double>::infinity());
        box.upper.fill(-std::numeric_limits<double>::infinity());
        for (auto const& p : body.surface->surface().points) {
            for (int d = 0; d < 3; ++d) {
                box.lower[d] = std::min(box.lower[d],p[d]);
                box.upper[d] = std::max(box.upper[d],p[d]);
            }
        }
    }
    const auto dx = geometry.CellSizeArray();
    for (int d = 0; d < 3; ++d) {
        if (!std::isfinite(dx[d]) || dx[d] <= 0) {
            throw std::invalid_argument("IBM grid spacing must be finite and positive");
        }
        spacing[d] = dx[d];
        inv_spacing[d] = Real(1)/dx[d];
        area[d] = dx[(d + 1)%3]*dx[(d + 2)%3];
        if (!std::isfinite(inv_spacing[d]) || !std::isfinite(area[d]) || area[d] <= 0) {
            throw std::invalid_argument("IBM grid spacing produces nonrepresentable metrics");
        }
    }
    accepted.define(cells,mapping);
    candidate.define(cells,mapping);
    start.define(cells,mapping,3,image_radius);
    predicted.define(cells,mapping,3,image_radius);
}

Vec detail::AdvanceImpl::reference_point(IntVect const& cell, Placement const& body) const
{
    auto const& pose = body.pose;
    auto const& lower = body.bounds.lower;
    auto const& upper = body.bounds.upper;
    const auto lo = geometry.Domain().smallEnd();
    const auto origin = geometry.ProbLoArray();
    Vec point;
    for (int d = 0; d < 2; ++d) {
        point[d] = origin[d] + (cell[d] - lo[d] + 0.5)*spacing[d] - pose.shift[d];
    }
    // Wrap stencil ghosts in the physical frame. Rotating about x or y
    // mixes z with another coordinate and does not commute with wrapping.
    int const nz = geometry.Domain().length(2);
    int const offset = (cell[2]-lo[2])%nz;
    point[2] = origin[2]+((offset < 0 ? offset+nz : offset)+0.5)*spacing[2]-pose.shift[2];
    double const period = geometry.ProbLength(2);
    if ((!pose.rotating || pose.axis == 2) && upper[2]-lower[2] < period) {
        // A compact translating or z-rotating body can itself straddle
        // the seam. Query its nearest image in reference coordinates.
        double const midpoint = 0.5*(lower[2]+upper[2]);
        point[2] = midpoint+std::remainder(point[2]-midpoint,period);
    }
    return pose.rotating ? pose.reference(point) : point;
}

bool detail::AdvanceImpl::active_box(amrex::Box const& box, Placement const& body) const
{
    auto const& pose = body.pose;
    for (int d = 0; d < 3; ++d) {
        bool const transverse = pose.rotating && pose.axis != d;
        double const low = transverse ? pose.center[d]-body.radius : body.bounds.lower[d]+pose.shift[d];
        double const high = transverse ? pose.center[d]+body.radius : body.bounds.upper[d]+pose.shift[d];
        double const padding = (image_radius + 1)*spacing[d];
        int const offset = box.smallEnd(d)-geometry.Domain().smallEnd(d);
        double const middle = geometry.ProbLo(d)+(offset+0.5*box.length(d))*spacing[d];
        double gap = middle-0.5*(low+high);
        if (d == 2) gap = std::remainder(gap,geometry.ProbLength(d));
        if (std::abs(gap) > 0.5*(high-low+box.length(d)*spacing[d])+padding) return false;
    }
    return true;
}

void detail::AdvanceImpl::classify_tile(TilePlan& tile, amrex::Box const& valid,
                                       std::vector<Placement const*> const& active) const
{
    const amrex::Box region = amrex::grow(valid,image_radius);
    const amrex::Box extended = amrex::grow(region,1);
    const auto lo = geometry.Domain().smallEnd();
    const auto hi = geometry.Domain().bigEnd();
    amrex::BaseFab<int> solid(extended,1,amrex::The_Cpu_Arena());
    const auto owner = solid.array();
    for (amrex::BoxIterator bit(extended); bit.ok(); ++bit) {
        const auto p = bit();
        if (p[0] < lo[0] || p[0] > hi[0] || p[1] < lo[1] || p[1] > hi[1]) {
            owner(p) = unavailable_cell;
            continue;
        }
        owner(p) = no_owner;
        for (auto const* body : active) {
            const auto point = reference_point(p,*body);
            bool in_bounds = true;
            for (int d = 0; d < 3; ++d) {
                in_bounds = in_bounds && point[d] >= body->bounds.lower[d]
                                      && point[d] <= body->bounds.upper[d];
            }
            if (!in_bounds || !bodies[body->id].surface->inside(point)) continue;
            if (owner(p) >= 0) throw std::invalid_argument("Overlapping IBM solids");
            owner(p) = body->id;
        }
    }

    tile.host_tags.resize(region,2,amrex::The_Cpu_Arena());
    const auto tags = tile.host_tags.array();
    for (amrex::BoxIterator bit(region); bit.ok(); ++bit) {
        const auto p = bit();
        int const id = owner(p);
        if (id == unavailable_cell) {
            tags(p) = unavailable_cell;
            tags(p,1) = no_owner;
        } else {
            // The legacy IBM marks the fluid side of the full 3x3x3 neighborhood.
            int const neighbor = neighboring_body(p,solid.const_array());
            tags(p) = id >= 0 ? solid_cell : (neighbor >= 0 ? forced_cell : regular_cell);
            tags(p,1) = neighbor;
        }
    }
}

Interpolation detail::AdvanceImpl::image(IntVect const& cell, Placement const& body,
                                         amrex::Array4<int const> const& donors) const
{
    const auto& pose = body.pose;
    const auto point = reference_point(cell,body);
    const auto wall = bodies[body.id].surface->nearest(point);
    const Vec offset{point[0] - wall.point[0],point[1] - wall.point[1],point[2] - wall.point[2]};
    if (!pose.rotating) {
        return {cell,make_image_stencil(cell,spacing,offset,wall.normal,donors),0,0,body.id};
    }
    auto const hit = pose.world(wall.point);
    return {cell,make_image_stencil(cell,spacing,pose.vector(offset),pose.vector(wall.normal),donors),
            Real(hit[pose.a]-pose.center[pose.a]),Real(hit[pose.b]-pose.center[pose.b]),body.id};
}

std::unique_ptr<GeometryPlan> detail::AdvanceImpl::make_geometry(
    Motions const& motions, std::vector<double> const& radii,
    std::vector<Recovery>& recovery, amrex::Long& recovery_fallbacks) const
{
    std::vector<Placement> placements;
    placements.reserve(bodies.size());
    for (std::size_t id = 0; id < bodies.size(); ++id) {
        auto const& motion = motions[id];
        placements.push_back({int(id),bounds[id],Pose(motion.displacement,motion.rotor),radii[id]});
    }
    auto next = std::make_unique<GeometryPlan>(candidate.velocity.boxArray(),
                                               candidate.velocity.DistributionMap(),bodies.size() > 1);
    next->tags.setVal(0);
    recovery.resize(next->tiles.size());
    // Aggregate counts, failure flag, and two counts (solid, forced) per body.
    std::vector<amrex::Long> totals(8+2*bodies.size());
    std::vector<Placement const*> active;
    for (amrex::MFIter mfi(next->tags); mfi.isValid(); ++mfi) {
        const int local = mfi.LocalIndex();
        auto& tile = next->tiles[local];
        const auto* old = plan ? &plan->tiles[local].host_tags : nullptr;
        const bool had_tags = old && old->isAllocated();
        auto const& valid = mfi.validbox();
        active.clear();
        for (auto const& body : placements) {
            if (active_box(valid,body)) active.push_back(&body);
        }
        if (!had_tags && active.empty()) {
            totals[0] += valid.numPts();
            continue;
        }

        try {
            classify_tile(tile,valid,active);
        } catch (std::invalid_argument const&) {
            // This box may be the only rank that sees the conflict. All ranks
            // must finish the same reduction before proceeding to the solve.
            ++totals[7];
            continue;
        }
        const auto tags = tile.host_tags.const_array();
        const auto old_tags = had_tags ? old->const_array() : amrex::Array4<int const>{};
        amrex::FArrayBox host(mfi.fabbox(),1,amrex::The_Pinned_Arena());
        const auto packed = host.array();
        for (amrex::BoxIterator bit(mfi.fabbox()); bit.ok(); ++bit) {
            packed(bit()) = valid.contains(bit()) ? static_cast<Real>(tags(bit())) : Real(0);
        }
        amrex::Gpu::htod_memcpy(next->tags[mfi].dataPtr(),host.dataPtr(),
                              std::size_t(host.size())*sizeof(Real));

        if (next->owner) {
            amrex::BaseFab<int> owners(mfi.fabbox(),1,amrex::The_Pinned_Arena());
            auto const ids = owners.array();
            for (amrex::BoxIterator bit(mfi.fabbox()); bit.ok(); ++bit) {
                ids(bit()) = tags(bit(),1);
            }
            amrex::Gpu::htod_memcpy((*next->owner)[mfi].dataPtr(),owners.dataPtr(),
                                    std::size_t(owners.size())*sizeof(int));
        }

        std::vector<Interpolation> forced;
        std::vector<IntVect> revealed;
        for (amrex::BoxIterator bit(valid); bit.ok(); ++bit) {
            const auto p = bit();
            if (tags(p) == solid_cell) {
                ++totals[2];
                ++totals[8+2*tags(p,1)];
                if (plan && (!had_tags || old_tags(p) != solid_cell)) {
                    ++totals[4];
                }
                continue;
            }
            if (had_tags && old_tags(p) == solid_cell) {
                revealed.push_back(p);
            }
            if (tags(p) == forced_cell) {
                ++totals[1];
                ++totals[9+2*tags(p,1)];
                forced.push_back(image(p,placements[tags(p,1)],tags));
                totals[5] += forced.back().stencil.method != ImageMethod::triangle;
            } else {
                ++totals[0];
            }
        }
        upload(forced,tile.forced);

        if (!revealed.empty()) {
            totals[3] += amrex::Long(revealed.size());
            // A recovered value cannot read either a former solid or a donor
            // that has just been covered. The accepted velocity is read-only.
            amrex::BaseFab<int> source_tags(tile.host_tags.box(),1,amrex::The_Cpu_Arena());
            const auto sources = source_tags.array();
            for (amrex::BoxIterator bit(source_tags.box()); bit.ok(); ++bit) {
                const auto p = bit();
                sources(p) = old_tags(p) == solid_cell ? solid_cell : tags(p);
            }
            std::vector<Interpolation> restore;
            restore.reserve(revealed.size());
            for (auto const& p : revealed) {
                auto const& body = placements[old_tags(p,1)];
                restore.push_back(image(p,body,source_tags.const_array()));
                totals[6] += restore.back().stencil.method != ImageMethod::triangle;
            }
            upload(restore,recovery[local]);
        }
        if (active.empty()) {
            tile.host_tags.clear();
        }
    }
    amrex::ParallelDescriptor::ReduceLongSum(totals.data(),int(totals.size()));
    if (totals[7]) {
        throw std::invalid_argument("IBM bodies overlap or have insufficient clearance for separate forcing layers");
    }
    for (std::size_t id = 0; id < bodies.size(); ++id) {
        if (!totals[8+2*id] || !totals[9+2*id]) {
            throw std::invalid_argument("IBM body " + bodies[id].id +
                                        " has no resolved solid or forcing layer at this grid spacing");
        }
    }
    next->tags.FillBoundary(geometry.periodicity(),false);
    if (next->owner) next->owner->FillBoundary(geometry.periodicity(),false);
    next->counts.fluid = totals[0];
    next->counts.forced = totals[1];
    next->counts.solid = totals[2];
    next->counts.newly_revealed = totals[3];
    next->counts.newly_covered = totals[4];
    next->counts.fallback_stencils = totals[5];
    recovery_fallbacks = totals[6];
    return next;
}

void detail::AdvanceImpl::prepare_velocity(GeometryPlan const& geometry_plan,
                                     std::vector<Recovery> const& recovery, WallTable const& walls)
{
    const Real inlet = options.inlet_velocity;
    if (plan) {
        MultiFab::Copy(start,accepted.velocity,0,0,3,0);
    } else {
        start.setVal(0);
        start.setVal(inlet,0,1,0);
    }
    for (amrex::MFIter mfi(start); mfi.isValid(); ++mfi) {
        const auto u = start.array(mfi);
        const auto wall = walls.view(mfi);
        const auto tags = geometry_plan.tags.const_array(mfi);
        amrex::ParallelFor(mfi.validbox(),3,[=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
            if (tags(i,j,k) == solid_cell) {
                u(i,j,k,n) = wall.solid(IntVect(i,j,k)).at(i,j,k,n);
            }
        });
        if (plan && !recovery.empty()) {
            apply_interpolation(start,accepted.velocity,mfi,recovery[mfi.LocalIndex()],wall);
        }
    }
    fill_velocity_halos(geometry,start,inlet);
}

void detail::AdvanceImpl::predict_momentum(GeometryPlan const& geometry_plan, WallTable const& walls, Real dt)
{
    const Real inlet = options.inlet_velocity;
    const Real viscosity = options.viscosity;
    const int x_low = geometry.Domain().smallEnd(0);
    const auto inv_dx = inv_spacing;
    const auto face_area = area;
    for (amrex::MFIter mfi(predicted); mfi.isValid(); ++mfi) {
        const auto wall = walls.view(mfi);
        const auto tags = geometry_plan.tags.const_array(mfi);
        const auto old_tags = plan->tags.const_array(mfi);
        const auto old_flux = face_views(accepted.flux,mfi);
        const auto u = start.const_array(mfi);
        const auto next = predicted.array(mfi);
        amrex::ParallelFor(mfi.validbox(),3,[=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
            const IntVect p(i,j,k);
            if (tags(p) == solid_cell) {
                next(p,n) = wall.solid(p).at(i,j,k,n);
                return;
            }
            const Real center = u(p,n);
            Real transport = 0, laplacian = 0;
            for (int d = 0; d < 3; ++d) {
                Real balance = 0, second_difference = 0;
                for (int side = -1; side <= 1; side += 2) {
                    auto other = p;
                    other[d] += side;
                    const auto face = side > 0 ? other : p;
                    const bool wall_face = tags(other) == solid_cell;
                    const Real neighbor = u(other,n);
                    Real momentum_flux;
                    if (wall_face) {
                        auto const& field = wall.solid(other);
                        momentum_flux = field.at(face[0],face[1],face[2],d)
                                      * field.at(face[0],face[1],face[2],n,d);
                    } else if (d == 0 && side < 0 && i == x_low) {
                        momentum_flux = n == 0 ? inlet*inlet : Real(0);
                    } else {
                        // Reuse the accepted normal flux on surviving fluid faces.
                        // A newly opened face has no accepted fluid advector.
                        const bool opened = old_tags(p) == solid_cell || old_tags(other) == solid_cell;
                        const Real speed = opened ? Real(0.5)*(u(p,d) + u(other,d))
                                                  : old_flux[d](face)/face_area[d];
                        momentum_flux = speed * (speed*side >= 0 ? center : neighbor);
                    }
                    balance += side*momentum_flux;
                    second_difference += neighbor - center;
                }
                transport += balance*inv_dx[d];
                laplacian += second_difference*inv_dx[d]*inv_dx[d];
            }
            next(p,n) = center + dt*(viscosity*laplacian - transport);
        });
    }
}

void detail::AdvanceImpl::provisional_flux(GeometryPlan const& geometry_plan, WallTable const& walls, Real dt)
{
    const auto lo = geometry.Domain().smallEnd();
    const auto hi = geometry.Domain().bigEnd();
    const Real inlet = options.inlet_velocity;
    const bool advance_existing = bool(plan);
    const bool increment_forced = options.stationary_increment || options.persistent_increment;
    // Restore the mirror trace over one streamwise cell transit time.
    // Increment-only transfer leaves an undamped offset after projection.
    const Real relaxation = increment_forced ? -std::expm1(-dt*inlet/spacing[0]) : 0;
    for (int d = 0; d < 3; ++d) {
        const Real face_area = area[d];
        for (amrex::MFIter mfi(candidate.flux[d]); mfi.isValid(); ++mfi) {
            const auto wall = walls.view(mfi);
            const auto tags = geometry_plan.tags.const_array(mfi);
            const auto old_tags = plan ? plan->tags.const_array(mfi) : tags;
            const auto u = candidate.velocity.const_array(mfi);
            const auto before = start.const_array(mfi);
            const auto old_flux = accepted.flux[d].const_array(mfi);
            const auto flux = candidate.flux[d].array(mfi);
            amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect right(i,j,k);
                auto left = right;
                --left[d];
                Real integrated;
                if (d == 0 && i == lo[0]) {
                    integrated = face_area*inlet;
                } else if (d == 0 && i == hi[0] + 1) {
                    // Zero normal velocity gradient at outflow. Extrapolate
                    // only the predictor increment on an existing fluid face.
                    integrated = advance_existing && tags(left) == regular_cell
                                               && old_tags(left) == regular_cell
                        ? old_flux(right) + face_area*(u(left,d) - before(left,d))
                        : face_area*u(left,d);
                } else if (d == 1 && (j == lo[1] || j == hi[1] + 1)) {
                    integrated = 0;
                } else if (tags(left) == solid_cell && tags(right) == solid_cell) {
                    integrated = 0;
                } else if (tags(left) == solid_cell || tags(right) == solid_cell) {
                    auto const& side = tags(left) == solid_cell ? left : right;
                    integrated = face_area*wall.solid(side).at(i,j,k,d);
                } else if (advance_existing
                           && old_tags(left) != solid_cell && old_tags(right) != solid_cell
                           && (increment_forced ||
                               (tags(left) == regular_cell && tags(right) == regular_cell
                                && old_tags(left) == regular_cell && old_tags(right) == regular_cell))) {
                    // An old wall flux is never a fluid history value. On a
                    // surviving fluid face both traces use the current geometry.
                    const Real increment = (u(left,d) - before(left,d))
                                         + (u(right,d) - before(right,d));
                    integrated = old_flux(right) + Real(0.5)*face_area*increment;
                    if (increment_forced && (tags(left) == forced_cell || tags(right) == forced_cell)) {
                        const Real trace = Real(0.5)*face_area*(before(left,d) + before(right,d));
                        integrated += relaxation*(trace - old_flux(right));
                    }
                } else {
                    // Initialization, newly opened faces and the default
                    // forcing layer use the current predictor's face trace.
                    integrated = Real(0.5)*face_area*(u(left,d) + u(right,d));
                }
                flux(right) = integrated;
            });
        }
        candidate.flux[d].OverrideSync(geometry.periodicity());
    }
}

void detail::AdvanceImpl::reconstruct(GeometryPlan const& geometry_plan, WallTable const& walls)
{
    const auto face_area = area;
    for (amrex::MFIter mfi(candidate.velocity); mfi.isValid(); ++mfi) {
        const auto velocity = candidate.velocity.array(mfi);
        const auto wall = walls.view(mfi);
        const auto tags = geometry_plan.tags.const_array(mfi);
        const auto flux = face_views(candidate.flux,mfi);
        amrex::ParallelFor(mfi.validbox(),3,[=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
            const IntVect p(i,j,k);
            auto upper = p;
            ++upper[n];
            velocity(p,n) = tags(p) == solid_cell ? wall.solid(p).at(i,j,k,n)
                : Real(0.5)*(flux[n](p) + flux[n](upper))/face_area[n];
        });
    }
}

double detail::AdvanceImpl::validate_motion(std::size_t id, BodyMotion const& motion) const
{
    auto const& displacement = motion.displacement;
    auto const& wall = motion.wall_velocity;
    auto const& rotor = motion.rotor;
    auto const& previous = plan ? accepted_motions[id] : motion;
    auto const& position = previous.displacement;
    auto const& rotation = previous.rotor;
    auto const& lower = bounds[id].lower;
    auto const& upper = bounds[id].upper;
    for (int d = 0; d < 3; ++d) {
        if (!std::isfinite(displacement[d]) || !std::isfinite(wall[d])) {
            throw std::invalid_argument("IBM displacement and wall velocity must be finite");
        }
        if (plan && std::abs(displacement[d] - position[d]) > spacing[d]) {
            throw std::invalid_argument("IBM displacement in one step exceeds one cell spacing");
        }
    }
    rotor.validate();
    if (plan && (rotor.enabled != rotation.enabled ||
                 (rotor.enabled && (rotor.axis != rotation.axis || rotor.center != rotation.center)))) {
        throw std::invalid_argument("IBM rotor mode and shaft must remain fixed");
    }
    double const tip = plan ? accepted_radii[id]
                            : (rotor.enabled ? rotor.radius(bodies[id].surface->surface()) : 0);
    if (rotor.enabled) {
        if (displacement != Vec{} || wall != Vec{} || options.stationary_increment) {
            throw std::invalid_argument("IBM rotor requires zero translation and moving-wall mode");
        }
        for (int d : {rotor.first(),rotor.second()}) {
            if (rotor.center[d]-tip < geometry.ProbLo(d)+spacing[d] ||
                rotor.center[d]+tip > geometry.ProbHi(d)-spacing[d]) {
                throw std::invalid_argument("IBM rotor swept disk requires one cell of transverse clearance");
            }
        }
        if (plan && std::abs(rotor.angle-rotation.angle)*tip > std::min(spacing[rotor.first()],spacing[rotor.second()])) {
            throw std::invalid_argument("IBM rotor tip travel exceeds one cell spacing");
        }
    }
    for (int d = 0; d < 2; ++d) {
        if (rotor.enabled && rotor.axis != d) continue;
        if (lower[d] + displacement[d] < geometry.ProbLo(d) + spacing[d]
            || upper[d] + displacement[d] > geometry.ProbHi(d) - spacing[d]) {
            throw std::invalid_argument("IBM surface requires one cell spacing to the x and y boundaries");
        }
    }
    if (upper[2] - lower[2] >= geometry.ProbLength(2)
        && (lower[2] + displacement[2] >= geometry.ProbLo(2)
            || upper[2] + displacement[2] <= geometry.ProbHi(2))) {
        throw std::invalid_argument("End caps of a z-spanning IBM surface must remain outside the domain");
    }

    if (options.stationary_increment && (wall != Vec{} || (plan && displacement != position))) {
        throw std::invalid_argument("IBM stationary_increment requires a fixed body and zero wall speed");
    }
    return tip;
}

Trial detail::AdvanceImpl::prepare_trial(Motions const& motions, std::vector<Recovery>& recovery,
                                         amrex::Long& recovery_fallbacks) const
{
    if (motions.size() != bodies.size()) {
        throw std::invalid_argument("IBM requires one motion per body");
    }
    Trial trial{nullptr,motions,{}};
    trial.radii.reserve(bodies.size());
    bool changed = !plan;
    for (std::size_t id = 0; id < bodies.size(); ++id) {
        trial.radii.push_back(validate_motion(id,motions[id]));
        changed = changed || motions[id].displacement != accepted_motions[id].displacement
                          || motions[id].rotor.angle != accepted_motions[id].rotor.angle;
    }
    if (changed) {
        trial.updated = make_geometry(motions,trial.radii,recovery,recovery_fallbacks);
    }
    return trial;
}

AdvanceReport detail::AdvanceImpl::step(bool initialize, double dt, Motions motions)
{
    pending.reset();
    if (initialize == bool(plan)) {
        throw std::logic_error(initialize ? "IBM flow is already initialized"
                                          : "Initialize IBM flow before advancing");
    }
    if (!std::isfinite(dt) || dt <= 0) {
        throw std::invalid_argument("IBM timestep must be finite and positive");
    }
    std::vector<Recovery> recovery;
    amrex::Long recovery_fallbacks = 0;
    auto trial = prepare_trial(motions,recovery,recovery_fallbacks);
    auto const& geometry_plan = trial.updated ? *trial.updated : *plan;
    AdvanceReport report = geometry_plan.counts;
    report.fallback_stencils += recovery_fallbacks;
    if (!trial.updated) {
        report.newly_revealed = 0;
        report.newly_covered = 0;
    }

    std::vector<WallField> fields;
    fields.reserve(motions.size());
    for (auto const& motion : motions) {
        fields.push_back(wall_field(geometry,motion.wall_velocity,motion.rotor));
    }
    WallTable const walls(fields,geometry_plan.owner.get());
    const Real inlet = options.inlet_velocity;
    prepare_velocity(geometry_plan,recovery,walls);
    if (initialize) {
        MultiFab::Copy(predicted,start,0,0,3,0);
    } else {
        predict_momentum(geometry_plan,walls,dt);
    }
    predicted.FillBoundary(geometry.periodicity(),false);
    MultiFab::Copy(candidate.velocity,predicted,0,0,3,0);
    for (amrex::MFIter mfi(candidate.velocity); mfi.isValid(); ++mfi) {
        apply_interpolation(candidate.velocity,predicted,mfi,geometry_plan.tiles[mfi.LocalIndex()].forced,
                            walls.view(mfi));
    }
    fill_velocity_halos(geometry,candidate.velocity,inlet);
    if (!initialize && (options.stationary_increment || options.persistent_increment)) {
        // The predictor has been consumed. Reuse its storage for the unforced
        // start field, so both endpoints use identical, frozen mirror donors.
        // Transfer the explicit mirror increment separately from trace relaxation.
        // This avoids reapplying a finite interpolation defect on surviving
        // faces. A changing mask can still introduce a finite wall flux jump.
        MultiFab::Copy(predicted,start,0,0,3,0);
        predicted.FillBoundary(geometry.periodicity(),false);
        for (amrex::MFIter mfi(start); mfi.isValid(); ++mfi) {
            apply_interpolation(start,predicted,mfi,geometry_plan.tiles[mfi.LocalIndex()].forced,
                                walls.view(mfi));
        }
        fill_velocity_halos(geometry,start,inlet);
    }
    provisional_flux(geometry_plan,walls,dt);

    candidate.pressure.setVal(0);
    report.projection = project_bodies(geometry,geometry_plan.tags,candidate.flux,candidate.pressure,
                                       walls,dt,options.projection_tolerance,options.projection_max_iterations);
    reconstruct(geometry_plan,walls);
    fill_velocity_halos(geometry,candidate.velocity,inlet);
    fill_pressure_halos(geometry,candidate.pressure);
    fill_flux_halos(geometry,candidate.flux,inlet,area);
    if (candidate.velocity.contains_nan() || candidate.velocity.contains_inf()) {
        throw std::runtime_error("IBM momentum update produced a nonfinite velocity");
    }

    pending.emplace(std::move(trial));
    return report;
}

Advance::Advance(amrex::Geometry const& geometry, amrex::BoxArray const& cells,
                 amrex::DistributionMapping const& mapping, SurfaceSearch const& surface,
                 AdvanceOptions const& options)
    : Advance(geometry,cells,mapping,std::vector<Body>{{"body",&surface}},options)
{}

Advance::Advance(amrex::Geometry const& geometry, amrex::BoxArray const& cells,
                 amrex::DistributionMapping const& mapping, std::vector<Body> const& bodies,
                 AdvanceOptions const& options)
    : impl_(std::make_unique<detail::AdvanceImpl>(geometry,cells,mapping,bodies,options))
{}

Advance::~Advance() = default;

AdvanceReport Advance::initialize(double dt, Vec const& displacement, Vec const& wall_velocity, Rotor const& rotor)
{
    return initialize_bodies(dt,{{displacement,wall_velocity,rotor}});
}

AdvanceReport Advance::initialize_bodies(double dt, Motions const& motions)
{
    auto const report = impl_->step(true,dt,motions);
    accept_trial();
    return report;
}

AdvanceReport Advance::advance(double dt, Vec const& displacement, Vec const& wall_velocity, Rotor const& rotor)
{
    return advance_bodies(dt,{{displacement,wall_velocity,rotor}});
}

AdvanceReport Advance::advance_bodies(double dt, Motions const& motions)
{
    auto const report = trial_bodies(dt,motions);
    accept_trial();
    return report;
}

AdvanceReport Advance::trial(double dt, Vec const& displacement, Vec const& wall_velocity,
                             Rotor const& rotor)
{
    return trial_bodies(dt,{{displacement,wall_velocity,rotor}});
}

AdvanceReport Advance::trial_bodies(double dt, Motions const& motions)
{
    return impl_->step(false,dt,motions);
}

bool Advance::has_trial() const noexcept
{
    return impl_->pending.has_value();
}

void detail::AdvanceImpl::require_trial() const
{
    if (!pending) throw std::logic_error("IBM flow has no successful trial");
}

MultiFab const& Advance::trial_tags() const
{
    impl_->require_trial();
    auto const& updated = impl_->pending->updated;
    return (updated ? updated : impl_->plan)->tags;
}

MultiFab const& Advance::trial_velocity() const
{
    impl_->require_trial();
    return impl_->candidate.velocity;
}

MultiFab const& Advance::trial_pressure() const
{
    impl_->require_trial();
    return impl_->candidate.pressure;
}

void Advance::reject_trial() noexcept
{
    impl_->pending.reset();
}

void Advance::accept_trial()
{
    impl_->require_trial();
    auto& next = *impl_->pending;
    std::swap(impl_->accepted,impl_->candidate);
    if (next.updated) impl_->plan = std::move(next.updated);
    impl_->accepted_motions = std::move(next.motions);
    impl_->accepted_radii = std::move(next.radii);
    impl_->pending.reset();
}

void Advance::checkpoint(std::string const& path, std::string const& signature,
                         std::string const& extra) const
{
    impl_->require_initialized();
    if (has_trial()) throw std::logic_error("Accept or reject the IBM trial before checkpointing");
    auto const& state = impl_->accepted;
    detail::write_checkpoint(path,signature,{impl_->accepted_motions,extra},
                             impl_->geometry,impl_->bodies,impl_->options,
                             state.velocity,state.pressure,state.flux);
}

std::string Advance::restart(std::string const& path, std::string const& signature)
{
    if (impl_->plan) throw std::logic_error("IBM restart requires an uninitialized flow");

    // Read into scratch space. The pose determines the mask and all stencils
    // on the new layout, including the history used for newly exposed cells.
    auto& state = impl_->candidate;
    auto const& grid = impl_->geometry;
    auto metadata = detail::read_checkpoint(path,signature,grid,impl_->bodies,
                                            impl_->options,state.velocity,state.pressure,state.flux);
    std::vector<Recovery> recovery;
    amrex::Long fallbacks = 0;
    auto trial = impl_->prepare_trial(metadata.motions,recovery,fallbacks);
    Real const inlet = impl_->options.inlet_velocity;
    fill_velocity_halos(grid,state.velocity,inlet);
    fill_pressure_halos(grid,state.pressure);
    fill_flux_halos(grid,state.flux,inlet,impl_->area);
    impl_->pending.emplace(std::move(trial));
    accept_trial();
    return std::move(metadata.extra);
}

void detail::AdvanceImpl::require_initialized() const
{
    if (!plan) {
        throw std::logic_error("Initialize IBM flow before accessing its state");
    }
}

MultiFab const& Advance::tags() const
{
    impl_->require_initialized();
    return impl_->plan->tags;
}

MultiFab const& Advance::velocity() const
{
    impl_->require_initialized();
    return impl_->accepted.velocity;
}

MultiFab const& Advance::pressure() const
{
    impl_->require_initialized();
    return impl_->accepted.pressure;
}

FaceFlux const& Advance::flux() const
{
    impl_->require_initialized();
    return impl_->accepted.flux;
}

Motions const& Advance::body_motions() const
{
    impl_->require_initialized();
    return impl_->accepted_motions;
}

Motions const& Advance::trial_body_motions() const
{
    impl_->require_trial();
    return impl_->pending->motions;
}

std::vector<Loads> detail::AdvanceImpl::loads(Motions const& motions, MultiFab const& tags,
                                              State const& state, std::vector<Vec> const& reference_centers,
                                              ShearScheme scheme) const
{
    if (reference_centers.size() != bodies.size()) {
        throw std::invalid_argument("IBM loads require one reference moment center per body");
    }
    std::vector<Loads> results;
    results.reserve(bodies.size());
    for (std::size_t id = 0; id < bodies.size(); ++id) {
        auto const& motion = motions[id];
        auto center = reference_centers[id];
        for (int d = 0; d < 3; ++d) center[d] += motion.displacement[d];
        try {
            results.push_back(integrate_loads(geometry,*bodies[id].surface,motion.displacement,
                                               motion.wall_velocity,center,tags,state.velocity,state.pressure,
                                               options.viscosity,scheme,motion.rotor));
        } catch (std::runtime_error const& error) {
            throw std::runtime_error("IBM body " + bodies[id].id + " loads: " + error.what());
        }
    }
    return results;
}

std::vector<Loads> Advance::body_loads(std::vector<Vec> const& reference_centers, ShearScheme scheme) const
{
    return impl_->loads(body_motions(),tags(),impl_->accepted,reference_centers,scheme);
}

std::vector<Loads> Advance::trial_body_loads(std::vector<Vec> const& reference_centers,
                                             ShearScheme scheme) const
{
    return impl_->loads(trial_body_motions(),trial_tags(),impl_->candidate,reference_centers,scheme);
}

std::vector<Vec> detail::AdvanceImpl::projected_areas(GeometryPlan const& geometry_plan) const
{
    if (!geometry_plan.owner) return {legacy_projected_area(geometry,geometry_plan.tags)};

    // Count only sparse forcing entries. Adjacent forcing cells of a
    // different body are not regular donors. A single integer reduction
    // collects the six exposed sides, paired by coordinate, for every body.
    amrex::Gpu::DeviceVector<amrex::Long> counts(3*bodies.size(),0);
    auto* faces = counts.data();
    for (amrex::MFIter mfi(geometry_plan.tags); mfi.isValid(); ++mfi) {
        auto const& forced = geometry_plan.tiles[mfi.LocalIndex()].forced;
        if (forced.empty()) continue;
        auto const* entries = forced.data();
        auto const tags = geometry_plan.tags.const_array(mfi);
        auto const owner = geometry_plan.owner->const_array(mfi);
        amrex::ParallelFor(amrex::Long(forced.size()),[=] AMREX_GPU_DEVICE(amrex::Long n) noexcept {
            auto const p = entries[n].cell;
            int const id = owner(p);
            for (int d = 0; d < 3; ++d) {
                auto low = p, high = p;
                --low[d];
                ++high[d];
                amrex::Long const open = (tags(low) == regular_cell) + (tags(high) == regular_cell);
                if (open) amrex::Gpu::Atomic::Add(faces+3*id+d,open);
            }
        });
    }
    std::vector<amrex::Long> total(counts.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost,counts.begin(),counts.end(),total.begin());
    amrex::ParallelDescriptor::ReduceLongSum(total.data(),int(total.size()));

    std::vector<Vec> result(bodies.size());
    for (std::size_t id = 0; id < bodies.size(); ++id) {
        for (int d = 0; d < 3; ++d) {
            result[id][d] = 0.5*double(total[3*id+d])*spacing[(d+1)%3]*spacing[(d+2)%3];
            if (!std::isfinite(result[id][d])) throw std::runtime_error("Non-finite IBM projected area");
        }
    }
    return result;
}

std::vector<Vec> Advance::body_projected_areas() const
{
    impl_->require_initialized();
    return impl_->projected_areas(*impl_->plan);
}

std::vector<Vec> Advance::trial_body_projected_areas() const
{
    impl_->require_trial();
    auto const& updated = impl_->pending->updated;
    return impl_->projected_areas(updated ? *updated : *impl_->plan);
}

BodyMotion const& detail::AdvanceImpl::single_motion() const
{
    require_initialized();
    if (bodies.size() != 1) throw std::logic_error("Use body_motions for multiple IBM bodies");
    return accepted_motions.front();
}

Vec const& Advance::displacement() const
{
    return impl_->single_motion().displacement;
}

Rotor const& Advance::rotor() const
{
    return impl_->single_motion().rotor;
}

Vec const& Advance::wall_velocity() const
{
    return impl_->single_motion().wall_velocity;
}

} // namespace avwis::ibm
