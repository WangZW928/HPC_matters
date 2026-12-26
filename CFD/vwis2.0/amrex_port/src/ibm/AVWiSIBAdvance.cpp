#include "AVWiSIBAdvance.H"

#include "AVWiSIBCheckpoint.H"
#include "AVWiSIBInterpolation.H"
#include "AVWiSIBWall.H"

#include <AMReX_Arena.H>
#include <AMReX_BaseFab.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace avwis::ibm {
namespace {

static_assert(AMREX_SPACEDIM == 3, "IBM advance requires three dimensions");

using amrex::IntVect;
using amrex::MultiFab;
using amrex::Real;
using detail::WallField;
using FaceFlux = amrex::Array<MultiFab,3>;
using Vector = amrex::GpuArray<Real,3>;
using FaceViews = amrex::GpuArray<amrex::Array4<Real const>,3>;

constexpr int unavailable_cell = -1;

struct Interpolation {
    IntVect cell;
    ImageStencil stencil;
    Real arm_a, arm_b;
};

struct TilePlan {
    amrex::BaseFab<int> host_tags;
    amrex::Gpu::DeviceVector<Interpolation> forced;
};

using Recovery = amrex::Gpu::DeviceVector<Interpolation>;

struct GeometryPlan {
    GeometryPlan(amrex::BoxArray const& cells, amrex::DistributionMapping const& mapping)
        : tags(cells,mapping,1,1), tiles(tags.local_size())
    {}

    MultiFab tags;
    std::vector<TilePlan> tiles;
    AdvanceReport counts;
};

struct Trial {
    // Null if the trial uses the accepted pose and its immutable stencils.
    std::unique_ptr<GeometryPlan> updated;
    Vec displacement;
    Vec wall;
    Rotor rotor;
    double tip;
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

bool next_to_solid(IntVect const& p, amrex::Array4<int const> const& solid)
{
    for (int k = p[2] - 1; k <= p[2] + 1; ++k) {
        for (int j = p[1] - 1; j <= p[1] + 1; ++j) {
            for (int i = p[0] - 1; i <= p[0] + 1; ++i) {
                if (solid(i,j,k) == solid_cell) {
                    return true;
                }
            }
        }
    }
    return false;
}

void apply_interpolation(MultiFab& destination, MultiFab const& source,
                         amrex::MFIter const& mfi, Recovery const& stencils, WallField wall)
{
    if (stencils.empty()) {
        return;
    }
    const auto* entries = stencils.data();
    const auto input = source.const_array(mfi);
    const auto output = destination.array(mfi);
    amrex::ParallelFor(amrex::Long(stencils.size()),[=] AMREX_GPU_DEVICE(amrex::Long s) noexcept {
        auto const& entry = entries[s];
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
         amrex::DistributionMapping const& mapping, SurfaceSearch const& surface,
         AdvanceOptions const& options);

    Vec reference_point(IntVect const& cell, Pose const& pose) const;
    bool active_box(amrex::Box const& box, Pose const& pose) const;
    void classify_tile(TilePlan& tile, amrex::Box const& valid, Pose const& pose) const;
    Interpolation image(IntVect const& cell, Pose const& pose,
                       amrex::Array4<int const> const& donors) const;
    std::unique_ptr<GeometryPlan> make_geometry(Pose const& pose,
                                               std::vector<Recovery>& recovery,
                                               amrex::Long& recovery_fallbacks) const;
    void prepare_velocity(GeometryPlan const& geometry_plan, std::vector<Recovery> const& recovery,
                          WallField wall);
    void predict_momentum(GeometryPlan const& geometry_plan, WallField wall, Real dt);
    void provisional_flux(GeometryPlan const& geometry_plan, WallField wall, Real dt);
    void reconstruct(GeometryPlan const& geometry_plan, WallField wall);
    void require_initialized() const;
    void require_trial() const;
    double validate_motion(Vec const& displacement, Vec const& wall, Rotor const& rotor) const;
    AdvanceReport step(bool initialize, double dt, Vec const& displacement, Vec const& wall, Rotor const& rotor);

    amrex::Geometry geometry;
    SurfaceSearch const& surface;
    AdvanceOptions options;
    Vec spacing;
    Vec lower;
    Vec upper;
    Vector inv_spacing;
    Vector area;
    State accepted;
    State candidate;
    MultiFab start;
    MultiFab predicted;
    std::unique_ptr<GeometryPlan> plan;
    std::optional<Trial> pending;
    Vec position{};
    Vec wall_velocity{};
    Rotor rotation{};
    double radius = 0;
};

detail::AdvanceImpl::AdvanceImpl(amrex::Geometry const& grid, amrex::BoxArray const& cells,
                    amrex::DistributionMapping const& mapping, SurfaceSearch const& ib_surface,
                    AdvanceOptions const& parameters)
    : geometry(grid), surface(ib_surface), options(parameters)
{
    auto const& domain = geometry.Domain();
    if (!domain.ok() || domain.length(0) < image_radius || domain.length(1) < image_radius
        || !geometry.IsCartesian() || geometry.isPeriodic(0) || geometry.isPeriodic(1)
        || !geometry.isPeriodic(2) || cells.empty() || !cells.ixType().cellCentered()
        || !cells.isDisjoint() || cells.minimalBox() != domain || cells.numPts() != domain.numPts()
        || mapping.size() != cells.size() || !surface.closed()) {
        throw std::invalid_argument("IBM advance requires a complete Cartesian level, periodic z, and a closed surface");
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
    lower.fill(std::numeric_limits<double>::infinity());
    upper.fill(-std::numeric_limits<double>::infinity());
    for (auto const& p : surface.surface().points) {
        for (int d = 0; d < 3; ++d) {
            lower[d] = std::min(lower[d],p[d]);
            upper[d] = std::max(upper[d],p[d]);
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

Vec detail::AdvanceImpl::reference_point(IntVect const& cell, Pose const& pose) const
{
    const auto lo = geometry.Domain().smallEnd();
    const auto origin = geometry.ProbLoArray();
    Vec point;
    for (int d = 0; d < 3; ++d) {
        point[d] = origin[d] + (cell[d] - lo[d] + 0.5)*spacing[d] - pose.shift[d];
    }
    if (pose.rotating) {
        point = pose.reference(point);
        if (pose.axis != 2) return point;
    }
    const double period = geometry.ProbLength(2);
    if (upper[2] - lower[2] < period) {
        // Pick the periodic image closest to a compact body's reference bounds.
        const double midpoint = 0.5*(lower[2] + upper[2]);
        point[2] = midpoint + std::remainder(point[2] - midpoint,period);
    } else {
        const int nz = geometry.Domain().length(2);
        const int offset = (cell[2] - lo[2])%nz;
        point[2] = origin[2] + ((offset < 0 ? offset + nz : offset) + 0.5)*spacing[2] - pose.shift[2];
    }
    return point;
}

bool detail::AdvanceImpl::active_box(amrex::Box const& box, Pose const& pose) const
{
    const auto first = reference_point(box.smallEnd(),pose);
    const auto last = reference_point(box.bigEnd(),pose);
    for (int d = 0; d < 2; ++d) {
        if (pose.rotating && pose.axis != d) continue;
        const double padding = (image_radius + 1)*spacing[d];
        if (last[d] + padding < lower[d] || first[d] - padding > upper[d]) {
            return false;
        }
    }
    return true;
}

void detail::AdvanceImpl::classify_tile(TilePlan& tile, amrex::Box const& valid,
                                  Pose const& pose) const
{
    const amrex::Box region = amrex::grow(valid,image_radius);
    const amrex::Box extended = amrex::grow(region,1);
    const auto lo = geometry.Domain().smallEnd();
    const auto hi = geometry.Domain().bigEnd();
    amrex::BaseFab<int> solid(extended,1,amrex::The_Cpu_Arena());
    const auto is_solid = solid.array();
    for (amrex::BoxIterator bit(extended); bit.ok(); ++bit) {
        const auto p = bit();
        if (p[0] < lo[0] || p[0] > hi[0] || p[1] < lo[1] || p[1] > hi[1]) {
            is_solid(p) = unavailable_cell;
            continue;
        }
        const auto point = reference_point(p,pose);
        bool in_bounds = true;
        for (int d = 0; d < 3; ++d) {
            in_bounds = in_bounds && point[d] >= lower[d] && point[d] <= upper[d];
        }
        is_solid(p) = in_bounds && surface.inside(point) ? solid_cell : regular_cell;
    }

    tile.host_tags.resize(region,1,amrex::The_Cpu_Arena());
    const auto tags = tile.host_tags.array();
    for (amrex::BoxIterator bit(region); bit.ok(); ++bit) {
        const auto p = bit();
        const int tag = is_solid(p);
        // The legacy IBM marks the fluid side of the full 3x3x3 neighborhood.
        tags(p) = tag == regular_cell && next_to_solid(p,solid.const_array()) ? forced_cell : tag;
    }
}

Interpolation detail::AdvanceImpl::image(IntVect const& cell, Pose const& pose,
                                  amrex::Array4<int const> const& donors) const
{
    const auto point = reference_point(cell,pose);
    const auto wall = surface.nearest(point);
    const Vec offset{point[0] - wall.point[0],point[1] - wall.point[1],point[2] - wall.point[2]};
    if (!pose.rotating) return {cell,make_image_stencil(cell,spacing,offset,wall.normal,donors),0,0};
    auto const hit = pose.world(wall.point);
    return {cell,make_image_stencil(cell,spacing,pose.vector(offset),pose.vector(wall.normal),donors),
            Real(hit[pose.a]-pose.center[pose.a]),Real(hit[pose.b]-pose.center[pose.b])};
}

std::unique_ptr<GeometryPlan> detail::AdvanceImpl::make_geometry(Pose const& pose,
                                                          std::vector<Recovery>& recovery,
                                                          amrex::Long& recovery_fallbacks) const
{
    auto next = std::make_unique<GeometryPlan>(candidate.velocity.boxArray(),
                                              candidate.velocity.DistributionMap());
    next->tags.setVal(0);
    recovery.resize(next->tiles.size());
    amrex::Long totals[7]{};
    for (amrex::MFIter mfi(next->tags); mfi.isValid(); ++mfi) {
        const int local = mfi.LocalIndex();
        auto& tile = next->tiles[local];
        const auto* old = plan ? &plan->tiles[local].host_tags : nullptr;
        const bool had_tags = old && old->isAllocated();
        auto const& valid = mfi.validbox();
        const bool active = active_box(valid,pose);
        if (!had_tags && !active) {
            totals[0] += valid.numPts();
            continue;
        }

        classify_tile(tile,valid,pose);
        const auto tags = tile.host_tags.const_array();
        const auto old_tags = had_tags ? old->const_array() : amrex::Array4<int const>{};
        amrex::FArrayBox host(mfi.fabbox(),1,amrex::The_Pinned_Arena());
        const auto packed = host.array();
        for (amrex::BoxIterator bit(mfi.fabbox()); bit.ok(); ++bit) {
            packed(bit()) = valid.contains(bit()) ? static_cast<Real>(tags(bit())) : Real(0);
        }
        amrex::Gpu::htod_memcpy(next->tags[mfi].dataPtr(),host.dataPtr(),
                              std::size_t(host.size())*sizeof(Real));

        std::vector<Interpolation> forced;
        std::vector<IntVect> revealed;
        for (amrex::BoxIterator bit(valid); bit.ok(); ++bit) {
            const auto p = bit();
            if (tags(p) == solid_cell) {
                ++totals[2];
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
                forced.push_back(image(p,pose,tags));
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
                restore.push_back(image(p,pose,source_tags.const_array()));
                totals[6] += restore.back().stencil.method != ImageMethod::triangle;
            }
            upload(restore,recovery[local]);
        }
        if (!active) {
            tile.host_tags.clear();
        }
    }
    next->tags.FillBoundary(geometry.periodicity(),false);
    amrex::ParallelDescriptor::ReduceLongSum(totals,7);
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
                                     std::vector<Recovery> const& recovery, WallField wall)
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
        const auto tags = geometry_plan.tags.const_array(mfi);
        amrex::ParallelFor(mfi.validbox(),3,[=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
            if (tags(i,j,k) == solid_cell) {
                u(i,j,k,n) = wall.at(i,j,k,n);
            }
        });
        if (plan && !recovery.empty()) {
            apply_interpolation(start,accepted.velocity,mfi,recovery[mfi.LocalIndex()],wall);
        }
    }
    fill_velocity_halos(geometry,start,inlet);
}

void detail::AdvanceImpl::predict_momentum(GeometryPlan const& geometry_plan, WallField wall, Real dt)
{
    const Real inlet = options.inlet_velocity;
    const Real viscosity = options.viscosity;
    const int x_low = geometry.Domain().smallEnd(0);
    const auto inv_dx = inv_spacing;
    const auto face_area = area;
    for (amrex::MFIter mfi(predicted); mfi.isValid(); ++mfi) {
        const auto tags = geometry_plan.tags.const_array(mfi);
        const auto old_tags = plan->tags.const_array(mfi);
        const auto old_flux = face_views(accepted.flux,mfi);
        const auto u = start.const_array(mfi);
        const auto next = predicted.array(mfi);
        amrex::ParallelFor(mfi.validbox(),3,[=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
            const IntVect p(i,j,k);
            if (tags(p) == solid_cell) {
                next(p,n) = wall.at(i,j,k,n);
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
                        momentum_flux = wall.at(face[0],face[1],face[2],d)*wall.at(face[0],face[1],face[2],n,d);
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

void detail::AdvanceImpl::provisional_flux(GeometryPlan const& geometry_plan, WallField wall, Real dt)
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
                    integrated = face_area*wall.at(i,j,k,d);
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

void detail::AdvanceImpl::reconstruct(GeometryPlan const& geometry_plan, WallField wall)
{
    const auto face_area = area;
    for (amrex::MFIter mfi(candidate.velocity); mfi.isValid(); ++mfi) {
        const auto velocity = candidate.velocity.array(mfi);
        const auto tags = geometry_plan.tags.const_array(mfi);
        const auto flux = face_views(candidate.flux,mfi);
        amrex::ParallelFor(mfi.validbox(),3,[=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
            const IntVect p(i,j,k);
            auto upper = p;
            ++upper[n];
            velocity(p,n) = tags(p) == solid_cell ? wall.at(i,j,k,n)
                : Real(0.5)*(flux[n](p) + flux[n](upper))/face_area[n];
        });
    }
}

double detail::AdvanceImpl::validate_motion(Vec const& displacement, Vec const& wall,
                                            Rotor const& rotor) const
{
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
    double const tip = rotor.enabled && !plan ? rotor.radius(surface.surface()) : radius;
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

AdvanceReport detail::AdvanceImpl::step(bool initialize, double dt, Vec const& displacement,
                                        Vec const& wall, Rotor const& rotor)
{
    pending.reset();
    if (initialize == bool(plan)) {
        throw std::logic_error(initialize ? "IBM flow is already initialized"
                                          : "Initialize IBM flow before advancing");
    }
    if (!std::isfinite(dt) || dt <= 0) {
        throw std::invalid_argument("IBM timestep must be finite and positive");
    }
    double const tip = validate_motion(displacement,wall,rotor);
    std::vector<Recovery> recovery;
    amrex::Long recovery_fallbacks = 0;
    auto updated = !plan || displacement != position || rotation.angle != rotor.angle
        ? make_geometry(Pose(displacement,rotor),recovery,recovery_fallbacks) : nullptr;
    auto const& geometry_plan = updated ? *updated : *plan;
    if (geometry_plan.counts.solid == 0 || geometry_plan.counts.forced == 0) {
        throw std::invalid_argument("IBM surface does not resolve a solid and a forcing layer at this grid spacing");
    }
    AdvanceReport report = geometry_plan.counts;
    report.fallback_stencils += recovery_fallbacks;
    if (!updated) {
        report.newly_revealed = 0;
        report.newly_covered = 0;
    }

    const auto wall_device = wall_field(geometry,wall,rotor);
    const Real inlet = options.inlet_velocity;
    prepare_velocity(geometry_plan,recovery,wall_device);
    if (initialize) {
        MultiFab::Copy(predicted,start,0,0,3,0);
    } else {
        predict_momentum(geometry_plan,wall_device,dt);
    }
    predicted.FillBoundary(geometry.periodicity(),false);
    MultiFab::Copy(candidate.velocity,predicted,0,0,3,0);
    for (amrex::MFIter mfi(candidate.velocity); mfi.isValid(); ++mfi) {
        apply_interpolation(candidate.velocity,predicted,mfi,geometry_plan.tiles[mfi.LocalIndex()].forced,
                            wall_device);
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
                                wall_device);
        }
        fill_velocity_halos(geometry,start,inlet);
    }
    provisional_flux(geometry_plan,wall_device,dt);

    candidate.pressure.setVal(0);
    report.projection = project(geometry,geometry_plan.tags,candidate.flux,candidate.pressure,wall,dt,
                                options.projection_tolerance,options.projection_max_iterations,rotor);
    reconstruct(geometry_plan,wall_device);
    fill_velocity_halos(geometry,candidate.velocity,inlet);
    fill_pressure_halos(geometry,candidate.pressure);
    fill_flux_halos(geometry,candidate.flux,inlet,area);
    if (candidate.velocity.contains_nan() || candidate.velocity.contains_inf()) {
        throw std::runtime_error("IBM momentum update produced a nonfinite velocity");
    }

    pending.emplace(Trial{std::move(updated),displacement,wall,rotor,tip});
    return report;
}

Advance::Advance(amrex::Geometry const& geometry, amrex::BoxArray const& cells,
                 amrex::DistributionMapping const& mapping, SurfaceSearch const& surface,
                 AdvanceOptions const& options)
    : impl_(std::make_unique<detail::AdvanceImpl>(geometry,cells,mapping,surface,options))
{}

Advance::~Advance() = default;

AdvanceReport Advance::initialize(double dt, Vec const& displacement, Vec const& wall_velocity, Rotor const& rotor)
{
    auto const report = impl_->step(true,dt,displacement,wall_velocity,rotor);
    accept_trial();
    return report;
}

AdvanceReport Advance::advance(double dt, Vec const& displacement, Vec const& wall_velocity, Rotor const& rotor)
{
    auto const report = trial(dt,displacement,wall_velocity,rotor);
    accept_trial();
    return report;
}

AdvanceReport Advance::trial(double dt, Vec const& displacement, Vec const& wall_velocity,
                             Rotor const& rotor)
{
    return impl_->step(false,dt,displacement,wall_velocity,rotor);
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
    impl_->rotation = next.rotor;
    impl_->radius = next.tip;
    impl_->position = next.displacement;
    impl_->wall_velocity = next.wall;
    impl_->pending.reset();
}

void Advance::checkpoint(std::string const& path, std::string const& signature,
                         std::string const& extra) const
{
    impl_->require_initialized();
    if (has_trial()) throw std::logic_error("Accept or reject the IBM trial before checkpointing");
    auto const& state = impl_->accepted;
    detail::write_checkpoint(path,signature,{impl_->position,impl_->wall_velocity,impl_->rotation,extra},
                             impl_->geometry,impl_->surface.surface(),impl_->options,
                             state.velocity,state.pressure,state.flux);
}

std::string Advance::restart(std::string const& path, std::string const& signature)
{
    if (impl_->plan) throw std::logic_error("IBM restart requires an uninitialized flow");

    // Read into scratch space. The pose determines the mask and all stencils
    // on the new layout, including the history used for newly exposed cells.
    auto& state = impl_->candidate;
    auto const& grid = impl_->geometry;
    auto metadata = detail::read_checkpoint(path,signature,grid,impl_->surface.surface(),
                                            impl_->options,state.velocity,state.pressure,state.flux);
    double const tip = impl_->validate_motion(metadata.displacement,metadata.wall,metadata.rotor);
    std::vector<Recovery> recovery;
    amrex::Long fallbacks = 0;
    auto plan = impl_->make_geometry(detail::Pose(metadata.displacement,metadata.rotor),
                                     recovery,fallbacks);
    if (!plan->counts.solid || !plan->counts.forced) {
        throw std::runtime_error("Unresolved IBM surface in checkpoint");
    }
    Real const inlet = impl_->options.inlet_velocity;
    fill_velocity_halos(grid,state.velocity,inlet);
    fill_pressure_halos(grid,state.pressure);
    fill_flux_halos(grid,state.flux,inlet,impl_->area);
    impl_->pending.emplace(Trial{std::move(plan),metadata.displacement,metadata.wall,metadata.rotor,tip});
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

Vec const& Advance::displacement() const
{
    impl_->require_initialized();
    return impl_->position;
}

Rotor const& Advance::rotor() const
{
    impl_->require_initialized();
    return impl_->rotation;
}

Vec const& Advance::wall_velocity() const
{
    impl_->require_initialized();
    return impl_->wall_velocity;
}

} // namespace avwis::ibm
