#include "AVWiSIBAdvance.H"

#include "AVWiSIBCheckpoint.H"
#include "AVWiSIBConnectivity.H"
#include "AVWiSIBInterpolation.H"
#include "AVWiSIBMappedAdvance.H"
#include "AVWiSIBMappedLoads.H"
#include "AVWiSIBMomentumBudget.H"
#include "AVWiSIBOpenSweep.H"
#include "AVWiSIBReaction.H"
#include "AVWiSIBRotorReaction.H"
#include "AVWiSIBLegacyForce.H"
#include "AVWiSIBLegacyFaceLoads.H"
#include "AVWiSIBRegularProjection.H"
#include "AVWiSIBRegularInterpolation.H"
#include "AVWiSIBRegularMomentum.H"
#include "AVWiSIBRegularWall.H"
#include "AVWiSIBWall.H"
#include "AVWiSIBWallFunction.H"
#include "AVWiSIBSurfaceObserver.H"
#ifdef AVWIS_USE_TENSOR_PRESSURE
#include "AVWiSIBTensorPressure.H"
#endif

#include <AMReX_Algorithm.H>
#include <AMReX_Arena.H>
#include <AMReX_BaseFab.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuMemory.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <type_traits>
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

struct CenterOnSheet {};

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
    Vector normal;
    Real distance;
};

struct WallLaw {
    Real nu, roughness;
    int* invalid;
};

struct TilePlan {
    // Component zero stores the tag. Component one identifies a solid or
    // forcing cell's owner, including the old solid for recovery on retry.
    amrex::BaseFab<int> host_tags;
    amrex::Gpu::DeviceVector<Interpolation> forced;
};

struct ReleasingStencil {
    IntVect cell;
    ImageStencil shadow;
    Real beta;
};

struct Recovery {
    amrex::Gpu::DeviceVector<Interpolation> revealed;
    amrex::Gpu::DeviceVector<ReleasingStencil> releasing;
};

struct GeometryPlan {
    explicit GeometryPlan(MultiFab mapped)
        : tags(std::move(mapped)), tiles(tags.local_size())
    {}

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
    MultiFab distance;
    std::optional<detail::MappedLoadGrid> load_grid;
    std::unique_ptr<detail::SurfaceObserver> observer;
    std::unique_ptr<detail::RegularWall> wall;
    std::unique_ptr<amrex::iMultiFab> owner;
    std::unique_ptr<amrex::iMultiFab> cuts; // Three low-face bits, only for thin searches.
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
    void define(amrex::BoxArray const& cells, amrex::DistributionMapping const& mapping,
                bool observe)
    {
        velocity.define(cells,mapping,3,image_radius);
        pressure.define(cells,mapping,1,observe ? image_radius : 1);
        for (int d = 0; d < 3; ++d) {
            flux[d].define(amrex::convert(cells,IntVect::TheDimensionVector(d)),mapping,1,1);
        }
    }

    MultiFab velocity;
    MultiFab pressure;
    MultiFab friction;
    FaceFlux flux;
    bool cn_seed = false;
};

FaceViews face_views(FaceFlux const& flux, amrex::MFIter const& mfi)
{
    return {flux[0].const_array(mfi),flux[1].const_array(mfi),flux[2].const_array(mfi)};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real limited_momentum_flux(amrex::Array4<Real const> const& u, IntVect const& face,
                           int d, int n, Real speed, Real dt_over_dx,
                           IntVect const& lo, IntVect const& hi) noexcept
{
    static_assert(image_radius >= 2);
    if (speed == 0) return 0;
    auto upwind = face;
    const int direction = speed > 0 ? 1 : -1;
    if (direction > 0) --upwind[d];
    const Real center = u(upwind,n);
    // Use the same upwind stencil for both cells sharing the face. Only z
    // has periodic halos. Fall back to donor flux at the physical edges.
    if (d != 2 && (upwind[d] <= lo[d] || upwind[d] >= hi[d])) return speed*center;
    const Real courant = (direction*speed)*dt_over_dx;
    if (courant >= 1) return speed*center;

    auto lower = upwind, upper = upwind;
    --lower[d];
    ++upper[d];
    const Real backward = center - u(lower,n);
    const Real forward = u(upper,n) - center;
    const Real centered = Real(0.5)*(backward + forward);
    Real slope = 0;
    if (backward > 0 && forward > 0) {
        slope = amrex::min(centered,amrex::min(2*backward,2*forward));
    } else if (backward < 0 && forward < 0) {
        slope = amrex::max(centered,amrex::max(2*backward,2*forward));
    }
    return speed*(center + Real(0.5)*direction*(Real(1)-courant)*slope);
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
                         amrex::MFIter const& mfi,
                         amrex::Gpu::DeviceVector<Interpolation> const& stencils, detail::WallView walls,
                         WallLaw law)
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
        if (law.invalid && entry.stencil.method != ImageMethod::wall_value) {
            Vector ua, uc;
            for (int n = 0; n < 3; ++n) {
                ua[n] = wall.trace(n,entry.arm_a,entry.arm_b);
                uc[n] = entry.stencil.sample(input,n);
            }
            auto const profile = wall_function_s(law.nu,law.roughness,entry.stencil.sc,
                                                 entry.stencil.sb,ua,uc,entry.normal);
            if (!profile.valid) {
                amrex::Gpu::Atomic::Exch(law.invalid,1);
                return;
            }
            for (int n = 0; n < 3; ++n) output(entry.cell,n) = profile.velocity[n];
            return;
        }
        for (int n = 0; n < 3; ++n) {
            output(entry.cell,n) = entry.stencil.velocity(input,n,wall.trace(n,entry.arm_a,entry.arm_b));
        }
    });
}

void release_stencils(MultiFab& velocity, MultiFab const& predicted,
                      amrex::MFIter const& mfi, Recovery const& recovery, Vector wall)
{
    if (recovery.releasing.empty()) return;
    auto const* entries = recovery.releasing.data();
    auto const input = predicted.const_array(mfi);
    auto const output = velocity.array(mfi);
    amrex::ParallelFor(amrex::Long(recovery.releasing.size()),[=] AMREX_GPU_DEVICE(amrex::Long s) noexcept {
        auto const& entry = entries[s];
        for (int n = 0; n < 3; ++n) {
            Real const trace = entry.shadow.velocity(input,n,wall[n]);
            Real& value = output(entry.cell,n);
            value = detail::sweep_rate(value,trace,entry.beta);
        }
    });
}

void fill_velocity_halos(amrex::Geometry const& geometry, MultiFab& velocity, Real inlet,
                         bool retain_inlet = false)
{
    velocity.FillBoundary(geometry.periodicity(),false);
    const auto lo = geometry.Domain().smallEnd();
    const auto hi = geometry.Domain().bigEnd();
    for (amrex::MFIter mfi(velocity); mfi.isValid(); ++mfi) {
        const auto u = velocity.array(mfi);
        amrex::ParallelFor(mfi.fabbox(),3,[=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
            const bool inflow = i < lo[0];
            const bool slip = j < lo[1] || j > hi[1];
            if (retain_inlet && i == lo[0]-1 && !slip) return;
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

void fill_pressure_halos(amrex::Geometry const& geometry, MultiFab& pressure, bool neumann)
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
                p(i,j,k) = outlet && !neumann ? -p(a,b,k) : p(a,b,k);
            }
        });
    }
}

void fill_flux_halos(amrex::Geometry const& geometry, FaceFlux& flux,
                     Real inlet, Vector const& area, MetricData const* metric = nullptr)
{
    for (int d = 0; d < 3; ++d) {
        flux[d].FillBoundary(geometry.periodicity(),false);
        const auto lo = geometry.Domain().smallEnd();
        const auto face_domain = amrex::surroundingNodes(geometry.Domain(),d);
        const auto hi = face_domain.bigEnd();
        const Real inlet_flux = d == 0 ? inlet*area[0] : Real(0);
        for (amrex::MFIter mfi(flux[d]); mfi.isValid(); ++mfi) {
            const auto f = flux[d].array(mfi);
            auto const inlet_area = metric && d == 0 ? metric->face_area_vector_fc(0).const_array(mfi)
                                                      : amrex::Array4<Real const>{};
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
                const Real prescribed = inflow && inlet_area ? inlet*inlet_area(a,b,k,0) : inlet_flux;
                const Real x_value = inflow ? 2*prescribed - reflected : reflected;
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
                AdvanceOptions const& options, bool allow_empty = false);

    Vec reference_point(IntVect const& cell, Placement const& body) const;
    bool active_box(amrex::Box const& box, Placement const& body) const;
    void classify_tile(TilePlan& tile, amrex::Box const& valid,
                       std::vector<Placement const*> const& active) const;
    bool crosses_link(IntVect const& p, IntVect const& q, Placement const& body) const;
    amrex::Long mark_thin(TilePlan& tile, amrex::Box const& valid,
                          std::vector<Placement const*> const& active,
                          amrex::Array4<int> const& cuts) const;
    Interpolation image(IntVect const& cell, Placement const& body,
                        amrex::Array4<int const> const& donors, int* triangle = nullptr,
                        Vector* wall_crossing = nullptr) const;
    std::unique_ptr<GeometryPlan> make_mapped_geometry() const;
    std::unique_ptr<GeometryPlan> make_geometry(Motions const& motions,
                                               std::vector<double> const& radii,
                                               std::vector<Recovery>& recovery,
                                               amrex::Long& recovery_fallbacks) const;
    void prepare_releasing_stencils(GeometryPlan const& geometry_plan, Placement const& body, Real width,
                                     std::vector<Recovery>& recovery) const;
    void prepare_velocity(GeometryPlan const& geometry_plan, std::vector<Recovery> const& recovery,
                          WallTable const& walls, WallLaw law);
    void predict_momentum(GeometryPlan const& geometry_plan, WallTable const& walls, Real dt);
    void provisional_flux(GeometryPlan const& geometry_plan, WallTable const& walls, Real dt,
                          MultiFab const& flux_start, bool record_momentum);
    void reconstruct(GeometryPlan const& geometry_plan, WallTable const& walls);
    bool sweep_active(GeometryPlan const& geometry_plan) const noexcept
    {
        return options.open_sweep && plan && plan.get() != &geometry_plan;
    }
    void require_initialized() const;
    void require_trial() const;
    BodyMotion const& single_motion() const;
    std::vector<Vec> projected_areas(GeometryPlan const& geometry_plan) const;
    double validate_motion(std::size_t id, BodyMotion const& motion) const;
    Trial prepare_trial(Motions const& motions, std::vector<Recovery>& recovery,
                        amrex::Long& recovery_fallbacks) const;
    void refresh_regular_wall(GeometryPlan const& geometry_plan, WallTable const& walls, bool initialize);
    void step_regular(GeometryPlan const& geometry_plan, WallTable const& walls, bool initialize,
                      Real dt, AdvanceReport& report);
    AdvanceReport step(bool initialize, double dt, Motions motions, MultiFab const* acceleration = nullptr);
    PlacedLoadSurface load_surface(std::size_t id, BodyMotion const& motion, double radius) const;
    std::vector<Loads> loads(Motions const& motions, GeometryPlan const& geometry_plan,
                             State const& state, std::vector<Vec> const& reference_centers,
                             ShearScheme scheme, LoadScheme method) const;

    amrex::Geometry geometry;
    MetricData const* metric = nullptr;
    std::uint64_t metric_epoch = 0;
    std::vector<Body> bodies;
    std::vector<Bounds> bounds;
    AdvanceOptions options;
    Vec spacing;
    Vector inv_spacing;
    Vector area;
    State accepted;
    State candidate;
    FaceFlux mobility;
    FaceFlux budget_flux;
#ifdef AVWIS_USE_TENSOR_PRESSURE
    std::unique_ptr<TensorPressure> tensor;
#endif
    MultiFab start;
    MultiFab predicted;
    MultiFab mirrored_start; // Trial scratch for persistent increments with rotor reaction.
    std::unique_ptr<GeometryPlan> plan;
    std::optional<Trial> pending;
    Motions accepted_motions;
    std::vector<double> accepted_radii;
};

detail::AdvanceImpl::AdvanceImpl(amrex::Geometry const& grid, amrex::BoxArray const& cells,
                    amrex::DistributionMapping const& mapping, std::vector<Body> const& surfaces,
                    AdvanceOptions const& parameters, bool allow_empty)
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
    bool const all_fluid = bodies.empty() && allow_empty;
    if (options.tensor_pressure) {
#ifdef AVWIS_USE_TENSOR_PRESSURE
        if (!all_fluid || options.legacy_regular || options.legacy_cn || options.mirror_remap ||
            cells.size() != 1 || amrex::ParallelDescriptor::NProcs() != 1) {
            throw std::invalid_argument("Tensor pressure requires all-fluid Cartesian flow on one rank and one box");
        }
        tensor = std::make_unique<TensorPressure>();
#else
        throw std::invalid_argument("Tensor pressure requires a CUDA build with AVWIS_IBM_TENSOR_PRESSURE");
#endif
    }
    if (options.limited_advection && (!all_fluid || options.legacy_regular || options.legacy_cn)) {
        throw std::invalid_argument("MC advection requires the standard all-fluid Cartesian advance");
    }
    if (all_fluid &&
        (options.stationary_increment || options.wallfunction || options.load_offset != default_load_offset)) {
        throw std::invalid_argument("All-fluid IBM advance requires standard projection without wall options");
    }
    // Increment relaxation assumes positive inflow when there is a forcing layer.
    bool const requires_inflow = options.legacy_regular ||
        options.stationary_increment || (!all_fluid && options.persistent_increment) || options.wallfunction ||
        options.surface_statistics;
    if (!std::isfinite(options.inlet_velocity) || options.inlet_velocity < 0
        || (requires_inflow && options.inlet_velocity == 0)
        || !std::isfinite(options.viscosity) || options.viscosity < 0
        || !std::isfinite(options.projection_tolerance) || options.projection_tolerance <= 0
        || options.projection_max_iterations < 1) {
        throw std::invalid_argument("Invalid IBM advance options");
    }
    if (!std::isfinite(options.load_offset) || options.load_offset < 1 || options.load_offset > 2) {
        throw std::invalid_argument("IBM load_offset must be finite and in [1, 2]");
    }
    if (options.load_offset != default_load_offset && (options.legacy_regular ||
        std::any_of(bodies.begin(), bodies.end(), [](Body const& body) { return body.thin; }))) {
        throw std::invalid_argument("Non-default IBM load_offset requires closed-surface triangle loads without thin mode");
    }
    auto const translation = options.regular_translation;
    if (options.regular_wall != RegularWallModel::Disabled &&
        (!options.regular_les || (options.regular_wall != RegularWallModel::Integral &&
                                  options.regular_wall != RegularWallModel::Power))) {
        throw std::invalid_argument("regular_wall requires regular_les=1 and integral or power");
    }
    if (options.regular_les && (!options.legacy_regular || !options.legacy_cn ||
        options.legacy_imm != 1 || options.projected_regular_start || options.regular_refresh ||
        options.regular_symmetry || translation != RegularTranslation::Disabled || options.viscosity <= 0)) {
        throw std::invalid_argument("regular_les requires stationary legacy_regular, legacy_cn, legacy_imm=1, "
                                    "uniform startup and positive viscosity without refresh or symmetry");
    }
    if (options.legacy_imm < 1 || options.legacy_imm > 3) {
        throw std::invalid_argument("legacy_imm requires 1, 2 or 3");
    }
    if (options.regular_symmetry && (!options.legacy_cn || !options.legacy_regular ||
        options.legacy_imm != 1 || options.projected_regular_start || translation != RegularTranslation::Disabled)) {
        throw std::invalid_argument("regular_symmetry requires stationary legacy_regular, legacy_cn, "
                                    "legacy_imm=1 and uniform startup");
    }
    if (options.legacy_imm != 1 && (!options.legacy_regular || !options.legacy_cn ||
        options.projected_regular_start || options.regular_refresh || translation != RegularTranslation::Disabled)) {
        throw std::invalid_argument("legacy_imm 2/3 requires stationary legacy_regular and legacy_cn "
                                    "with uniform startup and no regular_refresh");
    }
    if (options.regular_refresh && (!options.legacy_cn || !options.legacy_regular ||
        options.projected_regular_start || translation != RegularTranslation::Disabled)) {
        throw std::invalid_argument("regular_refresh requires stationary legacy_regular, legacy_cn and uniform startup");
    }
    if (translation != RegularTranslation::Disabled &&
        (!options.legacy_cn || !options.legacy_regular || options.projected_regular_start ||
         (translation != RegularTranslation::MovingWall && translation != RegularTranslation::NativeReplay))) {
        throw std::invalid_argument("regular translation requires legacy_regular, legacy_cn and uniform startup");
    }
    if (options.legacy_cn && (!options.legacy_regular || options.projected_regular_start ||
        !std::isfinite(options.momentum_tolerance) || options.momentum_tolerance <= 0 ||
        options.momentum_max_iterations < 1)) {
        throw std::invalid_argument("legacy_cn requires legacy_regular with uniform startup and positive momentum controls");
    }
    if (options.projected_regular_start && !options.legacy_regular) {
        throw std::invalid_argument("Projected regular startup requires the legacy_regular projection");
    }
    if (options.legacy_regular && (bodies.size() != 1 || bodies.front().thin ||
        options.wallfunction || options.mirror_remap || options.stationary_increment ||
        options.persistent_increment)) {
        throw std::invalid_argument("legacy_regular requires one fixed closed body without wall functions, "
                                    "mirror_remap or increment modes");
    }
    if (options.stationary_increment && options.persistent_increment) {
        throw std::invalid_argument("IBM increment modes are mutually exclusive");
    }
    if (!std::isfinite(options.roughness_size) || options.roughness_size < 0 ||
        (!options.wallfunction && options.roughness_size != 0)) {
        throw std::invalid_argument("IBM roughness_size must be finite, nonnegative and zero without wallfunction");
    }
    if (options.wallfunction && options.viscosity <= 0) {
        throw std::invalid_argument("IBM wallfunction requires positive viscosity");
    }
    if (options.open_sweep && !options.mirror_remap) {
        throw std::invalid_argument("IBM open_sweep requires mirror_remap");
    }
    if (options.wall_extrapolation && !options.mirror_remap) {
        throw std::invalid_argument("IBM wall_extrapolation requires mirror_remap");
    }
    if (options.interface_reaction && !options.mirror_remap) {
        throw std::invalid_argument("IBM interface_reaction requires mirror_remap");
    }
    if (options.momentum_budget && !options.mirror_remap) {
        throw std::invalid_argument("IBM momentum_budget requires mirror_remap");
    }
    if (options.mirror_remap &&
        (bodies.size() != 1 || bodies.front().thin || options.wallfunction || options.viscosity <= 0 ||
         options.stationary_increment || options.persistent_increment)) {
        throw std::invalid_argument("IBM mirror_remap requires a single non-thin body and positive viscosity "
                                    "without wallfunction or increment modes");
    }
    if ((bodies.empty() && !allow_empty) || bodies.size() > (std::numeric_limits<int>::max()-10)/3) {
        throw std::invalid_argument("Invalid IBM body count");
    }
    if (options.rotor_reaction && (bodies.size() != 1 || bodies.front().thin ||
        options.wallfunction || options.mirror_remap || options.stationary_increment || options.legacy_regular)) {
        throw std::invalid_argument("IBM rotor reaction requires one closed rotor and the standard Cartesian advance");
    }
    if (options.rotor_shear_stages &&
        (bodies.size() != 1 || bodies.front().thin || options.wallfunction ||
         options.mirror_remap || options.stationary_increment || options.legacy_regular ||
         options.surface_statistics)) {
        throw std::invalid_argument("IBM rotor shear stages require one closed rotor and the standard Cartesian advance");
    }
    std::set<std::string> ids;
    for (auto const& body : bodies) {
        if (body.id.empty() || !ids.insert(body.id).second || !body.surface) {
            throw std::invalid_argument("IBM bodies need unique nonempty IDs and valid surfaces");
        }
        if (!body.surface->closed() && !(body.thin && body.surface->planar_sheet())) {
            throw std::invalid_argument("An open IBM body requires thin mode and a planar surface");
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
        if (options.legacy_regular && std::abs(dx[d]-dx[0]) > 64*std::numeric_limits<Real>::epsilon()*dx[0]) {
            throw std::invalid_argument("legacy_regular requires equal Cartesian cell sizes");
        }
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
    if (options.surface_statistics && (bodies.size() != 1 || bodies.front().thin ||
        options.legacy_regular || options.mirror_remap || options.viscosity <= 0)) {
        throw std::invalid_argument("Surface statistics require one closed stationary body, fluid projection "
                                    "and positive viscosity without mirror remap");
    }
    accepted.define(cells,mapping,options.surface_statistics);
    candidate.define(cells,mapping,options.surface_statistics);
    if (options.regular_wall != RegularWallModel::Disabled) {
        accepted.friction.define(cells,mapping,1,0);
        candidate.friction.define(cells,mapping,1,0);
    }
    if (options.mirror_remap) {
        for (int d = 0; d < 3; ++d) mobility[d].define(candidate.flux[d].boxArray(),mapping,1,0);
    }
    if (options.momentum_budget) {
        for (int d = 0; d < 3; ++d) {
            budget_flux[d].define(candidate.flux[d].boxArray(),mapping,momentum_flux_components,0);
        }
    }
    start.define(cells,mapping,3,image_radius);
    predicted.define(cells,mapping,3,image_radius);
    if (options.persistent_increment && options.rotor_reaction) {
        mirrored_start.define(cells,mapping,3,1);
    }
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
    // A donor losing its forcing status can lie image_radius cells
    // from its target. Its former solid neighbor lies one cell farther.
    const amrex::Box region = amrex::grow(valid,image_radius+int(options.open_sweep));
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
            if (!in_bounds) continue;
            auto const& surface = *bodies[body->id].surface;
            if (surface.planar_sheet()) {
                // Endpoints do not define a unique fluid side. A center on
                // the actual panel cannot supply either pressure trace.
                double const h = *std::max_element(spacing.begin(),spacing.end());
                if (surface.nearest(point).distance <= 64*std::numeric_limits<double>::epsilon()*h) {
                    throw CenterOnSheet{};
                }
                continue;
            }
            if (!surface.inside(point)) continue;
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

// Segments have nonnegative offsets of at most one in each direction.
// Never connect wrapped endpoints by a long chord through the domain.
bool detail::AdvanceImpl::crosses_link(IntVect const& p, IntVect const& q, Placement const& body) const
{
    auto const& surface = *bodies[body.id].surface;
    auto a = reference_point(p,body);
    auto b = reference_point(q,body);
    if (q[2] == p[2]) return surface.crosses(a,b);
    if (body.pose.rotating && body.pose.axis != 2) {
        // A transverse swept disk leaves at least one cell at the seam.
        int const nz = geometry.Domain().length(2);
        if ((q[2]-geometry.Domain().smallEnd(2))%nz == 0) return false;
        return surface.crosses(a,b);
    }
    if (b[2] > a[2]) return surface.crosses(a,b);

    double const period = geometry.ProbLength(2);
    if (body.bounds.upper[2]-body.bounds.lower[2] < period) {
        // The cut between two nearest images can be anywhere in the slab.
        auto start = a, end = b;
        start[2] -= period;
        end[2] += period;
        return surface.crosses(a,end) || surface.crosses(start,b);
    }
    // A spanning extrusion may have its caps just outside the slab.
    // Split at the physical periodic plane so neither cap is sampled.
    Vec hi = {0.5*(a[0]+b[0]),0.5*(a[1]+b[1]),geometry.ProbHi(2)-body.pose.shift[2]};
    Vec lo = {hi[0],hi[1],geometry.ProbLo(2)-body.pose.shift[2]};
    return surface.crosses(a,hi) || surface.crosses(lo,b);
}

amrex::Long detail::AdvanceImpl::mark_thin(TilePlan& tile, amrex::Box const& valid,
                                           std::vector<Placement const*> const& active,
                                           amrex::Array4<int> const& cuts) const
{
    auto const tag = tile.host_tags.array();
    auto const& region = tile.host_tags.box();
    auto anchors = region;
    for (int d = 0; d < 3; ++d) anchors.growLo(d,1);
    amrex::Long added = 0;
    for (auto const* body : active) {
        if (!bodies[body->id].thin) continue;
        for (amrex::BoxIterator bit(anchors); bit.ok(); ++bit) {
            auto const p = bit();
            // A corner already in the solid forces all seven neighbors.
            // Only fluid-fluid crossings require new flux constraints.
            bool hit = false;
            for (int d = 0; d < 4; ++d) {
                if (d == 3 && hit) break;
                auto const q = p+(d < 3 ? IntVect::TheDimensionVector(d) : IntVect(1));
                if (!crosses_link(p,q,*body)) continue;
                hit = true;
                if (d < 3 && valid.contains(q) &&
                    tag(p) != solid_cell && tag(q) != solid_cell) {
                    cuts(q) |= (1 << d);
                }
            }
            if (!hit) continue;
            // PointCellThin supplements all eight corners of a dual cell.
            for (int n = 0; n < 8; ++n) {
                auto const q = p+IntVect(n&1,(n>>1)&1,(n>>2)&1);
                if (!region.contains(q) || tag(q) == unavailable_cell) continue;
                if (tag(q,1) >= 0 && tag(q,1) != body->id) {
                    throw std::invalid_argument("Shared IBM thin forcing layer");
                }
                if (tag(q) == regular_cell) {
                    tag(q) = forced_cell;
                    tag(q,1) = body->id;
                    if (valid.contains(q)) ++added;
                }
            }
        }
    }
    return added;
}

Interpolation detail::AdvanceImpl::image(IntVect const& cell, Placement const& body,
                                         amrex::Array4<int const> const& donors, int* triangle,
                                         Vector* wall_crossing) const
{
    const auto& pose = body.pose;
    const auto point = reference_point(cell,body);
    const auto wall = bodies[body.id].surface->nearest(point);
    if (triangle) *triangle = wall.face;
    const Vec offset{point[0] - wall.point[0],point[1] - wall.point[1],point[2] - wall.point[2]};
    auto const normal = pose.rotating ? pose.vector(wall.normal) : wall.normal;
    auto const arm = pose.rotating ? pose.vector(offset) : offset;
    if (wall_crossing) {
        for (int d = 0; d < 3; ++d) {
            if (wall.distance == 0) {
                // At coincidence the solid-neighbor tag establishes the side.
                (*wall_crossing)[d] = detail::coincident_wall_crossing;
            } else if (std::isfinite(wall.distance) && wall.distance > 0) {
                // At an edge or vertex the closest-point direction is independent
                // of which incident triangle supplied the nearest-point result.
                const double reach = spacing[d]*(std::abs(offset[d])/wall.distance);
                if (std::isfinite(reach) && reach >= wall.distance) {
                    // Encode side and 1+r so zero can mark an absent intersection.
                    (*wall_crossing)[d] = std::copysign(1+wall.distance/reach,-offset[d]);
                }
            }
        }
    }
    auto const stencil = [&] {
        if (!bodies[body.id].surface->planar_sheet()) {
            return make_image_stencil(cell,spacing,arm,normal,donors);
        }
        // Keep image donors in the open half-space of the forced cell.
        // At a panel edge the closest-point ray need not be normal.
        constexpr int width = 2*image_radius+1;
        std::array<int,width*width*width> scratch;
        auto const lo = cell-IntVect(image_radius);
        auto const hi = cell+IntVect(image_radius);
        amrex::Array4<int> same_side(scratch.data(),amrex::Dim3{lo[0],lo[1],lo[2]},
                                      amrex::Dim3{hi[0]+1,hi[1]+1,hi[2]+1},1);
        double const side = arm[0]*normal[0]+arm[1]*normal[1]+arm[2]*normal[2];
        auto const neighborhood = amrex::Box(lo,hi);
        for (amrex::BoxIterator bit(neighborhood); bit.ok(); ++bit) {
            auto const p = bit();
            double distance = side;
            for (int d = 0; d < 3; ++d) distance += (p[d]-cell[d])*spacing[d]*normal[d];
            same_side(p) = side*distance > 0 ? donors(p) : unavailable_cell;
        }
        return make_image_stencil(cell,spacing,arm,normal,same_side);
    }();
    bool const reverse = bodies[body.id].surface->planar_sheet() &&
                         arm[0]*normal[0]+arm[1]*normal[1]+arm[2]*normal[2] < 0;
    Vector const world_normal{reverse ? -normal[0] : normal[0],reverse ? -normal[1] : normal[1],
                              reverse ? -normal[2] : normal[2]};
    if (!pose.rotating) return {cell,stencil,0,0,body.id,world_normal,wall.distance};
    auto const hit = pose.world(wall.point);
    return {cell,stencil,
            Real(hit[pose.a]-pose.center[pose.a]),Real(hit[pose.b]-pose.center[pose.b]),body.id,world_normal,wall.distance};
}

std::unique_ptr<GeometryPlan> detail::AdvanceImpl::make_mapped_geometry() const
{
    auto const& body = *bodies.front().surface;
    auto next = std::make_unique<GeometryPlan>(
        mapped_tags(geometry,*metric,metric_epoch,body,image_radius));
    next->load_grid.emplace(*metric,metric_epoch);
    double const zmid = 0.5*bounds.front().lower[2]+0.5*bounds.front().upper[2];
    amrex::Long totals[3]{};
    for (amrex::MFIter mfi(next->tags); mfi.isValid(); ++mfi) {
        auto const tile = mapped_tile(geometry,*metric,body,zmid,next->tags,mfi);
        totals[0] += tile.solid;
        totals[1] += amrex::Long(tile.forced.size());
        std::vector<Interpolation> forced;
        forced.reserve(tile.forced.size());
        for (auto const& entry : tile.forced) {
            forced.push_back({entry.cell,entry.stencil,0,0,0,{}});
            totals[2] += entry.stencil.method != ImageMethod::triangle;
        }
        upload(forced,next->tiles[mfi.LocalIndex()].forced);
    }
    amrex::ParallelDescriptor::ReduceLongSum(totals,3);
    next->counts.solid = totals[0];
    next->counts.forced = totals[1];
    next->counts.fluid = geometry.Domain().numPts()-totals[0]-totals[1];
    next->counts.fallback_stencils = totals[2];
    return next;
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
    next->tags.setVal(regular_cell);
    if (bodies.empty()) {
        next->counts.fluid = geometry.Domain().numPts();
        return next;
    }
    if (std::any_of(bodies.begin(),bodies.end(),[](Body const& b) { return b.thin; })) {
        next->cuts = std::make_unique<amrex::iMultiFab>(next->tags.boxArray(),
                                                       next->tags.DistributionMap(),1,1);
        next->cuts->setVal(0);
    }
    if (options.mirror_remap) {
        next->distance.define(next->tags.boxArray(),next->tags.DistributionMap(),options.wall_extrapolation ? 4 : 1,1);
        next->distance.setVal(std::numeric_limits<Real>::max(),0,1,1);
    }
    recovery.resize(next->tiles.size());
    // Aggregate counts, failure flag, added forcing cells, then three
    // counts per body (solid cells, forced cells, thin faces).
    // Also reduce any change in the complete regular/forced/solid mask,
    // failed stencil, rejected static donors and coincidence with a thin sheet.
    bool const translate = options.regular_translation != RegularTranslation::Disabled;
    std::size_t const changed = 9+3*bodies.size(), missing = changed+1;
    std::size_t const rejected = missing+1;
    std::vector<amrex::Long> totals(rejected+2);
    std::vector<Placement const*> active;
    std::vector<SurfaceSite> sites;
    std::vector<DonorIndices> observer_indices;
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

        amrex::BaseFab<int> cuts;
        try {
            classify_tile(tile,valid,active);
            if (next->cuts) {
                cuts.resize(mfi.fabbox(),1,amrex::The_Pinned_Arena());
                auto const mask = cuts.array();
                for (amrex::BoxIterator bit(mfi.fabbox()); bit.ok(); ++bit) mask(bit()) = 0;
                totals[8] += mark_thin(tile,valid,active,mask);
                amrex::Gpu::htod_memcpy((*next->cuts)[mfi].dataPtr(),cuts.dataPtr(),
                                        std::size_t(cuts.size())*sizeof(int));
            }
        } catch (CenterOnSheet const&) {
            ++totals.back();
            continue;
        } catch (std::invalid_argument const&) {
            // This box may be the only rank that sees the conflict. All ranks
            // must finish the same reduction before proceeding to the solve.
            ++totals[7];
            continue;
        }
        const auto tags = tile.host_tags.const_array();
        const auto old_tags = had_tags ? old->const_array() : amrex::Array4<int const>{};
        amrex::FArrayBox host(mfi.fabbox(),options.wall_extrapolation ? 4 : 1,amrex::The_Pinned_Arena());
        if (options.wall_extrapolation) host.setVal<amrex::RunOn::Host>(Real(0),host.box(),1,3);
        const auto packed = host.array();
        for (amrex::BoxIterator bit(mfi.fabbox()); bit.ok(); ++bit) {
            packed(bit()) = valid.contains(bit()) ? static_cast<Real>(tags(bit())) : Real(0);
        }
        amrex::Gpu::htod_memcpy(next->tags[mfi].dataPtr(),host.dataPtr(),
                              std::size_t(host.box().numPts())*sizeof(Real));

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
            if (translate && plan && tags(p) != (had_tags ? old_tags(p) : regular_cell)) {
                ++totals[changed];
            }
            if (tags(p) == solid_cell) {
                ++totals[2];
                ++totals[9+3*tags(p,1)];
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
                ++totals[10+3*tags(p,1)];
                if (next->cuts) {
                    int const mask = cuts.const_array()(p);
                    for (int d = 0; d < 3; ++d) {
                        totals[11+3*tags(p,1)] += (mask >> d)&1;
                    }
                }
                if (translate || options.regular_refresh) {
                    // Store the first intercepted triangle with this pose.
                    // Stationary trials reuse this list after initialization
                    // or restart. Moving trials rebuild it when pose changes.
                    auto const x = reference_point(p,placements.front());
                    auto const hit = bodies.front().surface->nearest(x);
                    Vec const arm{x[0]-hit.point[0],x[1]-hit.point[1],x[2]-hit.point[2]};
                    auto s = regular_stencil(p,spacing,arm);
                    if (s.method != ImageMethod::triangle || !(s.sc > s.sb) || !std::isfinite(s.sc) ||
                        p[0] == geometry.Domain().smallEnd(0) || p[0] == geometry.Domain().bigEnd(0) ||
                        p[1] == geometry.Domain().smallEnd(1) || p[1] == geometry.Domain().bigEnd(1)) {
                        ++totals[missing];
                    } else {
                        // Static -fsi 0 rejects the whole triangle, even
                        // if the offending vertex has zero weight. -fsi 1
                        // retains all donors and reads a separate field.
                        if (options.regular_refresh && (tags(s.donors[0]) != regular_cell ||
                            tags(s.donors[1]) != regular_cell || tags(s.donors[2]) != regular_cell)) {
                            s.method = ImageMethod::wall_value;
                            ++totals[rejected];
                        }
                        forced.push_back({p,s,0,0,0,{},s.sb});
                    }
                    continue;
                }
                if (options.legacy_regular) continue; // fixed-body initialization owns its stencils
                int triangle = -1;
                Vector crossing{};
                forced.push_back(image(p,placements[tags(p,1)],tags,
                                       options.surface_statistics ? &triangle : nullptr,
                                       options.wall_extrapolation ? &crossing : nullptr));
                if (options.wall_extrapolation) {
                    for (int d = 0; d < 3; ++d) packed(p,1+d) = crossing[d];
                }
                if (options.surface_statistics) {
                    auto const& stencil = forced.back().stencil;
                    if (stencil.method != ImageMethod::wall_value) {
                        sites.push_back({triangle,stencil.sb,stencil.sc,stencil.weights});
                        observer_indices.push_back({local,stencil.donors,p});
                    }
                }
                totals[5] += forced.back().stencil.method != ImageMethod::triangle;
            } else {
                ++totals[0];
            }
        }
        if (options.wall_extrapolation) {
            amrex::Gpu::htod_memcpy(next->distance[mfi].dataPtr(1),host.dataPtr(1),
                                  3*std::size_t(host.box().numPts())*sizeof(Real));
        }
        upload(forced,tile.forced);
        if (options.mirror_remap && !forced.empty()) {
            auto const distances = next->distance.array(mfi);
            auto const* entries = tile.forced.data();
            const Real minimum = std::numeric_limits<Real>::epsilon()*
                                 std::min({spacing[0],spacing[1],spacing[2]});
            amrex::ParallelFor(amrex::Long(forced.size()),[=] AMREX_GPU_DEVICE(amrex::Long n) noexcept {
                distances(entries[n].cell) = amrex::max(minimum,entries[n].distance);
            });
        }

        if (!translate && !revealed.empty()) {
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
            upload(restore,recovery[local].revealed);
        }
        if (active.empty()) {
            tile.host_tags.clear();
        }
    }
    amrex::ParallelDescriptor::ReduceLongSum(totals.data(),int(totals.size()));
    if (totals[changed]) {
        throw std::invalid_argument("regular translation requires fixed cell tags");
    }
    if (totals[missing]) {
        throw std::invalid_argument("regular IBM requires resolved interior interpolation stencils");
    }
    next->counts.regular_rejected_stencils = totals[rejected];
    if (totals.back()) {
        throw std::invalid_argument("Open thin IBM surface coincides with a cell center");
    }
    if (totals[7]) {
        throw std::invalid_argument("IBM bodies overlap or have insufficient clearance for separate forcing layers");
    }
    for (std::size_t id = 0; id < bodies.size(); ++id) {
        next->counts.thin_faces += totals[11+3*id];
        if ((!totals[9+3*id] && !totals[11+3*id]) || !totals[10+3*id]) {
            if (bodies[id].thin) {
                throw std::invalid_argument("Unresolved thin IBM body " + bodies[id].id +
                                            " requires a solid center or a transverse grid-face crossing");
            }
            throw std::invalid_argument("IBM body " + bodies[id].id +
                                        " has no resolved solid or forcing layer at this grid spacing");
        }
    }
    next->tags.FillBoundary(geometry.periodicity(),false);
    if (options.mirror_remap) {
        // The crossing ratios are consumed at valid fluid centers only.
        next->distance.FillBoundary(0,1,IntVect(1),geometry.periodicity(),false);
    }
    if (next->owner) next->owner->FillBoundary(geometry.periodicity(),false);
    if (next->cuts) next->cuts->FillBoundary(geometry.periodicity(),false);
    // A positive mobility preserves connectivity on unchanged masks.
    bool const sweep_change = options.open_sweep && (!plan || totals[3] || totals[4]);
    if (next->counts.thin_faces || options.legacy_regular || sweep_change) {
        require_outlet(geometry,next->tags,next->cuts.get(),[&](int local) {
            auto const& tags = next->tiles[local].host_tags;
            return tags.isAllocated() ? tags.const_array() : amrex::Array4<int const>{};
        },options.legacy_regular);
    }
    if (options.surface_statistics) {
        SurfaceStatsOptions const stats{options.viscosity,options.wallfunction,options.roughness_size};
        next->observer = std::make_unique<SurfaceObserver>(bodies.front().surface->surface(),stats,
                                                          sites,observer_indices);
    }
    if (options.regular_wall != RegularWallModel::Disabled) {
        next->wall = std::make_unique<RegularWall>(geometry,next->tags,*bodies.front().surface);
    }
    next->counts.thin_forced = totals[8];
    next->counts.fluid = totals[0];
    next->counts.forced = totals[1];
    next->counts.solid = totals[2];
    next->counts.newly_revealed = totals[3];
    next->counts.newly_covered = totals[4];
    next->counts.fallback_stencils = totals[5];
    recovery_fallbacks = totals[6];
    return next;
}

void detail::AdvanceImpl::prepare_releasing_stencils(GeometryPlan const& geometry_plan,
                                                     Placement const& body, Real width,
                                                     std::vector<Recovery>& recovery) const
{
    // A crossing also changes the set of valid image donors. Continue
    // the old constraint at the NEW pose using common regular donors.
    // Fade it only where a former solid has freed the target or one
    // of its donors. Keep these stencils local to this trial.
    auto const& surface = *bodies.front().surface;
    for (amrex::MFIter mfi(geometry_plan.tags); mfi.isValid(); ++mfi) {
        int const local = mfi.LocalIndex();
        auto const& previous = plan->tiles[local].host_tags;
        auto const& current = geometry_plan.tiles[local].host_tags;
        if (!previous.isAllocated() || !current.isAllocated()) continue;
        auto const old = previous.const_array();
        auto const now = current.const_array();
        auto const donors = amrex::grow(mfi.validbox(),image_radius);
        amrex::BaseFab<Real> weights(donors,1,amrex::The_Cpu_Arena());
        auto const factor = weights.array();
        amrex::BaseFab<int> shared(donors,1,amrex::The_Cpu_Arena());
        auto const common = shared.array();
        bool affected = false;
        for (amrex::BoxIterator bit(donors); bit.ok(); ++bit) {
            auto const q = bit();
            common(q) = now(q) == regular_cell && old(q) == regular_cell ? regular_cell : unavailable_cell;
            factor(q) = 1;
            if (now(q) != regular_cell || old(q) == regular_cell) continue;
            auto const adjacent = amrex::grow(amrex::Box(q,q),1);
            for (amrex::BoxIterator src(adjacent); src.ok(); ++src) {
                auto const p = src();
                if (old(p) != solid_cell) continue;
                Real const gap = surface.nearest(reference_point(p,body)).distance;
                factor(q) = std::min(factor(q),sweep_factor(gap,width));
            }
            affected = affected || factor(q) < 1;
        }
        if (!affected) continue;
        std::vector<ReleasingStencil> releasing;
        for (amrex::BoxIterator bit(mfi.validbox()); bit.ok(); ++bit) {
            auto const p = bit();
            if (old(p) != forced_cell || now(p) == solid_cell) continue;
            Real beta = factor(p);
            if (now(p) == forced_cell) {
                auto const s = image(p,body,now).stencil;
                if (s.method != ImageMethod::wall_value) {
                    for (auto const& donor : s.donors) beta = std::min(beta,factor(donor));
                }
            }
            if (beta == 1) continue;
            auto const shadow = image(p,body,shared.const_array()).stencil;
            releasing.push_back({p,shadow,beta});
        }
        auto& target = recovery[local].releasing;
        target.resize(releasing.size());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,releasing.begin(),releasing.end(),target.begin());
    }
}

void detail::AdvanceImpl::prepare_velocity(GeometryPlan const& geometry_plan,
                                     std::vector<Recovery> const& recovery, WallTable const& walls,
                                     WallLaw law)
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
            // Recovery stencils were built from the new pose and the previous
            // owner; their samples exclude both old and newly covered solids.
            apply_interpolation(start,accepted.velocity,mfi,recovery[mfi.LocalIndex()].revealed,wall,law);
        }
    }
    if (sweep_active(geometry_plan) &&
        (geometry_plan.counts.newly_revealed || geometry_plan.counts.newly_covered)) {
        auto const& old = accepted_motions.front();
        auto const old_wall = wall_field(geometry,old.wall_velocity,old.rotor);
        transfer_sweep_momentum(geometry,plan->tags,geometry_plan.tags,accepted.velocity,
                                start,predicted,old_wall.base,walls.host.front().base);
    }
    fill_velocity_halos(geometry,start,inlet);
}

void detail::AdvanceImpl::predict_momentum(GeometryPlan const& geometry_plan, WallTable const& walls, Real dt)
{
    const Real inlet = options.inlet_velocity;
    const Real viscosity = options.viscosity;
    if (metric) {
        predict_mapped(*metric,geometry_plan.tags,accepted.flux,start,predicted,options,dt);
        return;
    }
    const auto lo = geometry.Domain().smallEnd();
    const auto hi = geometry.Domain().bigEnd();
    const int x_low = lo[0];
    const auto inv_dx = inv_spacing;
    const auto face_area = area;
    const bool limited_advection = options.limited_advection;
    bool const sweeping = sweep_active(geometry_plan);
    for (amrex::MFIter mfi(predicted); mfi.isValid(); ++mfi) {
        const auto wall = walls.view(mfi);
        const auto tags = geometry_plan.tags.const_array(mfi);
        const auto old_tags = plan->tags.const_array(mfi);
        const auto cuts = cut_view(geometry_plan.cuts.get(),mfi);
        const auto old_cuts = cut_view(plan->cuts.get(),mfi);
        const auto old_flux = face_views(accepted.flux,mfi);
        const auto beta = sweeping ? face_views(mobility,mfi) : FaceViews{};
        const auto u = start.const_array(mfi);
        const auto crossing = options.wall_extrapolation ? geometry_plan.distance.const_array(mfi)
                                                         : amrex::Array4<Real const>{};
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
                    bool const cut = cut_face(cuts,face,d);
                    Real neighbor = u(other,n);
                    Real momentum_flux;
                    if (cut || tags(other) == solid_cell) {
                        // A cut belongs to its forced right cell. Do not
                        // diffuse momentum from the opposite fluid side.
                        auto const& field = wall.solid(cut ? face : other);
                        Real const trace = field.at(face[0],face[1],face[2],n,d);
                        momentum_flux = field.at(face[0],face[1],face[2],d)*trace;
                        if (cut) neighbor = 2*trace-center;
                        else if (crossing) {
                            neighbor = extrapolated_wall_neighbor(tags,u,crossing,p,d,side,n,
                                                                  trace,neighbor,lo,hi);
                        }
                    } else if (d == 0 && side < 0 && i == x_low) {
                        momentum_flux = n == 0 ? inlet*inlet : Real(0);
                    } else if (limited_advection) {
                        const Real speed = old_flux[d](face)/face_area[d];
                        momentum_flux = limited_momentum_flux(u,face,d,n,speed,dt*inv_dx[d],lo,hi);
                    } else {
                        // Reuse the accepted normal flux on surviving fluid faces.
                        // A newly opened face has no accepted fluid advector.
                        const bool opened = old_tags(p) == solid_cell || old_tags(other) == solid_cell
                                         || cut_face(old_cuts,face,d);
                        const Real speed = opened ? Real(0.5)*(u(p,d) + u(other,d))
                                                  : old_flux[d](face)/face_area[d];
                        momentum_flux = sweeping
                            ? sweep_advection(speed,wall.first.base[d],beta[d](face),side,center,neighbor)
                            : speed * (speed*side >= 0 ? center : neighbor);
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

void detail::AdvanceImpl::provisional_flux(GeometryPlan const& geometry_plan, WallTable const& walls,
                                           Real dt, MultiFab const& flux_start, bool record_momentum)
{
    const auto lo = geometry.Domain().smallEnd();
    const auto hi = geometry.Domain().bigEnd();
    const Real inlet = options.inlet_velocity;
    if (metric) {
        provisional_mapped(*metric,geometry_plan.tags,plan ? &accepted.flux : nullptr,flux_start,
                           candidate.velocity,candidate.flux,options,dt);
        for (auto& q : candidate.flux) q.OverrideSync(geometry.periodicity());
        return;
    }
    const bool advance_existing = bool(plan);
    const bool remap = options.mirror_remap;
    bool const sweeping = sweep_active(geometry_plan);
    const auto previous_wall = remap && advance_existing
        ? wall_field(geometry,accepted_motions.front().wall_velocity,accepted_motions.front().rotor)
        : detail::WallField{};
    const Real band = std::min({spacing[0],spacing[1],spacing[2]});
    // A geometry-only weight makes the initial velocity independent of dt.
    const Real diffusion_sq = advance_existing ? options.viscosity*dt : band*band;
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
            auto const cuts = cut_view(geometry_plan.cuts.get(),mfi);
            auto const old_cuts = plan ? cut_view(plan->cuts.get(),mfi) : cuts;
            const auto u = candidate.velocity.const_array(mfi);
            const auto before = flux_start.const_array(mfi);
            const auto old_flux = accepted.flux[d].const_array(mfi);
            const auto flux = candidate.flux[d].array(mfi);
            const auto predicted_u = predicted.const_array(mfi);
            const auto distance = remap ? geometry_plan.distance.const_array(mfi)
                                        : amrex::Array4<Real const>{};
            const auto old_distance = remap && advance_existing ? plan->distance.const_array(mfi) : distance;
            const auto factor = remap ? mobility[d].array(mfi) : amrex::Array4<Real>{};
            // Pass the optional output explicitly. CUDA 11.8 cannot first
            // capture an extended-lambda variable inside an if constexpr.
            auto const flux_at = [=] AMREX_GPU_DEVICE(int i, int j, int k, auto record,
                                                      amrex::Array4<Real> const& budget) noexcept {
                constexpr bool recording = decltype(record)::value;
                const IntVect right(i,j,k);
                auto left = right;
                --left[d];
                Real integrated;
                Real inverse = 1;
                Real carried = 0, contracted = 0;
                bool weighted_face = false;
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
                } else if (tags(left) == solid_cell || tags(right) == solid_cell
                           || cut_face(cuts,right,d)) {
                    auto const& side = tags(left) == solid_cell ? left : right;
                    integrated = face_area*wall.solid(side).at(i,j,k,d);
                } else if (remap) {
                    const Real velocity = Real(0.5)*(predicted_u(left,d)+predicted_u(right,d));
                    const Real gap = amrex::min(distance(left),distance(right));
                    Real removed = 0;
                    if (advance_existing && gap < band &&
                        old_tags(left) != solid_cell && old_tags(right) != solid_cell) {
                        // The smooth gap weight is a model, not a cut-face area.
                        // Only the old relative flux is contracted. Newly
                        // opened faces carry their previous rigid normal speed.
                        const Real old_gap = amrex::min(old_distance(left),old_distance(right));
                        const Real t0 = old_gap < band ? old_gap/band : Real(1);
                        const Real t1 = gap/band;
                        const Real a0 = t0*t0*(Real(3)-Real(2)*t0);
                        const Real a1 = t1*t1*(Real(3)-Real(2)*t1);
                        if (a1 < a0) {
                            const Real relative = old_flux(right)-face_area*previous_wall.at(i,j,k,d);
                            removed = (Real(1)-a1/a0)*relative;
                        }
                    }
                    integrated = advance_existing
                        ? old_flux(right)-removed
                          +face_area*(velocity-Real(0.5)*(before(left,d)+before(right,d)))
                        : face_area*velocity;
                    if constexpr (recording) {
                        carried = old_flux(right)
                                + face_area*(velocity-Real(0.5)*(before(left,d)+before(right,d)));
                        contracted = integrated;
                        weighted_face = true;
                    }
                    if (gap < band) {
                        // Both halves of the face dual volume contribute an
                        // implicit rate nu*max(1/d-1/band,0)^2. Multiply the
                        // diagonal and RHS by gap^2 before forming the ratio.
                        const Real a = distance(left) < band
                            ? (gap/distance(left))*(Real(1)-distance(left)/band) : 0;
                        const Real b = distance(right) < band
                            ? (gap/distance(right))*(Real(1)-distance(right)/band) : 0;
                        const Real weight = a*a+b*b;
                        const Real gap_sq = gap*gap;
                        // Keep a positive pressure coupling at nearly coincident centers.
                        inverse = amrex::max(Real(1.e-14),gap_sq/(gap_sq+Real(0.5)*diffusion_sq*weight));
                        Real trace = (a*a*u(left,d)+b*b*u(right,d))/weight;
                        if (sweeping) {
                            // Fade only the wall-relative part of the image
                            // trace. The implicit inverse already weights
                            // the predictor and the pressure gradient.
                            trace = sweep_rate(trace,wall.first.base[d],factor(right));
                        }
                        integrated = inverse*integrated+(Real(1)-inverse)*face_area*trace;
                    }
                } else if (advance_existing && !cut_face(old_cuts,right,d)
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
                // The advector is complete. Each valid face now replaces
                // only its own beta with the inverse used by projection.
                if (remap) factor(right) = inverse;
                if constexpr (recording) {
                    budget(right,carried_flux) = weighted_face ? carried : integrated;
                    budget(right,contracted_flux) = weighted_face ? contracted : integrated;
                }
            };
            if (record_momentum) {
                auto const budget = budget_flux[d].array(mfi);
                amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    flux_at(i,j,k,std::true_type{},budget);
                });
            } else {
                amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    flux_at(i,j,k,std::false_type{},amrex::Array4<Real>{});
                });
            }
        }
        candidate.flux[d].OverrideSync(geometry.periodicity());
        if (record_momentum) budget_flux[d].OverrideSync(geometry.periodicity());
    }
}

void detail::AdvanceImpl::reconstruct(GeometryPlan const& geometry_plan, WallTable const& walls)
{
    if (metric) {
        reconstruct_mapped(*metric,geometry_plan.tags,candidate.flux,candidate.velocity);
        return;
    }
    const auto face_area = area;
    for (amrex::MFIter mfi(candidate.velocity); mfi.isValid(); ++mfi) {
        const auto velocity = candidate.velocity.array(mfi);
        const auto wall = walls.view(mfi);
        const auto tags = geometry_plan.tags.const_array(mfi);
        const auto flux = face_views(candidate.flux,mfi);
        amrex::ParallelFor(mfi.validbox(),3,[=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
            const IntVect p(i,j,k);
            velocity(p,n) = tags(p) == solid_cell ? wall.solid(p).at(i,j,k,n)
                : cartesian_cell_velocity(flux[n],p,n,face_area[n]);
        });
    }
}

double detail::AdvanceImpl::validate_motion(std::size_t id, BodyMotion const& motion) const
{
    auto const& displacement = motion.displacement;
    auto const& wall = motion.wall_velocity;
    auto const& rotor = motion.rotor;
    if (options.rotor_reaction && (!rotor.enabled || rotor.axis != 0 ||
                                   displacement != Vec{} || wall != Vec{})) {
        throw std::invalid_argument("IBM rotor reaction requires pure rotation about a fixed x-axis");
    }
    if (options.rotor_shear_stages && !rotor.enabled) {
        throw std::invalid_argument("IBM rotor shear stages require an enabled rotor");
    }
    if (options.wall_extrapolation && rotor.enabled) {
        throw std::invalid_argument("IBM wall_extrapolation requires a nonrotating body");
    }
    if (options.interface_reaction && rotor.enabled) {
        throw std::invalid_argument("IBM interface_reaction requires a nonrotating body");
    }
    if (options.open_sweep && rotor.enabled) {
        throw std::invalid_argument("IBM open_sweep requires a nonrotating body");
    }
    if (options.surface_statistics && (displacement != Vec{} || wall != Vec{} || rotor.enabled)) {
        throw std::invalid_argument("Surface statistics require a stationary body at its reference pose");
    }
    if (options.regular_translation != RegularTranslation::Disabled && rotor.enabled) {
        throw std::invalid_argument("regular translation requires a nonrotating body");
    }
    if (options.legacy_regular && options.regular_translation == RegularTranslation::Disabled &&
        (displacement != Vec{} || wall != Vec{} || rotor.enabled)) {
        throw std::invalid_argument("legacy_regular requires a stationary body at its reference pose");
    }
    if (metric && (displacement != Vec{} || wall != Vec{} || rotor.enabled)) {
        throw std::invalid_argument("Mapped IBM advance requires a stationary body and wall");
    }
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
        trial.updated = metric ? make_mapped_geometry()
                               : make_geometry(motions,trial.radii,recovery,recovery_fallbacks);
    }
    return trial;
}

// VWiS writes Ucat while reading the separate local lUcat. Use the
// uniform seed at startup. A subsequent refresh sees only the accepted
// samples, even across box boundaries and on repeated attempts.
void detail::AdvanceImpl::refresh_regular_wall(GeometryPlan const& geometry_plan,
                                              WallTable const& walls, bool initialize)
{
    auto& state = candidate;
    auto const& tags = geometry_plan.tags;
    if (initialize) start.FillBoundary(0,3,IntVect(1),geometry.periodicity());
    auto const& source = initialize ? start : accepted.velocity;
    for (amrex::MFIter mfi(state.velocity); mfi.isValid(); ++mfi) {
        auto const wall = walls.view(mfi);
        if (!initialize && !options.regular_refresh) {
            auto const mask = tags.const_array(mfi);
            auto const u = state.velocity.array(mfi);
            amrex::ParallelFor(mfi.validbox(),3,[=] AMREX_GPU_DEVICE(int i,int j,int k,int n) noexcept {
                if (mask(i,j,k) == solid_cell) u(i,j,k,n) = wall.first.base[n];
            });
        }
        apply_interpolation(state.velocity,source,mfi,geometry_plan.tiles[mfi.LocalIndex()].forced,wall,{});
    }
    refresh_regular_faces(geometry,tags,state.flux,state.velocity);
    if (initialize) recover_regular(geometry,tags,state.flux,state.velocity,!options.regular_refresh);
}

// The pressure time level follows Integrator::FormFunction and UpdatePressure.
void detail::AdvanceImpl::step_regular(GeometryPlan const& geometry_plan, WallTable const& walls,
                                       bool initialize, Real dt, AdvanceReport& report)
{
    auto const& tags = geometry_plan.tags;
    auto& state = candidate;
    bool const translate = options.regular_translation != RegularTranslation::Disabled;
    state.pressure.setVal(0);
    if (initialize) {
        // The original IBM interpolation sees uniform velocity even in the
        // solid. Contra2Cart clears the interior only in stationary mode.
        state.velocity.setVal(0);
        state.velocity.setVal(options.inlet_velocity,0,1,options.legacy_cn ? 0 : state.velocity.nGrow());
        // Preserve the padded restart before the first Cartesian sweep.
        if (options.legacy_cn) MultiFab::Copy(start,state.velocity,0,0,3,1);
        for (int d = 0; d < 3; ++d) {
            state.flux[d].setVal(d == 0 ? area[d]*options.inlet_velocity : 0);
        }
        if (translate || options.regular_refresh) {
            refresh_regular_wall(geometry_plan,walls,true);
        } else {
            auto const initial = initialize_regular(geometry,tags,state.flux,state.velocity,
                                                    *bodies.front().surface,options.legacy_imm == 3,
                                                    bool(geometry_plan.wall));
            if (geometry_plan.wall) state.friction.setVal(0);
            report.regular_rejected_stencils = initial.rejected;
        }
    } else if (options.legacy_cn) {
        for (int d = 0; d < 3; ++d) MultiFab::Copy(state.flux[d],accepted.flux[d],0,0,1,0);
        MultiFab::Copy(state.velocity,accepted.velocity,0,0,3,0);
        if (options.regular_refresh || options.regular_translation == RegularTranslation::MovingWall) {
            refresh_regular_wall(geometry_plan,walls,false);
        }
        // NativeReplay follows FSI::CalculatePosition, which repeats the
        // search but never calls IBMInterpolationAdvanced after startup.
        if (geometry_plan.wall) {
            geometry_plan.wall->calculate(tags,accepted.velocity,accepted.pressure,accepted.friction,
                                          options.viscosity,options.regular_wall == RegularWallModel::Power,
                                          state.friction);
        }
        predict_regular_cn(geometry,tags,accepted.flux,accepted.velocity,accepted.pressure,
                           accepted.cn_seed,options,dt,start,predicted,state.flux,state.velocity,report,
                           geometry_plan.wall.get());
    } else {
        MultiFab::Copy(start,accepted.velocity,0,0,3,1);
        predict_momentum(geometry_plan,walls,dt);
        predicted.FillBoundary(geometry.periodicity(),false);
        MultiFab::Copy(state.velocity,accepted.velocity,0,0,3,0);
        // Carry the previous forced-layer flux, including forced-to-solid
        // faces. Only regular pairs and the open outlet receive a predictor.
        auto const lo = geometry.Domain().smallEnd();
        auto const hi = geometry.Domain().bigEnd();
        for (int d = 0; d < 3; ++d) {
            Real const face_area = area[d];
            Real const coefficient = dt*face_area*inv_spacing[d];
            for (amrex::MFIter mfi(state.flux[d]); mfi.isValid(); ++mfi) {
                auto const mask = tags.const_array(mfi);
                auto const p = accepted.pressure.const_array(mfi);
                auto const old = accepted.flux[d].const_array(mfi);
                auto const before = start.const_array(mfi);
                auto const u = predicted.const_array(mfi);
                auto const q = state.flux[d].array(mfi);
                amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    IntVect const right(i,j,k);
                    auto left = right;
                    --left[d];
                    Real value = old(right);
                    if (d == 0 && left[0] == hi[0]) {
                        value += face_area*(u(left,d)-before(left,d));
                    } else if ((d == 2 || (right[d] > lo[d] && left[d] < hi[d])) &&
                               mask(left) == regular_cell && mask(right) == regular_cell) {
                        value += Real(0.5)*face_area*((u(left,d)-before(left,d))+
                                                       (u(right,d)-before(right,d))) -
                                 coefficient*(p(right)-p(left));
                    }
                    q(right) = value;
                });
            }
        }
    }

    auto const repair = options.legacy_imm == 3 ? RegularRepair::zero_interface :
                        options.legacy_imm == 2 ? RegularRepair::legacy_outlet :
                                                  RegularRepair::interface_flux;
    RegularReport budget;
    report.regular_projected = !initialize || options.projected_regular_start;
    if (report.regular_projected) {
        budget = project_regular(geometry,tags,state.flux,state.pressure,dt,
                                 options.projection_tolerance,options.projection_max_iterations,repair);
        if (!initialize) MultiFab::Add(state.pressure,accepted.pressure,0,0,1,0);
        recover_regular(geometry,tags,state.flux,state.velocity,translate);
    } else {
        budget = regular_seed_report(geometry,tags,state.flux,state.pressure,dt,repair);
    }
    report.projection = budget.projection;
    for (auto const& f : budget.faces) {
        report.regular_raw_flux += f.raw_flux;
        report.regular_corrected_flux += f.corrected_flux;
    }
    report.regular_selected_area = budget.selected_area;
    report.regular_outlet_change = budget.outlet_change;
    report.regular_net = budget.net_before_solve;
    if (state.pressure.contains_nan() || state.pressure.contains_inf()) {
        throw std::runtime_error("Nonfinite pressure after regular projection");
    }
}

AdvanceReport detail::AdvanceImpl::step(bool initialize, double dt, Motions motions, MultiFab const* acceleration)
{
    pending.reset();
    if (metric) require_mapped_epoch(*metric,metric_epoch);
    if (initialize == bool(plan)) {
        throw std::logic_error(initialize ? "IBM flow is already initialized"
                                          : "Initialize IBM flow before advancing");
    }
    if (!std::isfinite(dt) || dt <= 0) {
        throw std::invalid_argument("IBM timestep must be finite and positive");
    }
    std::vector<Recovery> recovery;
    amrex::Long recovery_fallbacks = 0;
    if (initialize && options.regular_translation != RegularTranslation::Disabled &&
        motions.size() == 1 && (motions.front().displacement != Vec{} || motions.front().wall_velocity != Vec{})) {
        throw std::invalid_argument("regular translation requires zero initial displacement and velocity");
    }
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
    const bool record_rotor = options.rotor_reaction && !initialize;
    auto& shear = report.rotor_shear;
    shear.recorded = options.rotor_shear_stages;
    std::vector<PlacedLoadSurface> shear_surfaces;
    if (shear.recorded) {
        shear_surfaces.push_back(load_surface(0,motions.front(),trial.radii.front()));
        // The first three samples only report viscous torque. The same zero
        // pressure field also seeds the standard projection below.
        candidate.pressure.setVal(0);
    }
    auto const shaft_shear = [&](MultiFab const& velocity) {
        auto const& motion = motions.front();
        auto const load = integrate_loads(geometry,shear_surfaces,0,motion.wall_velocity,motion.rotor.center,
            geometry_plan.tags,velocity,candidate.pressure,options.viscosity,
            options.rotor_shear_scheme,options.load_offset);
        return load.viscous_moment[motion.rotor.axis];
    };
    if (options.legacy_regular) {
        step_regular(geometry_plan,walls,initialize,dt,report);
    } else {
        // Report all invalid image/roughness pairs together, once per trial.
        std::optional<amrex::Gpu::DeviceScalar<int>> invalid;
        if (!initialize && options.wallfunction) invalid.emplace(0);
        WallLaw const law{options.viscosity,options.roughness_size,invalid ? invalid->dataPtr() : nullptr};
        bool const sweeping = sweep_active(geometry_plan);
        if (sweeping) {
            auto const& a = accepted_motions.front().displacement;
            auto const& b = motions.front().displacement;
            double const travel = std::hypot(b[0]-a[0],b[1]-a[1],b[2]-a[2]);
            double const width = std::max(travel,std::sqrt(options.viscosity*dt));
            prepare_sweep_weights(geometry,geometry_plan.tags,geometry_plan.distance,width,mobility);
            if (report.newly_revealed) {
                Placement const body{0,bounds.front(),Pose(b,motions.front().rotor),0};
                prepare_releasing_stencils(geometry_plan,body,width,recovery);
            }
        }
        prepare_velocity(geometry_plan,recovery,walls,law);
        if (initialize) {
            MultiFab::Copy(predicted,start,0,0,3,0);
        } else {
            predict_momentum(geometry_plan,walls,dt);
            if (acceleration) MultiFab::Saxpy(predicted,dt,*acceleration,0,0,3,0);
        }
        // In an all-fluid level the predictor only supplies valid cells
        // to candidate.velocity, whose halos are filled before face carry.
        if (!bodies.empty()) predicted.FillBoundary(geometry.periodicity(),false);
        // Triangle load stencils stay inside XY and use periodic halos in Z.
        if (shear.recorded) shear.predicted = shaft_shear(predicted);
        if (geometry_plan.observer) geometry_plan.observer->capture(predicted);
        MultiFab::Copy(candidate.velocity,predicted,0,0,3,0);
        if (!bodies.empty()) {
            for (amrex::MFIter mfi(candidate.velocity); mfi.isValid(); ++mfi) {
                apply_interpolation(candidate.velocity,predicted,mfi,geometry_plan.tiles[mfi.LocalIndex()].forced,
                                    walls.view(mfi),law);
                if (sweeping && report.newly_revealed) {
                    release_stencils(candidate.velocity,predicted,mfi,recovery[mfi.LocalIndex()],
                                     walls.host.front().base);
                }
            }
        }
        fill_velocity_halos(geometry,candidate.velocity,inlet);
        if (shear.recorded) shear.mirrored = shaft_shear(candidate.velocity);
        MultiFab const* flux_start = &start;
        if (!initialize && !bodies.empty() && (options.stationary_increment || options.persistent_increment)) {
            // Transfer the explicit mirror increment separately from trace relaxation.
            // This avoids reapplying a finite interpolation defect on surviving
            // faces. A changing mask can still introduce a finite wall flux jump.
            auto& mirrored = record_rotor ? mirrored_start : start;
            auto const& donors = record_rotor ? start : predicted;
            if (record_rotor) {
                // Preserve both raw endpoints for the angular impulse. Start
                // already has the internal and periodic halos used by image donors.
                MultiFab::Copy(mirrored,start,0,0,3,0);
            } else {
                // The predictor has been consumed. Reuse it for frozen start donors.
                MultiFab::Copy(predicted,start,0,0,3,0);
                predicted.FillBoundary(geometry.periodicity(),false);
            }
            for (amrex::MFIter mfi(mirrored); mfi.isValid(); ++mfi) {
                apply_interpolation(mirrored,donors,mfi,geometry_plan.tiles[mfi.LocalIndex()].forced,
                                    walls.view(mfi),law);
            }
            fill_velocity_halos(geometry,mirrored,inlet);
            flux_start = &mirrored;
        }
        if (invalid) {
            int any_invalid = invalid->dataValue();
            amrex::ParallelDescriptor::ReduceIntMax(any_invalid);
            if (any_invalid) {
                throw std::runtime_error("Invalid IBM wall profile or roughness_size outside the logarithmic range");
            }
        }
        auto& budget = report.momentum_budget;
        budget.recorded = options.momentum_budget && !initialize;
        provisional_flux(geometry_plan,walls,dt,*flux_start,budget.recorded);
        if (budget.recorded) {
            record_preprojection_momentum(geometry_plan.tags,start,predicted,budget_flux,
                                          candidate.flux,area,spacing,budget);
        }

        if (shear.recorded) {
            reconstruct(geometry_plan,walls);
            candidate.velocity.FillBoundary(geometry.periodicity(),false);
            shear.provisional = shaft_shear(candidate.velocity);
        } else {
            candidate.pressure.setVal(0);
        }
        TensorPressure* direct = nullptr;
#ifdef AVWIS_USE_TENSOR_PRESSURE
        direct = tensor.get();
#endif
        report.projection = project_bodies(geometry,geometry_plan.tags,candidate.flux,candidate.pressure,
                                           walls,dt,options.projection_tolerance,
                                           options.projection_max_iterations,geometry_plan.cuts.get(),
                                           options.mirror_remap ? &mobility : nullptr,metric,direct);
        reconstruct(geometry_plan,walls);
        if (budget.recorded) {
            budget.projected = projected_momentum(geometry_plan.tags,candidate.velocity,spacing);
        }
    }
    fill_velocity_halos(geometry,candidate.velocity,inlet);
    if (options.legacy_cn) {
        candidate.cn_seed = initialize;
        regular_cn_halos(geometry,candidate.velocity,initialize ? start : accepted.velocity,
                         inlet,initialize,false,options.regular_symmetry);
    }
    fill_pressure_halos(geometry,candidate.pressure,options.legacy_regular);
    if (shear.recorded) shear.projected = shaft_shear(candidate.velocity);
    fill_flux_halos(geometry,candidate.flux,inlet,area,metric);
    if (candidate.velocity.contains_nan() || candidate.velocity.contains_inf()) {
        throw std::runtime_error("IBM momentum update produced a nonfinite velocity");
    }

    if (record_rotor) {
        auto const& old = accepted_motions.front();
        report.rotor_reaction = record_rotor_reaction(
            geometry, {plan->tags, accepted.flux, wall_field(geometry,old.wall_velocity,old.rotor)},
            {geometry_plan.tags, candidate.flux, walls.host.front()}, start, predicted,
            candidate.pressure, motions.front().rotor.center, area, inv_spacing,
            options.viscosity, dt);
    }

    if (options.interface_reaction && !initialize) {
        report.reaction = record_interface_reaction(
            geometry, {plan->tags, accepted.flux, accepted_motions.front().wall_velocity},
            {geometry_plan.tags, candidate.flux, motions.front().wall_velocity},
            start, predicted, candidate.pressure, geometry_plan.distance, mobility,
            area, spacing, inv_spacing, options.viscosity, dt, options.wall_extrapolation);
    }

    pending.emplace(std::move(trial));
    return report;
}

Advance::Advance(amrex::Geometry const& geometry, amrex::BoxArray const& cells,
                 amrex::DistributionMapping const& mapping, AdvanceOptions const& options)
    : impl_(std::make_unique<detail::AdvanceImpl>(geometry,cells,mapping,std::vector<Body>{},options,true))
{}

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

Advance::Advance(amrex::Geometry const& geometry, MetricData const& metric,
                 std::uint64_t expected_epoch, SurfaceSearch const& surface,
                 AdvanceOptions const& options)
    : Advance(geometry,metric.cell_volume_cc().boxArray(),metric.cell_volume_cc().DistributionMap(),
              surface,options)
{
    detail::require_mapped_epoch(metric,expected_epoch);
    if (options.load_offset != default_load_offset) {
        throw std::invalid_argument("Non-default IBM load_offset requires a uniform Cartesian grid");
    }
    if (options.rotor_reaction) {
        throw std::invalid_argument("IBM rotor reaction requires a uniform Cartesian grid");
    }
    if (options.rotor_shear_stages) {
        throw std::invalid_argument("IBM rotor shear stages require a uniform Cartesian grid");
    }
    if (options.inlet_velocity == 0) {
        throw std::invalid_argument("Mapped IBM advance requires positive inflow");
    }
    if (options.surface_statistics) {
        throw std::invalid_argument("Surface statistics require a uniform Cartesian grid");
    }
    if (options.legacy_regular || options.projected_regular_start) {
        throw std::invalid_argument("Mapped IBM advance cannot use legacy_regular");
    }
    if (options.wallfunction || options.mirror_remap) {
        throw std::invalid_argument("Mapped IBM advance does not support wall profiles or mirror remap");
    }
    impl_->metric = &metric;
    impl_->metric_epoch = expected_epoch;
}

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

AdvanceReport Advance::advance_forced(double dt, MultiFab const& acceleration)
{
    auto const report = trial_forced(dt,acceleration);
    accept_trial();
    return report;
}

AdvanceReport Advance::trial_forced(double dt, MultiFab const& acceleration)
{
    reject_trial();
    if (!impl_->bodies.empty()) throw std::logic_error("Cell acceleration requires an all-fluid IBM level");
    impl_->require_initialized();
    auto const& velocity = impl_->accepted.velocity;
    if (!acceleration.isDefined() || acceleration.nComp() != 3 ||
        acceleration.boxArray() != velocity.boxArray() ||
        acceleration.DistributionMap() != velocity.DistributionMap()) {
        throw std::invalid_argument("IBM acceleration requires three components on the velocity cell layout");
    }
    if (!acceleration.is_finite(0,3,0)) {
        throw std::invalid_argument("IBM acceleration must be finite in all valid cells");
    }
    return impl_->step(false,dt,{},&acceleration);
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

bool Advance::interface_reaction_enabled() const noexcept
{
    return impl_->options.interface_reaction;
}

bool Advance::has_trial() const noexcept
{
    return impl_->pending.has_value();
}

void detail::AdvanceImpl::require_trial() const
{
    if (!pending) throw std::logic_error("IBM flow has no successful trial");
    if (metric) require_mapped_epoch(*metric,metric_epoch);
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
    if (impl_->options.surface_statistics) {
        auto& geometry = next.updated ? *next.updated : *impl_->plan;
        try {
            geometry.observer->accept(impl_->candidate.velocity,impl_->candidate.pressure,!impl_->plan);
        } catch (...) {
            impl_->pending.reset();
            throw;
        }
    }
    commit_trial();
}

void Advance::commit_trial()
{
    auto& next = *impl_->pending;
    std::swap(impl_->accepted,impl_->candidate);
    if (next.updated) impl_->plan = std::move(next.updated);
    impl_->accepted_motions = std::move(next.motions);
    impl_->accepted_radii = std::move(next.radii);
    impl_->pending.reset();
}

SurfaceFrame const& Advance::surface_frame() const
{
    impl_->require_initialized();
    if (!impl_->plan->observer) throw std::logic_error("IBM surface statistics are disabled");
    return impl_->plan->observer->statistics.accepted_frame();
}

bool Advance::surface_written(amrex::Long step, double time) const
{
    impl_->require_initialized();
    return impl_->plan->observer && impl_->plan->observer->written(step,time);
}

void Advance::write_surface(std::string const& path, amrex::Long step, double time, SurfaceFormat format)
{
    impl_->require_initialized();
    if (!impl_->plan->observer) throw std::logic_error("IBM surface statistics are disabled");
    if (has_trial()) throw std::logic_error("Accept or reject the IBM trial before surface output");
    auto& stats = impl_->plan->observer->statistics;
    if (step != stats.history_steps()) throw std::invalid_argument("IBM surface output step mismatch");
    stats.write_accepted(path,step,time,format);
}

void Advance::checkpoint(std::string const& path, std::string const& signature,
                         std::string const& extra) const
{
    impl_->require_initialized();
    if (impl_->metric) throw std::logic_error("Mapped IBM checkpoints are unsupported");
    if (has_trial()) throw std::logic_error("Accept or reject the IBM trial before checkpointing");
    auto const& state = impl_->accepted;
    auto const& observer = impl_->plan->observer;
    auto const surface = observer ? observer->checkpoint() : std::string{};
    detail::write_checkpoint(path,signature,{impl_->accepted_motions,extra,state.cn_seed},
                             impl_->geometry,impl_->bodies,impl_->options,
                             state.velocity,state.pressure,state.flux,
                             state.friction.isDefined() ? &state.friction : nullptr,
                             observer ? &surface : nullptr);
}

std::string Advance::restart(std::string const& path, std::string const& signature)
{
    if (impl_->metric) throw std::logic_error("Mapped IBM checkpoints are unsupported");
    if (impl_->plan) throw std::logic_error("IBM restart requires an uninitialized flow");

    // Read into scratch space. The pose determines the mask and all stencils
    // on the new layout, including the history used for newly exposed cells.
    auto& state = impl_->candidate;
    auto const& grid = impl_->geometry;
    if (impl_->options.legacy_cn) state.velocity.setVal(0);
    std::string surface;
    auto metadata = detail::read_checkpoint(path,signature,grid,impl_->bodies,
                                            impl_->options,state.velocity,state.pressure,state.flux,
                                            state.friction.isDefined() ? &state.friction : nullptr,
                                            impl_->options.surface_statistics ? &surface : nullptr);
    std::vector<Recovery> recovery;
    amrex::Long fallbacks = 0;
    auto trial = impl_->prepare_trial(metadata.motions,recovery,fallbacks);
    if (impl_->options.surface_statistics) trial.updated->observer->restore(surface);
    if (state.friction.isDefined()) {
        detail::validate_wall_history(trial.updated->tags,state.friction,metadata.cn_seed);
    }
    if (impl_->options.regular_translation != RegularTranslation::Disabled) {
        auto const& motion = metadata.motions.front();
        if (metadata.cn_seed && (motion.displacement != Vec{} || motion.wall_velocity != Vec{})) {
            throw std::invalid_argument("regular translation requires zero initial displacement and velocity");
        }
        if (motion.displacement != Vec{}) {
            // A restart can change the box layout. Rebuild the reference
            // mask on this layout before accepting a nonzero saved pose.
            auto zero = impl_->prepare_trial(Motions(1),recovery,fallbacks);
            MultiFab::Subtract(zero.updated->tags,trial.updated->tags,0,0,1,0);
            if (zero.updated->tags.norm0(0) != 0) {
                throw std::invalid_argument("regular translation requires fixed cell tags");
            }
        }
    }
    Real const inlet = impl_->options.inlet_velocity;
    state.cn_seed = metadata.cn_seed;
    if (state.cn_seed) MultiFab::Copy(impl_->start,state.velocity,0,0,3,1);
    fill_velocity_halos(grid,state.velocity,inlet,impl_->options.legacy_cn);
    if (impl_->options.legacy_cn) {
        detail::regular_cn_halos(grid,state.velocity,state.cn_seed ? impl_->start : state.velocity,
                                 inlet,state.cn_seed,true,impl_->options.regular_symmetry);
    }
    fill_pressure_halos(grid,state.pressure,impl_->options.legacy_regular);
    fill_flux_halos(grid,state.flux,inlet,impl_->area);
    impl_->pending.emplace(std::move(trial));
    // This accepted step already contributed to the saved donor moments.
    commit_trial();
    return std::move(metadata.extra);
}

void detail::AdvanceImpl::require_initialized() const
{
    if (metric) require_mapped_epoch(*metric,metric_epoch);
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

detail::PlacedLoadSurface detail::AdvanceImpl::load_surface(std::size_t id, BodyMotion const& motion,
                                                           double radius) const
{
    auto const& rotor = motion.rotor;
    auto const& box = bounds[id];
    Vec lower, upper;
    for (int d = 0; d < 3; ++d) {
        if (rotor.enabled && rotor.axis != d) {
            // The validated swept disk encloses both the accepted and trial poses.
            lower[d] = rotor.center[d]-radius;
            upper[d] = rotor.center[d]+radius;
        } else {
            lower[d] = box.lower[d]+motion.displacement[d];
            upper[d] = box.upper[d]+motion.displacement[d];
        }
    }
    bool const spans_period = (!rotor.enabled || rotor.axis == 2) &&
                              box.upper[2]-box.lower[2] >= geometry.ProbLength(2);
    return {*bodies[id].surface,lower,upper,motion.displacement,rotor,spans_period};
}

std::vector<Loads> detail::AdvanceImpl::loads(Motions const& motions, GeometryPlan const& geometry_plan,
                                              State const& state, std::vector<Vec> const& reference_centers,
                                              ShearScheme scheme, LoadScheme method) const
{
    if (options.load_offset != default_load_offset && method != LoadScheme::Triangles) {
        throw std::invalid_argument("Non-default IBM load_offset requires triangle loads");
    }
    if (options.legacy_regular && method != LoadScheme::LegacyFaces) {
        throw std::invalid_argument("legacy_regular requires legacy_faces load integration");
    }
    if (metric && method != LoadScheme::Triangles) {
        throw std::invalid_argument("Mapped IBM requires triangle loads");
    }
    if (reference_centers.size() != bodies.size()) {
        throw std::invalid_argument("IBM loads require one reference moment center per body");
    }
    std::vector<PlacedLoadSurface> surfaces;
    if (!metric && method == LoadScheme::Triangles) {
        surfaces.reserve(bodies.size());
        for (std::size_t id = 0; id < bodies.size(); ++id) {
            surfaces.push_back(load_surface(id,motions[id],accepted_radii[id]));
        }
    }
    std::vector<Loads> results;
    results.reserve(bodies.size());
    for (std::size_t id = 0; id < bodies.size(); ++id) {
        auto const& motion = motions[id];
        auto center = reference_centers[id];
        for (int d = 0; d < 3; ++d) center[d] += motion.displacement[d];
        try {
            if (metric) {
                results.push_back(integrate_mapped_loads(geometry,*geometry_plan.load_grid,
                    *bodies[id].surface,center,geometry_plan.tags,state.velocity,state.pressure,
                    options.viscosity,scheme));
            } else if (method == LoadScheme::LegacyFaces) {
                if (bodies[id].thin) {
                    throw std::invalid_argument("legacy_faces requires a resolved solid interior");
                }
                // A compact body's periodic image follows its geometry, even
                // when the requested moment center is off the body.
                std::optional<double> midpoint;
                auto const& box = bounds[id];
                if ((!motion.rotor.enabled || motion.rotor.axis == 2) &&
                    box.upper[2]-box.lower[2] < geometry.ProbLength(2)) {
                    midpoint = 0.5*(box.lower[2]+box.upper[2])+motion.displacement[2];
                }
                auto const face = legacy_face_loads(geometry,center,geometry_plan.tags,state.velocity,
                    state.pressure,options.viscosity,geometry_plan.owner.get(),static_cast<int>(id),midpoint);
                results.push_back(face.cartesian);
            } else {
                results.push_back(integrate_loads(geometry,surfaces,id,motion.wall_velocity,center,
                    geometry_plan.tags,state.velocity,state.pressure,options.viscosity,scheme,options.load_offset));
            }
        } catch (std::runtime_error const& error) {
            throw std::runtime_error("IBM body " + bodies[id].id + " loads: " + error.what());
        }
    }
    return results;
}

std::vector<Loads> Advance::body_loads(std::vector<Vec> const& reference_centers,
                                       ShearScheme scheme, LoadScheme method) const
{
    impl_->require_initialized();
    return impl_->loads(body_motions(),*impl_->plan,impl_->accepted,reference_centers,scheme,method);
}

std::vector<Loads> Advance::trial_body_loads(std::vector<Vec> const& reference_centers,
                                             ShearScheme scheme, LoadScheme method) const
{
    impl_->require_trial();
    auto const& updated = impl_->pending->updated;
    return impl_->loads(trial_body_motions(),updated ? *updated : *impl_->plan,impl_->candidate,
                        reference_centers,scheme,method);
}

std::vector<Vec> detail::AdvanceImpl::projected_areas(GeometryPlan const& geometry_plan) const
{
    if (metric) throw std::logic_error("Mapped IBM projected areas are unsupported");
    if (bodies.empty()) return {};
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
