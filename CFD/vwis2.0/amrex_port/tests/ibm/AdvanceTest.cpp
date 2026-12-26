#include "AVWiSIBAdvance.H"
#include "AVWiSIBInterpolation.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using namespace avwis::ibm;
using amrex::IntVect;
using amrex::MultiFab;
using amrex::Real;

constexpr double dt = 0.005;
constexpr double projection_tolerance = 1.e-10;
constexpr Real h = 0.25;
constexpr Real area = h*h;

void check(bool condition, char const* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Error, typename Function>
void must_throw(Function&& function, char const* message)
{
    try {
        function();
    } catch (Error const&) {
        return;
    }
    throw std::runtime_error(message);
}

SurfaceSearch make_body(double z_low = 0.10, double z_high = 0.58)
{
    Surface box;
    box.points = {{-0.58,-0.34,z_low},{0.58,-0.34,z_low},{0.58,0.34,z_low},{-0.58,0.34,z_low},
                  {-0.58,-0.34,z_high},{0.58,-0.34,z_high},{0.58,0.34,z_high},{-0.58,0.34,z_high}};
    box.faces = {{0,2,1},{0,3,2},{4,5,6},{4,6,7},{0,1,5},{0,5,4},
                 {1,2,6},{1,6,5},{2,3,7},{2,7,6},{3,0,4},{3,4,7}};
    return SurfaceSearch(std::move(box));
}

AMREX_GPU_HOST_DEVICE
bool reference_solid(int i, int j, int k, bool shifted) noexcept
{
    const int z = (k + 8)%8;
    return i >= 4 && i <= 7 && j >= 5 && j <= 6 && (z == 0 || z == (shifted ? 7 : 1));
}

void check_mask(Advance const& flow, bool shifted)
{
    auto const& field = flow.tags();
    amrex::ReduceOps<amrex::ReduceOpMax> reduce;
    amrex::ReduceData<int> data(reduce);
    using Tuple = decltype(data)::Type;
    for (amrex::MFIter mfi(field); mfi.isValid(); ++mfi) {
        const auto tag = field.const_array(mfi);
        reduce.eval(mfi.fabbox(),data,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Tuple {
            if (i < 0 || i > 11 || j < 0 || j > 11) {
                return {0};
            }
            if (reference_solid(i,j,k,shifted)) {
                return {tag(i,j,k) != solid_cell};
            }
            bool forced = false;
            for (int b = -1; b <= 1; ++b) {
                for (int c = -1; c <= 1; ++c) {
                    for (int a = -1; a <= 1; ++a) {
                        forced = forced || reference_solid(i+a,j+b,k+c,shifted);
                    }
                }
            }
            return {tag(i,j,k) != (forced ? forced_cell : regular_cell)};
        });
    }
    int invalid = amrex::get<0>(data.value());
    amrex::ParallelDescriptor::ReduceIntMax(invalid);
    check(invalid == 0,"Valid or ghost tags disagree with the periodic analytic box");
}

void check_fields(Advance const& flow, AdvanceReport const& report)
{
    auto const& mask = flow.tags();
    auto const& faces = flow.flux();
    auto const& velocity = flow.velocity();
    auto const& wall = flow.wall_velocity();
    auto const& rotor = flow.rotor();
    Real const omega = rotor.omega, yc = rotor.center[1], zc = rotor.center[2];
    const amrex::GpuArray<Real,3> boundary{Real(wall[0]),Real(wall[1]),Real(wall[2])};
    amrex::ReduceOps<amrex::ReduceOpMax,amrex::ReduceOpMax,amrex::ReduceOpMax> reduce;
    amrex::ReduceData<Real,Real,Real> data(reduce);
    using Tuple = decltype(data)::Type;
    for (amrex::MFIter mfi(mask); mfi.isValid(); ++mfi) {
        const auto tag = mask.const_array(mfi);
        const auto u = velocity.const_array(mfi);
        const amrex::GpuArray<amrex::Array4<Real const>,3> q{
            faces[0].const_array(mfi),faces[1].const_array(mfi),faces[2].const_array(mfi)};
        reduce.eval(mfi.validbox(),data,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Tuple {
            const IntVect p(i,j,k);
            Real divergence = 0, reconstruction = 0, wall_error = 0;
            for (int d = 0; d < 3; ++d) {
                auto lo = p, hi = p;
                --lo[d];
                ++hi[d];
                const Real low_flux = q[d](p), high_flux = q[d](hi);
                Real const local_wall = boundary[d] + (d == 1 ? -omega*((k+0.5)*h-zc)
                    : (d == 2 ? omega*((j+0.5)*h-1.5-yc) : 0));
                Real expected = local_wall;
                if (tag(p) != solid_cell) {
                    expected = 0.5*(low_flux + high_flux)/area;
                    divergence += (high_flux - low_flux)/(h*area);
                    if (tag(lo) == solid_cell) {
                        wall_error = amrex::max(wall_error,std::abs(low_flux - area*local_wall));
                    }
                    if (tag(hi) == solid_cell) {
                        wall_error = amrex::max(wall_error,std::abs(high_flux - area*local_wall));
                    }
                }
                reconstruction = amrex::max(reconstruction,std::abs(u(p,d) - expected));
            }
            return {std::abs(divergence),reconstruction,wall_error};
        });
    }
    const auto measured = data.value();
    Real global[3]{amrex::get<0>(measured),amrex::get<1>(measured),amrex::get<2>(measured)};
    amrex::ParallelDescriptor::ReduceRealMax(global,3);
    constexpr Real roundoff = 128 * std::numeric_limits<Real>::epsilon();
    check(global[0] <= projection_tolerance + roundoff,"Accepted face flux is not divergence free");
    check(global[1] <= roundoff,"Velocity was not reconstructed from accepted faces");
    check(global[2] <= roundoff,"Accepted fluid-solid face disagrees with the wall flux");
    check(report.projection.divergence <= projection_tolerance,"Projection report exceeds tolerance");
    check(!flow.pressure().contains_nan(0,1,1) && !flow.pressure().contains_inf(0,1,1),
          "Pressure or pressure halos are nonfinite");
}

MultiFab snapshot(MultiFab const& source)
{
    MultiFab copy(source.boxArray(),source.DistributionMap(),source.nComp(),source.nGrowVect());
    MultiFab::Copy(copy,source,0,0,source.nComp(),source.nGrowVect());
    return copy;
}

void check_unchanged(MultiFab& before, MultiFab const& after)
{
    MultiFab::Subtract(before,after,0,0,after.nComp(),after.nGrowVect());
    for (int n = 0; n < after.nComp(); ++n) {
        check(before.norm0(n,after.nGrow()) == 0,"Projection failure changed an accepted field");
    }
}

void check_advance()
{
    const amrex::Box domain(IntVect(0,0,0),IntVect(11,11,7));
    const amrex::RealBox physical({-1.5,-1.5,0.},{1.5,1.5,2.});
    const amrex::Geometry geometry(domain,physical,amrex::CoordSys::cartesian,{0,0,1});
    amrex::BoxArray cells(domain);
    cells.maxSize(4);
    const amrex::DistributionMapping mapping(cells);
    auto const spanning = make_body(0,2.5);
    Advance touching(geometry,cells,mapping,spanning,{});
    must_throw<std::invalid_argument>([&] { touching.initialize(dt); },
                                      "A cap on the lower periodic boundary was accepted");
    must_throw<std::invalid_argument>([&] { touching.initialize(dt,{0,0,-0.5}); },
                                      "A cap on the upper periodic boundary was accepted");

    auto const blade = make_body(0.76,1.24);
    Advance spin(geometry,cells,mapping,blade,{});
    Rotor rotor{true,{0,0.05,0.95},0.3,0.4};
    must_throw<std::invalid_argument>([&] { spin.initialize(dt,{},{},Rotor{true,{0,0,0},0,1}); },
                                      "Rotor crossing the periodic boundary was accepted");
    auto const first = spin.initialize(dt,{},{},rotor);
    check(first.solid > 0,"Missing rotor");
    check_fields(spin,first);
    auto old_tags = snapshot(spin.tags());
    auto old_velocity = snapshot(spin.velocity());
    auto bad = rotor;
    bad.angle += 1;
    must_throw<std::invalid_argument>([&] { spin.advance(dt,{},{},bad); },
                                      "Excessive rotor tip travel was accepted");
    bad = rotor;
    bad.center[1] += 0.01;
    must_throw<std::invalid_argument>([&] { spin.advance(dt,{},{},bad); },
                                      "Changing shaft was accepted");
    check(spin.rotor().angle == rotor.angle && spin.rotor().center == rotor.center,
          "Rejected rotor step changed accepted pose");
    check_unchanged(old_tags,spin.tags());
    check_unchanged(old_velocity,spin.velocity());
    rotor.angle += dt*rotor.omega;
    auto const retry_spin = spin.advance(dt,{},{},rotor);
    check_fields(spin,retry_spin);
    rotor.omega = -0.1;
    auto const changed_speed = spin.advance(dt,{},{},rotor);
    check_fields(spin,changed_speed);

    auto const body = make_body();

    AdvanceOptions uniform;
    uniform.mirror_remap = true;
    std::vector<Body> const pair{{"a",&body},{"b",&blade}};
    must_throw<std::invalid_argument>([&] { Advance bad_pair(geometry,cells,mapping,pair,uniform); },
                                      "mirror_remap accepted multiple bodies");
    Advance remap_spin(geometry,cells,mapping,blade,uniform);
    check_fields(remap_spin,remap_spin.initialize(dt,{},{},rotor));
    rotor.angle += dt*rotor.omega;
    auto spin_before = snapshot(remap_spin.velocity());
    remap_spin.trial(dt,{},{},rotor);
    auto spin_trial = snapshot(remap_spin.trial_velocity());
    remap_spin.reject_trial();
    check_unchanged(spin_before,remap_spin.velocity());
    auto const spin_result = remap_spin.advance(dt,{},{},rotor);
    check_fields(remap_spin,spin_result);
    check_unchanged(spin_trial,remap_spin.velocity());
    Advance translate(geometry,cells,mapping,body,uniform);
    Vec const constant{1,0,0};
    constexpr double delta = 0.025;
    auto start = translate.initialize(delta,{},constant);
    check_fields(translate,start);
    amrex::Long revealed = 0, covered = 0;
    for (int n = 1; n <= 10; ++n) {
        auto const report = translate.advance(delta,{n*delta,0,0},constant);
        check_fields(translate,report);
        revealed += report.newly_revealed;
        covered += report.newly_covered;
        check(translate.pressure().norminf() < 1.e-13,"comoving pressure impulse");
        for (int i = 0; i < 3; ++i) {
            check(std::abs(translate.velocity().min(i)-constant[i]) < 1.e-13 &&
                  std::abs(translate.velocity().max(i)-constant[i]) < 1.e-13,
                  "uniform translation drifted");
        }
    }
    check(revealed > 0 && revealed == covered,"missing comoving mask exchange");
    amrex::Print() << "comoving covered " << covered << " revealed " << revealed << '\n';

    Advance flow(geometry,cells,mapping,body,{});
    must_throw<std::logic_error>([&] { (void)flow.tags(); },"Premature IBM tags access succeeded");
    must_throw<std::logic_error>([&] { (void)flow.velocity(); },"Premature IBM velocity access succeeded");
    must_throw<std::logic_error>([&] { (void)flow.pressure(); },"Premature IBM pressure access succeeded");
    must_throw<std::logic_error>([&] { (void)flow.flux(); },"Premature IBM flux access succeeded");
    must_throw<std::logic_error>([&] { flow.advance(dt,{0,0,0},{0,0,0}); },"Advance skipped initialization");
    const auto initial = flow.initialize(dt);
    check(initial.solid == 16 && initial.forced > 0 && initial.newly_revealed == 0
          && initial.newly_covered == 0,"Unexpected initial geometry counts");
    check_mask(flow,false);
    check_fields(flow,initial);
    const auto still = flow.advance(dt,{0,0,0},{0,0,0});
    check(still.newly_revealed == 0 && still.newly_covered == 0,"Static motion changed cell phases");

    must_throw<std::invalid_argument>([&] { flow.advance(dt,{0,0,-0.26},{0,0,0}); },
                                      "An oversize displacement was accepted");
    const Vec shifted{0,0,-0.25};
    const auto moved = flow.advance(dt,shifted,{0,0,-0.3});
    check(moved.solid == initial.solid && moved.newly_revealed == 8 && moved.newly_covered == 8,
          "Motion across the periodic seam did not restore the expected exposed layer");
    check_mask(flow,true);
    check_fields(flow,moved);
    const auto stopped = flow.advance(dt,shifted,{0,0,0});
    check(stopped.newly_revealed == 0 && stopped.newly_covered == 0 && stopped.forced == moved.forced,
          "Stopping the body changed its accepted geometry");
    check_mask(flow,true);
    check_fields(flow,stopped);

    AdvanceOptions increments;
    increments.stationary_increment = true;
    Advance stationary(geometry,cells,mapping,body,increments);
    must_throw<std::invalid_argument>([&] { stationary.initialize(dt,{},{0,0,0.1}); },
                                      "Stationary update accepted a moving wall");
    const auto rest = stationary.initialize(dt);
    check_fields(stationary,rest);
    auto saved = snapshot(stationary.velocity());
    must_throw<std::invalid_argument>([&] { stationary.advance(dt,shifted,{}); },
                                      "Stationary update accepted a displacement");
    check_unchanged(saved,stationary.velocity());
    auto const next = stationary.advance(dt,{},{});
    check_fields(stationary,next);

    AdvanceOptions persistent;
    persistent.persistent_increment = true;
    Advance moving(geometry,cells,mapping,body,persistent);
    moving.initialize(dt);
    auto const fixed = moving.advance(dt,{},{});
    check_fields(moving,fixed);
    auto fixed_velocity = snapshot(stationary.velocity());
    check_unchanged(fixed_velocity,moving.velocity());
    auto const crossing = moving.advance(dt,shifted,{0,0,-0.3});
    check(crossing.newly_covered == 8 && crossing.newly_revealed == 8,
          "Persistent increment lost a crossing at the periodic seam");
    check_fields(moving,crossing);
    auto const back = moving.advance(dt,{},{0,0,0.3});
    check_fields(moving,back);
    check_mask(moving,false);
    persistent.stationary_increment = true;
    must_throw<std::invalid_argument>([&] { Advance invalid(geometry,cells,mapping,body,persistent); },
                                      "Multiple forcing-face update modes were accepted");

    AdvanceOptions limits;
    limits.projection_max_iterations = 1;
    Advance limited(geometry,cells,mapping,body,limits);
    const Vec matched_inflow{1,0,0};
    limited.initialize(dt,{0,0,0},matched_inflow);
    auto tags = snapshot(limited.tags());
    auto velocity = snapshot(limited.velocity());
    auto pressure = snapshot(limited.pressure());
    amrex::Array<MultiFab,3> flux{snapshot(limited.flux()[0]),snapshot(limited.flux()[1]),
                                  snapshot(limited.flux()[2])};
    bool failed = false;
    try {
        limited.advance(dt,shifted,{0,0,-0.3});
    } catch (std::runtime_error const& error) {
        failed = std::string(error.what()).find("did not converge") != std::string::npos;
    }
    check(failed,"Expected a genuine projection iteration-limit failure");
    check(limited.displacement() == Vec{0,0,0} && limited.wall_velocity() == matched_inflow,
          "A failed step changed accepted body motion");
    check_unchanged(tags,limited.tags());
    check_unchanged(velocity,limited.velocity());
    check_unchanged(pressure,limited.pressure());
    for (int d = 0; d < 3; ++d) {
        check_unchanged(flux[d],limited.flux()[d]);
    }
    const auto retry = limited.advance(dt,{0,0,0},matched_inflow);
    check_fields(limited,retry);
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        check_advance();
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
