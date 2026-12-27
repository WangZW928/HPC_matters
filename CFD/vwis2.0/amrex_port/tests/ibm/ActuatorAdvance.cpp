#include "AVWiSIBAdvance.H"
#include "AVWiSIBInterpolation.H"

#include <AMReX.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace avwis::ibm;
using amrex::IntVect;
using amrex::MultiFab;
using amrex::Real;
namespace parallel = amrex::ParallelDescriptor;

constexpr Real length = 2;
constexpr Real h = 0.25;
constexpr Real inlet = 0.75;
constexpr Real dt = 0.0625;
constexpr Real spanwise_acceleration = 0.5;
constexpr Real roundoff = 64*std::numeric_limits<Real>::epsilon();
constexpr double projection_tolerance = std::max(1.e-10,double(roundoff));

void check(bool condition, char const* message)
{
    if (!condition) throw std::runtime_error(message);
}

template<class Failure, class Call>
void rejected(Call const& call, char const* message)
{
    int failed = 0;
    try {
        call();
    } catch (Failure const&) {
        failed = 1;
    }
    parallel::ReduceIntMin(failed);
    check(failed != 0,message);
}

void check_report(AdvanceReport const& report, amrex::Long cells, Real expected_inlet)
{
    check(report.fluid == cells && report.forced == 0 && report.solid == 0 &&
          report.newly_revealed == 0 && report.newly_covered == 0 &&
          report.thin_faces == 0 && report.fallback_stencils == 0,
          "Unexpected all-fluid cell counts");
    check(report.projection.divergence <= projection_tolerance &&
          report.projection.wall_flux_error == 0,
          "Unexpected all-fluid face divergence or wall flux");
    const double expected_flux = expected_inlet*length*length;
    check(std::abs(report.projection.inlet_flux-expected_flux) <= roundoff &&
          std::abs(report.projection.outlet_flux-expected_flux) <= 32*projection_tolerance,
          "Projection changed prescribed inflow or failed to balance the outlet");
}

void check_constant(MultiFab const& field, int comp, Real expected, double tolerance)
{
    check(field.is_finite(comp,1,0) &&
          std::abs(field.min(comp)-expected) <= tolerance &&
          std::abs(field.max(comp)-expected) <= tolerance,
          "Field disagrees with the constant reference");
}

void check_uniform(Advance const& flow, Real inlet_speed, Real spanwise, double tolerance)
{
    check_constant(flow.tags(),0,regular_cell,0);
    check_constant(flow.velocity(),0,inlet_speed,tolerance);
    check_constant(flow.velocity(),1,0,tolerance);
    check_constant(flow.velocity(),2,spanwise,tolerance);
    check_constant(flow.flux()[0],0,h*h*inlet_speed,tolerance);
    check_constant(flow.flux()[1],0,0,tolerance);
    check_constant(flow.flux()[2],0,h*h*spanwise,tolerance);
    check(flow.body_motions().empty() && flow.body_loads({}).empty() && flow.body_projected_areas().empty(),
          "All-fluid flow reported a body");
    check(!flow.has_trial(),"Accepted all-fluid step left a trial pending");
}

void compare(MultiFab const& reference, MultiFab const& result, double tolerance)
{
    MultiFab error(result.boxArray(),result.DistributionMap(),result.nComp(),0);
    error.ParallelCopy(reference,0,0,result.nComp(),0,0);
    MultiFab::Subtract(error,result,0,0,result.nComp(),0);
    check(error.is_finite(0,error.nComp(),0),"Nonfinite field difference");
    for (int n = 0; n < error.nComp(); ++n) {
        check(error.norm0(n) <= tolerance,"Accepted fields differ");
    }
}

void compare(Advance const& reference, Advance const& result, double tolerance)
{
    compare(reference.tags(),result.tags(),0);
    compare(reference.velocity(),result.velocity(),tolerance);
    compare(reference.pressure(),result.pressure(),tolerance);
    for (int d = 0; d < 3; ++d) compare(reference.flux()[d],result.flux()[d],tolerance);
}

AMREX_GPU_HOST_DEVICE
Real transport_profile(int i) noexcept
{
    const Real x = Real(i-9)/6;
    const Real amplitude = Real(1)-x*x;
    return amplitude > 0 ? amplitude*amplitude : Real(0);
}

void check_advection(std::string const& checkpoint)
{
    const amrex::Box domain(IntVect(0,0,0),IntVect(31,3,3));
    const amrex::RealBox physical({0,0,0},{32*h,4*h,4*h});
    const amrex::Geometry geometry(domain,physical,amrex::CoordSys::cartesian,{0,0,1});
    amrex::BoxArray cells(domain), alternate(domain);
    cells.maxSize(4);
    alternate.maxSize(2);
    const amrex::DistributionMapping mapping(cells), alternate_mapping(alternate);
    constexpr Real step = h/(2*inlet);
    constexpr int steps = 8;

    AdvanceOptions donor_options;
    donor_options.inlet_velocity = inlet;
    donor_options.viscosity = 0;
    donor_options.projection_tolerance = projection_tolerance;
    auto mc_options = donor_options;
    mc_options.limited_advection = true;
    auto unsupported = mc_options;
    unsupported.legacy_regular = true;
    rejected<std::invalid_argument>([&] { Advance flow(geometry,cells,mapping,unsupported); },
                                    "MC advection accepted the legacy projection");
    Surface mesh;
    mesh.points = {{1,0.25,0.25},{1,0.75,0.25},{1,0.25,0.75}};
    mesh.faces = {{0,1,2}};
    SurfaceSearch const sheet(mesh);
    rejected<std::invalid_argument>([&] {
        Advance flow(geometry,cells,mapping,std::vector<Body>{{"sheet",&sheet,true}},mc_options);
    }, "MC advection accepted an immersed sheet");

    Advance donor(geometry,cells,mapping,donor_options);
    Advance mc(geometry,cells,mapping,mc_options);
    donor.initialize_bodies(step,{});
    mc.initialize_bodies(step,{});
    compare(donor,mc,0);
    MultiFab acceleration(cells,mapping,3,0), exact(cells,mapping,1,0);
    MultiFab alternate_acceleration(alternate,alternate_mapping,3,0);
    acceleration.setVal(0);
    alternate_acceleration.setVal(0);
    // Spanwise shear varying only with x is divergence-free. The prescribed
    // uniform x speed transports it by half a cell per step.
    for (amrex::MFIter mfi(acceleration); mfi.isValid(); ++mfi) {
        auto const force = acceleration.array(mfi);
        auto const reference = exact.array(mfi);
        amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            force(i,j,k,2) = transport_profile(i)/step;
            reference(i,j,k) = transport_profile(i-steps/2);
        });
    }
    donor.advance_forced(step,acceleration);
    mc.advance_forced(step,acceleration);
    compare(donor,mc,roundoff);
    const Real initial_mean = mc.velocity().sum(2)/domain.numPts();
    mc.checkpoint(checkpoint,"actuator-transport","seed");
    Advance wrong_scheme(geometry,cells,mapping,donor_options);
    rejected<std::runtime_error>([&] { wrong_scheme.restart(checkpoint,"actuator-transport"); },
                                 "Donor-cell restart accepted an MC checkpoint");
    Advance restarted(geometry,alternate,alternate_mapping,mc_options);
    check(restarted.restart(checkpoint,"actuator-transport") == "seed","Wrong MC checkpoint metadata");
    compare(mc,restarted,roundoff);

    acceleration.setVal(0);
    for (int s = 0; s < steps; ++s) {
        donor.advance_forced(step,acceleration);
        mc.advance_forced(step,acceleration);
        restarted.advance_forced(step,alternate_acceleration);
        check(mc.velocity().min(2) >= -roundoff && mc.velocity().max(2) <= 1+roundoff,
              "MC transport introduced a new extremum");
    }
    compare(mc,restarted,32*projection_tolerance);
    check(std::abs(mc.velocity().sum(2)/domain.numPts()-initial_mean) <= roundoff,
          "MC transport changed the total spanwise momentum");
    MultiFab error(cells,mapping,1,0);
    MultiFab::Copy(error,exact,0,0,1,0);
    MultiFab::Subtract(error,donor.velocity(),2,0,1,0);
    const Real donor_error = error.norm0(0);
    MultiFab::Copy(error,exact,0,0,1,0);
    MultiFab::Subtract(error,mc.velocity(),2,0,1,0);
    check(error.norm0(0) < Real(0.5)*donor_error,"MC transport did not improve the translated profile");

    // A z-dependent perturbation exercises nonzero slopes at the periodic
    // seam with z split into two-cell boxes in the restarted flow.
    for (MultiFab* force : {&acceleration,&alternate_acceleration}) {
        for (amrex::MFIter mfi(*force); mfi.isValid(); ++mfi) {
            auto const a = force->array(mfi);
            amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                a(i,j,k,1) = k == 1 ? Real(0.125) : (k == 3 ? Real(-0.125) : Real(0));
            });
        }
    }
    mc.advance_forced(step,acceleration);
    restarted.advance_forced(step,alternate_acceleration);
    acceleration.setVal(0);
    alternate_acceleration.setVal(0);
    mc.advance_forced(step,acceleration);
    restarted.advance_forced(step,alternate_acceleration);
    compare(mc,restarted,64*projection_tolerance);
}

void run(std::string const& checkpoint)
{
    const amrex::Box domain(IntVect(0,0,0),IntVect(7,7,7));
    const amrex::RealBox physical({0,0,0},{length,length,length});
    const amrex::Geometry geometry(domain,physical,amrex::CoordSys::cartesian,{0,0,1});
    amrex::BoxArray cells(domain), alternate(domain);
    cells.maxSize(4);
    alternate.maxSize(2);
    const amrex::DistributionMapping mapping(cells), alternate_mapping(alternate);

    AdvanceOptions options;
    options.inlet_velocity = inlet;
    options.projection_tolerance = projection_tolerance;
    rejected<std::invalid_argument>([&] { Advance flow(geometry,cells,mapping,std::vector<Body>{},options); },
                                    "Body constructor accepted an empty body list");
    auto unsupported = options;
    unsupported.stationary_increment = true;
    rejected<std::invalid_argument>([&] { Advance flow(geometry,cells,mapping,unsupported); },
                                    "All-fluid advance accepted the mirror increment option");

    Advance flow(geometry,cells,mapping,options);
    MultiFab acceleration(cells,mapping,3,1);
    // The forcing contract owns only valid values. Poison the unused halo.
    acceleration.setVal(std::numeric_limits<Real>::quiet_NaN());
    acceleration.setVal(0,0,3,0);
    rejected<std::logic_error>([&] { flow.advance_forced(dt,acceleration); },
                               "Uninitialized flow accepted acceleration");
    check_report(flow.initialize_bodies(dt,{}),domain.numPts(),inlet);
    check_report(flow.advance_forced(dt,acceleration),domain.numPts(),inlet);
    check_uniform(flow,inlet,0,roundoff);
    check_constant(flow.pressure(),0,0,roundoff);

    AdvanceOptions limited_options = options;
    limited_options.projection_max_iterations = 1;
    Advance limited(geometry,cells,mapping,limited_options);
    limited.initialize_bodies(dt,{});

    // Both spanwise forces are divergence-free and must start from the
    // accepted zero spanwise velocity, even when a candidate is pending.
    acceleration.setVal(spanwise_acceleration,2,1,0);
    check_report(limited.trial_forced(dt,acceleration),domain.numPts(),inlet);
    check(limited.has_trial(),"Successful forced trial did not publish a candidate");
    check_constant(limited.trial_velocity(),2,dt*spanwise_acceleration,roundoff);
    rejected<std::logic_error>([&] { limited.checkpoint(checkpoint,"actuator-advance-v1","pending"); },
                               "Checkpoint accepted a pending forced trial");

    acceleration.setVal(-spanwise_acceleration,2,1,0);
    check_report(limited.trial_forced(dt,acceleration),domain.numPts(),inlet);
    check_constant(limited.trial_velocity(),2,-dt*spanwise_acceleration,roundoff);
    compare(flow,limited,0);
    limited.reject_trial();
    check(!limited.has_trial(),"Rejected forced trial left a candidate");
    rejected<std::logic_error>([&] { limited.trial_velocity(); },"Rejected forced trial exposed velocity");
    compare(flow,limited,0);

    MultiFab scalar(cells,mapping,1,0);
    MultiFab wrong_layout(alternate,alternate_mapping,3,0);
    check_report(limited.trial_forced(dt,acceleration),domain.numPts(),inlet);
    rejected<std::invalid_argument>([&] { limited.trial_forced(dt,scalar); },
                                    "Scalar acceleration was accepted");
    check(!limited.has_trial(),"Invalid acceleration left an older candidate pending");
    compare(flow,limited,0);
    rejected<std::invalid_argument>([&] { limited.advance_forced(dt,wrong_layout); },
                                    "Acceleration on a different box layout was accepted");
    rejected<std::invalid_argument>([&] { limited.advance_forced(0,acceleration); },
                                    "Zero timestep was accepted");
    acceleration.setVal(std::numeric_limits<Real>::infinity(),1,1,0);
    rejected<std::invalid_argument>([&] { limited.advance_forced(dt,acceleration); },
                                    "Nonfinite valid cell acceleration was accepted");

    acceleration.setVal(0,1,1,0);
    check_report(limited.trial_forced(dt,acceleration),domain.numPts(),inlet);
    acceleration.setVal(0,0,3,0);
    // A constant x acceleration requires a pressure gradient to enforce the
    // inlet flux. A one-iteration projection cannot recover that gradient.
    acceleration.setVal(1,0,1,0);
    rejected<std::runtime_error>([&] { limited.trial_forced(dt,acceleration); },
                                 "One-iteration projection unexpectedly succeeded");
    check(!limited.has_trial(),"Failed forced step left a trial pending");
    rejected<std::logic_error>([&] { limited.accept_trial(); },"Failed forced step could still be accepted");
    compare(flow,limited,0);

    Advance direct(geometry,cells,mapping,options);
    direct.initialize_bodies(dt,{});
    compare(direct,flow,0);
    check_report(direct.advance_forced(dt,acceleration),domain.numPts(),inlet);
    auto const projected = flow.trial_forced(dt,acceleration);
    check_report(projected,domain.numPts(),inlet);
    check(projected.projection.initial_divergence > projection_tolerance &&
          projected.projection.iterations > 1,
          "The longitudinal forcing did not reach projection");
    compare(limited,flow,0);
    compare(direct.tags(),flow.trial_tags(),0);
    compare(direct.velocity(),flow.trial_velocity(),32*projection_tolerance);
    compare(direct.pressure(),flow.trial_pressure(),32*projection_tolerance);
    flow.accept_trial();
    compare(direct,flow,32*projection_tolerance);
    check_uniform(flow,inlet,0,32*projection_tolerance);
    check(std::abs(flow.pressure().min(0)-(0.5*h-length)) <= 32*projection_tolerance &&
          std::abs(flow.pressure().max(0)+0.5*h) <= 32*projection_tolerance,
          "Pressure did not balance the unit streamwise acceleration");

    // Uniform z forcing is divergence-free because z is periodic.
    acceleration.setVal(0,0,3,0);
    acceleration.setVal(spanwise_acceleration,2,1,0);
    check_report(limited.advance_forced(dt,acceleration),domain.numPts(),inlet);
    check_uniform(limited,inlet,dt*spanwise_acceleration,roundoff);

    options.inlet_velocity = 0;
    options.persistent_increment = true;
    Advance forced(geometry,cells,mapping,options);
    forced.initialize_bodies(dt,{});
    check_report(forced.advance_forced(dt,acceleration),domain.numPts(),0);
    check_uniform(forced,0,dt*spanwise_acceleration,roundoff);
    check_constant(forced.pressure(),0,0,roundoff);
    forced.checkpoint(checkpoint,"actuator-advance-v1","step 1");

    Advance restarted(geometry,alternate,alternate_mapping,options);
    check(restarted.restart(checkpoint,"actuator-advance-v1") == "step 1","Wrong checkpoint step metadata");
    compare(forced,restarted,0);
    MultiFab alternate_acceleration(alternate,alternate_mapping,3,0);
    alternate_acceleration.setVal(0);
    alternate_acceleration.setVal(spanwise_acceleration,2,1,0);
    check_report(forced.advance_forced(dt,acceleration),domain.numPts(),0);
    check_report(restarted.advance_forced(dt,alternate_acceleration),domain.numPts(),0);
    compare(forced,restarted,roundoff);

    check_advection(checkpoint+"-mc");
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    char directory[] = "avwis-actuator-advance-XXXXXX";
    if (parallel::IOProcessor() && !::mkdtemp(directory)) directory[0] = '\0';
    parallel::Bcast(directory,sizeof(directory),parallel::IOProcessorNumber());
    try {
        check(directory[0] != '\0',"Cannot create temporary directory");
        run(std::string(directory)+"/step");
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    parallel::Barrier();
    if (parallel::IOProcessor() && directory[0]) {
        std::error_code error;
        std::filesystem::remove_all(directory,error);
        if (error) status = 1;
    }
    parallel::ReduceIntMax(status);
    amrex::Finalize();
    return status;
}
