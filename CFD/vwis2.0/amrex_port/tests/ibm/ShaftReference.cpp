#include "AVWiSIBAdvance.H"
#include "AVWiSIBShaft.H"

#include <AMReX.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using namespace avwis::ibm;
using amrex::MultiFab;

constexpr double dt = 0.01;
constexpr double inertia = 0.2;
constexpr double damping = 0.02;
constexpr double torque_tolerance = 2.e-11;

struct Sample {
    double omega, theta, torque, residual;
};

std::array<MultiFab const*,6> accepted_fields(Advance const& flow)
{
    auto const& flux = flow.flux();
    return {&flow.tags(),&flow.velocity(),&flow.pressure(),&flux[0],&flux[1],&flux[2]};
}

MultiFab snapshot(MultiFab const& field)
{
    MultiFab saved(field.boxArray(),field.DistributionMap(),field.nComp(),field.nGrowVect());
    MultiFab::Copy(saved,field,0,0,field.nComp(),field.nGrowVect());
    return saved;
}

void check_rejected(Advance const& flow, Rotor const& held, std::array<MultiFab,6> const& saved)
{
    auto const& rotor = flow.rotor();
    if (flow.has_trial() || rotor.enabled != held.enabled || rotor.axis != held.axis ||
        rotor.center != held.center || rotor.omega != held.omega || rotor.angle != held.angle ||
        flow.displacement() != Vec{} || flow.wall_velocity() != Vec{}) {
        throw std::runtime_error("Shaft reference trial changed the accepted motion");
    }
    auto const fields = accepted_fields(flow);
    for (std::size_t n = 0; n < fields.size(); ++n) {
        auto const& field = *fields[n];
        for (amrex::MFIter mfi(field); mfi.isValid(); ++mfi) {
            auto const& fab = field[mfi];
            auto const& before = saved[n][mfi];
            if (!std::equal(fab.dataPtr(),fab.dataPtr()+fab.size(),before.dataPtr())) {
                throw std::runtime_error("Shaft reference trial changed an accepted field");
            }
        }
    }
}

Sample solve(amrex::Geometry const& geometry, amrex::BoxArray const& cells,
             amrex::DistributionMapping const& mapping, SurfaceSearch const& surface,
             bool use_reaction, double applied_torque, bool trapezoidal)
{
    AdvanceOptions options;
    options.inlet_velocity = 1;
    options.viscosity = 0.01;
    options.projection_tolerance = 1.e-9;
    options.projection_max_iterations = 1000;
    options.persistent_increment = use_reaction;
    options.rotor_reaction = use_reaction;
    Advance flow(geometry,cells,mapping,surface,options);
    Rotor held{true,{},0.07,0.5,0};
    flow.initialize(dt,{},{},held);
    held.angle += dt*held.omega;
    auto const accepted = flow.advance(dt,{},{},held);
    double previous_torque = 0;
    if (trapezoidal) {
        if (use_reaction) {
            if (!accepted.rotor_reaction.recorded) {
                throw std::runtime_error("Shaft reference has no previous rotor reaction");
            }
            previous_torque = accepted.rotor_reaction.torque;
        } else {
            auto const loads = flow.body_loads({held.center}).front();
            previous_torque = loads.pressure_moment[0]+loads.viscous_moment[0];
        }
    }

    auto const fields = accepted_fields(flow);
    std::array<MultiFab,6> saved;
    for (std::size_t n = 0; n < fields.size(); ++n) {
        saved[n] = snapshot(*fields[n]);
    }

    auto evaluate = [&](double omega) {
        double const mid = 0.5*(held.omega+omega);
        Rotor rotor = held;
        rotor.angle += dt*mid;
        rotor.omega = omega;
        double torque;
        try {
            auto const report = flow.trial(dt,{},{},rotor);
            if (use_reaction) {
                if (!report.rotor_reaction.recorded) {
                    throw std::runtime_error("Shaft reference has no recorded rotor reaction");
                }
                torque = report.rotor_reaction.torque;
            } else {
                auto const loads = flow.trial_body_loads({held.center}).front();
                torque = loads.pressure_moment[0]+loads.viscous_moment[0];
            }
        } catch (...) {
            flow.reject_trial();
            check_rejected(flow,held,saved);
            throw;
        }
        flow.reject_trial();
        check_rejected(flow,held,saved);
        // Torque balance for the midpoint shaft step, evaluated at this trial.
        double const fluid_torque = trapezoidal ? (previous_torque+torque)/2 : torque;
        double const residual = inertia*(omega-held.omega)/dt+damping*mid-fluid_torque-applied_torque;
        if (!std::isfinite(residual)) {
            throw std::runtime_error("Shaft reference has a nonfinite torque residual");
        }
        return Sample{omega,rotor.angle,torque,residual};
    };

    auto lower = evaluate(held.omega-0.25);
    auto upper = evaluate(held.omega+0.25);
    if (std::abs(lower.residual) <= torque_tolerance) return lower;
    if (std::abs(upper.residual) <= torque_tolerance) return upper;
    if (lower.residual > 0 || upper.residual < 0) {
        throw std::runtime_error("Shaft reference speed is outside the search bracket");
    }
    for (int i = 0; i < 56; ++i) {
        double const omega = 0.5*(lower.omega+upper.omega);
        if (!(lower.omega < omega && omega < upper.omega)) break;
        auto const trial = evaluate(omega);
        // A mask change can give opposite signs without a zero residual.
        if (std::abs(trial.residual) <= torque_tolerance) return trial;
        if (trial.residual < 0) lower = trial;
        else upper = trial;
    }
    throw std::runtime_error("Shaft reference bracket closed without balancing torque");
}

void check_aitken()
{
    auto check_weight = [](double actual, double expected) {
        if (!(std::abs(actual-expected) <= 4*std::numeric_limits<double>::epsilon())) {
            throw std::runtime_error("Unexpected scalar shaft Aitken weight");
        }
    };

    // For defects r and -r of any magnitude the next weight is half the first.
    for (double scale : {std::numeric_limits<double>::min(),1.0,
                         std::numeric_limits<double>::max()}) {
        ShaftAitken aitken(0.5);
        check_weight(aitken.update(scale),0.5);
        check_weight(aitken.update(-scale),0.25);
    }

    ShaftAitken constant(0.25);
    check_weight(constant.update(1),0.25);
    check_weight(constant.update(1),0.25);
    check_weight(constant.update(std::nextafter(1.0,2.0)),0.25);
    ShaftAitken zero(0.5);
    check_weight(zero.update(0),0.5);
    check_weight(zero.update(0),0.5);

    ShaftAitken clipped(0.5);
    check_weight(clipped.update(1),0.5);
    check_weight(clipped.update(0.75),1.2);
    check_weight(clipped.update(1),0.1);

    // A new physical step starts at the configured weight with fresh history.
    ShaftAitken restarted(0.5);
    check_weight(restarted.update(0.5),0.5);
    check_weight(restarted.update(-0.5),0.25);
}

void run()
{
    check_aitken();
    if (amrex::ParallelDescriptor::NProcs() != 1) {
        throw std::runtime_error("Run the shaft reference on one CPU rank");
    }
    double applied_torque = 0;
    amrex::ParmParse().query("applied_torque",applied_torque);
    if (!std::isfinite(applied_torque)) {
        throw std::invalid_argument("Shaft reference applied_torque must be finite");
    }
    int trapezoidal = 0;
    amrex::ParmParse().query("trapezoidal",trapezoidal);
    if (trapezoidal != 0 && trapezoidal != 1) {
        throw std::invalid_argument("Shaft reference trapezoidal must be 0 or 1");
    }
    std::string surface_path;
    amrex::ParmParse().get("surface",surface_path);
    SurfaceSearch const surface(read_ucd(surface_path));
    amrex::Box const domain({0,0,0},{35,31,31});
    amrex::RealBox const bounds({-1.4,-1.6,-1.6},{2.2,1.6,1.6});
    amrex::Geometry const geometry(domain,bounds,amrex::CoordSys::cartesian,{0,0,1});
    amrex::BoxArray cells(domain);
    cells.maxSize(16);
    amrex::DistributionMapping const mapping(cells);
    for (bool use_reaction : {false,true}) {
        auto const result = solve(geometry,cells,mapping,surface,use_reaction,applied_torque,trapezoidal != 0);
        amrex::Print() << std::setprecision(17)
                       << "SHAFT_REFERENCE " << (use_reaction ? "reaction" : "surface")
                       << ' ' << result.omega << ' ' << result.theta << ' ' << result.torque
                       << ' ' << std::abs(result.residual) << '\n';
    }
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        run();
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
