// Independent, single-coordinate reference solve for the moving-wall test.
// No production structural update, coupling driver, relaxation or stop test.
#include "AVWiSIBAdvance.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace {
using namespace avwis::ibm;

constexpr double dt = .005;
constexpr double a = 1.5/dt;
constexpr double r = 2., damp = .1, mu = .01;
constexpr double radius = .04;       // velocity search interval
constexpr double residual = 5.e-13;
constexpr double probe = 5.e-12;
// Ten occupied rows (solid and one forced row on either side), four
// layers in the periodic direction, each face has width and height 1/8.
constexpr double area = 10.*4./64.;

void require(bool result, char const* message)
{
    if (!result) throw std::runtime_error(message);
}

struct Point {
    double x = 0, v = 0, g = 0;
};

Point step(Advance& fluid, int number, Point n, Point prior, std::ostream& trace)
{
    double const b = (4*n.x-prior.x)/(2*dt);
    double const c = (4*n.v-prior.v)/(2*dt);
    auto evaluate = [&](double v, char const* stage, bool commit = false) {
        require(!fluid.has_trial() && fluid.displacement()[0] == n.x &&
                fluid.wall_velocity()[0] == n.v,"changed accepted fluid state before trial");
        double const x = (b+v)/a;
        try {
            auto const f = fluid.trial(dt,{x,0,0},{v,0,0});
            auto const measured = fluid.trial_body_projected_areas();
            require(measured.size() == 1 && measured.front()[0] == area &&
                    f.fluid == 5792 && f.forced == 144 && f.solid == 208 &&
                    !f.newly_revealed && !f.newly_covered,"changed cylinder mask");
            auto const loads = fluid.trial_body_loads({Vec{0,0,.25}},ShearScheme::LinearFit,
                                                       LoadScheme::LegacyFaces);
            double const pressure = loads.at(0).pressure_force[0];
            double const viscous = loads.at(0).viscous_force[0];
            double const force = 2*(pressure+viscous)/area;
            double const required = (a*(c+mu*force)-r*r*b)/(a*(a+2*damp*r)+r*r);
            double const g = v-required;
            require(std::isfinite(g) && f.regular_projected && f.projection.divergence >= 0 &&
                    f.projection.divergence <= 1.e-10 && f.momentum_residual >= 0 &&
                    f.momentum_residual <= 1.e-12,"invalid fluid evaluation");
            trace << number << ',' << stage << ',' << x << ',' << v << ',' << g << ','
                  << pressure << ',' << viscous << ',' << force << ',' << f.projection.divergence
                  << ',' << f.momentum_residual << ',' << f.regular_net << '\n';
            if (commit) {
                require(std::abs(g) <= residual,"root moved on reevaluation");
                fluid.accept_trial();
            } else {
                fluid.reject_trial();
            }
            return Point{x,v,g};
        } catch (...) {
            fluid.reject_trial();
            throw;
        }
    };

    auto lo = evaluate(-radius,"low");
    auto hi = evaluate(radius,"high");
    require(lo.g < 0 && hi.g > 0,"velocity root is unbracketed");
    for (int k=0; k<48; ++k) {
        // Retain a sign bracket even when one endpoint barely changes.
        // Midpoints prevent a long sequence of one-sided secants.
        double v = lo.v-lo.g*(hi.v-lo.v)/(hi.g-lo.g);
        bool const midpoint = !(lo.v < v && v < hi.v) || k%4 == 3;
        if (midpoint) v = .5*(lo.v+hi.v);
        auto const sample = evaluate(v,midpoint ? "midpoint" : "secant");
        if (std::abs(sample.g) <= residual) {
            require(std::abs(v)+probe < radius,"velocity root on search boundary");
            auto const left = evaluate(v-probe,"left");
            auto const right = evaluate(v+probe,"right");
            require(left.g < 0 && right.g > 0,"local sign check failed");
            return evaluate(v,"accepted",true);
        }
        if (sample.g < 0) lo = sample;
        else hi = sample;
    }
    throw std::runtime_error("independent velocity solve exhausted the bracket iterations");
}

void run()
{
    amrex::Box const domain({0,0,0},{47,31,3});
    amrex::RealBox const bounds({-2.,-2.,0.},{4.,2.,.5});
    amrex::Geometry const grid(domain,&bounds,0,amrex::Array<int,3>{0,0,1}.data());
    amrex::BoxArray cells(domain);
    cells.maxSize(16);
    amrex::DistributionMapping const mapping(cells);
    SurfaceSearch const mesh(read_ucd("cylinder.ucd"));
    AdvanceOptions options;
    options.legacy_regular = true;
    options.legacy_cn = true;
    options.regular_translation = RegularTranslation::MovingWall;
    Advance fluid(grid,cells,mapping,mesh,options);
    auto const seed = fluid.initialize(dt);
    require(!seed.regular_projected,"projected startup");
    std::ostringstream trace;
    trace << std::setprecision(17)
          << "step,stage,x,v,g,pressure,viscous,force,divergence,momentum_residual,regular_net\n";
    Point old{}, previous{};
    for (int i=1; i<=4; ++i) {
        auto const accepted = step(fluid,i,previous,old,trace);
        old = previous;
        previous = accepted;
    }
    int failed = 0;
    if (amrex::ParallelDescriptor::IOProcessor()) {
        std::ofstream out("bracket.csv");
        out << trace.str();
        out.close();
        failed = out.fail();
    }
    amrex::ParallelDescriptor::ReduceIntMax(failed);
    require(!failed,"cannot write bracket.csv");
}
} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int result = 0;
    try {
        run();
    } catch (std::exception const& error) {
        amrex::Print() << "Independent moving-wall solve failed: " << error.what() << '\n';
        result = 1;
    }
    amrex::Finalize();
    return result;
}
