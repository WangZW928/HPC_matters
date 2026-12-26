// CPU diagnostic for the first mask crossing in the prescribed cylinder case.
// The two advances are independent. Only accepted fields enter this comparison.
#include "AVWiSIBAdvance.H"
#include "AVWiSIBInterpolation.H"
#include "AVWiSIBLoads.H"

#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
using namespace avwis::ibm;
using amrex::IntVect;
constexpr double h = 0.125;
constexpr double period = 0.32;

void check(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

// Undo the pressure gradient on each open face. At the outlet, the odd
// pressure halo encodes the half-cell distance to the zero-pressure trace.
std::array<double,6> outward(Advance const& flow, amrex::MFIter const& mfi,
                             IntVect const& cell, amrex::Box const& domain, double dt)
{
    auto const p = flow.pressure().const_array(mfi);
    auto const tag = flow.tags().const_array(mfi);
    std::array<double,6> values{};
    for (int d = 0; d < 3; ++d) {
        auto const flux = flow.flux()[d].const_array(mfi);
        for (int sign : {-1, 1}) {
            auto other = cell;
            other[d] += sign;
            double q = sign*flux(sign > 0 ? other : cell);
            bool const outlet = d == 0 && other[d] > domain.bigEnd(d);
            bool const interior = d == 2 || domain.contains(other);
            if (outlet || (interior && tag(other) != solid_cell)) {
                q += dt*h*(p(other)-p(cell));
            }
            values[2*d+(sign > 0)] = q;
        }
    }
    return values;
}

struct Comparison {
    double low_max = 0, high_max = 0, divergence_gap = 0, face_gap = 0, revealed_speed = 0;
    int revealed = 0;
};

Comparison compare(Advance const& low, Advance const& high, amrex::Box const& domain, double dt)
{
    Comparison result;
    for (amrex::MFIter mfi(low.tags()); mfi.isValid(); ++mfi) {
        auto const a = low.tags().const_array(mfi);
        auto const b = high.tags().const_array(mfi);
        auto const u = high.velocity().const_array(mfi);
        for (amrex::BoxIterator cell(mfi.validbox()); cell.ok(); ++cell) {
            auto const& x = cell();
            if (b(x) == solid_cell) {
                check(a(x) == solid_cell, "unexpected cell coverage");
                continue;
            }
            auto const qb = outward(high,mfi,x,domain,dt);
            double const db = std::accumulate(qb.begin(),qb.end(),0.)/(h*h*h);
            result.high_max = std::max(result.high_max,std::abs(db));
            if (a(x) == solid_cell) {
                ++result.revealed;
                result.revealed_speed = std::max(result.revealed_speed,std::hypot(u(x,0),u(x,1),u(x,2)));
                continue;
            }
            auto const qa = outward(low,mfi,x,domain,dt);
            double const da = std::accumulate(qa.begin(),qa.end(),0.)/(h*h*h);
            result.low_max = std::max(result.low_max,std::abs(da));
            result.divergence_gap = std::max(result.divergence_gap,std::abs(da-db));
            if (a(x) == forced_cell || b(x) == forced_cell) {
                for (int f = 0; f < 6; ++f) {
                    result.face_gap = std::max(result.face_gap,std::abs(qa[f]-qb[f]));
                }
            }
        }
    }
    return result;
}

void probe()
{
    check(amrex::ParallelDescriptor::NProcs() == 1, "single-rank probe");
    amrex::ParmParse pp;
    double threshold;
    int steps, persistent;
    pp.get("threshold",threshold);
    pp.get("steps",steps);
    pp.get("persistent",persistent);
    check((steps == 64 || steps == 128 || steps == 256) && (persistent == 0 || persistent == 1),
          "invalid threshold test");
    double const dt = period/steps;
    SurfaceSearch const body(read_ucd("cylinder.ucd"));
    amrex::Box const domain({0,0,0},{47,31,3});
    amrex::RealBox const bounds({-2.,-2.,0.},{4.,2.,.5});
    amrex::Geometry const grid(domain,bounds,amrex::CoordSys::cartesian,{0,0,1});
    amrex::BoxArray boxes(domain);
    boxes.maxSize(16);
    amrex::DistributionMapping const mapping(boxes);
    AdvanceOptions options;
    options.persistent_increment = persistent != 0;
    Advance low(grid,boxes,mapping,body,options), high(grid,boxes,mapping,body,options);
    for (int k = 0; k <= steps/4+1; ++k) {
        auto advance = [&](Advance& flow, double amplitude) {
            double const phase = 2*std::acos(-1.)*(k*dt/period);
            Vec const shift{0,amplitude*std::sin(phase),0};
            Vec const speed{0,amplitude*(2*std::acos(-1.)/period*std::cos(phase)),0};
            return k ? flow.advance(dt,shift,speed) : flow.initialize(dt,shift,speed);
        };
        auto const a = advance(low,threshold-1.e-7);
        auto const b = advance(high,threshold+1.e-7);
        check(a.newly_revealed == 0 && a.newly_covered == 0 &&
              b.newly_revealed == (k == steps/4 ? 8 : 0) && b.newly_covered == (k == steps/4+1 ? 8 : 0),
              "expected one reveal and return");
        if (k < steps/4-1) continue;
        auto const gaps = compare(low,high,domain,dt);
        check(std::abs(gaps.low_max-a.projection.initial_divergence) < 1.e-11 &&
              std::abs(gaps.high_max-b.projection.initial_divergence) < 1.e-11 &&
              gaps.revealed == b.newly_revealed, "pre-projection reconstruction failed");
        // Hold the sampling geometry fixed while substituting the high
        // pressure. integrate_loads rejects stencils touching solid cells.
        auto force = [&](Advance const& sampling, Advance const& field) {
            auto const& pos = sampling.displacement();
            return integrate_loads(grid,body,pos,sampling.wall_velocity(),{0,pos[1],.25},
                field.tags(),field.velocity(),field.pressure(),options.viscosity).pressure_force[1];
        };
        double const f0 = force(low,low), f1 = force(low,high), f2 = force(high,high);
        std::cout << std::setprecision(17) << "probe," << persistent << ',' << steps << ',' << k
                  << ',' << gaps.revealed << ',' << gaps.revealed_speed << ',' << gaps.face_gap
                  << ',' << gaps.divergence_gap << ',' << f1-f0 << ',' << f2-f1 << ',' << f2-f0 << '\n';
    }
}
} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        probe();
    } catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
