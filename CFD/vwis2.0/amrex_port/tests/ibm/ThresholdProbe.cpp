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
#include <vector>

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

// Independent single-rank pressure matrix on the common fluid cells.
// Coefficients are in units of dt*h. At the outlet p_ghost = -p_cell.
struct Row {
    int neighbors[6]{};
    int count = 0;
    int diagonal = 0;
};

using Field = std::vector<double>;

Field solve(std::vector<Row> const& matrix, Field const& rhs)
{
    auto dot = [](Field const& a, Field const& b) {
        return std::inner_product(a.begin(),a.end(),b.begin(),0.);
    };
    Field x(rhs.size()), residual(rhs), direction(rhs), product(rhs.size());
    double square = dot(residual,residual);
    for (int iteration = 0; iteration < 1000; ++iteration) {
        if (square < 1.e-26) return x;
        for (std::size_t i = 0; i < matrix.size(); ++i) {
            auto const& row = matrix[i];
            double sum = row.diagonal*direction[i];
            for (int j = 0; j < row.count; ++j) sum -= direction[row.neighbors[j]];
            product[i] = sum;
        }
        double const curvature = dot(direction,product);
        check(curvature > 0 && std::isfinite(curvature), "invalid pressure operator");
        double const alpha = square/curvature;
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] += alpha*direction[i];
            residual[i] -= alpha*product[i];
        }
        double const next = dot(residual,residual);
        for (std::size_t i = 0; i < x.size(); ++i)
            direction[i] = residual[i] + (next/square)*direction[i];
        square = next;
    }
    throw std::runtime_error("pressure split CG failed");
}

struct Opening {
    IntVect cell;
    int axis, sign;
};

void check_closing(Advance const& high, std::vector<Opening> const& openings, int step)
{
    auto const& tags = high.tags();
    int closed = 0;
    for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const mask = tags.const_array(mfi);
        for (auto const& [x,d,sign] : openings) {
            if (!mfi.validbox().contains(x)) continue;
            auto y = x;
            y[d] += sign;
            check(mask(x) != solid_cell && mask(y) == solid_cell, "face did not close");
            double const q = sign*high.flux()[d].const_array(mfi)(sign > 0 ? y : x);
            check(q == sign*h*h*high.wall_velocity()[d], "wall flux on closing face");
            std::cout << "closed," << step << ',' << x[0] << ',' << x[1] << ',' << x[2]
                      << ',' << d << ',' << sign << ',' << q << '\n';
            ++closed;
        }
    }
    check(closed == 16, "incomplete closing face set");
}

// On cells fluid in both runs, A_low delta_p = delta_b - delta_A p_high.
// The low-amplitude fluid graph is a subset of the high-amplitude graph.
// A newly exposed neighbor enters the right hand side through its actual
// pressure. No extension of low pressure into solid cells is needed.
void budget(Advance const& low, Advance const& high, amrex::Geometry const& grid,
            SurfaceSearch const& body, double dt, int step, double force_difference,
            std::vector<Opening>& openings)
{
    auto const domain = grid.Domain();
    int const size = domain.numPts();
    std::vector<Row> matrix(size);
    Field opening(size), coupling(size), other(size), measured(size);
    int changed = 0;
    auto const& tags = low.tags();
    for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const a = tags.const_array(mfi);
        auto const b = high.tags().const_array(mfi);
        auto const pa = low.pressure().const_array(mfi);
        auto const pb = high.pressure().const_array(mfi);
        for (amrex::BoxIterator it(mfi.validbox()); it.ok(); ++it) {
            auto const x = it();
            if (a(x) == solid_cell) continue;
            check(b(x) != solid_cell, "non-nested masks");
            auto const qa = outward(low,mfi,x,domain,dt);
            auto const qb = outward(high,mfi,x,domain,dt);
            auto const i = domain.index(x);
            measured[i] = pb(x)-pa(x);
            auto& row = matrix[i];
            for (int d = 0; d < 3; ++d) {
                for (int sign : {-1,1}) {
                    auto y = x;
                    y[d] += sign;
                    int const f = 2*d+(sign>0);
                    double const source = (qa[f]-qb[f])/(dt*h);
                    if (d == 2) {
                        if (y[d] < domain.smallEnd(d)) y[d] = domain.bigEnd(d);
                        if (y[d] > domain.bigEnd(d)) y[d] = domain.smallEnd(d);
                    }
                    if (!domain.contains(y)) {
                        if (d == 0 && sign > 0) row.diagonal += 2;
                    } else if (a(y) != solid_cell) {
                        check(b(y) != solid_cell,"open face lost");
                        row.neighbors[row.count++] = domain.index(y);
                        ++row.diagonal;
                    } else if (b(y) != solid_cell) {
                        ++changed;
                        openings.push_back({x,d,sign});
                        opening[i] += source;
                        coupling[i] += pb(y)-pb(x);
                        auto const flux = high.flux()[d].const_array(mfi);
                        double const accepted = sign*flux(sign > 0 ? y : x);
                        check(std::abs(source+pb(y)-pb(x)-(qa[f]-accepted)/(dt*h)) < 1.e-12,
                              "opening flux and pressure correction disagree");
                        std::cout << "face," << step << ',' << x[0] << ',' << x[1] << ',' << x[2]
                                  << ',' << d << ',' << sign << ',' << qa[f] << ',' << qb[f]
                                  << ',' << accepted << ',' << pb(y)-pb(x) << '\n';
                        continue;
                    }
                    other[i] += source;
                }
            }
        }
    }
    auto const& pos = low.displacement();
    auto load = [&](Field const& values) {
        amrex::MultiFab pressure(tags.boxArray(),tags.DistributionMap(),1,1);
        pressure.setVal(0.);
        for (amrex::MFIter mfi(pressure); mfi.isValid(); ++mfi) {
            auto const p = pressure.array(mfi);
            for (amrex::BoxIterator it(mfi.validbox()); it.ok(); ++it)
                p(it()) = values[domain.index(it())];
        }
        pressure.FillBoundary(grid.periodicity());
        return integrate_loads(grid,body,pos,low.wall_velocity(),{0,pos[1],.25},tags,
                               low.velocity(),pressure,.01).pressure_force[1];
    };
    auto const p_open = solve(matrix,opening);
    auto const p_links = solve(matrix,coupling);
    auto const p_other = solve(matrix,other);
    double error = 0;
    for (int i = 0; i < size; ++i) {
        double const delta = p_open[i]+p_links[i]+p_other[i]-measured[i];
        check(std::isfinite(delta),"nonfinite pressure difference");
        error = std::max(error,std::abs(delta));
    }
    double const a = load(p_open), b = load(p_links), c = load(p_other);
    check(error < 1.e-7 && std::abs(a+b+c-force_difference) < 1.e-9,
          "independent pressure and force split");
    std::cout << "budget," << step << ',' << changed << ',' << a << ',' << b << ',' << c
              << ',' << force_difference << ',' << error << '\n';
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
    bool split = false;
    pp.query("split_flux",split);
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
    std::vector<Opening> openings;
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
        std::cout << std::setprecision(17);
        if (split) {
            if (k == steps/4+1) check_closing(high,openings,k);
            budget(low,high,grid,body,dt,k,f1-f0,openings);
        }
        std::cout << "probe," << persistent << ',' << steps << ',' << k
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
