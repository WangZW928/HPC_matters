#include "AVWiSGeneralAdvance.H"
#include "AVWiSGeneralMomentum.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_Print.H>
#include <cmath>
#include <iomanip>
#include <stdexcept>

namespace {
using namespace amrex;
constexpr int n = 8;
constexpr Real h = 1.0/n;
constexpr Real wave = 6.2831853071795864769;
constexpr Real end_time = 0.25;

enum class Method { Joint, CN, BDF2 };
struct Errors { Real velocity, pressure, layer_pressure; };

// Uniform accelerating flow u=(0.1 exp(t),0,0) and p=0.02 exp(-t) sin(2 pi y).
// Sample the continuous gradient on faces. The centered difference has symbol
// 2 sin(pi h)/h, so use the exact fixed-grid pressure response for time errors.
void pressure_mode(MultiFab& p, Real time)
{
    Real const amplitude = 0.02*std::exp(-time)*wave*h/(2*std::sin(wave*h/2));
    for (MFIter it(p); it.isValid(); ++it) {
        auto const a = p.array(it);
        ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            a(i,j,k) = amplitude*std::sin(wave*(j+0.5)*h);
        });
    }
}

Errors measure(Method method, int steps)
{
    Box const domain(IntVect(0),IntVect(n-1));
    RealBox const unit({0,0,0},{1,1,1});
    int const periodic[3]{1,1,1};
    Geometry const geom(domain,&unit,CoordSys::cartesian,periodic);
    BoxArray cells(domain);
    cells.maxSize(4);
    DistributionMapping const dm(cells);
    MetricData metric;
    metric.define(cells,dm,2);
    metric.build(IdentityCoordinateMapping{},LogicalGrid::from_cartesian_geometry(geom),geom);
    auto const native = build_vwis_face_metrics(metric);
    GeneralAdvanceGeometry grid{geom,metric.cell_volume_cc(),{},{},
                                method == Method::Joint ? nullptr : &native};
    MultiFab u(cells,dm,3,2), p(cells,dm,1,1), sample(cells,dm,1,0);
    u.setVal(0);
    u.setVal(0.1,0,1,2);
    pressure_mode(p,0);
    p.FillBoundary(geom.periodicity());
    sample.setVal(0);
    Array<MultiFab,3> flux, source;
    Array<MultiFab const*,3> force{};
    GeneralAdvanceState state{{},u,p};
    for (int d=0; d<3; ++d) {
        auto const layout = convert(cells,IntVect::TheDimensionVector(d));
        flux[d].define(layout,dm,1,0);
        source[d].define(layout,dm,1,0);
        flux[d].setVal(d == 0 ? 0.1*h*h : 0);
        source[d].setVal(0);
        state.flux[d] = &flux[d];
        force[d] = &source[d];
        grid.face_area[d] = &metric.face_area_vector_fc(d);
        grid.face_coefficients[d] = &metric.face_gradient_metric_fc(d);
    }
    GeneralAdvanceOptions opt;
    opt.dt = end_time/steps;
    opt.viscosity = 0.01;
    opt.relative_tolerance = 1e-12;
    opt.absolute_tolerance = 1e-15;
    opt.divergence_tolerance = 1e-10;
    opt.pressure = {500,1e-12,1e-16};
    bool const bdf = method == Method::BDF2;
    if (bdf) opt.vwis_time_scheme = VWiSTimeScheme::BDF2;
    VWiSIncrementalHistory history;
    Real weight = 0;
    for (int s=1; s<=steps; ++s) {
        // Native BDF2 uses a single CN startup.
        Real const t = (bdf && s>1 ? Real(s) : s-0.5)*opt.dt;
        source[0].setVal(h*h*0.1*std::exp(t));
        Real const scale = h*h*0.02*wave*std::exp(-t);
        for (MFIter it(source[1]); it.isValid(); ++it) {
            auto const f = source[1].array(it);
            ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                f(i,j,k) = scale*std::cos(wave*j*h);
            });
        }
        GeneralAdvanceResult const result = method == Method::Joint
            ? advance_general_flow(state,grid,{},{},opt,force)
            : advance_vwis_incremental_flow(state,grid,{},opt,history,force);
        if (!result.converged || !(result.max_divergence <= 1e-10) ||
            state.step != s || state.time != s*opt.dt || state.pressure_time != t ||
            result.pressure_time != t || !p.is_finite() || !u.is_finite())
            throw std::runtime_error("Temporal MMS advance, time layer or divergence failed");
        // Compare all pressures at T/2, interpolating the two bracketing CN midpoints.
        if (s == steps/2 || (!bdf && s == steps/2+1)) {
            Real const w = bdf ? 1 : 0.5;
            MultiFab::Saxpy(sample,w,p,0,0,1,0);
            weight += w;
        }
    }
    if (weight != 1) throw std::runtime_error("Missing pressure sample");
    // Compare at the solver's own pressure time as well. Joint pressure
    // can be exact to the solver tolerance here; don't fit a slope to noise.
    MultiFab exact(cells,dm,1,0);
    pressure_mode(exact,state.pressure_time);
    MultiFab::Subtract(p,exact,0,0,1,0);
    Real const layer_error = p.norm2(0)/std::sqrt(Real(n*n*n));
    pressure_mode(p,end_time/2);
    MultiFab::Subtract(sample,p,0,0,1,0);
    u.plus(-0.1*std::exp(end_time),0,1,0);
    Real const count = n*n*n;
    Real usq = 0;
    for (int d=0; d<3; ++d) usq += std::pow(u.norm2(d),2);
    return {std::sqrt(usq/count),sample.norm2(0)/std::sqrt(count),layer_error};
}

void audit(Method method, char const* label)
{
    Errors previous{};
    for (int steps : {4,8,16,32,64}) {
        Errors const e = measure(method,steps);
        Print() << std::setprecision(14) << "TemporalMMS " << label << " steps=" << steps
                << " u_rms=" << e.velocity << " p_rms=" << e.pressure
                << " p_layer_rms=" << e.layer_pressure << '\n';
        if (!(e.velocity > 0 && e.pressure > 0 && std::isfinite(e.velocity+e.pressure)))
            throw std::runtime_error("Invalid temporal error");
        if (!(e.layer_pressure >= 0 && e.layer_pressure <= 0.02*std::pow(end_time/steps,2)))
            throw std::runtime_error("Pressure error at native layer exceeded quadratic envelope");
        if (steps > 4) {
            Real const pu = std::log2(previous.velocity/e.velocity);
            Real const pp = std::log2(previous.pressure/e.pressure);
            Print() << "orders u=" << pu << " p=" << pp << '\n';
            // The 4-step BDF2 midpoint immediately follows the CN startup.
            // Record that pair too, but assess asymptotic order on 8..64 steps.
            bool const startup = method == Method::BDF2 && steps == 8;
            if (!(pu >= 1.8 && pu <= 2.2 && pp >= 1.8 && (startup || pp <= 2.2)))
                throw std::runtime_error("Temporal MMS outside second-order range");
        }
        previous = e;
    }
}
}

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        audit(Method::Joint,"joint");
        audit(Method::CN,"cn");
        audit(Method::BDF2,"bdf2");
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
