#include "AVWiSIBMapped.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_GpuMemory.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

using namespace amrex;
using namespace avwis::ibm;
using Faces = Array<MultiFab,3>;

constexpr double dt = 0.025;
constexpr double h = 0.25;
constexpr double tolerance = 1.e-10;
constexpr double pi = 3.14159265358979323846;

void check(bool valid, char const* message)
{
    if (!valid) throw std::runtime_error(message);
}

template<class Call>
void rejected(Call const& call, char const* diagnostic)
{
    int caught = 0;
    try {
        call();
    } catch (std::exception const& error) {
        caught = std::string(error.what()).find(diagnostic) != std::string::npos;
        if (!caught) Print() << error.what() << '\n';
    }
    ParallelDescriptor::ReduceIntMin(caught);
    check(caught != 0,diagnostic);
}

void append_box(Surface& mesh, double a)
{
    int const offset = int(mesh.points.size());
    mesh.points.insert(mesh.points.end(),{{-a,-a,-a},{a,-a,-a},{a,a,-a},{-a,a,-a},
                                         {-a,-a,a},{a,-a,a},{a,a,a},{-a,a,a}});
    Surface const box{{},{{0,2,1},{0,3,2},{4,5,6},{4,6,7},{0,1,5},{0,5,4},
                          {1,2,6},{1,6,5},{2,3,7},{2,7,6},{3,0,4},{3,4,7}}};
    for (auto triangle : box.faces) {
        for (int& index : triangle) index += offset;
        mesh.faces.push_back(triangle);
    }
}

// Independent scalar oracle. The cube straddles the periodic seam. Analytic
// node positions determine all areas, center spacings, tags and volumes.
struct Exact {
    double stretch;

    double y(int j) const { return -2+h*j+(2*stretch/pi)*std::sin(pi*j/8); }
    double dy(int j) const { return y(j+1)-y(j); }
    double yc(int j) const { return 0.5*(y(j)+y(j+1)); }

    Vec center(IntVect const& c) const
    {
        return {-2+h*(c[0]+0.5),yc(c[1]),h*((c[2]+8)%8+0.5)};
    }

    bool solid(IntVect const& c) const
    {
        auto const xyz = center(c);
        return std::abs(xyz[0]) < 0.48 && std::abs(xyz[1]) < 0.48 &&
               std::min(xyz[2],2-xyz[2]) < 0.48;
    }

    int tag(IntVect const& c) const
    {
        if (solid(c)) return 3;
        auto const stencil = grow(Box(c,c),1);
        for (BoxIterator neighbor(stencil); neighbor.ok(); ++neighbor) {
            if (solid(neighbor())) return 1;
        }
        return 0;
    }

    double pressure(IntVect const& c) const
    {
        if (solid(c)) return 0;
        auto const xyz = center(c);
        return 0.29+0.08*xyz[0]+0.17*xyz[1]*xyz[1]-0.30*std::cos(pi*xyz[2])
               +0.02*xyz[0]*xyz[1];
    }

    double flux(IntVect const& c, int d) const
    {
        return d == 0 && yc(c[1]) > 0.8 ? 0.7*h*dy(c[1]) : 0;
    }

    double predicted(IntVect const& right, int d, bool poison) const
    {
        auto left = right;
        --left[d];
        double const target = flux(right,d);
        if (d == 0 && right[0] == 0) return target;
        if ((d == 1 && (right[1] == 0 || right[1] == 16)) || solid(left) || solid(right)) {
            return poison ? 0.73 : 0;
        }
        double const area = d == 1 ? h*h : h*dy(right[1]);
        if (d == 0 && right[0] == 16) return target-dt*area*pressure(left)/(0.5*h);
        double const distance = d == 1 ? yc(right[1])-yc(left[1]) : h;
        return target+dt*area*(pressure(right)-pressure(left))/distance;
    }
};

FArrayBox snapshot(FArrayBox const& device)
{
    FArrayBox copy(device.box(),device.nComp(),The_Pinned_Arena());
    Gpu::dtoh_memcpy(copy.dataPtr(),device.dataPtr(),std::size_t(device.size())*sizeof(Real));
    return copy;
}

void fill(Faces& input, MultiFab const& tags, Exact const& exact)
{
    for (int d = 0; d < 3; ++d) {
        input[d].define(convert(tags.boxArray(),IntVect::TheDimensionVector(d)),
                        tags.DistributionMap(),1,1);
        for (MFIter mfi(input[d]); mfi.isValid(); ++mfi) {
            FArrayBox copy(mfi.fabbox(),1,The_Pinned_Arena());
            auto const q = copy.array();
            for (BoxIterator bit(mfi.fabbox()); bit.ok(); ++bit) {
                q(bit()) = mfi.validbox().contains(bit()) ? exact.predicted(bit(),d,true) : -9;
            }
            Gpu::htod_memcpy(input[d][mfi].dataPtr(),copy.dataPtr(),std::size_t(copy.size())*sizeof(Real));
        }
    }
}

void compare(MultiFab const& a, MultiFab const& b, int ng, double bound)
{
    MultiFab delta(a.boxArray(),a.DistributionMap(),1,ng);
    MultiFab::Copy(delta,a,0,0,1,ng);
    MultiFab::Subtract(delta,b,0,0,1,ng);
    check(!delta.contains_nan(0,1,ng) && delta.norminf(0,ng) <= bound,
          "field mismatch after rollback or against Cartesian projection");
}

void verify(MetricData const& metric, MultiFab const& tags, MultiFab const& pressure,
            Faces const& flux, ProjectionReport const& report, Exact const& exact, int block)
{
    double coord = 0, pressure_error = 0, face_error = 0, initial = 0, final = 0;
    int counts[3]{};
    for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const centers = snapshot(metric.cell_center_coordinates_cc()[mfi]);
        auto const mask = snapshot(tags[mfi]);
        auto const p = snapshot(pressure[mfi]);
        FArrayBox const q[]{snapshot(flux[0][mfi]),snapshot(flux[1][mfi]),snapshot(flux[2][mfi])};
        for (BoxIterator bit(mfi.validbox()); bit.ok(); ++bit) {
            auto const c = bit();
            auto const xyz = exact.center(c);
            int const tag = exact.tag(c);
            counts[0] += mask(c) != tag;
            counts[1] += tag == 3;
            counts[2] += tag == 1;
            pressure_error = std::max(pressure_error,std::abs(p(c)-exact.pressure(c)));
            double before = 0, after = 0;
            for (int d = 0; d < 3; ++d) {
                coord = std::max(coord,std::abs(centers(c,d)-xyz[d]));
                auto high = c;
                ++high[d];
                for (auto const& face : {c,high}) {
                    face_error = std::max(face_error,std::abs(q[d](face)-exact.flux(face,d)));
                }
                before += exact.predicted(c,d,false)-exact.predicted(high,d,false);
                after += q[d](c)-q[d](high);
            }
            if (tag == 3) continue;
            double const volume = h*h*exact.dy(c[1]);
            initial = std::max(initial,std::abs(before)/volume);
            final = std::max(final,std::abs(after)/volume);
        }
    }
    ParallelDescriptor::ReduceIntSum(counts,3);
    ParallelDescriptor::ReduceRealMax(coord);
    ParallelDescriptor::ReduceRealMax(pressure_error);
    ParallelDescriptor::ReduceRealMax(face_error);
    ParallelDescriptor::ReduceRealMax(initial);
    ParallelDescriptor::ReduceRealMax(final);
    double inlet = 0;
    for (int j = 0; j < 16; ++j) inlet += 8*exact.flux({0,j,0},0);
    Print() << "Mapped IBM y_stretch=" << exact.stretch << " block=" << block
            << " solid=" << counts[1] << " forced=" << counts[2] << " center_err=" << coord
            << " p_err=" << pressure_error << " q_err=" << face_error
            << " wall_err=" << report.wall_flux_error << " div_initial=" << initial
            << " div_final=" << final << " inlet=" << report.inlet_flux
            << " outlet=" << report.outlet_flux << '\n';
    check(counts[0] == 0 && counts[1] == (exact.stretch == 0 ? 64 : 96) && coord < 5.e-14,
          "wrong physical centers, periodic seam or stretched-grid tags");
    check(initial > 0.1 && std::abs(initial-report.initial_divergence) < 2.e-12 &&
          final <= tolerance && std::abs(final-report.divergence) < 1.e-14,
          "physical-volume divergence mismatch");
    check(pressure_error < 3.e-9 && face_error < 1.e-10 && report.wall_flux_error == 0,
          "mapped manufactured pressure or face flux mismatch");
    check(inlet > 0 && std::abs(report.inlet_flux-inlet) < 1.e-12 &&
          std::abs(report.outlet_flux-inlet) < 1.e-9,"inlet or outlet imbalance");
}

void run(double stretch, int block)
{
    Box const domain({0,0,0},{15,15,7});
    RealBox const logical_box({-2.,-2.,0.},{2.,2.,2.});
    Geometry const grid(domain,logical_box,CoordSys::cartesian,{0,0,1});
    auto const logical = LogicalGrid::from_cartesian_geometry(grid);
    BoxArray cells(domain);
    cells.maxSize(block);
    DistributionMapping const mapping(cells);
    MetricData metric;
    metric.define(cells,mapping);
    AnalyticOrthogonalMappingParameters params;
    params.stretch[1] = stretch;
    if (stretch == 0) metric.build(IdentityCoordinateMapping{},logical,grid);
    else metric.build(AnalyticOrthogonalCoordinateMapping(params),logical,grid);

    Surface mesh;
    append_box(mesh,0.48);
    SurfaceSearch const cube(std::move(mesh));
    MappedProjection const projection(grid,metric,metric.epoch(),cube);
    auto const& tags = projection.tags();
    Exact const exact{stretch};
    MultiFab pressure(cells,mapping,1,1), reference(cells,mapping,1,1);
    pressure.setVal(7);
    reference.setVal(7);
    Faces flux, backup;
    fill(flux,tags,exact);
    fill(backup,tags,exact);
    rejected([&] { projection.project(flux,pressure,dt,tolerance,1); },"did not converge");
    compare(pressure,reference,1,0);
    for (int d = 0; d < 3; ++d) compare(flux[d],backup[d],1,0);

    auto const report = projection.project(flux,pressure,dt,tolerance,500);
    verify(metric,tags,pressure,flux,report,exact,block);
    if (stretch == 0) {
        project(grid,tags,backup,reference,{},dt,tolerance,500);
        compare(pressure,reference,0,1.e-12);
        for (int d = 0; d < 3; ++d) compare(flux[d],backup[d],0,1.e-13);
        return;
    }
    if (block != 4) return;
    auto build = [&](SurfaceSearch const& body) {
        MappedProjection const candidate(grid,metric,metric.epoch(),body);
    };
    Surface tiny;
    append_box(tiny,0.05);
    rejected([&] { build(SurfaceSearch(tiny)); },"resolved interior body");
    Surface cavity;
    append_box(cavity,0.74);
    append_box(cavity,0.21);
    rejected([&] { build(SurfaceSearch(cavity)); },"isolates a fluid region");
    Surface const sheet{{{0,0,0},{0,1,0},{0,0,1}},{{0,1,2}}};
    rejected([&] { build(SurfaceSearch(sheet)); },"stationary closed body");
    metric.rebuild(AnalyticShearCoordinateMapping(params,0.08),logical,grid);
    rejected([&] { projection.project(flux,pressure,dt,tolerance,500); },"current built metric epoch");
    rejected([&] { build(cube); },"requires an orthogonal");
    params.stretch[0] = 0.12;
    metric.rebuild(AnalyticOrthogonalCoordinateMapping(params),logical,grid);
    rejected([&] { build(cube); },"only unscaled orthogonal y");
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        run(0,4);
        run(0.35,4);
        run(0.35,8);
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(status);
    amrex::Finalize();
    return status;
}
