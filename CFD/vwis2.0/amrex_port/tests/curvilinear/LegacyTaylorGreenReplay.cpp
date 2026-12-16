#include "AVWiSGeneralAdvance.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <cmath>
#include <fstream>
#include <stdexcept>

namespace {
using namespace amrex;
constexpr Real tau = 6.283185307179586476925286766559;
constexpr Real amplitude = 0.25;
constexpr Real dt = 0.002;
constexpr Real viscosity = 0.01;
constexpr int steps = 21;

void dump(std::ostream& out, MultiFab const& field, Box const& box)
{
    const DistributionMapping io(Vector<int>{ParallelDescriptor::IOProcessorNumber()});
    MultiFab gathered(BoxArray(box), io, field.nComp(), 0);
    gathered.ParallelCopy(field, 0, 0, field.nComp(), 0, 0);
    Gpu::streamSynchronize();
    if (!ParallelDescriptor::IOProcessor()) return;
    FArrayBox host(box, field.nComp(), The_Pinned_Arena());
    Gpu::dtoh_memcpy(host.dataPtr(), gathered[0].dataPtr(), host.size()*sizeof(Real));
    out << '[';
    for (Long n = 0; n < host.size(); ++n) {
        if (n) out << ',';
        out << host.dataPtr()[n];
    }
    out << ']';
}

void replay(std::string const& path)
{
    const Box domain({0,0,0}, {15,15,3});
    const RealBox unit({0,0,0}, {1,1,1});
    const int periods[3]{1,1,1};
    const Geometry geom(domain, &unit, CoordSys::cartesian, periods);
    BoxArray boxes(domain);
    boxes.maxSize(8);
    const DistributionMapping dm(boxes);
    const auto h = geom.CellSizeArray();
    MetricData metric;
    metric.define(boxes, dm, 2);
    metric.build(IdentityCoordinateMapping{}, LogicalGrid::from_cartesian_geometry(geom), geom);
    MultiFab u(boxes, dm, 3, 2), p(boxes, dm, 1, 2);
    Array<MultiFab,3> faces;
    Array<MultiFab*,3> flux{};
    Array<MultiFab const*,3> area{}, coefficients{};
    for (int d = 0; d < 3; ++d) {
        const auto layout = convert(boxes, IntVect::TheDimensionVector(d));
        faces[d].define(layout, dm, 1, 0);
        flux[d] = &faces[d];
        area[d] = &metric.face_area_vector_fc(d);
        coefficients[d] = &metric.face_gradient_metric_fc(d);
        for (MFIter mfi(faces[d]); mfi.isValid(); ++mfi) {
            const auto f = faces[d].array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real sx = std::sin(tau*(i%16)*h[0]);
                const Real sy = std::sin(tau*(j%16)*h[1]);
                const Real sx_next = std::sin(tau*((i+1)%16)*h[0]);
                const Real sy_next = std::sin(tau*((j+1)%16)*h[1]);
                f(i,j,k) = amplitude*h[2]/tau *
                    (d == 0 ? sx*(sy_next-sy) : (d == 1 ? -sy*(sx_next-sx) : 0));
            });
        }
        faces[d].OverrideSync(geom.periodicity());
    }
    for (MFIter mfi(p); mfi.isValid(); ++mfi) {
        const auto pressure = p.array(mfi);
        const auto velocity = u.array(mfi);
        const auto fx = faces[0].const_array(mfi), fy = faces[1].const_array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            pressure(i,j,k) = amplitude*amplitude/4 *
                (std::cos(2*tau*(i+0.5)*h[0])+std::cos(2*tau*(j+0.5)*h[1]));
            velocity(i,j,k,0) = (fx(i,j,k)+fx(i+1,j,k))/(2*h[1]*h[2]);
            velocity(i,j,k,1) = (fy(i,j,k)+fy(i,j+1,k))/(2*h[0]*h[2]);
            velocity(i,j,k,2) = 0;
        });
    }
    const GeneralAdvanceGeometry grid{geom, metric.cell_volume_cc(), area, coefficients};
    const GeneralVelocityBoundaryData velocity_bc{};
    const GeneralPressureBoundaryData pressure_bc{};
    GeneralAdvanceState state{flux,u,p};
    GeneralAdvanceOptions options;
    options.dt = dt;
    options.viscosity = viscosity;
    options.divergence_tolerance = 1e-10;
    std::ofstream report;
    int ready = 1;
    if (ParallelDescriptor::IOProcessor()) {
        report.open(path);
        ready = bool(report);
        report.precision(17);
        report << "{\"shape\":[16,16,4],\"dt\":" << dt << ",\"viscosity\":" << viscosity
               << ",\"amplitude\":" << amplitude << ",\"series\":[";
    }
    ParallelDescriptor::ReduceIntMin(ready);
    if (!ready) throw std::runtime_error("cannot open replay output");

    for (int n = 0; n <= steps; ++n) {
        Real divergence = 0;
        if (n) {
            const auto result = advance_general_flow(state, grid, velocity_bc, pressure_bc, options);
            if (!result.converged) throw std::runtime_error("Taylor–Green advance failed");
            divergence = result.max_divergence;
        }
        if (ParallelDescriptor::IOProcessor()) {
            if (n) report << ',';
            report << "{\"step\":" << state.step << ",\"velocity_time\":" << state.time
                   << ",\"pressure_time\":" << state.pressure_time
                   << ",\"divergence\":" << divergence << ",\"Ucat\":";
        }
        dump(report,u,domain);
        if (ParallelDescriptor::IOProcessor()) report << ",\"P\":";
        dump(report,p,domain);
        constexpr char const* fields[]{"Ucont_x", "Ucont_y", "Ucont_z"};
        for (int d = 0; d < 3; ++d) {
            auto unique_faces = convert(domain, IntVect::TheDimensionVector(d));
            unique_faces.setBig(d, unique_faces.bigEnd(d)-1);
            if (ParallelDescriptor::IOProcessor()) report << ",\"" << fields[d] << "\":";
            dump(report,faces[d],unique_faces);
        }
        if (ParallelDescriptor::IOProcessor()) report << '}';
    }
    if (ParallelDescriptor::IOProcessor()) {
        report << "]}\n";
        ready = bool(report);
    }
    ParallelDescriptor::ReduceIntMin(ready);
    if (!ready) throw std::runtime_error("cannot write replay output");
}
}

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        std::string output;
        amrex::ParmParse().get("report", output);
        replay(output);
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
