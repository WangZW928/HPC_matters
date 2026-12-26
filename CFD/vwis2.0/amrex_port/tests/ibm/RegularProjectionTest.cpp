#include "AVWiSIBRegularProjection.H"
#include "AVWiSIBConnectivity.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace amrex;
using avwis::ibm::detail::RegularRepair;
using avwis::ibm::detail::project_regular;
using Faces = Array<MultiFab,3>;
constexpr Real h = .125;
constexpr Real dt = .005;
constexpr Real tolerance = 2.e-11;
constexpr int limit = 1200;

void check(bool valid, char const* message)
{
    if (!valid) throw std::runtime_error(message);
}

AMREX_GPU_HOST_DEVICE
int tag(int i, int j)
{
    if (i < 16 || i >= 32 || j < 12 || j >= 20) return 0;
    return (i == 16 || i == 31 || j == 12 || j == 19) ? 1 : 3;
}

AMREX_GPU_HOST_DEVICE
Real exact(int i, int j, int k)
{
    // Odd about the middle of each axis. The mean over regular cells is zero.
    return tag(i,j) ? 0. : (2*i-47)/64.+(2*j-31)/32.+(2*((k+4)%4)-3)/16.;
}

template<class F>
void reject(F&& operation, char const* expected)
{
    try {
        operation();
    } catch (std::runtime_error const& error) {
        if (std::string(error.what()).find(expected) != std::string::npos) return;
        throw;
    }
    throw std::runtime_error("regular projection accepted invalid input");
}

void connectivity(Geometry const& geometry, MultiFab const& tags)
{
    // A closed ring of forced cells encloses a regular pocket across several
    // boxes. Counting forced pressure cells would wrongly reconnect it.
    iMultiFab markers(tags.boxArray(),tags.DistributionMap(),1,0,
                      MFInfo().SetArena(The_Pinned_Arena()));
    std::vector<Array4<int const>> views(markers.local_size());
    for (MFIter mfi(markers); mfi.isValid(); ++mfi) {
        views[mfi.LocalIndex()] = markers.const_array(mfi);
        auto const t = markers.array(mfi);
        for (BoxIterator bit(mfi.validbox()); bit.ok(); ++bit) {
            auto const& p = bit();
            t(p) = tag(p[0],p[1]) == 1 ? 1 : 0;
        }
    }
    auto const host_mask = [&](int local) { return views[local]; };
    avwis::ibm::detail::require_outlet(geometry,tags,nullptr,host_mask);
    try {
        avwis::ibm::detail::require_outlet(geometry,tags,nullptr,host_mask,true);
    } catch (std::invalid_argument const& error) {
        if (std::string(error.what()).find("isolates a fluid region") != std::string::npos) return;
        throw;
    }
    throw std::runtime_error("unreachable regular pressure component was accepted");
}

void manufactured(Geometry const& geometry, MultiFab& tags, Faces& q, MultiFab& pressure)
{
    MultiFab target(tags.boxArray(),tags.DistributionMap(),1,0);
    for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const t = tags.array(mfi);
        auto const p = target.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            t(i,j,k) = tag(i,j);
            p(i,j,k) = exact(i,j,k);
        });
    }
    tags.FillBoundary(geometry.periodicity());
    for (int d = 0; d < 3; ++d) {
        for (MFIter mfi(q[d]); mfi.isValid(); ++mfi) {
            auto const face = q[d].array(mfi);
            ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                int const il = i-(d == 0);
                int const jl = j-(d == 1);
                int const kl = k-(d == 2);
                bool const boundary = il < 0 || i == 48 || jl < 0 || j == 32;
                face(i,j,k) = boundary || tag(il,jl) || tag(i,j)
                    ? 0. : dt*h*(exact(i,j,k)-exact(il,jl,kl));
            });
        }
    }
    pressure.setVal(9.);
    reject([&] { project_regular(geometry,tags,q,pressure,dt,tolerance,1); }, "did not converge");
    check(pressure.min(0) == 9. && pressure.max(0) == 9., "failure modified pressure");
    auto const result = project_regular(geometry,tags,q,pressure,dt,tolerance,limit);
    check(result.active_cells == 5632 && result.selected_area == 0. &&
          result.correction_velocity == 0. && result.projection.divergence <= tolerance,
          "wrong regular-cell count or zero-area solve");
    MultiFab::Subtract(pressure,target,0,0,1,0);
    auto const error = pressure.norminf();
    check(error < 1.e-8, "wrong manufactured pressure");
    for (auto const& f : q) check(f.norminf() < 1.e-11, "manufactured flux mismatch");
    Print() << "Regular pressure error " << error << " divergence " << result.projection.divergence << '\n';

    for (Real sign : {1.,-1.}) {
        for (auto& f : q) f.setVal(0.);
        for (MFIter mfi(q[0]); mfi.isValid(); ++mfi) {
            auto const face = q[0].array(mfi);
            ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                if (i == 0) face(i,j,k) = 2./128.;
                if (i == 48) face(i,j,k) = 1.25/128.;
                if (k == 1 && j == 15 && i == 16) face(i,j,k) = sign*.02;
                if (k == 1 && j == 15 && i == 32) face(i,j,k) = sign*.01;
                if (k == 1 && j == 16 && i == 16) face(i,j,k) = 1.e-10;
            });
        }
        // The two signal faces fall exactly on box boundaries for maxSize(8).
        // Their flux gap changes sign. The clipped face tests the strict cutoff.
        reject([&] { project_regular(geometry,tags,q,pressure,dt,tolerance,limit,
                                     RegularRepair::legacy_outlet); }, "Incompatible regular");
        auto const r = project_regular(geometry,tags,q,pressure,dt,tolerance,limit);
        check(r.faces[0].regular_to_forced == 32 && r.faces[0].forced_to_regular == 32 &&
              r.faces[1].regular_to_forced == 64 && r.faces[1].forced_to_regular == 64 &&
              !r.faces[2].regular_to_forced && !r.faces[2].forced_to_regular &&
              r.faces[0].selected == 2 && r.selected_area == 2*h*h,
              "incorrect ownership or interface area");
        check(std::abs(r.faces[0].raw_flux-sign*.01-1.e-10) < 1.e-14 &&
              std::abs(r.faces[0].clipped_flux-sign*.01) < 1.e-14 &&
              std::abs(r.faces[0].corrected_flux) < 1.e-14 &&
              std::abs(r.correction_velocity-sign*.01/(2*h*h)) < 1.e-14 &&
              r.outlet_before == 1.25 && r.projection.inlet_flux == 2. &&
              r.projection.outlet_flux == 2. && r.projection.divergence <= tolerance,
              "wrong signed flux repair or outlet balance");
    }
    // The -imm 3 branch zeroes both orientations, even for nonzero
    // predictor data. Keep forced/forced and solid/solid internal signals.
    for (int d = 0; d < 3; ++d) {
        for (MFIter mfi(q[d]); mfi.isValid(); ++mfi) {
            auto const f = q[d].array(mfi);
            ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                Real value = 0.;
                if (d == 0 && j == 15 && k == 1) {
                    if (i == 16) value = .02;
                    if (i == 32) value = .01;
                }
                if (d == 1 && i == 22 && k == 1) {
                    if (j == 12) value = -1.e-12;
                    if (j == 20) value = .01;
                }
                if (d == 2 && j == 15 && k == 1) {
                    if (i == 16) value = .03;
                    if (i == 17) value = -.04;
                }
                f(i,j,k) = value;
            });
        }
    }
    auto const zero = project_regular(geometry,tags,q,pressure,dt,tolerance,limit,
                                      RegularRepair::zero_interface);
    check(zero.selected_area == 192*h*h && zero.correction_velocity == 0. &&
          zero.outlet_change == 0. && zero.projection.divergence == 0. &&
          zero.faces[0].corrected_flux == 0. && zero.faces[1].corrected_flux == 0. &&
          std::abs(zero.faces[0].raw_flux-.01) < 1.e-14 &&
          std::abs(zero.faces[1].raw_flux+.01+1.e-12) < 1.e-14,
          "wrong zero-interface projection");
    check(q[0].norminf() == 0. && q[1].norminf() == 0. && pressure.norminf() == 0. &&
          q[2].min(0) == -.04 && q[2].max(0) == .03,
          "zero-interface projection changed the wrong faces");
}

// A small test fixture contains double arrays reordered by regular_projection.py.
// Each rank reads the same stream. Copy to the device before populating its boxes.
void load(std::ifstream& input, MultiFab& field)
{
    auto const box = field.boxArray().minimalBox();
    auto const dim = box.length();
    std::vector<double> host(box.numPts());
    check(bool(input.read(reinterpret_cast<char*>(host.data()),host.size()*sizeof(double))),
          "incomplete regular projection fixture");
    Gpu::DeviceVector<double> buffer(host.size());
    Gpu::copy(Gpu::hostToDevice,host.begin(),host.end(),buffer.begin());
    auto const* raw = buffer.data();
    for (MFIter mfi(field); mfi.isValid(); ++mfi) {
        auto const values = field.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            values(i,j,k) = raw[(k*dim[1]+j)*dim[0]+i];
        });
    }
    Gpu::streamSynchronize();
}

void probe(char const* path, Geometry const& geometry, MultiFab& tags, Faces& q, MultiFab& pressure)
{
    std::ifstream input(path,std::ios::binary);
    load(input,tags);
    tags.FillBoundary(geometry.periodicity());
    MultiFab target(tags.boxArray(),tags.DistributionMap(),1,0);
    for (int ti = 0; ti < 4; ++ti) {
        load(input,target);
        for (auto& f : q) load(input,f);
        auto const r = project_regular(geometry,tags,q,pressure,dt,tolerance,limit);
        MultiFab::Subtract(pressure,target,0,0,1,0);
        double const p_error = pressure.norminf();
        double q_error = 0;
        for (int d = 0; d < 3; ++d) {
            MultiFab expected(q[d].boxArray(),q[d].DistributionMap(),1,0);
            load(input,expected);
            MultiFab::Subtract(q[d],expected,0,0,1,0);
            q_error = std::max(q_error,q[d].norminf());
        }
        auto const& p = r.projection;
        Print() << std::setprecision(17) << "REGULAR_STEP " << ti << ' ' << p_error << ' '
                << q_error << ' ' << p.divergence << ' ' << p.iterations << ' '
                << r.net_before_solve << ' ' << r.outlet_change << ' ' << r.correction_velocity << '\n';
        check(p_error < 1.e-8 && q_error < 1.e-11 && p.divergence <= tolerance,
              "regular projection disagrees with native trace");
        check(r.active_cells == 5792 && r.selected_area == 1.25 &&
              std::abs(p.outlet_flux-2.) < 1.e-12 && std::abs(p.inlet_flux-2.) < 1.e-12,
              "unexpected native channel or IBM budget");
        for (int d = 0; d < 3; ++d) {
            auto const& f = r.faces[d];
            int const count = d == 2 ? 0 : 40;
            check(f.regular_to_forced == count && f.forced_to_regular == count &&
                  f.selected == (d == 0 ? 80 : 0), "incorrect native interface ownership");
        }
    }
    check(input.peek() == std::char_traits<char>::eof(), "trailing projection fixture bytes");
}

void run(char const* path, int block)
{
    Box const domain({0,0,0},{47,31,3});
    RealBox const bounds({-2.,-2.,0.},{4.,2.,.5});
    Geometry const geometry(domain,bounds,CoordSys::cartesian,{0,0,1});
    BoxArray boxes(domain);
    boxes.maxSize(block);
    DistributionMapping const mapping(boxes);
    MultiFab tags(boxes,mapping,1,1), pressure(boxes,mapping,1,1);
    Faces q;
    for (int d = 0; d < 3; ++d) {
        q[d].define(convert(boxes,IntVect::TheDimensionVector(d)),mapping,1,1);
    }
    connectivity(geometry,tags);
    manufactured(geometry,tags,q,pressure);
    if (path) probe(path,geometry,tags,q,pressure);
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv,false);
    int result = 0;
    try {
        if (argc > 2) throw std::invalid_argument("Use at most one regular projection fixture");
        if (argc == 2) run(argv[1],8);
        else {
            run(nullptr,8);
            run(nullptr,16);
        }
    } catch (std::exception const& e) {
        amrex::Print() << e.what() << '\n';
        result = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(result);
    amrex::Finalize();
    return result;
}
