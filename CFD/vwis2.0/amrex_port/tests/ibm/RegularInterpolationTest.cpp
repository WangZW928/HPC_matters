#include "AVWiSIBRegularInterpolation.H"

#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <vector>

namespace {

using namespace amrex;
using namespace avwis::ibm;
using avwis::ibm::detail::initialize_regular;
using avwis::ibm::detail::recover_regular;
using avwis::ibm::detail::regular_stencil;
using Faces = Array<MultiFab,3>;
constexpr Real h = .125;
constexpr Real limit = 2.e-13;

void check(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

void stencil_test()
{
    IntVect const p{0,0,0};
    FArrayBox tags(grow(Box(p,p),1),1,The_Cpu_Arena());
    auto const t = tags.array();
    for (BoxIterator b(tags.box()); b.ok(); ++b) t(b()) = regular_cell;
    t(p) = forced_cell;
    Vec const spacing{.25,.5,.125};
    for (Vec ray : {Vec{.01,.02,.04},Vec{-.1,.02,.001},Vec{-.01,-.1,.01}}) {
        auto const s = regular_stencil(p,spacing,ray,tags.const_array());
        check(s.method == ImageMethod::triangle, "missing oblique image");
        for (int d = 0; d < 3; ++d) {
            Real x = 0;
            for (int n = 0; n < 3; ++n) x += s.weights[n]*s.donors[n][d]*spacing[d];
            check(std::abs(x-ray[d]*(s.sc/s.sb-1)) < limit,"incorrect anisotropic image");
        }
    }
    // The first axial triangle includes two zero-weight vertices. The
    // legacy rule rejects a non-fluid vertex even when its weight is zero.
    Vec const axial{.1,0,0};
    auto const s = regular_stencil(p,spacing,axial,tags.const_array());
    check(s.method == ImageMethod::triangle && s.weights[0] == 0, "wrong axial triangle");
    t(s.donors[0]) = forced_cell;
    auto const rejected = regular_stencil(p,spacing,axial,tags.const_array());
    check(rejected.method == ImageMethod::wall_value && rejected.sc == s.sc, "reselected a donor");
}

void manufactured(Geometry const& geometry, MultiFab& tags, MultiFab& u, Faces& q)
{
    Surface body;
    body.points = {{-h,-h,-1},{0,-h,-1},{0,0,-1},{-h,0,-1},
                   {-h,-h,1},{0,-h,1},{0,0,1},{-h,0,1}};
    body.faces = {{0,2,1},{0,3,2},{4,5,6},{4,6,7},{0,1,5},{0,5,4},
                  {1,2,6},{1,6,5},{2,3,7},{2,7,6},{3,0,4},{3,4,7}};
    SurfaceSearch const surface(std::move(body));
    for (auto& face : q) face.setVal(2*h*h);
    tags.setVal(0);
    u.setVal(3);
    for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const t = tags.array(mfi);
        auto const v = u.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            if (i == 15 && j == 15) t(i,j,k) = 3;
            else if (i >= 14 && i <= 16 && j >= 14 && j <= 16) t(i,j,k) = 1;
            v(i,j,k,0) = (i-14)*3;
            if (i == 0 && j == 0 && k == 0) t(i,j,k) = 1;
        });
    }
    tags.FillBoundary(geometry.periodicity());
    bool failed = false;
    try { initialize_regular(geometry,tags,q,u,surface); }
    catch (std::runtime_error const&) { failed = true; }
    check(failed && u.norminf(1) == 3 && q[0].min(0) == 2*h*h, "invalid boundary mask accepted");
    for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const t = tags.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            if (i == 0 && j == 0 && k == 0) t(i,j,k) = 0;
        });
    }
    tags.FillBoundary(geometry.periodicity());
    auto const counts = initialize_regular(geometry,tags,q,u,surface);
    check(counts.triangles+counts.rejected == 32, "wrong manufactured count");
    MultiFab error(tags.boxArray(),tags.DistributionMap(),1,0);
    for (int step = 0; step < 2; ++step) {
        if (step) {
            for (auto& face : q) face.setVal(-h*h);
            recover_regular(geometry,tags,q,u);
        }
        for (MFIter mfi(u); mfi.isValid(); ++mfi) {
            auto const e = error.array(mfi);
            auto const v = u.const_array(mfi);
            auto const f = q[0].const_array(mfi);
            ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                Real err = 0;
                if (j == 15 && i == 15) err = std::abs(v(i,j,k,0));
                if (j == 15 && i == 16) {
                    // sb = h/2, sc = 3h/2, donor x velocity = 9, solid seed = 3.
                    err = std::abs(v(i,j,k,0)-3)+std::abs(v(i,j,k,1)-1)+std::abs(v(i,j,k,2)-1);
                    if (!step) err += std::abs(f(i,j,k)-3*h*h);
                }
                if (j == 15 && i == 17) err = std::abs(v(i,j,k,0)-(step ? -1. : 4.));
                e(i,j,k) = err;
            });
        }
        check(error.norminf() < limit, "incorrect manufactured interpolation, flux or recovery");
    }
}

std::vector<Real> load(std::ifstream& in, MultiFab& field, int component = 0)
{
    auto const box = field.boxArray().minimalBox();
    auto const dim = box.length();
    std::vector<Real> host(box.numPts());
    check(bool(in.read(reinterpret_cast<char*>(host.data()),host.size()*sizeof(Real))),"truncated fixture");
    Gpu::DeviceVector<Real> buffer(host.size());
    Gpu::copy(Gpu::hostToDevice,host.begin(),host.end(),buffer.begin());
    auto const data = buffer.data();
    for (MFIter mfi(field); mfi.isValid(); ++mfi) {
        auto const out = field.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            out(i,j,k,component) = data[(k*dim[1]+j)*dim[0]+i];
        });
    }
    Gpu::streamSynchronizeAll();
    return host;
}

double difference(std::ifstream& in, MultiFab const& field)
{
    MultiFab expected(field.boxArray(),field.DistributionMap(),1,0);
    double diff = 0;
    for (int n = 0; n < field.nComp(); ++n) {
        load(in,expected);
        MultiFab::Subtract(expected,field,n,0,1,0);
        check(!expected.contains_nan() && !expected.contains_inf(), "nonfinite field discrepancy");
        diff = std::max(diff,expected.norminf());
    }
    return diff;
}

// Verify the actual first-plane addresses, weights, and wall coefficients.
// The original uniform seed on its own cannot distinguish coincident samples.
void compare_stencils(std::ifstream& in, SurfaceSearch const& surface, Box const& domain,
                      std::vector<Real> const& tags)
{
    BaseFab<int> old_tags(grow(domain,2),1,The_Cpu_Arena());
    FArrayBox current(grow(domain,1),1,The_Cpu_Arena());
    auto const t = old_tags.array();
    for (BoxIterator bit(old_tags.box()); bit.ok(); ++bit) {
        auto const p = bit();
        int const id = (((p[2]+4)%4)*32+p[1])*48+p[0];
        t(p) = p[0] >= 0 && p[0] < 48 && p[1] >= 0 && p[1] < 32 ? int(tags[id]) : -2;
        if (current.box().contains(p)) current.array()(p) = t(p);
    }
    int mismatched = 0, changed = 0;
    double wall_error = 0, weight_error = 0, baseline_error = 0;
    for (int n = 0; n < 144; ++n) {
        std::array<double,21> row;
        check(bool(in.read(reinterpret_cast<char*>(row.data()),row.size()*sizeof(double))),"truncated stencil");
        IntVect const p{int(row[0]),int(row[1]),int(row[2])};
        check(domain.contains(p) && t(p) == forced_cell, "wrong forced point");
        Vec const center{-2+(p[0]+.5)*h,-2+(p[1]+.5)*h,(p[2]+.5)*h};
        auto const hit = surface.nearest(center);
        Vec arm{};
        for (int d = 0; d < 3; ++d) {
            arm[d] = center[d]-hit.point[d];
            wall_error = std::max(wall_error,std::abs(hit.point[d]-row[5+d]));
        }
        auto const s = regular_stencil(p,{h,h,h},arm,current.const_array());
        wall_error = std::max({wall_error,std::abs(s.sb-row[3]),std::abs(s.sc-row[4])});
        for (int m = 0; m < 3; ++m) {
            for (int d = 0; d < 3; ++d) mismatched += s.donors[m][d] != int(row[8+4*m+d]);
            weight_error = std::max(weight_error,std::abs(s.weights[m]-row[11+4*m]));
        }
        auto const baseline = make_image_stencil(p,{h,h,h},arm,hit.normal,old_tags.const_array());
        double const error = std::abs(baseline.wall_ratio-row[20]);
        changed += error > limit;
        baseline_error = std::max(baseline_error,error);
    }
    Print() << std::setprecision(17) << "IBM_STENCILS " << mismatched << ' ' << wall_error << ' '
            << weight_error << ' ' << changed << ' ' << baseline_error << '\n';
    check(!mismatched && wall_error < limit && weight_error < limit, "original stencil mismatch");
}

void replay(char const* path, char const* ucd, Geometry const& geometry,
            MultiFab& tags, MultiFab& u, Faces& q)
{
    std::ifstream in(path,std::ios::binary);
    SurfaceSearch const surface(read_ucd(ucd));
    auto const host = load(in,tags);
    tags.FillBoundary(geometry.periodicity());
    for (int n = 0; n < 3; ++n) load(in,u,n);
    for (auto& f : q) load(in,f);
    auto const counts = initialize_regular(geometry,tags,q,u,surface);
    double const error = difference(in,u);
    double flux_error = 0;
    for (auto const& f : q) flux_error = std::max(flux_error,difference(in,f));
    Print() << std::setprecision(17) << "IBM_INITIAL " << counts.triangles << ' ' << counts.rejected
            << ' ' << error << ' ' << flux_error << '\n';
    double recovery_error = 0;
    for (int ti = 0; ti < 4; ++ti) {
        for (auto& f : q) load(in,f);
        recover_regular(geometry,tags,q,u);
        auto const delta = difference(in,u);
        Print() << std::setprecision(17) << "IBM_RECOVERY " << ti << ' ' << delta << '\n';
        recovery_error = std::max(recovery_error,delta);
    }
    compare_stencils(in,surface,geometry.Domain(),host);
    check(in.peek() == std::char_traits<char>::eof(), "unexpected fixture tail");
    check(counts.triangles == 112 && counts.rejected == 32 && error < limit &&
          flux_error < limit && recovery_error < limit, "native interpolation or recovery mismatch");
}

void run(int argc, char** argv)
{
    check(argc == 1 || argc == 3, "usage: avwis_ibm_regular_interpolation [fixture cylinder.ucd]");
    stencil_test();
    Box const domain({0,0,0},{47,31,3});
    Geometry const geometry(domain,RealBox({-2.,-2.,0.},{4.,2.,.5}),CoordSys::cartesian,{0,0,1});
    BoxArray boxes(domain);
    boxes.maxSize(8);
    DistributionMapping const mapping(boxes);
    MultiFab tags(boxes,mapping,1,1), u(boxes,mapping,3,1);
    Faces q;
    for (int d = 0; d < 3; ++d) q[d].define(convert(boxes,IntVect::TheDimensionVector(d)),mapping,1,1);
    manufactured(geometry,tags,u,q);
    if (argc == 3) replay(argv[1],argv[2],geometry,tags,u,q);
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv,false);
    int result = 0;
    try { run(argc,argv); }
    catch (std::exception const& e) {
        amrex::Print() << e.what() << '\n';
        result = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(result);
    amrex::Finalize();
    return result;
}
