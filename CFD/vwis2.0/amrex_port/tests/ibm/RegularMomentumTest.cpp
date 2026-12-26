#include "AVWiSIBAdvance.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <stdexcept>
#include <string>

namespace {

using namespace amrex;
using namespace avwis::ibm;

void check(bool value, char const* message)
{
    if (!value) throw std::runtime_error(message);
}

void same(MultiFab const& field, MultiFab const& reference)
{
    MultiFab delta(field.boxArray(),field.DistributionMap(),field.nComp(),1);
    MultiFab::Copy(delta,field,0,0,field.nComp(),1);
    MultiFab::Subtract(delta,reference,0,0,field.nComp(),1);
    for (int n = 0; n < field.nComp(); ++n) {
        check(delta.norminf(n,1) == 0,"failed trial changed accepted values or history");
    }
}

void test()
{
    Real const h = .125;
    Surface body;
    body.points = {{-2*h,-2*h,-1},{2*h,-2*h,-1},{2*h,2*h,-1},{-2*h,2*h,-1},
                   {-2*h,-2*h,1},{2*h,-2*h,1},{2*h,2*h,1},{-2*h,2*h,1}};
    body.faces = {{0,2,1},{0,3,2},{4,5,6},{4,6,7},{0,1,5},{0,5,4},
                  {1,2,6},{1,6,5},{2,3,7},{2,7,6},{3,0,4},{3,4,7}};
    SurfaceSearch const surface(std::move(body));
    Box const domain({0,0,0},{15,15,3});
    Geometry const grid(domain,RealBox({-1.,-1.,0.},{1.,1.,.5}),CoordSys::cartesian,{0,0,1});
    BoxArray boxes(domain);
    boxes.maxSize(8);
    DistributionMapping const mapping(boxes);
    AdvanceOptions options;
    options.legacy_regular = true;
    options.legacy_cn = true;
    options.momentum_max_iterations = 1;
    Advance a(grid,boxes,mapping,surface,options), reference(grid,boxes,mapping,surface,options);
    constexpr Real dt = .005;
    a.initialize(dt);
    reference.initialize(dt);
    for (int attempt = 0; attempt < 2; ++attempt) {
        bool failed = false;
        try { a.trial(dt,{},{}); }
        catch (std::runtime_error const& e) {
            failed = std::string(e.what()).find("momentum did not converge") != std::string::npos;
        }
        check(failed && !a.has_trial(), "legacy_cn accepted an unconverged candidate");
        same(a.velocity(),reference.velocity());
        same(a.pressure(),reference.pressure());
        for (int d = 0; d < 3; ++d) same(a.flux()[d],reference.flux()[d]);
    }
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv,false);
    int status = 0;
    try { test(); }
    catch (std::exception const& e) {
        amrex::Print() << e.what() << '\n';
        status = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(status);
    amrex::Finalize();
    return status;
}
