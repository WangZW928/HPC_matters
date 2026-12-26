#include "MappedReference.H"

#include "AVWiSIBAdvance.H"
#include "AVWiSIBInterpolation.H"
#include "AVWiSIBOpenSweep.H"

#include <array>

namespace {

using namespace mapped_test;
namespace sweep = avwis::ibm::detail;

void check_advection()
{
    // The weighted advector can reverse sign relative to the raw trace.
    // Check both incident cells independently in that case too.
    for (Real const beta : {1.e-12,0.125,0.5,0.875,1.}) {
        for (Real const speed : {-0.75,0.,0.75}) {
            for (Real const wall : {-1.,0.,1.}) {
                Real const advector = (1-beta)*wall+beta*speed;
                for (int n = 0; n < 3; ++n) {
                    Real const a = 2-n, b = -0.25-n;
                    Real const exact = advector >= 0 ? a*advector : b*advector;
                    Real const left = sweep::sweep_advection(speed,wall,beta,1,a,b);
                    Real const right = sweep::sweep_advection(speed,wall,beta,-1,b,a);
                    check(left == right && std::abs(left-exact) < 1.e-15,
                          "unequal or incorrectly upwinded face momentum");
                }
            }
        }
    }
}

void check_transfer(Geometry const& grid, BoxArray const& boxes, DistributionMapping const& dm,
                    bool accelerating)
{
    // Three releases, one cover. The first three sources have 5, 4, 5
    // recipients, the last has 6. Contributions overlap across both
    // processor boundaries and the periodic z seam.
    std::array<IntVect,4> const changed{{{7,7,0},{8,7,0},{8,8,0},{4,4,7}}};
    std::array<int,4> const counts{{5,4,5,6}};
    auto const index = [&](IntVect p) {
        p[2] = (p[2]+8)%8;
        for (int n = 0; n < 4; ++n) if (p == changed[n]) return n;
        return -1;
    };
    MultiFab old(boxes,dm,1,1), mask(boxes,dm,1,1), distance(boxes,dm,1,1);
    MultiFab velocity(boxes,dm,3,0), start(boxes,dm,3,1), scratch(boxes,dm,3,2);
    GpuArray<Real,3> const wall{{0.5,-1,2}};
    GpuArray<Real,3> const previous = accelerating ? GpuArray<Real,3>{{-1,2,4}} : wall;
    old.setVal(regular_cell);
    mask.setVal(regular_cell);
    distance.setVal(1);
    for (int n = 0; n < 3; ++n) {
        velocity.setVal(wall[n]+n+1,n,1,0);
        start.setVal(wall[n]+n+1,n,1,0);
    }
    for (int a = 0; a < 4; ++a) {
        Box const region(changed[a],changed[a]);
        if (a == 1) mask.setVal(solid_cell,region,0,1,0);
        else old.setVal(solid_cell,region,0,1,0);
        if (a == 0 || a == 3) distance.setVal(a == 0 ? h/2 : 0,region,0,1,0);
        for (int n = 0; n < 3; ++n) {
            start.setVal(a == 1 ? wall[n] : wall[n]-(a+1)*(n+1),region,n,1,0);
        }
    }
    old.FillBoundary(grid.periodicity());
    mask.FillBoundary(grid.periodicity());
    distance.FillBoundary(grid.periodicity());
    sweep::transfer_sweep_momentum(grid,old,mask,velocity,start,scratch,previous,wall);
    double error = 0;
    double balance[3]{};
    for (MFIter mfi(start); mfi.isValid(); ++mfi) {
        auto const data = snapshot(start[mfi]);
        auto const u = data.const_array();
        for (BoxIterator bit(mfi.validbox()); bit.ok(); ++bit) {
            auto const p = bit();
            int const a = index(p);
            for (int n = 0; n < 3; ++n) {
                double expected = n+1;
                if (a >= 0) {
                    expected = a == 1 ? 0 : -(a+1)*(n+1);
                } else {
                    for (int r = 0; r < 4; ++r) {
                        auto const delta = p-changed[r];
                        int const z = std::abs(delta[2]);
                        if (std::abs(delta[0])+std::abs(delta[1])+std::min(z,8-z) == 1) {
                            double const amount = r == 1 ? (wall[n]+n+1)-previous[n] : (r+1)*(n+1);
                            expected += amount/counts[r];
                        }
                    }
                }
                double const real = u(p,n)-wall[n];
                error = std::max(error,std::abs(real-expected));
                // Form the laboratory sum directly, without using the
                // relative contribution or the number of recipients.
                balance[n] += (a == 1 ? 0 : u(p,n)) - (a < 0 || a == 1 ? wall[n]+n+1 : 0);
            }
        }
    }
    ParallelDescriptor::ReduceRealSum(balance,3);
    ParallelDescriptor::ReduceRealMax(error);
    check(error < 1.e-14,"incorrect per-cell momentum transfer");
    double const volume = grid.CellSize(0)*grid.CellSize(1)*grid.CellSize(2);
    for (int n = 0; n < 3; ++n) {
        double const revealed = 3*volume*wall[n], covered = volume*previous[n];
        double const change = volume*balance[n];
        double const defect = change-revealed+covered;
        check(std::abs(defect) < 1.e-13*volume,"incorrect moving capacity in lab momentum");
        Print() << "open_sweep accelerating " << accelerating << " local transfer error " << error
                << " n " << n << " revealed " << revealed << " covered " << covered
                << " lab_change " << change << " residual " << defect << '\n';
    }

    Faces beta;
    for (int d = 0; d < 3; ++d) beta[d].define(convert(boxes,IntVect::TheDimensionVector(d)),dm,1,0);
    sweep::prepare_sweep_weights(grid,mask,distance,h,beta);
    for (int d = 0; d < 3; ++d) {
        for (MFIter mfi(beta[d]); mfi.isValid(); ++mfi) {
            auto const data = snapshot(beta[d][mfi]);
            auto const weight = data.const_array();
            for (BoxIterator bit(mfi.validbox()); bit.ok(); ++bit) {
                int const a = index(bit()-IntVect::TheDimensionVector(d)), b = index(bit());
                Real const expected = a == 1 || b == 1 ? 1 :
                    (a == 0 || b == 0 ? 0.5 : (a == 3 || b == 3 ? 1.e-12 : 1));
                Real const actual = weight(bit());
                if (actual != expected || std::abs(sweep::sweep_rate(5,1,actual)-(1+4*expected)) > 1.e-15) {
                    error = 1;
                }
            }
        }
    }
    ParallelDescriptor::ReduceRealMax(error);
    check(error < 1.e-14,"incorrect mobility or disconnected fluid face");

    old.setVal(solid_cell);
    mask.setVal(solid_cell);
    mask.setVal(regular_cell,Box(changed[0],changed[0]),0,1,0);
    mask.FillBoundary(grid.periodicity());
    rejected([&] { sweep::transfer_sweep_momentum(grid,old,mask,velocity,start,scratch,previous,wall); },
             "surviving fluid face neighbor");
}

void same(MultiFab const& a, MultiFab const& b)
{
    MultiFab diff(a.boxArray(),a.DistributionMap(),a.nComp(),0);
    MultiFab::Copy(diff,a,0,0,a.nComp(),0);
    MultiFab::Subtract(diff,b,0,0,a.nComp(),0);
    check(diff.is_finite(0,a.nComp(),0),"nonfinite field");
    for (int n = 0; n < a.nComp(); ++n) check(diff.norm0(n) == 0,"unexpected change to accepted field");
}

void same(Advance const& a, Advance const& b)
{
    check(a.displacement() == b.displacement() && a.wall_velocity() == b.wall_velocity(),"motion changed");
    same(a.velocity(),b.velocity());
    same(a.pressure(),b.pressure());
    same(a.tags(),b.tags());
    for (int d = 0; d < 3; ++d) same(a.flux()[d],b.flux()[d]);
}

void run()
{
    Box const domain({0,0,0},{15,15,7});
    RealBox const physical({-2.,-2.,0.},{2.,2.,2.});
    Geometry const grid(domain,physical,CoordSys::cartesian,{0,0,1});
    BoxArray cells(domain);
    cells.maxSize(4);
    DistributionMapping const dm(cells);
    check_advection();
    check_transfer(grid,cells,dm,false);
    check_transfer(grid,cells,dm,true);

    Surface mesh;
    append_box(mesh,0.48);
    SurfaceSearch const cube(std::move(mesh));
    AdvanceOptions opts;
    opts.mirror_remap = true;
    Advance baseline(grid,cells,dm,cube,opts);
    opts.open_sweep = true;
    Advance flow(grid,cells,dm,cube,opts);
    Advance clean(grid,cells,dm,cube,opts);
    for (auto* state : {&baseline,&flow,&clean}) {
        state->initialize(dt);
        state->advance(dt,{},{});
    }
    same(baseline,flow);
    Vec const shift{0.125,0,0}, speed{0.5,0,0};
    flow.trial(dt,shift,speed);
    flow.reject_trial();
    same(baseline,flow);
    rejected([&] { flow.trial(dt,{}, {},Rotor{true}); },"nonrotating");
    same(baseline,flow);
    flow.trial(dt,shift,speed);
    flow.accept_trial();
    clean.advance(dt,shift,speed);
    same(clean,flow);
    Advance comoving(grid,cells,dm,cube,opts);
    Vec const wall{1,0,0};
    comoving.initialize(dt,{},wall);
    auto const report = comoving.advance(h,{h,0,0},wall);
    check(report.newly_covered && report.newly_revealed,"comoving test skipped mask transition");
    check(comoving.velocity().min(0) == 1 && comoving.velocity().max(0) == 1 &&
          comoving.velocity().norm0(1) == 0 && comoving.velocity().norm0(2) == 0 &&
          comoving.pressure().norm0(0) == 0,"uniform translation was disturbed");

    opts.mirror_remap = false;
    rejected([&] { Advance conflict(grid,cells,dm,cube,opts); },"open_sweep");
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
