#include "AVWiSIBSurfaceStats.H"

#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

using namespace avwis::ibm;
namespace parallel = amrex::ParallelDescriptor;

void check(bool valid, char const* message)
{
    if (!valid) throw std::runtime_error(message);
}

bool close(double a, double b) { return std::abs(a-b) < 1.e-12; }

Surface mesh()
{
    return {{{0,0,0},{1,0,0},{0,1,0},{0,0,1}},{{0,1,2},{0,3,1},{0,2,3},{1,2,3}}};
}

SurfaceSite site(int face)
{
    SurfaceSite s;
    s.face = face;
    s.sb = 0.06;
    s.sc = 0.4;
    s.weights = {0.2,0.3,0.5};
    return s;
}

SurfaceDonors manufactured(int id, int step)
{
    SurfaceDonors donors;
    for (int j = 0; j < 3; ++j) {
        auto& value = donors[j];
        value.velocity = {id+1.+j,step+2.*j,-double(step)};
        if (id == 5 || id == 6) value.velocity = {0,step+2.*j,0}; // zero shear
        value.pressure = 4.+id+2*step+j;
    }
    return donors;
}

std::array<double,9> fields(FaceStatistics const& f)
{
    return {f.pressure,f.shear,f.mean_shear,f.reynolds[0],f.reynolds[1],f.reynolds[2],
            f.relative_velocity[0],f.relative_velocity[1],f.relative_velocity[2]};
}

SurfaceFrame partition(int block)
{
    amrex::BoxArray boxes(amrex::Box({0,0,0},{7,1,1}));
    boxes.maxSize(block);
    amrex::DistributionMapping const dm(boxes);
    amrex::MultiFab layout(boxes,dm,1,0);
    std::vector<int> ids;
    std::vector<SurfaceSite> sites;
    for (amrex::MFIter mfi(layout); mfi.isValid(); ++mfi) {
        for (amrex::BoxIterator bit(mfi.validbox()); bit.ok(); ++bit) {
            auto const c = bit();
            if (c[1] || c[2]) continue;
            ids.push_back(c[0]);
            sites.push_back(site(c[0] < 5 ? 0 : (c[0] < 7 ? 1 : 3)));
        }
    }
    auto samples = [&](int step) {
        std::vector<SurfaceDonors> result;
        for (int i : ids) result.push_back(manufactured(i,step));
        return result;
    };
    SurfaceStatistics stats(mesh(),sites,{0.01,false,0});
    auto const first = stats.trial(samples(0));
    check(first.history_steps == 0 && first.faces[0].mean_shear == 0 &&
          first.faces[0].reynolds[0] == 0 && first.native_writer.empty(),"incorrect empty history");
    stats.accept_trial();
    stats.trial(samples(8));
    stats.reject_trial();
    check(!stats.has_trial() && stats.history_steps() == 1,"rejected trial entered statistics");
    stats.trial(samples(9));
    auto bad = samples(2);
    for (std::size_t j = 0; j < ids.size(); ++j) {
        if (ids[j] == 0) bad[j][0].velocity[1] = std::numeric_limits<double>::infinity();
    }
    int caught = 0;
    try { stats.trial(bad); } catch (std::runtime_error const&) { caught = 1; }
    parallel::ReduceIntMin(caught);
    check(caught && !stats.has_trial() && stats.history_steps() == 1,"failed trial was accepted");
    stats.trial(samples(1));
    stats.accept_trial();
    auto frame = stats.trial(samples(2),true);
    check(frame.history_steps == 2 && frame.count == std::vector<amrex::Long>{5,2,0,1} &&
          close(frame.area[0],0.5) && close(frame.area[3],0.5*std::sqrt(3.)),"triangle geometry or count");
    auto const& f = frame.faces[0];
    double shear = 0, mean_shear = 0;
    for (int i = 0; i < 5; ++i) {
        shear += 0.01*std::hypot(i+2.3,4.6)/0.4/5;
        mean_shear += 0.01*std::hypot(i+2.3,3.1)/0.4/5;
    }
    check(close(f.pressure,11.3) && close(f.shear,shear) && close(f.mean_shear,mean_shear) &&
          close(f.reynolds[0],1.22) && close(f.reynolds[1],-0.25) && close(f.reynolds[2],0) &&
          close(f.relative_velocity[0],4.3),"native donor moment order or shear mismatch");
    check(close(frame.faces[1].pressure,14.8) && frame.faces[1].shear == 0 &&
          frame.native_writer[1].pressure == 0 && frame.faces[2].pressure == 0,
          "zero shear removed physical pressure or unobserved face leaked");
    int count = 0;
    double legacy = 0;
    for (int id : ids) {
        if (id < 5) {
            legacy += 9.3+id;
            ++count;
        }
    }
    if (count) legacy /= count;
    parallel::ReduceRealSum(legacy);
    check(close(frame.native_writer[0].pressure,legacy),"native rank-mean compatibility");
    amrex::Print() << "Surface statistics block=" << block << " count=" << frame.count[0]
                   << " p=" << f.pressure << " native_p=" << legacy
                   << " shear=" << f.shear << " UV=" << f.reynolds[0] << '\n';
    return frame;
}

void replay_samples()
{
    bool const export_rows = std::getenv("AVWIS_SURFACE_SAMPLES") && parallel::IOProcessor();
    for (auto options : {SurfaceStatsOptions{0.02,false,0},SurfaceStatsOptions{1.e-5,true,0},
                         SurfaceStatsOptions{1.e-5,true,0.001}}) {
        for (int row = 0; row < 4; ++row) {
            auto input = site(0);
            input.weights = {0.2+0.05*row,0.3,0.5-0.05*row};
            input.sc += 0.1*row;
            input.basis[0] = {1,0.12*row,-0.03};
            input.basis[1] = {-0.2,2,0.05*row};
            input.basis[2] = {0.09,0.01*row,0.7};
            bool const owner = parallel::MyProc() == row%parallel::NProcs();
            std::vector<SurfaceSite> sites;
            if (owner) sites.push_back(input);
            SurfaceStatistics stats(mesh(),sites,options);
            SurfaceFrame result;
            for (int t = 0; t < 3; ++t) {
                std::vector<SurfaceDonors> samples;
                if (owner) samples.push_back(manufactured(row,t));
                result = stats.trial(samples);
                stats.accept_trial();
            }
            check(result.count[0] == 1 && result.faces[0].shear > 0 &&
                  result.faces[0].mean_shear > 0,"invalid wall sample");
            if (!export_rows) continue;
            std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
                      << "surface-sample " << options.viscosity << ' ' << options.roughness
                      << ' ' << int(options.wallfunction) << ' ' << input.sb << ' ' << input.sc;
            auto vector = [](WallVector const& v) {
                std::cout << ' ' << v[0] << ' ' << v[1] << ' ' << v[2];
            };
            vector({0,0,1});
            vector(input.weights);
            for (int d = 0; d < 3; ++d) vector(input.basis[d]);
            for (int t = 0; t < 3; ++t) {
                auto const values = manufactured(row,t);
                for (int j = 0; j < 3; ++j) {
                    vector(values[j].velocity);
                    std::cout << ' ' << values[j].pressure;
                }
            }
            for (double x : fields(result.faces[0])) std::cout << ' ' << x;
            std::cout << '\n';
        }
    }
}

void run()
{
    auto const a = partition(8);
    auto const b = partition(2);
    for (int f = 0; f < 4; ++f) {
        auto const x = fields(a.faces[f]), y = fields(b.faces[f]);
        for (int j = 0; j < 9; ++j) check(close(x[j],y[j]),"partition-dependent surface statistics");
    }
    replay_samples();
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try { run(); }
    catch (std::exception const& e) {
        amrex::Print() << e.what() << '\n';
        status = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(status);
    amrex::Finalize();
    return status;
}
