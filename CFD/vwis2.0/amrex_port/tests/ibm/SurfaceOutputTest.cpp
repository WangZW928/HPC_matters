#include "AVWiSIBSurfaceStats.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <stdexcept>
#include <string>

namespace {

using namespace avwis::ibm;
namespace parallel = amrex::ParallelDescriptor;

template<class Call>
void rejected(Call const& call, char const* reason)
{
    int caught = 0;
    try { call(); }
    catch (std::exception const& error) {
        caught = std::string(error.what()).find(reason) != std::string::npos;
    }
    parallel::ReduceIntMin(caught);
    if (!caught) throw std::runtime_error(reason);
}

void run(SurfaceFormat format)
{
    Surface const mesh{{{0,0,0},{1,0,0},{0,1,0},{0,0,1}},{{0,1,2},{0,3,1},{0,2,3},{1,2,3}}};
    std::vector<int> ids;
    std::vector<SurfaceSite> sites;
    for (int i = 0; i < 8; ++i) {
        if (i%parallel::NProcs() != parallel::MyProc()) continue;
        ids.push_back(i);
        SurfaceSite s;
        s.face = i < 5 ? 0 : (i < 7 ? 1 : 3);
        s.weights = {0.2,0.3,0.5};
        s.sb = 0.06;
        s.sc = 0.4;
        sites.push_back(s);
    }
    SurfaceStatistics stats(mesh,sites,{0.01,false,0});
    auto trial = [&](int t) {
        std::vector<SurfaceDonors> donors;
        for (int id : ids) {
            auto& value = donors.emplace_back();
            for (int j = 0; j < 3; ++j) {
                value[j].pressure = 4.+id+2*t+j;
                value[j].velocity = {id+1.+j,t+2.*j,-double(t)};
                if (id == 5 || id == 6) value[j].velocity = {0,t+2.*j,0};
            }
        }
        stats.trial(donors,true);
    };
    std::string const ext = format == SurfaceFormat::csv ? ".csv" : ".dat";
    auto write = [&](std::string const& name, int step) {
        stats.write_accepted(name+ext,step,step*0.125,format);
    };
    rejected([&] { write("premature",0); },"requires an accepted");
    trial(0);
    rejected([&] { write("pending",0); },"requires an accepted");
    stats.accept_trial();
    write("initial",0);
    rejected([&] { write("duplicate",1); },"already written");
    trial(1);
    stats.accept_trial();
    trial(99);
    rejected([&] { write("pending",1); },"requires an accepted");
    stats.reject_trial();
    rejected([&] { write("old",0); },"Invalid IBM surface");
    rejected([&] { write("initial",1); },"Cannot publish");
    write("second",1);
    trial(2);
    stats.accept_trial();
    rejected([&] { write("missing/file",2); },"Cannot publish");
    write("third",2);
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        run(SurfaceFormat::csv);
        run(SurfaceFormat::tecplot);
    } catch (std::exception const& e) {
        amrex::Print() << e.what() << '\n';
        status = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(status);
    amrex::Finalize();
    return status;
}
