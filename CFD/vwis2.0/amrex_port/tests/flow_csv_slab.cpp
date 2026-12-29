#include "AVWiSGeneralFieldOutput.H"

#include <AMReX.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <stdexcept>
#include <string>

namespace {
using namespace amrex;

constexpr int nx = 512;
constexpr int ny = 256;
constexpr int nz = 2;

AMREX_GPU_HOST_DEVICE int marker(int i, int j, int k) noexcept
{
    return i + nx*(j + ny*k);
}

void run()
{
    std::string output;
    ParmParse("avwis").get("field_file", output);

    // An x/y plane requires 9 MiB of CSV staging in double precision. The
    // production 16 MiB limit gives two slabs, each cutting every source box.
    Box const domain(IntVect(0), IntVect(nx-1, ny-1, nz-1));
    BoxArray boxes(domain);
    boxes.maxSize(IntVect(128, 64, nz));
    DistributionMapping distribution(boxes);
    MultiFab velocity(boxes, distribution, 3, 1);
    MultiFab pressure(boxes, distribution, 1, 1);
    MultiFab sampled(boxes, distribution, 1, 0);
    Array<MultiFab,3> flux;
    for (int d = 0; d < 3; ++d) {
        flux[d].define(convert(boxes, IntVect::TheDimensionVector(d)), distribution, 1, 0);
        for (MFIter mfi(flux[d]); mfi.isValid(); ++mfi) {
            auto const f = flux[d].array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                f(i,j,k) = 1000000*(d+1) + marker(i,j,k);
            });
        }
    }
    for (MFIter mfi(velocity); mfi.isValid(); ++mfi) {
        auto const u = velocity.array(mfi);
        auto const p = pressure.array(mfi);
        auto const q = sampled.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            int const m = marker(i,j,k);
            for (int d = 0; d < 3; ++d) u(i,j,k,d) = 2*m+d;
            p(i,j,k) = -m;
            q(i,j,k) = m+7;
        });
    }
    GeneralAdvanceState const state{{&flux[0], &flux[1], &flux[2]}, velocity, pressure, 0, 0};
    avwis::write_general_csv(output, domain, state, sampled, GeneralTimeMethod::VWiSBDF2);
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc, argv);
    int status = 0;
    try {
        run();
    } catch (std::exception const& error) {
        amrex::Print() << "flow_csv_slab: " << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
