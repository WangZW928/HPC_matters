#include "AVWiSImplicitMomentum.H"
#include "PeriodicMomentumFixture.H"

#include <AMReX.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>

#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
void run()
{
    using namespace amrex;
    if (ParallelDescriptor::NProcs() != 1)
        throw std::runtime_error("Cartesian fixture requires one rank");
    const Box domain(IntVect(0), IntVect(fixture::n-1));
    const RealBox unit_cube({0,0,0}, {1,1,1});
    const int periodic[3] = {1,1,1};
    const Geometry geometry(domain, &unit_cube, CoordSys::cartesian, periodic);
    BoxArray boxes(domain);
    boxes.maxSize(fixture::n/2);
    const DistributionMapping distribution(boxes);
    MultiFab pressure(boxes, distribution, 1, 0);
    avwis::MomentumFaces old, result;
    for (MFIter mfi(pressure); mfi.isValid(); ++mfi) {
        auto const values = pressure.array(mfi);
        LoopOnCpu(mfi.validbox(), [&](int i, int j, int k) {
            values(i,j,k) = fixture::pressure(i,j,k);
        });
    }
    for (int d=0; d<3; ++d) {
        auto const faces = convert(boxes, IntVect::TheDimensionVector(d));
        old[d].define(faces, distribution, 1, 0);
        result[d].define(faces, distribution, 1, 0);
        for (MFIter mfi(old[d]); mfi.isValid(); ++mfi) {
            auto const values = old[d].array(mfi);
            LoopOnCpu(mfi.validbox(), [&](int i, int j, int k) {
                values(i,j,k) = fixture::flux(d,i,j,k);
            });
        }
    }
    auto const report = avwis::solve_implicit_momentum(
        geometry, old, pressure, fixture::dt, fixture::viscosity, result, {1e-14, 1e-12, 100});
    if (!report.converged)
        throw std::runtime_error("AMReX implicit predictor did not converge");

    MultiFab canonical(BoxArray(domain), DistributionMapping(Vector<int>{0}), 7, 0);
    MultiFab packed(boxes, distribution, 7, 0);
    for (MFIter mfi(packed); mfi.isValid(); ++mfi) {
        auto const output = packed.array(mfi);
        auto const p = pressure.const_array(mfi);
        auto const fx = result[0].const_array(mfi);
        auto const fy = result[1].const_array(mfi);
        auto const fz = result[2].const_array(mfi);
        LoopOnCpu(mfi.validbox(), [&](int i, int j, int k) {
            output(i,j,k,0) = fx(i,j,k);
            output(i,j,k,1) = fy(i,j,k);
            output(i,j,k,2) = fz(i,j,k);
            output(i,j,k,3) = (fx(i,j,k)+fx(i+1,j,k))/(2*fixture::area);
            output(i,j,k,4) = (fy(i,j,k)+fy(i,j+1,k))/(2*fixture::area);
            output(i,j,k,5) = (fz(i,j,k)+fz(i,j,k+1))/(2*fixture::area);
            output(i,j,k,6) = p(i,j,k);
        });
    }
    canonical.ParallelCopy(packed);
    std::ofstream field("amrex.csv");
    field << std::setprecision(17) << "i,j,k,Fx,Fy,Fz\n";
    std::ofstream cells("amrex-cells.csv");
    cells << std::setprecision(17) << "i,j,k,u,v,w,P_old\n";
    auto const faces = canonical.const_array(0);
    LoopOnCpu(domain, [&](int i, int j, int k) {
        field << i << ',' << j << ',' << k << ',' << faces(i,j,k,0)
              << ',' << faces(i,j,k,1) << ',' << faces(i,j,k,2) << '\n';
        cells << i << ',' << j << ',' << k << ',' << faces(i,j,k,3)
              << ',' << faces(i,j,k,4) << ',' << faces(i,j,k,5)
              << ',' << faces(i,j,k,6) << '\n';
    });
    std::ofstream metadata("amrex.json");
    metadata << std::setprecision(17) << "{\"iterations\":" << report.iterations
             << ",\"initial_residual_linf\":" << report.initial_residual
             << ",\"residual_linf\":" << report.residual << "}\n";
    if (!field || !cells || !metadata) throw std::runtime_error("failed writing AMReX comparison output");
}
}

int main(int argc, char** argv)
{
    amrex::Initialize(argc, argv);
    try {
        run();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        amrex::Finalize();
        return 1;
    }
    amrex::Finalize();
    return 0;
}
