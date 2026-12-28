#include "AVWiSIBTensorPressure.H"

#include <AMReX.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Print.H>

#include <cmath>
#include <stdexcept>

namespace {

using namespace amrex;
using avwis::ibm::detail::TensorPressure;

// Form the right hand side from a nonseparable pressure without using any
// eigenfunctions or transform code. An alternating mode excites Nyquist.
AMREX_GPU_HOST_DEVICE
Real exact(int i, int j, int k) noexcept
{
    return (1+i*j-2*k+k*k-i*j*k)*0.003125 + ((k & 1) ? 0.75 : -0.75);
}

void verify(TensorPressure& solver, IntVect const& size)
{
    IntVect const lo(-4,7,-6);
    Box const domain(lo,lo+size-IntVect(1));
    BoxArray const boxes(domain);
    DistributionMapping const map(boxes);
    MultiFab rhs(boxes,map,1,0), pressure(boxes,map,1,1), error(boxes,map,1,1);
    for (Real scale : {1.,0.37}) {
        GpuArray<Real,3> const a{scale*0.7,scale*2.3,scale*1.5};
        pressure.setVal(-888.);
        for (MFIter mfi(rhs); mfi.isValid(); ++mfi) {
            auto const f = rhs.array(mfi);
            ParallelFor(domain,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                int const x = i-lo[0], y = j-lo[1], z = k-lo[2];
                Real const p = exact(x,y,z);
                Real const xm = x == 0 ? p : exact(x-1,y,z);
                Real const xp = x == size[0]-1 ? -p : exact(x+1,y,z);
                Real const ym = y == 0 ? p : exact(x,y-1,z);
                Real const yp = y == size[1]-1 ? p : exact(x,y+1,z);
                Real const zm = exact(x,y,z == 0 ? size[2]-1 : z-1);
                Real const zp = exact(x,y,z == size[2]-1 ? 0 : z+1);
                f(i,j,k) = a[0]*(2*p-xm-xp)+a[1]*(2*p-ym-yp)+a[2]*(2*p-zm-zp);
            });
        }
        solver.solve(rhs,pressure,a);
        for (MFIter mfi(pressure); mfi.isValid(); ++mfi) {
            auto const p = pressure.const_array(mfi);
            auto const e = error.array(mfi);
            ParallelFor(mfi.fabbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                Real const expected = domain.contains(IntVect(i,j,k)) ? exact(i-lo[0],j-lo[1],k-lo[2]) : -888.;
                e(i,j,k) = p(i,j,k)-expected;
            });
        }
        Real const peak = error.norm0(0,1);
        Print() << "Tensor pressure " << size << " scale " << scale << " max error " << peak << '\n';
        if (error.contains_nan(0,1,1) || !(peak < 3.e-10)) {
            throw std::runtime_error("Invalid tensor solution or overwritten pressure halo");
        }
    }
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int code = 0;
    try {
        TensorPressure solver;
        for (auto const& size : {amrex::IntVect(1,1,1),amrex::IntVect(9,7,5),
                                  amrex::IntVect(16,9,12),amrex::IntVect(31,18,24)}) {
            verify(solver,size);
        }
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        code = 1;
    }
    amrex::Finalize();
    return code;
}
