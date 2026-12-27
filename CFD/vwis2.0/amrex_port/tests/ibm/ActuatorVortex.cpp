#include "AVWiSActuatorVortex.H"

#include <AMReX.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>

#include <cmath>
#include <stdexcept>
#include <string>

namespace {

using namespace amrex;
using avwis::actuator::vortex_fields;

enum class Field { Rotation, Shear, Quadratic, Periodic };

constexpr Real untouched = -3000.0;
constexpr Real two_pi = 6.2831853071795864769;
constexpr int first = 1;

void verify(Field field, char const* name, IntVect const& box_size, IntVect const& ghosts)
{
    Box const domain({-3,5,-2},{3,10,5});
    RealBox const physical({-1.5,2.,-3.5},{0.25,6.5,0.5});
    Geometry const geometry(domain,physical,CoordSys::cartesian,{0,0,field == Field::Periodic});
    BoxArray boxes(domain);
    boxes.maxSize(box_size);
    DistributionMapping const distribution(boxes);
    MultiFab velocity(boxes,distribution,3,ghosts);
    MultiFab plot(boxes,distribution,6,1);
    velocity.setVal(untouched);
    plot.setVal(untouched);

    auto const lower = domain.smallEnd();
    auto const origin = geometry.ProbLoArray();
    auto const h = geometry.CellSizeArray();
    Real const wave_number = two_pi/(geometry.ProbHi(2)-origin[2]);
    for (MFIter mfi(velocity); mfi.isValid(); ++mfi) {
        auto const u = velocity.array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            Real const x = origin[0]+(i-lower[0]+Real(0.5))*h[0];
            Real const y = origin[1]+(j-lower[1]+Real(0.5))*h[1];
            Real const z = origin[2]+(k-lower[2]+Real(0.5))*h[2];
            switch (field) {
            case Field::Rotation:
                u(i,j,k,0) = -z-0.5*y;
                u(i,j,k,1) = 0.5*x-2*z;
                u(i,j,k,2) = 2*y+x;
                break;
            case Field::Shear:
                u(i,j,k,0) = 3*y;
                u(i,j,k,1) = 0;
                u(i,j,k,2) = 0;
                break;
            case Field::Quadratic:
                u(i,j,k,0) = x*x+2*y*y+z;
                u(i,j,k,1) = -x*y+2*z*z;
                u(i,j,k,2) = 3*x*z-y*y;
                break;
            case Field::Periodic:
                u(i,j,k,0) = std::sin(wave_number*z);
                u(i,j,k,1) = 2*std::cos(wave_number*z);
                u(i,j,k,2) = 0;
                break;
            }
        });
    }
    velocity.FillBoundary(geometry.periodicity());
    vortex_fields(geometry,velocity,plot,first);

    // A centered difference multiplies a Fourier mode by its modified wavenumber.
    Real const modified_wave_number = std::sin(wave_number*h[2])/h[2];
    ReduceOps<ReduceOpMax> reduce;
    ReduceData<Real> data(reduce);
    using Tuple = decltype(data)::Type;
    for (MFIter mfi(plot); mfi.isValid(); ++mfi) {
        auto const out = plot.const_array(mfi);
        auto const valid = mfi.validbox();
        reduce.eval(mfi.fabbox(),data,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Tuple {
            bool const interior = valid.contains(IntVect(i,j,k));
            GpuArray<Real,4> exact{untouched,untouched,untouched,untouched};
            if (interior) {
                Real const x = origin[0]+(i-lower[0]+Real(0.5))*h[0];
                Real const y = origin[1]+(j-lower[1]+Real(0.5))*h[1];
                Real const z = origin[2]+(k-lower[2]+Real(0.5))*h[2];
                switch (field) {
                case Field::Rotation: exact = {4.,-2.,1.,5.25}; break;
                case Field::Shear: exact = {0.,0.,-3.,0.}; break;
                case Field::Quadratic: exact = {-2*y-4*z,1-3*z,-5*y,-7*x*x+4*y*y-3*z+8*y*z}; break;
                case Field::Periodic:
                    exact = {2*modified_wave_number*std::sin(wave_number*z),
                             modified_wave_number*std::cos(wave_number*z),0.,0.};
                    break;
                }
            }
            if (out(i,j,k,0) != untouched || out(i,j,k,5) != untouched) return {1.e99};
            Real error = 0;
            for (int n = 0; n < 4; ++n) {
                Real const delta = std::abs(out(i,j,k,first+n)-exact[n]);
                if (!(delta < 1.e99)) return {1.e99};
                if (delta > error) error = delta;
            }
            return {error};
        });
    }
    Real error = amrex::get<0>(data.value());
    ParallelDescriptor::ReduceRealMax(error);
    if (!(error < 2.e-12)) {
        throw std::runtime_error(std::string(name)+" vortex error "+std::to_string(error));
    }
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv,false);
    int result = 0;
    try {
        verify(Field::Rotation,"rigid-body rotation",IntVect(7,6,8),IntVect(1));
        verify(Field::Shear,"pure shear",IntVect(4,3,4),IntVect(1));
        verify(Field::Quadratic,"anisotropic quadratic",IntVect(3,4,3),IntVect(2));
        verify(Field::Quadratic,"thin-box quadratic",IntVect(1,1,3),IntVect(1,2,1));
        verify(Field::Periodic,"periodic Fourier mode",IntVect(4,3,3),IntVect(1));
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        result = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(result);
    amrex::Finalize();
    return result;
}
