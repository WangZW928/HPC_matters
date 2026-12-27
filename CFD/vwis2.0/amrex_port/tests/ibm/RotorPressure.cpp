#include "AVWiSIBInterpolation.H"
#include "AVWiSIBRotorReaction.H"

#include <AMReX.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

using avwis::ibm::Vec;

constexpr double y_low = 0.25;
constexpr double y_high = 0.75;
constexpr double z_low = -0.5;
constexpr double z_high = 0;
constexpr double x_length = 1;
constexpr double dt = 0.25;

AMREX_GPU_HOST_DEVICE
double manufactured_pressure(double y, double z) noexcept
{
    return 3*y*y*z-z*z*z;
}

double analytic_torque(Vec const& shaft)
{
    const double y_width = y_high-y_low;
    const double z_width = z_high-z_low;
    const double y1 = (y_high*y_high-y_low*y_low)/2;
    const double y2 = (y_high*y_high*y_high-y_low*y_low*y_low)/3;
    const double y3 = (y_high*y_high*y_high*y_high-y_low*y_low*y_low*y_low)/4;
    const double z1 = (z_high*z_high-z_low*z_low)/2;
    const double z2 = (z_high*z_high*z_high-z_low*z_low*z_low)/3;
    // The body traction is -p*n. The divergence theorem gives
    // -(y-y_shaft)*dp/dz + (z-z_shaft)*dp/dy integrated over the solid.
    return x_length*(9*y1*z2-3*y3*z_width
                    +3*shaft[1]*(y2*z_width-y_width*z2)-6*shaft[2]*y1*z1);
}

double staircase_torque(double h, Vec const& shaft)
{
    double torque = 0;
    // Sum opposite solid faces in pairs. Each uses the pressure at the
    // exterior fluid center, half a cell away from the face.
    for (double z = z_low+h/2; z < z_high; z += h) {
        const double jump = manufactured_pressure(y_low-h/2,z)-manufactured_pressure(y_high+h/2,z);
        torque -= (z-shaft[2])*jump*h*x_length;
    }
    for (double y = y_low+h/2; y < y_high; y += h) {
        const double jump = manufactured_pressure(y,z_low-h/2)-manufactured_pressure(y,z_high+h/2);
        torque += (y-shaft[1])*jump*h*x_length;
    }
    return torque;
}

void close(double actual, double expected, char const* message)
{
    constexpr double tolerance = 512*std::numeric_limits<amrex::Real>::epsilon();
    if (!std::isfinite(actual) || std::abs(actual-expected) > tolerance) {
        amrex::Print() << message << " got " << actual << ", expected " << expected << '\n';
        throw std::runtime_error(message);
    }
}

void run()
{
    using namespace amrex;
    using namespace avwis::ibm;
    const Vec centered{};
    const Vec offset{0,-0.125,0.25};
    const double exact = analytic_torque(offset);
    double previous_error = std::numeric_limits<double>::infinity();
    for (int n : {16,32,64}) {
        Box const domain({0,0,0},{n-1,n-1,n-1});
        RealBox const bounds({-1.,-1.,-1.},{1.,1.,1.});
        Geometry const grid(domain,bounds,CoordSys::cartesian,{0,0,1});
        BoxArray boxes(domain);
        // Several boxes and ranks can own pieces of the same solid face.
        boxes.maxSize(8);
        DistributionMapping const mapping(boxes);
        MultiFab tags(boxes,mapping,1,1), velocity(boxes,mapping,3,1), pressure(boxes,mapping,1,1);
        Array<MultiFab,3> flux;
        const Real h = grid.CellSize(0);
        const GpuArray<Real,3> area{h*h,h*h,h*h};
        const GpuArray<Real,3> inv_h{Real(1)/h,Real(1)/h,Real(1)/h};
        velocity.setVal(0);
        for (int d = 0; d < 3; ++d) {
            flux[d].define(convert(boxes,IntVect::TheDimensionVector(d)),mapping,1,1);
            flux[d].setVal(0);
        }
        for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
            const auto mask = tags.array(mfi);
            ParallelFor(mfi.fabbox(),[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const double x = -1+(i+0.5)*h;
                const double y = -1+(j+0.5)*h;
                const double z = -1+(k+0.5)*h;
                const bool solid = x > -x_length/2 && x < x_length/2 &&
                                   y > y_low && y < y_high && z > z_low && z < z_high;
                mask(i,j,k) = solid ? solid_cell : regular_cell;
            });
        }

        double offset_torque = 0;
        for (Real gauge : {Real(0),Real(2)}) {
            for (MFIter mfi(pressure); mfi.isValid(); ++mfi) {
                const auto p = pressure.array(mfi);
                ParallelFor(mfi.fabbox(),[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    const double y = -1+(j+0.5)*h;
                    const double z = -1+(k+0.5)*h;
                    p(i,j,k) = manufactured_pressure(y,z)+gauge;
                });
            }
            for (auto const& shaft : {centered,offset}) {
                Rotor rotor;
                rotor.enabled = true;
                rotor.center = shaft;
                avwis::ibm::detail::RotorReactionState const state{tags,flux,avwis::ibm::detail::wall_field(grid,{},rotor)};
                auto const reaction = avwis::ibm::detail::record_rotor_reaction(
                    grid,state,state,velocity,velocity,pressure,shaft,area,inv_h,0,dt);
                const double expected = staircase_torque(h,shaft);
                if (!reaction.recorded || reaction.torque*analytic_torque(shaft) <= 0) {
                    throw std::runtime_error("IBM rotor pressure torque has the wrong sign");
                }
                close(reaction.pressure,-dt*expected,"IBM rotor fluid pressure impulse");
                close(reaction.torque,expected,"IBM rotor staircase pressure torque");
                if (shaft == offset) {
                    if (gauge == 0) offset_torque = reaction.torque;
                    else close(reaction.torque,offset_torque,"IBM rotor pressure gauge invariance");
                }
            }
        }
        const double error = std::abs(offset_torque-exact);
        // Exterior pressure samples introduce an O(h) face error. Centered
        // torque has a near cancellation on the coarse grid, so use the
        // offset shaft for the refinement check.
        if (!(error < 0.55*previous_error)) {
            throw std::runtime_error("IBM rotor offset pressure torque did not converge under refinement");
        }
        previous_error = error;
        Print() << "IBM rotor pressure n=" << n << " offset torque=" << offset_torque
                << " exact=" << exact << " error=" << error << '\n';
    }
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
    amrex::ParallelDescriptor::ReduceIntMax(status);
    amrex::Finalize();
    return status;
}
