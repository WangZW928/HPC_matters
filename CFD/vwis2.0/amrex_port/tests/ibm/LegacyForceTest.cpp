#include "AVWiSIBLegacyForce.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_Print.H>

#include <limits>

namespace {

using namespace avwis::ibm;

void check(bool ok, char const* reason)
{
    if (!ok) throw std::runtime_error(reason);
}

void run()
{
    using namespace amrex;
    Box const domain({0,0,0},{15,15,7});
    RealBox const physical({0.,0.,0.},{8.,4.,1.});
    Geometry const grid(domain,physical,CoordSys::cartesian,{0,0,1});
    BoxArray boxes(domain);
    boxes.maxSize(4);
    DistributionMapping const mapping(boxes);
    MultiFab tags(boxes,mapping,1,1);

    // The outer forced shell is an axis-aligned prism with a solid inside.
    // Its z extent crosses the periodic seam. h = (1/2, 1/4, 1/8).
    auto const prism = [&](int nx, int ny, int nz, bool invalid = false) {
        tags.setVal(0);
        for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
            auto const tag = tags.array(mfi);
            ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                int const x = i-6, y = j-4, z = (k+2)%8;
                if (x >= 0 && x < nx && y >= 0 && y < ny && z < nz) {
                    bool const surface = x == 0 || x == nx-1 || y == 0 || y == ny-1 ||
                        (nz < 8 && (z == 0 || z == nz-1));
                    tag(i,j,k) = surface ? 1 : 3;
                }
                if (invalid && i == 0 && j == 0 && k == 0) tag(i,j,k) = 2;
            });
        }
        tags.FillBoundary(grid.periodicity());
        return legacy_projected_area(grid,tags);
    };
    check(prism(4,6,5) == Vec{.9375,1.25,3.},"wrong projected areas at the seam");
    check(prism(3,8,5) == Vec{1.25,.9375,3.},"wrong areas after 90 degree rotation");
    auto const area = prism(4,6,8);
    check(area == Vec{1.5,2.,0.},"periodic extrusion has spurious end faces");
    check(legacy_structure_force({3.,-1.,4.},area) == Vec{4.,-1.,4.},"incorrect per-axis scaling");
    check(legacy_structure_force({1.,2.,3.},{1.e-7,1.e-6,2.e-6}) == Vec{1.,2.,3.e6},
          "incorrect native small-area cutoff");
    bool rejected = false;
    try {
        (void)prism(4,6,5,true);
    } catch (std::runtime_error const&) {
        rejected = true;
    }
    check(rejected,"accepted an invalid tag on one rank");
    rejected = false;
    try {
        (void)legacy_structure_force({1.,2.,3.},{0.,-1.,std::numeric_limits<double>::infinity()});
    } catch (std::invalid_argument const&) {
        rejected = true;
    }
    check(rejected,"accepted a malformed area");
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int result = 0;
    try {
        run();
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        result = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(result);
    amrex::Finalize();
    return result;
}
