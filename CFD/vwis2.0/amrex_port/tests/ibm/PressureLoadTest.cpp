#include "AVWiSIBLegacyFaceLoads.H"
#include "AVWiSIBLoads.H"

#include <AMReX.H>
#include <AMReX_Geometry.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <cmath>
#include <stdexcept>
#include <string>

namespace {

using namespace avwis::ibm;

constexpr double lower = -1.5;
constexpr double x0 = -0.5, y0 = -0.25, z0 = -0.5;
constexpr double width = 0.875, height = 1.0;
constexpr Vec gradient{2.0,-0.75,1.25};
constexpr Vec moment_center{-0.75,0.5,-0.25};
constexpr double surface_tolerance = 2.e-11;  // LoadsTest.cpp
constexpr double face_tolerance = 1.e-12;     // LegacyFaceLoadsTest.cpp

void check(bool condition, char const* message)
{
    if (!condition) throw std::runtime_error(message);
}

void close(double actual, double expected, double tolerance, char const* message)
{
    if (!std::isfinite(actual) || std::abs(actual-expected) > tolerance) {
        amrex::Print() << message << " got " << actual << ", expected " << expected << '\n';
        throw std::runtime_error(message);
    }
}

void close(Vec const& actual, Vec const& expected, double tolerance, char const* message)
{
    for (int d = 0; d < 3; ++d) {
        close(actual[d],expected[d],tolerance,message);
    }
}

Vec pressure_force(double volume)
{
    return {-volume*gradient[0],-volume*gradient[1],-volume*gradient[2]};
}

Vec moment(Vec const& center, Vec const& force)
{
    Vec const r{center[0]-moment_center[0],center[1]-moment_center[1],center[2]-moment_center[2]};
    return {r[1]*force[2]-r[2]*force[1],r[2]*force[0]-r[0]*force[2],r[0]*force[1]-r[1]*force[0]};
}

Surface prism()
{
    Surface mesh;
    double const z1 = z0 + height;
    mesh.points = {{x0,y0,z0},{x0+width,y0,z0},{x0,y0+width,z0},
                   {x0,y0,z1},{x0+width,y0,z1},{x0,y0+width,z1}};
    mesh.faces = {{0,2,1},{3,4,5},{0,1,4},{0,4,3},
                  {1,2,5},{1,5,4},{2,0,3},{2,3,5}};
    return mesh;
}

void run()
{
    using namespace amrex;

    SurfaceSearch const surface(prism());
    check(surface.closed(),"manufactured pressure surface is open");
    double const area_xy = width*width/2;
    double const volume = area_xy*height;
    double const z_center = z0+height/2;
    Vec const force = pressure_force(volume);
    Vec const torque = moment({x0+width/3,y0+width/3,z_center},force);
    double const area = 2*area_xy+height*width*(2+std::sqrt(2.));

    for (int n : {24,48,96}) {
        Box const domain({0,0,0},{n-1,n-1,n-1});
        RealBox const bounds({lower,lower,lower},{-lower,-lower,-lower});
        Geometry const grid(domain,bounds,CoordSys::cartesian,{0,0,1});
        BoxArray boxes(domain);
        boxes.maxSize(8);
        DistributionMapping const mapping(boxes);
        MultiFab tags(boxes,mapping,1,1), velocity(boxes,mapping,3,1), pressure(boxes,mapping,1,1);
        tags.setVal(-1);
        velocity.setVal(0);
        double const h = grid.CellSize(0);

        // Select the centers strictly inside the triangle. The slope goes
        // through centers with i+j+1 = width/h, so these centers are outside.
        // Mark the boundary of the resulting voxelized body as forced.
        int const rows = static_cast<int>(width/h)-1;
        int const height_cells = static_cast<int>(height/h);
        int const i0 = static_cast<int>((x0-lower)/h);
        int const j0 = static_cast<int>((y0-lower)/h);
        int const k0 = static_cast<int>((z0-lower)/h);
        for (MFIter mfi(tags); mfi.isValid(); ++mfi) {
            auto const tag = tags.array(mfi);
            ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                int const x = i-i0, y = j-j0, z = k-k0;
                bool const inside = x >= 0 && y >= 0 && x+y < rows && z >= 0 && z < height_cells;
                bool const interior = x > 0 && y > 0 && x+y+1 < rows && z > 0 && z+1 < height_cells;
                tag(i,j,k) = inside ? (interior ? 3 : 1) : 0;
            });
        }
        tags.FillBoundary(grid.periodicity());
        velocity.FillBoundary(grid.periodicity());

        // The XY layer contains the triangular number 1+...+rows. For a
        // uniformly chosen cell, the three nonnegative triangle indices
        // sum to rows-1, so each of the two XY indices averages (rows-1)/3.
        double const voxel_xy = (rows*(rows+1)/2)*h*h;
        double const voxel_volume = voxel_xy*height;
        double const voxel_offset = ((rows-1)/3. + 0.5)*h;
        Vec const voxel_center{x0+voxel_offset,y0+voxel_offset,z_center};
        Vec const voxel_force = pressure_force(voxel_volume);
        Vec face_force = voxel_force;
        Vec face_torque = moment(voxel_center,voxel_force);

        // The divergence theorem for the voxel union gives the midpoint-face
        // terms above. Legacy pressure instead comes from the regular donor
        // center, adding (h/2)*gradient[d]*normal[d] to face pressure.
        // Each XY direction exposes two faces per transverse row and Z layer.
        // Each Z cap has one face per cell of the footprint.
        Vec const projected{rows*h*height,rows*h*height,voxel_xy};
        double const row_midpoint = rows*h/2;
        Vec const exposure_centers[3]{{x0,y0+row_midpoint,z_center},
                                      {x0+row_midpoint,y0,z_center},voxel_center};
        for (int d = 0; d < 3; ++d) {
            Vec correction{};
            correction[d] = -gradient[d]*h*projected[d];
            face_force[d] += correction[d];
            auto const correction_torque = moment(exposure_centers[d],correction);
            for (int component = 0; component < 3; ++component) {
                face_torque[component] += correction_torque[component];
            }
        }
        check(voxel_volume < volume && face_force[0] < force[0] && face_force[0] < voxel_force[0],
              "pressure fixture failed to distinguish the continuous, voxel, and donor forces");

        Loads triangle_base, face_base;
        double const gx = gradient[0], gy = gradient[1], gz = gradient[2];
        for (double gauge : {0.,8.}) {
            for (MFIter mfi(pressure); mfi.isValid(); ++mfi) {
                auto const p = pressure.array(mfi);
                ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                    p(i,j,k) = gauge + gx*(lower+(i+0.5)*h)
                                    + gy*(lower+(j+0.5)*h) + gz*(lower+(k+0.5)*h);
                });
            }
            pressure.FillBoundary(grid.periodicity());
            auto const triangle = integrate_loads(grid,surface,{},{},moment_center,tags,velocity,pressure,0.1);
            auto const legacy = legacy_face_loads(grid,moment_center,tags,velocity,pressure,0.1);
            auto const& face = legacy.cartesian;
            close(triangle.area,area,surface_tolerance,"triangle prism area");
            close(legacy.projected_area,projected,face_tolerance,"staircase projected area");
            close(triangle.pressure_force,force,surface_tolerance,"continuous pressure force");
            close(triangle.pressure_moment,torque,surface_tolerance,"continuous pressure moment");
            close(face.pressure_force,face_force,face_tolerance,"staircase donor pressure force");
            close(face.pressure_moment,face_torque,face_tolerance,"staircase donor pressure moment");
            close(legacy.native_pressure_moment,{-face_torque[0],-face_torque[1],-face_torque[2]},
                  face_tolerance,"native staircase donor pressure moment");
            close(triangle.viscous_force,{},surface_tolerance,"stationary triangle shear force");
            close(triangle.viscous_moment,{},surface_tolerance,"stationary triangle shear moment");
            close(face.viscous_force,{},face_tolerance,"stationary staircase shear force");
            close(face.viscous_moment,{},face_tolerance,"stationary staircase shear moment");
            if (gauge == 0.) {
                triangle_base = triangle;
                face_base = face;
            } else {
                close(triangle.pressure_force,triangle_base.pressure_force,surface_tolerance,"triangle gauge force");
                close(triangle.pressure_moment,triangle_base.pressure_moment,surface_tolerance,"triangle gauge moment");
                close(face.pressure_force,face_base.pressure_force,face_tolerance,"staircase gauge force");
                close(face.pressure_moment,face_base.pressure_moment,face_tolerance,"staircase gauge moment");
            }
        }
        Print() << "IBM affine pressure n=" << n << " volume=" << volume << " voxel volume=" << voxel_volume
                << " Fx triangle=" << triangle_base.pressure_force[0]
                << " legacy faces=" << face_base.pressure_force[0] << '\n';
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
