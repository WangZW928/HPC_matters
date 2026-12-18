#include "AVWiSIBAdvance.H"
#include "AVWiSIBInterpolation.H"
#include "AVWiSIBLoads.H"

#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_EB2.H>
#include <AMReX_EB2_IF_Cylinder.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using amrex::Real;

constexpr Real radius = 0.5;

struct CylinderMeasures {
    Real volume;
    Real area;
};

double norm(avwis::ibm::Vec const& vector)
{
    return std::hypot(vector[0],vector[1],vector[2]);
}

void check_ibm_reference(amrex::Geometry const& geometry, amrex::BoxArray const& boxes,
                         amrex::DistributionMapping const& mapping, std::string const& cylinder_path,
                         amrex::Long center_solid, CylinderMeasures const& circle,
                         CylinderMeasures const& polygon, CylinderMeasures const& eb)
{
    using namespace avwis::ibm;
    SurfaceSearch const surface(read_ucd(cylinder_path));
    Advance flow(geometry,boxes,mapping,surface,{});
    const auto initialized = flow.initialize(0.005);

    const Vec center{0,0,0.25};
    const auto dx = geometry.CellSizeArray();
    amrex::MultiFab pressure(boxes,mapping,1,1);
    pressure.setVal(1);
    const auto integrate = [&] {
        return integrate_loads(geometry,surface,flow.displacement(),flow.wall_velocity(),
                               center,flow.tags(),flow.velocity(),pressure,0);
    };
    const auto constant = integrate();
    const auto low = geometry.Domain().smallEnd();
    const auto origin = geometry.ProbLoArray();
    amrex::Long mask_mismatches = 0;
    for (amrex::MFIter mfi(pressure); mfi.isValid(); ++mfi) {
        const auto p = pressure.array(mfi);
        const auto tags = flow.tags().const_array(mfi);
        const auto valid = mfi.validbox();
        for (amrex::BoxIterator it(mfi.fabbox()); it.ok(); ++it) {
            const auto cell = it();
            const Real x = origin[0] + (cell[0] - low[0] + 0.5)*dx[0];
            p(cell) = x;
            if (valid.contains(cell)) {
                const Real y = origin[1] + (cell[1] - low[1] + 0.5)*dx[1];
                mask_mismatches += (tags(cell) == solid_cell) != (x*x + y*y <= radius*radius);
            }
        }
    }
    amrex::ParallelDescriptor::ReduceLongSum(mask_mismatches);
    const auto linear = integrate();
    amrex::Print() << std::setprecision(16)
                   << "ibm_solid_cells " << initialized.solid
                   << "\nibm_forced_cells " << initialized.forced
                   << "\nibm_mask_mismatches " << mask_mismatches
                   << "\nibm_mask_volume " << initialized.solid*dx[0]*dx[1]*dx[2]
                   << "\nibm_wetted_area " << constant.area
                   << "\nibm_constant_pressure_force " << constant.pressure_force[0] << ' '
                   << constant.pressure_force[1] << ' ' << constant.pressure_force[2]
                   << "\nibm_linear_pressure_force " << linear.pressure_force[0] << ' '
                   << linear.pressure_force[1] << ' ' << linear.pressure_force[2] << '\n';

    const double roundoff = 2048 * std::numeric_limits<double>::epsilon();
    const Vec linear_error{linear.pressure_force[0] + polygon.volume,linear.pressure_force[1],
                           linear.pressure_force[2]};
    if (mask_mismatches != 0 || initialized.solid != center_solid || initialized.forced <= 0
        || !(std::abs(constant.area - polygon.area) < roundoff*polygon.area)
        || !(std::abs(linear.area - polygon.area) < roundoff*polygon.area)
        || !(norm(constant.pressure_force) < roundoff*polygon.area)
        || !(norm(linear_error) < roundoff*polygon.volume)
        || !(norm(constant.pressure_moment) < roundoff*polygon.area)
        || !(norm(linear.pressure_moment) < roundoff*polygon.volume)
        || !(std::abs(constant.area - circle.area) < 0.001*circle.area)
        || !(std::abs(linear.pressure_force[0] + circle.volume) < 0.002*circle.volume)
        || !(std::abs(constant.area - eb.area) < 0.01*circle.area)
        || !(std::abs(linear.pressure_force[0] + eb.volume) < 0.02*circle.volume)) {
        throw std::runtime_error("Production IBM cylinder mask, area or pressure load failed");
    }
}

void check_reference(std::string const& cylinder_path)
{
    constexpr Real length = 0.5;
    constexpr int sides = 64;
    const auto pi = std::acos(Real(-1));
    const amrex::Box domain(amrex::IntVect(0,0,0),amrex::IntVect(47,31,3));
    const amrex::RealBox physical({-2.,-2.,0.},{4.,2.,length});
    const amrex::Geometry geometry(domain,physical,amrex::CoordSys::cartesian,{0,0,1});
    amrex::BoxArray boxes(domain);
    boxes.maxSize(8);
    const amrex::DistributionMapping mapping(boxes);

    amrex::ParallelDescriptor::Barrier();
    const auto start = amrex::second();
    // CylinderIF's last argument selects fluid inside the cylinder.
    const amrex::EB2::CylinderIF cylinder(radius,2,{0,0,0},false);
    amrex::EB2::Build(amrex::EB2::makeShop(cylinder),geometry,0,0);
    const auto factory = amrex::makeEBFabFactory(geometry,boxes,mapping,{2,2,2},
                                                 amrex::EBSupport::full);
    Real setup_seconds = amrex::second() - start;
    amrex::ParallelDescriptor::ReduceRealMax(setup_seconds);

    const auto dx = geometry.CellSizeArray();
    const Real cell_volume = dx[0]*dx[1]*dx[2];
    const amrex::GpuArray<Real,3> area{dx[1]*dx[2],dx[0]*dx[2],dx[0]*dx[1]};
    auto const& volume = factory->getVolFrac();
    auto const& flags = factory->getMultiEBCellFlagFab();
    auto const faces = factory->getAreaFrac();
    auto const& wall_areas = factory->getBndryArea();
    auto const& centroids = factory->getBndryCent();
    auto const& normals = factory->getBndryNormal();

    Real solid_volume = 0, wetted_area = 0, max_closure_error = 0, max_normal_error = 0;
    amrex::RealArray constant_force{}, linear_force{};
    amrex::Long covered = 0, cut = 0, center_solid = 0;
    int invalid_wall = 0;
    for (amrex::MFIter mfi(volume); mfi.isValid(); ++mfi) {
        const auto vf = volume.const_array(mfi);
        auto const& flag_fab = flags[mfi];
        const auto fs = flag_fab.const_array();
        if (flag_fab.getType(mfi.validbox()) == amrex::FabType::multivalued) {
            invalid_wall = 1;
        }
        const bool has_cuts = flag_fab.getType(mfi.validbox()) == amrex::FabType::singlevalued;
        for (amrex::BoxIterator it(mfi.validbox()); it.ok(); ++it) {
            const auto p = it();
            const Real x = geometry.ProbLo(0) + (p[0] + 0.5)*dx[0];
            const Real y = geometry.ProbLo(1) + (p[1] + 0.5)*dx[1];
            center_solid += x*x + y*y <= radius*radius;
            covered += fs(p).isCovered();
            solid_volume += (1 - vf(p))*cell_volume;
            if (!has_cuts || !fs(p).isSingleValued()) {
                continue;
            }
            ++cut;
            const auto wall_area = wall_areas.const_array(mfi);
            const auto centroid = centroids.const_array(mfi);
            const auto normal = normals.const_array(mfi);
            const Real xb = x + centroid(p,0)*dx[0];
            const Real yb = y + centroid(p,1)*dx[1];
            const Real nx = normal(p,0), ny = normal(p,1), nz = normal(p,2);
            // EB2 stores wall area in reference-cell coordinates and the
            // physical outward normal of the fluid, pointing into the body.
            const Real physical_area = wall_area(p)*std::hypot(nx*area[0],ny*area[1],nz*area[2]);
            if (!std::isfinite(physical_area) || !(physical_area > 0)
                || !std::isfinite(xb) || !std::isfinite(yb) || !(nx*xb + ny*yb < 0)) {
                invalid_wall = 1;
            }
            max_normal_error = std::max(max_normal_error,std::abs(std::hypot(nx,ny,nz) - 1));
            wetted_area += physical_area;
            for (int d = 0; d < 3; ++d) {
                auto hi = p;
                ++hi[d];
                const auto af = faces[d]->const_array(mfi);
                const Real wall_area_vector = normal(p,d)*physical_area;
                const Real closure = (af(hi) - af(p))*area[d] + wall_area_vector;
                max_closure_error = std::max(max_closure_error,std::abs(closure));
                // The fluid's pressure traction is -p*n_fluid. This is the
                // reaction on the solid at constant pressure and at p=x.
                constant_force[d] += wall_area_vector;
                linear_force[d] += xb*wall_area_vector;
            }
        }
    }
    amrex::ParallelDescriptor::ReduceIntMax(invalid_wall);
    amrex::ParallelDescriptor::ReduceLongSum(covered);
    amrex::ParallelDescriptor::ReduceLongSum(cut);
    amrex::ParallelDescriptor::ReduceLongSum(center_solid);
    amrex::ParallelDescriptor::ReduceRealSum(solid_volume);
    amrex::ParallelDescriptor::ReduceRealSum(wetted_area);
    amrex::ParallelDescriptor::ReduceRealSum(constant_force.data(),3);
    amrex::ParallelDescriptor::ReduceRealSum(linear_force.data(),3);
    amrex::ParallelDescriptor::ReduceRealMax(max_closure_error);
    amrex::ParallelDescriptor::ReduceRealMax(max_normal_error);

    const Real exact_volume = pi*radius*radius*length;
    const Real exact_area = 2*pi*radius*length;
    const Real triangle_area = 2*sides*radius*std::sin(pi/sides)*length;
    const Real triangle_volume = 0.5*sides*radius*radius*std::sin(2*pi/sides)*length;
    amrex::Print() << std::setprecision(16)
                   << "eb_setup_seconds " << setup_seconds
                   << "\neb_covered_cells " << covered
                   << "\neb_cut_cells " << cut
                   << "\ncenter_solid_cells " << center_solid
                   << "\ncenter_mask_volume " << center_solid*cell_volume
                   << "\neb_solid_volume " << solid_volume
                   << "\nanalytic_solid_volume " << exact_volume
                   << "\n64_sided_solid_volume " << triangle_volume
                   << "\neb_wetted_area " << wetted_area
                   << "\nanalytic_wetted_area " << exact_area
                   << "\n64_sided_wetted_area " << triangle_area
                   << "\nmax_cut_cell_area_closure " << max_closure_error
                   << "\nmax_eb_normal_error " << max_normal_error
                   << "\nconstant_pressure_force " << constant_force[0] << ' '
                   << constant_force[1] << ' ' << constant_force[2]
                   << "\nlinear_pressure_force " << linear_force[0] << ' '
                   << linear_force[1] << ' ' << linear_force[2] << '\n';

    const Real epsilon = std::numeric_limits<Real>::epsilon();
    if (invalid_wall || !covered || !cut || covered >= center_solid || center_solid >= covered + cut
        || max_normal_error > 64*epsilon || max_closure_error > 64*epsilon*area[0]
        || !(std::abs(solid_volume - exact_volume) < 0.02*exact_volume)
        || !(std::abs(wetted_area - exact_area) < 0.01*exact_area)
        || !(std::hypot(constant_force[0],constant_force[1],constant_force[2]) < 256*epsilon*exact_area)
        || !(std::hypot(linear_force[0] + solid_volume,linear_force[1],linear_force[2])
             < 1024*epsilon*exact_volume)) {
        throw std::runtime_error("AMReX EB circular-cylinder geometry reference failed");
    }
    if (!cylinder_path.empty()) {
        check_ibm_reference(geometry,boxes,mapping,cylinder_path,center_solid,
                            {exact_volume,exact_area},{triangle_volume,triangle_area},
                            {solid_volume,wetted_area});
    }
}

} // namespace

int main(int argc, char** argv)
{
    const std::string cylinder_path = argc > 1 ? argv[1] : "";
    // The UCD is surface input for this program, not an AMReX parameter file.
    int amrex_argc = 1;
    char* arguments[]{argv[0],nullptr};
    char** amrex_argv = arguments;
    amrex::Initialize(amrex_argc,amrex_argv);
    int status = 0;
    try {
        if (argc > 2) {
            throw std::invalid_argument("Expected at most one cylinder UCD path");
        }
        check_reference(cylinder_path);
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::EB2::IndexSpace::clear();
    amrex::Finalize();
    return status;
}
