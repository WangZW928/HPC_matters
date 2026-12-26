#include "AVWiSIBMappedLoads.H"
#include "AVWiSIBAdvance.H"
#include "MappedReference.H"

namespace {

using namespace mapped_test;

Vec moment(Vec const& center, Vec const& force)
{
    return {center[2]*force[1]-center[1]*force[2],
            center[0]*force[2]-center[2]*force[0],
            center[1]*force[0]-center[0]*force[1]};
}

void run(double stretch, int block)
{
    Box const domain({0,0,0},{15,15,7});
    RealBox const physical({-2.,-2.,0.},{2.,2.,2.});
    Geometry const grid(domain,physical,CoordSys::cartesian,{0,0,1});
    auto const logical = LogicalGrid::from_cartesian_geometry(grid);
    BoxArray cells(domain);
    cells.maxSize(block);
    DistributionMapping const distribution(cells);
    AnalyticOrthogonalMappingParameters params;
    params.stretch[1] = stretch;
    AnalyticOrthogonalCoordinateMapping const mapping(params);
    MetricData metric;
    metric.define(cells,distribution);
    metric.build(mapping,logical,grid);

    // The box straddles the periodic seam. The tangential field is zero
    // inside its y span and linear outside. Only the two y faces contribute.
    constexpr double a = 0.48, b = 0.72, shear = 0.7, nu = 0.03;
    Surface mesh;
    append_box(mesh,a);
    for (auto& point : mesh.points) point[1] = std::copysign(b,point[1]);
    SurfaceSearch const box(std::move(mesh));
    MappedProjection const body(grid,metric,metric.epoch(),box);
    auto const& tags = body.tags();
    avwis::ibm::detail::MappedLoadGrid const line(metric,metric.epoch());
    Exact const exact{stretch};
    MultiFab pressure(cells,distribution,1,1), velocity(cells,distribution,3,1);
    for (MFIter mfi(pressure); mfi.isValid(); ++mfi) {
        FArrayBox p(mfi.fabbox(),1,The_Pinned_Arena()), u(mfi.fabbox(),3,The_Pinned_Arena());
        for (BoxIterator bit(mfi.fabbox()); bit.ok(); ++bit) {
            auto const c = exact.center(bit());
            p(bit()) = 0.31+0.7*c[0]-0.41*c[1];
            u(bit(),0) = shear*std::max(0.,std::abs(c[1])-b);
            u(bit(),1) = u(bit(),2) = 0;
        }
        Gpu::htod_memcpy(pressure[mfi].dataPtr(),p.dataPtr(),std::size_t(p.size())*sizeof(Real));
        Gpu::htod_memcpy(velocity[mfi].dataPtr(),u.dataPtr(),std::size_t(u.size())*sizeof(Real));
    }
    Vec const center{0.32,-0.29,0.16};
    double const volume = 8*a*a*b;
    Vec const fp{-0.7*volume,0.41*volume,0}, fv{8*nu*shear*a*a,0,0};
    auto const mp = moment(center,fp), mv = moment(center,fv);
    auto load = [&](ShearScheme scheme) {
        return avwis::ibm::detail::integrate_mapped_loads(grid,line,box,center,tags,
                                                           velocity,pressure,nu,scheme);
    };
    double error = 0;
    for (auto scheme : {ShearScheme::LinearFit,ShearScheme::Quadratic}) {
        auto const result = load(scheme);
        error = std::max(error,std::abs(result.area-8*(a*a+2*a*b)));
        for (int n = 0; n < 3; ++n) {
            error = std::max({error,std::abs(result.pressure_force[n]-fp[n]),
                              std::abs(result.viscous_force[n]-fv[n]),
                              std::abs(result.pressure_moment[n]-mp[n]),
                              std::abs(result.viscous_moment[n]-mv[n])});
        }
    }
    Print() << "Mapped loads y=" << stretch << " block=" << block << " error=" << error << '\n';
    check(error < 2.e-12,"incorrect physical pressure, shear, area or moment");

    Advance flow(grid,metric,metric.epoch(),box,{});
    flow.initialize(0.004);
    auto const first = flow.body_loads({center}).front();
    flow.trial(0.004,{},{});
    auto const trial = flow.trial_body_loads({center}).front();
    flow.reject_trial();
    auto const retry = flow.body_loads({center}).front();
    check(retry.pressure_force == first.pressure_force &&
          retry.viscous_moment == first.viscous_moment &&
          trial.pressure_force != first.pressure_force,"trial and accepted loads are inconsistent");
    metric.rebuild(mapping,logical,grid);
    rejected([&] { load(ShearScheme::LinearFit); },"current built metric epoch");
}

} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        run(0,4);
        run(0.35,4);
        run(0.35,8);
        run(-0.35,4);
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(status);
    amrex::Finalize();
    return status;
}
