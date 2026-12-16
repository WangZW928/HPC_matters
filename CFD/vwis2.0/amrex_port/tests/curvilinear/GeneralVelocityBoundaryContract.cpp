#include "AVWiSGeneralVelocityBoundary.H"
#include "AVWiSGeneralPressureSolve.H"

#include <AMReX.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>
#include <cmath>
#include <stdexcept>

namespace {
using amrex::Real;
using Vector = amrex::GpuArray<Real,3>;
constexpr int n = 8;
constexpr Real unmodified = 9;
constexpr Real h = 1.0/n;
constexpr Real wave = 6.2831853071795864769;

AMREX_GPU_HOST_DEVICE
Vector interior(int i, int j, int k)
{
    return {1+0.1*i,2-0.2*j,3+0.3*k};
}

AMREX_GPU_HOST_DEVICE
Vector area(int d, int i, int j, int k)
{
    // Rows of the adjugate of a cyclic smooth twist Jacobian, evaluated at
    // face centers. h² converts the oriented area vectors to integrated units.
    Real const a = 0.23*std::cos(wave*(j+(d != 1 ? 0.5 : 0))*h);
    Real const b = 0.23*std::cos(wave*(k+(d != 2 ? 0.5 : 0))*h);
    Real const c = 0.23*std::cos(wave*(i+(d != 0 ? 0.5 : 0))*h);
    if (d == 0) return {h*h,-a*h*h,a*b*h*h};
    if (d == 1) return {b*c*h*h,h*h,-b*h*h};
    return {-c*h*h,c*a*h*h,h*h};
}

AMREX_GPU_HOST_DEVICE
Vector wall(int d, int j, int k)
{
    return d == 0 ? Vector{0.8,0.1*j,0.3*k} : Vector{0.2*k,-0.7,0.3};
}

void check(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

template<class Expected>
void check_point(amrex::MultiFab const& field, amrex::IntVect const& point,
                 bool include_ghosts, Expected expected, char const* message)
{
    amrex::ReduceOps<amrex::ReduceOpMax> reduce;
    amrex::ReduceData<Real> data(reduce);
    using Tuple = typename decltype(data)::Type;
    int tested = 0;
    for (amrex::MFIter mfi(field); mfi.isValid(); ++mfi) {
        auto const box = include_ghosts ? field[mfi].box() : mfi.validbox();
        if (!box.contains(point)) continue;
        ++tested;
        auto const values = field.const_array(mfi);
        int const components = field.nComp();
        reduce.eval(amrex::Box(point,point,box.ixType()),data,
            [=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
                Real error = 0;
                auto const reference = expected();
                for (int c = 0; c < components; ++c) {
                    Real const difference = std::abs(values(i,j,k,c)-reference[c]);
                    error = amrex::max(error,std::isfinite(difference) ? difference : Real(1));
                }
                return {error};
            });
    }
    Real error = amrex::get<0>(data.value());
    amrex::ParallelDescriptor::ReduceRealMax(error);
    amrex::ParallelDescriptor::ReduceIntSum(tested);
    check(tested != 0 && error < 1e-13,message);
}

AMREX_GPU_HOST_DEVICE
Vector reflected_slip(Vector const& u, Vector const& s)
{
    Real norm = std::sqrt(s[0]*s[0]+s[1]*s[1]+s[2]*s[2]);
    Real projected = (s[0]*u[0]+s[1]*u[1]+s[2]*u[2])/norm;
    return {u[0]-2*projected*s[0]/norm,u[1]-2*projected*s[1]/norm,u[2]-2*projected*s[2]/norm};
}

void run(int box_size)
{
    using Type = GeneralVelocityBoundary;
    amrex::Box const domain({0,0,0},{n-1,n-1,n-1});
    amrex::RealBox const unit({0,0,0},{1,1,1});
    amrex::Array<int,3> const periodic{0,0,1};
    amrex::Geometry const geometry(domain,&unit,0,periodic.data());
    amrex::BoxArray boxes(domain);
    boxes.maxSize(box_size);
    amrex::DistributionMapping const dm(boxes);
    amrex::MultiFab u(boxes,dm,3,2);
    u.setVal(unmodified);
    for (amrex::MFIter mfi(u,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const values = u.array(mfi);
        amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            auto const v = interior(i,j,k);
            for (int c = 0; c < 3; ++c) values(i,j,k,c) = v[c];
        });
    }
    amrex::Array<amrex::MultiFab,2> metrics, imposed, targets;
    amrex::Array<amrex::MultiFab const*,3> area_view{};
    amrex::Array<amrex::MultiFab*,3> flux{};
    GeneralVelocityBoundaryData boundary;
    boundary.type = {Type::NoSlipWall,Type::NoSlipWall,Type::SlipWall,Type::Inlet,Type::Inlet,Type::Inlet};
    for (int d = 0; d < 2; ++d) {
        auto const faces = amrex::convert(boxes,amrex::IntVect::TheDimensionVector(d));
        metrics[d].define(faces,dm,3,2);
        imposed[d].define(faces,dm,3,2);
        targets[d].define(faces,dm,1,0);
        targets[d].setVal(unmodified);
        area_view[d] = &metrics[d];
        flux[d] = &targets[d];
        for (amrex::MFIter mfi(metrics[d],amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const q = metrics[d].array(mfi);
            auto const v = imposed[d].array(mfi);
            amrex::ParallelFor(mfi.tilebox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                auto const s = area(d,i,j,k);
                auto const w = wall(d,j,k);
                for (int c = 0; c < 3; ++c) {
                    q(i,j,k,c) = s[c];
                    v(i,j,k,c) = w[c];
                }
            });
        }
        metrics[d].OverrideSync(geometry.periodicity());
        imposed[d].OverrideSync(geometry.periodicity());
        metrics[d].FillBoundary(geometry.periodicity());
        imposed[d].FillBoundary(geometry.periodicity());
        boundary.velocity[2*d+1] = &imposed[d];
    }

    auto invalid = boundary;
    invalid.velocity[3] = nullptr;
    bool rejected = false;
    try {
        fill_general_velocity_boundary(u,area_view,geometry,invalid,flux);
    } catch (std::invalid_argument const&) {
        rejected = true;
    }
    check(rejected && targets[0].min(0) == unmodified,"rejected inlet published target flux");
    check_point(u,{-1,2,2},true,[] AMREX_GPU_DEVICE() noexcept {
        return Vector{unmodified,unmodified,unmodified};
    },"rejected inlet touched physical ghost");

    fill_general_velocity_boundary(u,area_view,geometry,boundary,flux);
    check_point(u,{5,3,2},false,[] AMREX_GPU_DEVICE() noexcept { return interior(5,3,2); },
                "valid velocity changed");
    check_point(u,{-2,2,2},true,[] AMREX_GPU_DEVICE() noexcept {
        auto q = interior(1,2,2);
        return Vector{-q[0],-q[1],-q[2]};
    },"stationary wall second ghost");
    check_point(u,{n,3,2},true,[] AMREX_GPU_DEVICE() noexcept {
        auto q = interior(n-1,3,2);
        auto w = wall(0,3,2);
        return Vector{2*w[0]-q[0],2*w[1]-q[1],2*w[2]-q[2]};
    },"moving wall first ghost");
    check_point(u,{2,-1,2},true,[] AMREX_GPU_DEVICE() noexcept {
        return reflected_slip(interior(2,0,2),area(1,2,0,2));
    },"curved wall local-normal slip");
    check_point(u,{2,n+1,2},true,[] AMREX_GPU_DEVICE() noexcept {
        auto q = interior(2,n-2,2);
        auto w = wall(1,n-1,2);
        return Vector{2*w[0]-q[0],2*w[1]-q[1],2*w[2]-q[2]};
    },"specified inlet second ghost");
    check_point(u,{-1,-1,-1},true,[] AMREX_GPU_DEVICE() noexcept {
        auto q = interior(0,0,n-1);
        return reflected_slip({-q[0],-q[1],-q[2]},area(1,0,0,n-1));
    },"wall corner composition across periodic seam");

    check_point(targets[0],{0,3,2},false,[] AMREX_GPU_DEVICE() noexcept { return Vector{}; },
                "stationary wall flux");
    check_point(targets[0],{n,3,2},false,[] AMREX_GPU_DEVICE() noexcept {
        auto s = area(0,n,3,2);
        auto w = wall(0,3,2);
        return Vector{s[0]*w[0]+s[1]*w[1]+s[2]*w[2],0,0};
    },"moving wall integrated flux");
    check_point(targets[1],{2,n,2},false,[] AMREX_GPU_DEVICE() noexcept {
        auto s = area(1,2,n,2);
        auto w = wall(1,n-1,2);
        return Vector{s[0]*w[0]+s[1]*w[1]+s[2]*w[2],0,0};
    },"specified inlet integrated flux");
    check_point(targets[0],{4,3,2},false,[] AMREX_GPU_DEVICE() noexcept { return Vector{unmodified,0,0}; },
                "internal shared face flux changed");

    auto const& faces = targets[1].boxArray();
    amrex::MultiFab predicted(faces,dm,1,0), neumann(faces,dm,1,0);
    predicted.setVal(0.2);
    neumann.setVal(unmodified);
    set_general_pressure_neumann_flux(predicted,targets[1],geometry,1,true,0.1,neumann);
    check_point(neumann,{2,n,2},false,[] AMREX_GPU_DEVICE() noexcept {
        auto s = area(1,2,n,2);
        auto w = wall(1,n-1,2);
        return Vector{(0.2-s[0]*w[0]-s[1]*w[1]-s[2]*w[2])/0.1,0,0};
    },"velocity target is incompatible with pressure Neumann sign");

    boundary.type[1] = Type::Outflow;
    targets[0].setVal(unmodified);
    fill_general_velocity_boundary(u,area_view,geometry,boundary,flux);
    check_point(u,{n+1,3,-1},true,[] AMREX_GPU_DEVICE() noexcept { return interior(n-1,3,n-1); },
                "outflow extrapolation at the periodic seam");
    check_point(targets[0],{n,3,2},false,[] AMREX_GPU_DEVICE() noexcept { return Vector{unmodified,0,0}; },
                "pressure outlet flux target changed");

    metrics[1].setVal(0);
    rejected = false;
    try {
        fill_general_velocity_boundary(u,area_view,geometry,boundary,flux);
    } catch (std::invalid_argument const&) {
        rejected = true;
    }
    check(rejected,"zero-area physical wall was accepted");
}
}

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        run(8);
        run(4);
        amrex::Print() << "General curved-wall velocity boundary contract passed\n";
    } catch (std::exception const& error) {
        amrex::Print() << error.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
