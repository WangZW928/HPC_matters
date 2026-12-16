#include "AVWiSCompatibleAdvance.H"
#include "AVWiSGeneralMomentum.H"
#include "AVWiSLegacyGrid.H"
#include "AVWiSMetricData.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
using namespace amrex;
using Vec = GpuArray<Real,3>;
using Views = GpuArray<Array4<Real const>,3>;
using Faces = Array<MultiFab,3>;
constexpr Real pi = 3.1415926535897932384626433832795;
constexpr Vec translation{0.31,-0.17,0.11};
constexpr Real epsilon = std::numeric_limits<Real>::epsilon();

void require(bool condition, std::string const& message)
{
    if (!condition) throw std::runtime_error(message);
}

AMREX_GPU_HOST_DEVICE Real dot(Vec const& a, Vec const& b)
{
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

AMREX_GPU_HOST_DEVICE Vec get(Array4<Real const> const& a, IntVect const& cell)
{
    return {a(cell,0), a(cell,1), a(cell,2)};
}

AMREX_GPU_HOST_DEVICE Vec blend(Real weight, Vec const& a, Vec const& b)
{
    return {weight*a[0]+(1-weight)*b[0],
            weight*a[1]+(1-weight)*b[1],
            weight*a[2]+(1-weight)*b[2]};
}

AMREX_GPU_HOST_DEVICE Vec normal_part(Vec const& value, Vec const& area)
{
    const Real factor = dot(value,area)/dot(area,area);
    return {factor*area[0], factor*area[1], factor*area[2]};
}

class ThreeDimensionalWarp final : public CoordinateMapping {
public:
    std::string id() const override { return "periodic_three_dimensional_warp"; }

    void fill_nodes(MultiFab& nodes, LogicalGrid const& logical) const override
    {
        const Vec h{logical.spacing[0], logical.spacing[1], logical.spacing[2]};
        for (MFIter mfi(nodes); mfi.isValid(); ++mfi) {
            const auto xyz = nodes.array(mfi);
            ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const Real x=i*h[0], y=j*h[1], z=k*h[2];
                xyz(i,j,k,0) = x + .055*std::sin(2*pi*y+.2)*std::sin(2*pi*z+.1)
                               + .018*std::sin(2*pi*x)*std::cos(2*pi*y);
                xyz(i,j,k,1) = y + .045*std::sin(2*pi*z+.4)*std::sin(2*pi*x-.3);
                xyz(i,j,k,2) = z + .032*std::sin(2*pi*x+.6)*std::sin(2*pi*y-.2);
            });
        }
    }
};

// A translated ABC Beltrami vortex is an exact unforced solution on the
// physical unit torus. Its periodic velocity decays as exp(-4*pi*pi*nu*t).
AMREX_GPU_HOST_DEVICE Vec exact_vortex(Vec const& xyz, Real time, Real viscosity)
{
    const Real x=2*pi*(xyz[0]-.31*time), y=2*pi*(xyz[1]+.17*time);
    const Real z=2*pi*(xyz[2]-.11*time);
    const Real amplitude = .23*std::exp(-4*pi*pi*viscosity*time);
    return {.31+amplitude*(std::sin(z)+std::cos(y)),
            -.17+amplitude*(std::sin(x)+std::cos(z)),
            .11+amplitude*(std::sin(y)+std::cos(x))};
}

AMREX_GPU_HOST_DEVICE Real bump_streamfunction(Vec const& xyz)
{
    const Real x=(xyz[0]-.7)/1.4, z=(xyz[2]-1.4)/1.25;
    const Real radius=1-x*x-z*z;
    if (radius<=0) return 0;
    const Real square=radius*radius;
    return .01*square*square;
}

Array<MultiFab const*,3> read(Faces const& fields);

void initialize_bump(MetricData const& metric, GeneralAdvanceGeometry const& grid,
                     GeneralVelocityBoundaryData const& boundary, Real viscosity,
                     MultiFab& velocity, Faces& flux)
{
    // Match the G9 unsteady fixture through its cell reconstruction. The
    // compatible projection then changes only what its constraint requires.
    const auto& geometry=grid.geometry;
    const Real span=1./geometry.Domain().length(0);
    Faces target, rate;
    for (int d=0; d<3; ++d) {
        target[d].define(flux[d].boxArray(),flux[d].DistributionMap(),1,0);
        rate[d].define(flux[d].boxArray(),flux[d].DistributionMap(),1,0);
        if (d==0) {
            flux[d].setVal(0);
        } else {
            for (MFIter mfi(flux[d]); mfi.isValid(); ++mfi) {
                const auto f=flux[d].array(mfi);
                const auto nodes=metric.node_coordinates_nd().const_array(mfi);
                ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    const IntVect low{i,j,k}, high{i,j+(d==2),k+(d==1)};
                    const Real jump=bump_streamfunction(get(nodes,high))-bump_streamfunction(get(nodes,low));
                    f(low)=(d==1 ? span : -span)*jump;
                });
            }
        }
        flux[d].OverrideSync(geometry.periodicity());
    }
    compute_general_momentum(read(flux),grid.face_area,grid.face_coefficients,
                             grid.cell_volume,geometry,boundary,viscosity,velocity,
                             {&target[0],&target[1],&target[2]}, {&rate[0],&rate[1],&rate[2]});
}

struct FaceSide {
    IntVect face;
    IntVect neighbor;
    Real cell_weight;
    int wall; // 0 interior, 1 slip, 2 no slip
};

struct Stencil {
    IntVect lower;
    IntVect upper;
    GpuArray<int,6> wall{};
    Vec high_weight{};

    Stencil(Geometry const& geometry, GeneralVelocityBoundaryData const& boundary)
        : lower(geometry.Domain().smallEnd()), upper(geometry.Domain().bigEnd())
    {
        for (int d=0; d<3; ++d) {
            high_weight[d] = .5+.25/geometry.Domain().length(d);
            if (!geometry.isPeriodic(d)) {
                for (int side=0; side<2; ++side) {
                    wall[2*d+side] = boundary.type[2*d+side]==GeneralVelocityBoundary::SlipWall ? 1 : 2;
                }
            }
        }
    }

    AMREX_GPU_HOST_DEVICE FaceSide side(IntVect const& c, int d, int high) const
    {
        const auto shift = IntVect::TheDimensionVector(d);
        return {high ? c+shift : c, high ? c+shift : c-shift,
                high ? high_weight[d] : 1-high_weight[d],
                c[d]==(high ? upper[d] : lower[d]) ? wall[2*d+high] : 0};
    }
};

Views views(Array<MultiFab const*,3> const& fields, MFIter const& mfi)
{
    return {fields[0]->const_array(mfi), fields[1]->const_array(mfi), fields[2]->const_array(mfi)};
}

Array<MultiFab const*,3> read(Faces const& fields)
{
    return {&fields[0], &fields[1], &fields[2]};
}

Real difference(MultiFab const& a, MultiFab const& b, int ghosts=0)
{
    MultiFab diff(a.boxArray(),a.DistributionMap(),a.nComp(),ghosts);
    MultiFab::Copy(diff,a,0,0,a.nComp(),ghosts);
    MultiFab::Subtract(diff,b,0,0,a.nComp(),ghosts);
    Real error=0;
    for (int c=0; c<a.nComp(); ++c) error=std::max(error,diff.norm0(c,ghosts));
    return error;
}

bool finite(MultiFab const& field, int ghosts=0)
{
    return !field.contains_nan(0,field.nComp(),ghosts) &&
           !field.contains_inf(0,field.nComp(),ghosts);
}

struct MassCheck {
    Real divergence = 0;
    Real mismatch = 0;
    Real wall_flux = 0;
};

MassCheck check_mass(MultiFab const& velocity, Faces const& flux, GeneralAdvanceGeometry const& grid,
                    Stencil const& stencil, MultiFab& checks)
{
    const auto& volume = grid.cell_volume;
    for (MFIter mfi(checks); mfi.isValid(); ++mfi) {
        const auto out=checks.array(mfi);
        const auto u=velocity.const_array(mfi);
        const auto vol=volume.const_array(mfi);
        const auto area=views(grid.face_area,mfi), flux_values=views(read(flux),mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            const IntVect c{i,j,k};
            const auto value=get(u,c);
            Real net=0, mismatch=0, wall_flux=0;
            for (int d=0; d<3; ++d) {
                for (int high=0; high<2; ++high) {
                    const auto side=stencil.side(c,d,high);
                    const auto s=get(area[d],side.face);
                    const Real actual=flux_values[d](side.face);
                    const Real expected=side.wall ? 0 :
                        dot(blend(side.cell_weight,value,get(u,side.neighbor)),s);
                    net+=(high ? actual : -actual);
                    mismatch=amrex::max(mismatch,std::abs(actual-expected));
                    if (side.wall) wall_flux=amrex::max(wall_flux,std::abs(actual));
                }
            }
            out(c,0)=net/vol(c);
            out(c,1)=mismatch;
            out(c,2)=wall_flux;
        });
    }
    require(finite(checks), "nonfinite mass or endpoint velocity");
    return {checks.norm0(0),checks.norm0(1),checks.norm0(2)};
}

void build_stress(MultiFab const& midpoint, GeneralAdvanceGeometry const& grid,
                  Stencil const& stencil, MultiFab& strain, Real viscosity)
{
    // Gauss's theorem gives V G = sum_faces (u_f tensor S_out).
    // Store the symmetric gradient, with viscosity applied in the balance.
    for (MFIter mfi(strain); mfi.isValid(); ++mfi) {
        const auto out=strain.array(mfi);
        const auto u=midpoint.const_array(mfi);
        const auto vol=grid.cell_volume.const_array(mfi);
        const auto area=views(grid.face_area,mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            const IntVect c{i,j,k};
            const auto value=get(u,c);
            Real gradient[3][3]{};
            for (int d=0; d<3; ++d) {
                for (int high=0; high<2; ++high) {
                    const auto side=stencil.side(c,d,high);
                    const auto s=get(area[d],side.face);
                    Vec trace{};
                    if (side.wall==0) {
                        trace=blend(side.cell_weight,value,get(u,side.neighbor));
                    } else if (side.wall==1) {
                        const auto normal=normal_part(value,s);
                        for (int m=0; m<3; ++m) trace[m]=value[m]-normal[m];
                    }
                    for (int m=0; m<3; ++m)
                        for (int n=0; n<3; ++n)
                            gradient[m][n]+=(high ? 1 : -1)*trace[m]*s[n];
                }
            }
            for (int m=0; m<3; ++m)
                for (int n=0; n<3; ++n)
                    out(c,3*m+n)=.5*(gradient[m][n]+gradient[n][m])/vol(c);
        });
    }
    if (viscosity > 0) strain.FillBoundary(grid.geometry.periodicity());
}

AMREX_GPU_HOST_DEVICE Vec traction(Array4<Real const> const& strain, IntVect const& cell,
                                  Vec const& area, Real viscosity)
{
    Vec force{};
    if (viscosity==0) return force;
    for (int m=0; m<3; ++m)
        for (int n=0; n<3; ++n)
            force[m]+=2*viscosity*strain(cell,3*m+n)*area[n];
    return force;
}

enum Check : int {
    Momentum=0, Kinetic=3, Dissipation, Energy, WallForce, TotalMomentum=WallForce+3,
    MomentumChange=TotalMomentum+3, PressureWork=MomentumChange+3, ViscousWork,
    ConvectiveWork, CheckCount
};

void check_balances(MultiFab const& before, MultiFab const& after, MultiFab const& midpoint,
                    MultiFab const& pressure, MultiFab const& strain, GeneralAdvanceGeometry const& grid,
                    Stencil const& stencil, GeneralAdvanceOptions const& options, MultiFab& checks)
{
    const Real dt=options.dt, viscosity=options.viscosity;
    for (MFIter mfi(checks); mfi.isValid(); ++mfi) {
        const auto out=checks.array(mfi);
        const auto old=before.const_array(mfi), now=after.const_array(mfi), u=midpoint.const_array(mfi);
        const auto p=pressure.const_array(mfi), strain_values=strain.const_array(mfi);
        const auto vol=grid.cell_volume.const_array(mfi);
        const auto area=views(grid.face_area,mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            const IntVect c{i,j,k};
            const auto value=get(u,c);
            const Real volume=vol(c);
            Vec momentum_flux{}, wall_force{};
            Real energy_flux=0, peak_pressure=0, peak_viscous=0, peak_convective=0;
            for (int d=0; d<3; ++d) {
                for (int high=0; high<2; ++high) {
                    const auto side=stencil.side(c,d,high);
                    auto s=get(area[d],side.face);
                    if (!high) for (auto& component : s) component=-component;
                    const auto stress=traction(strain_values,c,s,viscosity);
                    if (side.wall) {
                        // Stationary wall velocity trace is Q*u. The outward
                        // stress is (I-Q)*T*S, with Q the slip/no-slip trace.
                        const auto wall_stress=side.wall==1 ? normal_part(stress,s) : stress;
                        for (int m=0; m<3; ++m) {
                            const Real force=wall_stress[m]-p(c)*s[m];
                            wall_force[m]+=force;
                            momentum_flux[m]-=force;
                        }
                    } else {
                        const auto neighbor=get(u,side.neighbor);
                        const auto neighbor_stress=traction(strain_values,side.neighbor,s,viscosity);
                        const Real a=side.cell_weight, b=1-a;
                        const Real f=dot(blend(a,value,neighbor),s);
                        const Real p_face=b*p(c)+a*p(side.neighbor);
                        for (int m=0; m<3; ++m) {
                            momentum_flux[m]+=.5*f*(value[m]+neighbor[m])+p_face*s[m]
                                              - b*stress[m]-a*neighbor_stress[m];
                        }
                        const Real convection=.5*f*dot(value,neighbor);
                        const Real pressure_work=a*p(side.neighbor)*dot(value,s)+b*p(c)*dot(neighbor,s);
                        const Real viscous_work=b*dot(neighbor,stress)+a*dot(value,neighbor_stress);
                        energy_flux+=convection+pressure_work-viscous_work;
                        peak_pressure=amrex::max(peak_pressure,std::abs(pressure_work));
                        peak_viscous=amrex::max(peak_viscous,std::abs(viscous_work));
                        peak_convective=amrex::max(peak_convective,std::abs(convection));
                    }
                }
            }
            Real dissipation=0;
            for (int m=0; m<9; ++m)
                dissipation+=2*viscosity*volume*strain_values(c,m)*strain_values(c,m);
            const auto previous=get(old,c), current=get(now,c);
            const Real e0=.5*dot(previous,previous), e1=.5*dot(current,current);
            for (int m=0; m<3; ++m) {
                const Real change=current[m]-previous[m];
                out(c,Momentum+m)=change/dt+momentum_flux[m]/volume;
                out(c,WallForce+m)=wall_force[m];
                out(c,TotalMomentum+m)=volume*current[m];
                out(c,MomentumChange+m)=volume*change;
            }
            out(c,Kinetic)=(e1-e0)/dt+(energy_flux+dissipation)/volume;
            out(c,Dissipation)=dissipation;
            out(c,Energy)=volume*e1;
            out(c,PressureWork)=peak_pressure;
            out(c,ViscousWork)=peak_viscous;
            out(c,ConvectiveWork)=peak_convective;
        });
    }
    require(finite(checks), "nonfinite finite-volume balance");
}

Real initial_energy(MultiFab const& velocity, MultiFab const& volume)
{
    MultiFab energy(volume.boxArray(),volume.DistributionMap(),1,0);
    for (MFIter mfi(energy); mfi.isValid(); ++mfi) {
        const auto out=energy.array(mfi);
        const auto u=velocity.const_array(mfi), v=volume.const_array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            const IntVect c{i,j,k};
            const auto value=get(u,c);
            out(c)=.5*v(c)*dot(value,value);
        });
    }
    return energy.sum(0);
}

void check_result(GeneralAdvanceResult const& result, std::string const& context)
{
    if (!result.converged) {
        Print() << std::setprecision(17) << context << " status=" << int(result.status)
                << " pressure_status=" << int(result.pressure.status)
                << " iterations=" << result.iterations
                << " pressure_iterations=" << result.pressure.iterations
                << " pressure_residual=" << result.pressure.residual_l2
                << " momentum_defect=" << result.momentum_defect
                << " divergence=" << result.max_divergence << '\n';
        require(false,context+" did not converge");
    }
}

void check_projection_setup(GeneralAdvanceResult const& result, GeneralAdvanceOptions const& options,
                            bool previously_projected)
{
    if (options.pressure.preconditioner != GeneralPressurePreconditioner::GeometricMG) return;
    const bool reuse=previously_projected && options.reuse_pressure_preconditioner;
    require(result.pressure.iterations>0 && result.pressure_preconditioner_builds==int(!reuse) &&
            result.pressure_preconditioner_reuses==int(reuse),
            "projection did not use the expected geometric multigrid setup");
}

Real checkerboard_recovery(GeneralAdvanceState& state, GeneralAdvanceGeometry const& grid,
                           GeneralVelocityBoundaryData const& boundary, Stencil const& stencil,
                           GeneralAdvanceOptions const& options, CompatibleAdvanceWorkspace& workspace)
{
    MultiFab mode(state.pressure.boxArray(),state.pressure.DistributionMap(),1,1);
    Real maximum_error=0;
    // Cover every nonconstant parity combination, including each axial mode
    // and mixed modes with zero centered difference in all directions.
    for (int mask=1; mask<8; ++mask) {
        for (MFIter mfi(mode); mfi.isValid(); ++mfi) {
            const auto p=mode.array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const int parity=(mask&1 ? i : 0)+(mask&2 ? j : 0)+(mask&4 ? k : 0);
                p(i,j,k)=parity%2 ? -1 : 1;
            });
        }
        mode.FillBoundary(grid.geometry.periodicity());
        for (MFIter mfi(state.velocity); mfi.isValid(); ++mfi) {
            const auto velocity=state.velocity.array(mfi);
            const auto p=mode.const_array(mfi), v=grid.cell_volume.const_array(mfi);
            const auto area=views(grid.face_area,mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const IntVect c{i,j,k};
                Vec gradient{};
                // Apply the incidence transpose directly, using pressure
                // jumps, independently of the conservative traction oracle.
                for (int d=0; d<3; ++d) {
                    for (int high=0; high<2; ++high) {
                        const auto side=stencil.side(c,d,high);
                        const auto s=get(area[d],side.face);
                        const Real jump=(p(c)-p(side.neighbor))*(high ? 1 : -1);
                        for (int m=0; m<3; ++m) gradient[m]+=side.cell_weight*jump*s[m];
                    }
                }
                for (int m=0; m<3; ++m) velocity(c,m)=gradient[m]/v(c);
            });
        }
        Real input=0;
        for (int m=0; m<3; ++m) input=std::max(input,state.velocity.norm0(m));
        require(input>.1,"checkerboard pressure gradient test is degenerate");
        const auto result=project_compatible_flow(state,grid,boundary,options,workspace);
        check_result(result,"checkerboard "+std::to_string(mask)+" projection");
        check_projection_setup(result,options,mask>1);
        for (int m=0; m<3; ++m) maximum_error=std::max(maximum_error,state.velocity.norm0(m)/input);
        require(maximum_error<5.e-9 && state.step==0 && state.time==0 && state.pressure_time==0
                && state.pressure.min(0,2)==8 && state.pressure.max(0,2)==8,
                "checkerboard survived projection or projection changed pressure/time");
    }
    return maximum_error;
}

void check_rollback(GeneralAdvanceState& state, GeneralAdvanceGeometry const& grid,
                    GeneralVelocityBoundaryData const& boundary, GeneralAdvanceOptions options,
                    CompatibleAdvanceWorkspace& workspace, Faces const& flux)
{
    MultiFab old_velocity(state.velocity.boxArray(),state.velocity.DistributionMap(),3,2);
    MultiFab old_pressure(state.pressure.boxArray(),state.pressure.DistributionMap(),1,2);
    MultiFab::Copy(old_velocity,state.velocity,0,0,3,2);
    MultiFab::Copy(old_pressure,state.pressure,0,0,1,2);
    Faces old_flux;
    for (int d=0; d<3; ++d) {
        old_flux[d].define(flux[d].boxArray(),flux[d].DistributionMap(),1,0);
        MultiFab::Copy(old_flux[d],flux[d],0,0,1,0);
    }
    const auto old_time=state.time, old_pressure_time=state.pressure_time;
    const auto old_step=state.step;
    const auto unchanged=[&]() {
        require(state.time==old_time && state.pressure_time==old_pressure_time && state.step==old_step &&
                finite(state.velocity,2) && finite(state.pressure,2) &&
                difference(state.velocity,old_velocity,2)==0 && difference(state.pressure,old_pressure,2)==0,
                "rejected advance changed the cell state or timestamps");
        for (int d=0; d<3; ++d) {
            require(finite(flux[d]) && difference(flux[d],old_flux[d])==0,
                    "rejected advance changed a published face");
        }
    };
    // Adding a uniform integrated flux to all faces of a periodic axis
    // leaves every cell incidence unchanged. The cell velocity still
    // determines the face cache and must invalidate this supplied state.
    MultiFab inconsistent(flux[0].boxArray(),flux[0].DistributionMap(),1,0);
    MultiFab expected_inconsistent(inconsistent.boxArray(),inconsistent.DistributionMap(),1,0);
    MultiFab::Copy(inconsistent,flux[0],0,0,1,0);
    inconsistent.plus(.001,0,1,0);
    MultiFab::Copy(expected_inconsistent,inconsistent,0,0,1,0);
    auto inconsistent_state=state;
    require(grid.geometry.isPeriodic(0),"face-cache rejection fixture needs a periodic axis");
    inconsistent_state.flux[0]=&inconsistent;
    const auto checked=check_compatible_flow(inconsistent_state,grid,boundary,options,workspace);
    require(checked.status==GeneralAdvanceResult::Status::InvalidInitialState,
            "state validation accepted a divergence-free but inconsistent face cache");
    CompatibleAdvanceDiagnostics diagnostic;
    diagnostic.max_momentum_residual=17;
    const auto invalid=advance_compatible_flow(inconsistent_state,grid,boundary,options,workspace,&diagnostic);
    require(!invalid.converged && invalid.status==GeneralAdvanceResult::Status::InvalidInitialState &&
            inconsistent_state.time==old_time && inconsistent_state.pressure_time==old_pressure_time &&
            inconsistent_state.step==old_step && finite(inconsistent) &&
            difference(inconsistent,expected_inconsistent)==0 && diagnostic.max_momentum_residual==17,
            "face-cache rejection changed fields, metadata, or diagnostics");
    unchanged();

    auto limited=options;
    limited.max_iterations=1;
    const auto failed=advance_compatible_flow(state,grid,boundary,limited,workspace);
    require(!failed.converged && failed.status==GeneralAdvanceResult::Status::IterationLimit,
            "one-iteration nonlinear advance unexpectedly succeeded or returned the wrong failure");
    unchanged();

    // A distinct pressure failure must also preserve the fully published
    // state. Keep the reusable workspace for the following successful step.
    limited=options;
    if (options.pressure.preconditioner!=GeneralPressurePreconditioner::GeometricMG)
        limited.pressure.preconditioner=GeneralPressurePreconditioner::Diagonal;
    limited.pressure.max_iterations=1;
    const auto pressure_failed=advance_compatible_flow(state,grid,boundary,limited,workspace);
    require(!pressure_failed.converged && pressure_failed.status==GeneralAdvanceResult::Status::PressureFailure,
            "one-iteration pressure solve unexpectedly succeeded or returned the wrong failure");
    unchanged();
}

void write_fields(std::string const& path, Box const& domain, MetricData const& metric,
                  Faces const& flux, MultiFab const& velocity, MultiFab const& aligned_pressure)
{
    const auto& centers=metric.cell_center_coordinates_cc();
    const auto& volume=metric.cell_volume_cc();
    MultiFab packed(volume.boxArray(),volume.DistributionMap(),11,0);
    for (MFIter mfi(packed); mfi.isValid(); ++mfi) {
        const auto out=packed.array(mfi);
        const auto xyz=centers.const_array(mfi), v=volume.const_array(mfi);
        const auto u=velocity.const_array(mfi), p=aligned_pressure.const_array(mfi);
        const auto f=views(read(flux),mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            const IntVect c{i,j,k};
            for (int m=0; m<3; ++m) {
                out(c,m)=xyz(c,m);
                out(c,4+m)=f[m](c);
                out(c,7+m)=u(c,m);
            }
            out(c,3)=v(c);
            out(c,10)=p(c);
        });
    }
    DistributionMapping io(Vector<int>{ParallelDescriptor::IOProcessorNumber()});
    MultiFab gathered(BoxArray(domain),io,packed.nComp(),0);
    gathered.ParallelCopy(packed);
    Gpu::streamSynchronize();
    int ok=1;
    if (ParallelDescriptor::IOProcessor()) {
        FArrayBox host(domain,packed.nComp(),The_Pinned_Arena());
        Gpu::dtoh_memcpy(host.dataPtr(),gathered[0].dataPtr(),host.size()*sizeof(Real));
        const auto values=host.const_array();
        std::ofstream out(path);
        out << std::setprecision(17) << "i,j,k,x,y,z,volume,Fx,Fy,Fz,u,v,w,P_aligned\n";
        for (int k=0; k<=domain.bigEnd(2); ++k)
            for (int j=0; j<=domain.bigEnd(1); ++j)
                for (int i=0; i<=domain.bigEnd(0); ++i) {
                    out << i << ',' << j << ',' << k;
                    for (int c=0; c<packed.nComp(); ++c) out << ',' << values(i,j,k,c);
                    out << '\n';
                }
        out.close();
        ok=bool(out);
    }
    ParallelDescriptor::ReduceIntMin(ok);
    require(ok!=0,"cannot write compatible advance field sample");
}

std::ostream& array(std::ostream& out, Vec const& value)
{
    return out << '[' << value[0] << ',' << value[1] << ',' << value[2] << ']';
}

void audit(CoordinateMapping const& mapping, IntVect counts, bool nasa,
           GeneralAdvanceOptions const& options, int steps, int max_grid, std::string const& wall,
           bool checkerboard, bool rollback, std::string const& field_path)
{
    const Box domain(IntVect(0),counts-IntVect(1));
    const RealBox unit({0,0,0},{1,1,1});
    const int periods[]{1,wall=="periodic",!nasa};
    const Geometry geometry(domain,&unit,CoordSys::cartesian,periods);
    BoxArray boxes(domain);
    boxes.maxSize(max_grid);
    const DistributionMapping dm(boxes);
    MetricData metric;
    metric.define(boxes,dm,2);
    metric.build(mapping,LogicalGrid::from_cartesian_geometry(geometry),geometry);
    const auto metric_check=metric.validate();
    require(metric_check.passed,"fixture metric failed geometric conservation");
    const auto& volume=metric.cell_volume_cc();
    GeneralAdvanceGeometry grid{geometry,volume,{},{}};
    GeneralVelocityBoundaryData boundary;
    boundary.type.fill(wall=="no_slip" ? GeneralVelocityBoundary::NoSlipWall :
                                         GeneralVelocityBoundary::SlipWall);
    const Stencil stencil(geometry,boundary);
    MultiFab velocity(boxes,dm,3,2), pressure(boxes,dm,1,2), original(boxes,dm,3,0);
    MultiFab last(boxes,dm,3,0), midpoint(boxes,dm,3,1), strain(boxes,dm,9,1);
    MultiFab endpoint(boxes,dm,3,1), midpoint_pressure(boxes,dm,1,1);
    MultiFab mass_checks(boxes,dm,3,0), balances(boxes,dm,CheckCount,0);
    MultiFab aligned_pressure;
    if (!field_path.empty()) {
        aligned_pressure.define(boxes,dm,1,0);
        aligned_pressure.setVal(0);
    }
    velocity.setVal(7);
    pressure.setVal(8);
    Faces flux;
    GeneralAdvanceState state{{},velocity,pressure};
    Real cross=0, max_area=0;
    for (int d=0; d<3; ++d) {
        grid.face_area[d]=&metric.face_area_vector_fc(d);
        grid.face_coefficients[d]=&metric.face_gradient_metric_fc(d);
        flux[d].define(convert(boxes,IntVect::TheDimensionVector(d)),dm,1,0);
        flux[d].setVal(9);
        state.flux[d]=&flux[d];
        for (int m=0; m<3; ++m) {
            const auto size=grid.face_area[d]->norm0(m);
            max_area=std::max(max_area,size);
            if (m!=d) cross=std::max(cross,size);
        }
    }
    const Real total_volume=volume.sum(0);
    const Real volume_ratio=volume.max(0)/volume.min(0);
    require(cross/max_area>.015 && volume_ratio>1.05,"fixture lacks skew or volume variation");
    CompatibleAdvanceWorkspace workspace;
    Real checkerboard_error=0;
    if (checkerboard) {
        require(wall=="periodic" && counts[0]%2==0 && counts[1]%2==0 && counts[2]%2==0,
                "checkerboard fixture requires an even fully periodic grid");
        checkerboard_error=checkerboard_recovery(state,grid,boundary,stencil,options,workspace);
    }

    if (nasa) {
        initialize_bump(metric,grid,boundary,options.viscosity,velocity,flux);
    } else {
        for (MFIter mfi(velocity); mfi.isValid(); ++mfi) {
            const auto u=velocity.array(mfi);
            const auto xyz=metric.cell_center_coordinates_cc().const_array(mfi);
            const Real viscosity=options.viscosity;
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const IntVect c{i,j,k};
                const Vec initial=exact_vortex(get(xyz,c),0,viscosity);
                for (int m=0; m<3; ++m) u(c,m)=initial[m];
            });
        }
    }

    const Real unprojected_energy=initial_energy(velocity,volume);
    MultiFab::Copy(last,velocity,0,0,3,0);
    const auto projection=project_compatible_flow(state,grid,boundary,options,workspace);
    check_result(projection,"initial vortex projection");
    check_projection_setup(projection,options,checkerboard);
    require(state.step==0 && state.time==0 && state.pressure_time==0 &&
            pressure.min(0,2)==8 && pressure.max(0,2)==8,
            "initial projection modified pressure or time metadata");
    MultiFab::Copy(original,velocity,0,0,3,0);

    constexpr Real divergence_limit=2.e-9;
    MassCheck maxima;
    auto audit_mass=[&]() {
        MultiFab::Copy(endpoint,velocity,0,0,3,0);
        endpoint.FillBoundary(geometry.periodicity());
        const auto mass=check_mass(endpoint,flux,grid,stencil,mass_checks);
        Real flux_scale=0;
        for (auto const& face : flux) {
            require(finite(face),"nonfinite endpoint face");
            flux_scale=std::max(flux_scale,face.norm0());
        }
        require(flux_scale>1.e-6 && mass.divergence<=divergence_limit &&
                mass.mismatch<=256*epsilon*flux_scale && mass.wall_flux==0,
                "endpoint mass, shared face value or wall impermeability");
        maxima.divergence=std::max(maxima.divergence,mass.divergence);
        maxima.mismatch=std::max(maxima.mismatch,mass.mismatch);
        maxima.wall_flux=std::max(maxima.wall_flux,mass.wall_flux);
    };
    audit_mass();

    const Real e_start=initial_energy(velocity,volume);
    require(e_start>1.e-7 && unprojected_energy>0,"initial vortex energy is degenerate");
    MultiFab::Subtract(last,velocity,0,0,3,0);
    const Real projection_correction_energy=initial_energy(last,volume);
    const Real projection_fraction_lost=(unprojected_energy-e_start)/unprojected_energy;
    const Real projection_orthogonality_error=
        std::abs(unprojected_energy-e_start-projection_correction_energy)/unprojected_energy;
    require(projection_fraction_lost>0 && projection_fraction_lost<1 &&
            projection_orthogonality_error<=2.e-10,
            "startup projection is not orthogonal in the volume-weighted kinetic norm");
    Vec initial_momentum{};
    for (int m=0; m<3; ++m) initial_momentum[m]=MultiFab::Dot(velocity,m,volume,0,1,0);
    if (wall=="periodic") {
        for (int m=0; m<3; ++m)
            require(std::abs(initial_momentum[m]/total_volume-translation[m])<.025,
                    "periodic vortex mean velocity fixture failed");
    }
    Vec impulse{}, maximum_momentum_residual{}, maximum_impulse_residual{}, final_momentum{};
    Real energy=e_start, dissipated=0, max_energy_growth=0, max_energy_budget=0;
    Real max_kinetic=0, maximum_wall_force=0, maximum_gauge=0, maximum_pressure=0;
    Real max_convective=0, max_pressure_work=0, max_viscous=0;
    int max_iterations=0, max_pressure_iterations=0;
    int step_pressure_builds=0, step_pressure_reuses=0;

    for (int step=1; step<=steps; ++step) {
        MultiFab::Copy(last,velocity,0,0,3,0);
        const auto result=advance_compatible_flow(state,grid,boundary,options,workspace);
        check_result(result,"step "+std::to_string(step));
        const Real time_slop=8*epsilon*step*(step*options.dt);
        require(state.step==step &&
                std::abs(state.time-step*options.dt)<=time_slop &&
                std::abs(state.pressure_time-(step-.5)*options.dt)<=time_slop,
                "endpoint or pressure midpoint timestamp");
        max_iterations=std::max(max_iterations,result.iterations);
        max_pressure_iterations=std::max(max_pressure_iterations,result.pressure.iterations);
        step_pressure_builds+=result.pressure_preconditioner_builds;
        step_pressure_reuses+=result.pressure_preconditioner_reuses;
        if (options.pressure.preconditioner==GeneralPressurePreconditioner::GeometricMG) {
            if (options.reuse_pressure_preconditioner) {
                require(result.pressure_preconditioner_builds==0 && result.pressure_preconditioner_reuses>0,
                        "midpoint advance did not reuse geometric multigrid");
            } else {
                require(result.pressure_preconditioner_builds>0 && result.pressure_preconditioner_reuses==0,
                        "midpoint advance did not rebuild geometric multigrid");
            }
        }
        audit_mass();
        MultiFab::LinComb(midpoint,.5,last,0,.5,velocity,0,0,3,0);
        midpoint.FillBoundary(geometry.periodicity());
        MultiFab::Copy(midpoint_pressure,pressure,0,0,1,0);
        midpoint_pressure.FillBoundary(geometry.periodicity());
        maximum_pressure=std::max(maximum_pressure,pressure.norm0(0));
        maximum_gauge=std::max(maximum_gauge,std::abs(MultiFab::Dot(pressure,0,volume,0,1,0)/total_volume));
        build_stress(midpoint,grid,stencil,strain,options.viscosity);
        check_balances(last,velocity,midpoint,midpoint_pressure,strain,grid,stencil,options,balances);
        for (int m=0; m<3; ++m) {
            maximum_momentum_residual[m]=std::max(maximum_momentum_residual[m],balances.norm0(Momentum+m));
            const Real wall_force=balances.sum(WallForce+m);
            maximum_wall_force=std::max(maximum_wall_force,std::abs(wall_force));
            const Real wall_impulse=options.dt*wall_force;
            impulse[m]+=wall_impulse;
            const Real change=balances.sum(MomentumChange+m);
            maximum_impulse_residual[m]=std::max(maximum_impulse_residual[m],std::abs(change-wall_impulse));
            final_momentum[m]=balances.sum(TotalMomentum+m);
        }
        max_kinetic=std::max(max_kinetic,balances.norm0(Kinetic));
        max_convective=std::max(max_convective,balances.norm0(ConvectiveWork));
        max_pressure_work=std::max(max_pressure_work,balances.norm0(PressureWork));
        max_viscous=std::max(max_viscous,balances.norm0(ViscousWork));
        const Real next_energy=balances.sum(Energy);
        const Real step_dissipation=options.dt*balances.sum(Dissipation);
        require(step_dissipation>=0,"negative dissipation");
        max_energy_growth=std::max(max_energy_growth,(next_energy-energy)/e_start);
        max_energy_budget=std::max(max_energy_budget,std::abs(next_energy-energy+step_dissipation)/e_start);
        energy=next_energy;
        dissipated+=step_dissipation;

        if (!field_path.empty() && (step==steps/2 || step==steps/2+1))
            MultiFab::Saxpy(aligned_pressure,.5,pressure,0,0,1,0);
        if (rollback && step==1) check_rollback(state,grid,boundary,options,workspace,flux);
    }
    const Real velocity_change=difference(velocity,original);
    const Real global_energy_error=std::abs(energy-e_start+dissipated)/e_start;
    Vec global_momentum_error{};
    const Real momentum_scale=std::sqrt(2*total_volume*e_start);
    for (int m=0; m<3; ++m)
        global_momentum_error[m]=std::abs(final_momentum[m]-initial_momentum[m]-impulse[m])/momentum_scale;
#ifdef AMREX_USE_GPU
    constexpr char const* backend="CUDA";
#else
    constexpr char const* backend="CPU";
#endif
    std::ostringstream line;
    line << std::setprecision(17)
         << "COMPATIBLE_ADVANCE {\"schema\":\"avwis-compatible-advance-contract-v1\""
         << ",\"backend\":\"" << backend << "\",\"ranks\":" << ParallelDescriptor::NProcs()
         << ",\"box_count\":" << boxes.size() << ",\"n_cell\":[" << counts[0] << ',' << counts[1]
         << ',' << counts[2] << "],\"steps\":" << state.step << ",\"dt\":" << options.dt
         << ",\"viscosity\":" << options.viscosity << ",\"wall\":\"" << wall
         << "\",\"nasa_grid\":" << (nasa ? "true" : "false")
         << ",\"rollback\":" << (rollback ? "true" : "false")
         << ",\"checkerboard\":" << (checkerboard ? "true" : "false")
         << ",\"checkerboard_relative_error\":" << checkerboard_error
         << ",\"area_cross_ratio\":" << cross/max_area << ",\"volume_ratio\":" << volume_ratio
         << ",\"max_divergence\":" << maxima.divergence << ",\"max_flux_mismatch\":" << maxima.mismatch
         << ",\"max_wall_flux\":" << maxima.wall_flux << ",\"max_pressure_gauge\":" << maximum_gauge
         << ",\"max_pressure\":" << maximum_pressure << ",\"velocity_change\":" << velocity_change
         << ",\"max_nonlinear_iterations\":" << max_iterations
         << ",\"max_pressure_iterations\":" << max_pressure_iterations
         << ",\"projection_pressure_preconditioner_builds\":" << projection.pressure_preconditioner_builds
         << ",\"projection_pressure_preconditioner_reuses\":" << projection.pressure_preconditioner_reuses
         << ",\"step_pressure_preconditioner_builds\":" << step_pressure_builds
         << ",\"step_pressure_preconditioner_reuses\":" << step_pressure_reuses
         << ",\"max_kinetic_residual\":" << max_kinetic
         << ",\"max_convective_face_work\":" << max_convective
         << ",\"max_pressure_face_work\":" << max_pressure_work
         << ",\"max_viscous_face_work\":" << max_viscous
         << ",\"max_wall_force\":" << maximum_wall_force
         << ",\"unprojected_energy\":" << unprojected_energy
         << ",\"projection_fraction_lost\":" << projection_fraction_lost
         << ",\"projection_orthogonality_error\":" << projection_orthogonality_error
         << ",\"initial_energy\":" << e_start << ",\"final_energy\":" << energy
         << ",\"dissipated_energy\":" << dissipated << ",\"max_relative_energy_growth\":" << max_energy_growth
         << ",\"max_relative_energy_budget_error\":" << max_energy_budget
         << ",\"global_relative_energy_budget_error\":" << global_energy_error
         << ",\"max_momentum_residual\":";
    array(line,maximum_momentum_residual) << ",\"max_momentum_impulse_error\":";
    array(line,maximum_impulse_residual) << ",\"global_relative_momentum_error\":";
    array(line,global_momentum_error) << ",\"initial_momentum\":";
    array(line,initial_momentum) << ",\"final_momentum\":";
    array(line,final_momentum) << ",\"wall_impulse\":";
    array(line,impulse) << "}\n";
    Print() << line.str();

    for (int m=0; m<3; ++m) {
        require(maximum_momentum_residual[m]<2.e-8, "local momentum equation failed");
        require(maximum_impulse_residual[m]/momentum_scale<5.e-12 &&
                global_momentum_error[m]<2.e-10,"global momentum and wall impulse differ");
    }
    require(max_kinetic<1.e-8 && max_energy_budget<5.e-12 && global_energy_error<2.e-10 &&
            max_energy_growth<5.e-12,"local or global kinetic energy equation failed");
    require(velocity_change>1.e-9 && maximum_pressure>1.e-7 && maximum_gauge<2.e-12 &&
            max_convective>1.e-10 && max_pressure_work>1.e-12 &&
            max_iterations>1,"fixture lacks resolved evolution or pressure gauge");
    require(wall=="periodic" ? maximum_wall_force==0 : maximum_wall_force>1.e-9,
            "fixture lacks nonzero wall impulse");
    require(options.viscosity>0 ? dissipated>0 && max_viscous>0 : dissipated==0 && max_viscous==0,
            "viscous balance exercise");
    if (!field_path.empty()) write_fields(field_path,domain,metric,flux,velocity,aligned_pressure);
}

void run()
{
    ParmParse pp("test");
    int n=8, steps=8, max_grid=4, ranks=ParallelDescriptor::NProcs();
    bool checkerboard=false, rollback=false;
    std::string wall="periodic", nasa_grid, topology, field_path, pressure_method="diagonal";
    GeneralAdvanceOptions options;
    options.dt=.01;
    options.viscosity=0;
    options.max_iterations=60;
    options.relative_tolerance=5.e-13;
    options.absolute_tolerance=5.e-15;
    options.divergence_tolerance=1.e-9;
    options.pressure={4000,3.e-13,1.e-16};
    pp.query("n",n);
    pp.query("steps",steps);
    pp.query("ranks",ranks);
    pp.query("max_grid",max_grid);
    pp.query("dt",options.dt);
    pp.query("viscosity",options.viscosity);
    pp.query("wall",wall);
    pp.query("checkerboard",checkerboard);
    pp.query("rollback",rollback);
    pp.query("pressure_method",pressure_method);
    pp.query("reuse_pressure_preconditioner",options.reuse_pressure_preconditioner);
    pp.query("nasa_grid",nasa_grid);
    pp.query("topology",topology);
    pp.query("fields",field_path);
    require(ranks==ParallelDescriptor::NProcs(),"fixture launched with the wrong rank count");
    require(n>=4 && steps>=2 && max_grid>=2 && options.dt>0 && options.viscosity>=0 &&
            (field_path.empty() || steps%2==0),"invalid compatible advance fixture controls");
    require(wall=="periodic" || wall=="slip" || wall=="no_slip","unknown fixture wall");
    if (pressure_method=="normal-ldlt") {
        options.pressure.preconditioner=GeneralPressurePreconditioner::NormalLDLT;
    } else if (pressure_method=="geometric-mg" || pressure_method=="geometric_mg") {
        options.pressure.preconditioner=GeneralPressurePreconditioner::GeometricMG;
    } else {
        require(pressure_method=="diagonal","unknown pressure method");
    }
    if (!nasa_grid.empty()) {
        require(wall=="slip" && !topology.empty(),"NASA fixture requires stationary slip and Plot3D topology");
        const LegacyGridMapping mapping(nasa_grid,LegacyGridFormat::Plot3DText,1,topology);
        audit(mapping,mapping.cell_counts(),true,options,steps,max_grid,wall,checkerboard,rollback,field_path);
    } else {
        audit(ThreeDimensionalWarp{},IntVect(n),false,options,steps,max_grid,wall,checkerboard,rollback,field_path);
    }
}
}

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status=0;
    try {
        run();
    } catch (std::exception const& error) {
        amrex::Print() << "Compatible advance contract failed: " << error.what() << '\n';
        status=1;
    }
    amrex::Finalize();
    return status;
}
