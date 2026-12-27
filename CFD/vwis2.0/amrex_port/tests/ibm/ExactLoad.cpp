// Exact steady axial shear in a mixed-boundary channel. The companion
// script supplies the equipotential contour and the scalar seed once.
#include "AVWiSIBCheckpoint.H"
#include "AVWiSIBInterpolation.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace avwis::ibm;
using amrex::MultiFab;

void require(bool condition, char const* message)
{
    if (!condition) throw std::runtime_error(message);
}

void setup_checks(amrex::Geometry const& grid, amrex::BoxArray const& cells,
                  amrex::DistributionMapping const& mapping, SurfaceSearch const& mesh,
                  AdvanceOptions options)
{
    auto invalid = [&](AdvanceOptions const& candidate) {
        try {
            Advance rejected(grid,cells,mapping,mesh,candidate);
        } catch (std::invalid_argument const& error) {
            require(std::string(error.what()) == "Invalid IBM advance options","unrelated rejection");
            return;
        }
        throw std::runtime_error("unsupported inlet accepted");
    };
    options.inlet_velocity = -1;
    invalid(options);
    options.inlet_velocity = 0;
    for (auto flag : {&AdvanceOptions::legacy_regular,
                      &AdvanceOptions::persistent_increment,&AdvanceOptions::stationary_increment,
                      &AdvanceOptions::wallfunction,&AdvanceOptions::surface_statistics}) {
        auto changed = options;
        changed.*flag = true;
        invalid(changed);
    }
    auto mirror = options;
    mirror.mirror_remap = true;
    Advance zero_mirror(grid,cells,mapping,mesh,mirror);
    zero_mirror.initialize(.005);
    auto const stationary = zero_mirror.advance(.005,{},{});
    require(stationary.projection.inlet_flux == 0 && zero_mirror.velocity().norm0(2) == 0,
            "zero-inlet mirror advance generated axial flow");
    options.inlet_velocity = .5;
    Advance positive(grid,cells,mapping,mesh,options);
    auto const report = positive.initialize(.005);
    require(std::abs(report.projection.inlet_flux-1.) < 1.e-12,"positive inlet changed");
    bool rejected = false;
    try {
        Advance other(grid,cells,mapping,mesh,options);
        other.restart("seed.chk","axial-shear");
    } catch (std::runtime_error const& error) {
        rejected = std::string(error.what()).find("incompatible format") != std::string::npos;
    }
    require(rejected,"changed inlet accepted on restart");
}

// The initialized geometry supplies tags only. The restart receives one
// analytical velocity field, zero pressure and its consistent face fluxes.
AdvanceReport seed(amrex::Geometry const& grid, amrex::BoxArray const& cells,
          amrex::DistributionMapping const& mapping, SurfaceSearch const& mesh,
          AdvanceOptions const& options, Advance& flow, double dt, double speed)
{
    int const n = grid.Domain().length(0);
    double const h = grid.CellSize(0);
    Vec const wall{0,0,speed};
    std::vector<double> profile(n*n);
    std::ifstream input("profile.bin",std::ios::binary);
    input.read(reinterpret_cast<char*>(profile.data()),sizeof(double)*profile.size());
    require(input.good() && input.peek() == std::ifstream::traits_type::eof() &&
            std::all_of(profile.begin(),profile.end(),[](double x){return std::isfinite(x);}),
            "bad axial velocity seed");
    amrex::Gpu::DeviceVector<double> device(profile.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice,profile.begin(),profile.end(),device.begin());
    auto const* values = device.data();
    Advance shape(grid,cells,mapping,mesh,options);
    auto const geometry_report = shape.initialize(dt,{},wall);
    MultiFab u(cells,mapping,3,1), p(cells,mapping,1,1);
    amrex::Array<MultiFab,3> q;
    for (int d=0; d<3; ++d) {
        q[d].define(shape.flux()[d].boxArray(),mapping,1,1);
        q[d].setVal(0);
    }
    p.setVal(0);
    u.setVal(0);
    for (amrex::MFIter mfi(u); mfi.isValid(); ++mfi) {
        auto const tags = shape.tags().const_array(mfi);
        auto const vel = u.array(mfi);
        auto const flux = q[2].array(mfi);
        amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            vel(i,j,k,2) = tags(i,j,k)==solid_cell ? speed : speed*values[i+n*j];
        });
        amrex::ParallelFor(amrex::surroundingNodes(mfi.validbox(),2),
                          [=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            flux(i,j,k) = tags(i,j,k)==solid_cell ? 0. : h*h*speed*values[i+n*j];
        });
    }
    std::vector<Body> const bodies{{"body",&mesh}};
    detail::write_checkpoint("seed.chk","axial-shear",{shape.body_motions(),"t=0",false},
                             grid,bodies,options,u,p,q);
    require(flow.restart("seed.chk","axial-shear")=="t=0" && flow.wall_velocity()==wall,
            "lost the prescribed seed motion");
    MultiFab::Subtract(u,flow.velocity(),0,0,3,0);
    for (int d=0; d<3; ++d) {
        MultiFab::Subtract(q[d],flow.flux()[d],0,0,1,0);
        require(q[d].norm0(0)==0 && u.norm0(d)==0,"inconsistent restart seed");
    }
    // Axial flux is constant in z, and zero on every solid column.
    AdvanceReport seed_report{};
    seed_report.fluid = geometry_report.fluid;
    seed_report.forced = geometry_report.forced;
    seed_report.solid = geometry_report.solid;
    seed_report.fallback_stencils = geometry_report.fallback_stencils;
    return seed_report;
}

// Estimate the bulk dissipation independently of all force estimators.
// Difference only fluid velocities. At a solid neighbor use the opposite
// one-sided difference. Physical ghosts use the actual driver conditions.
void diagnostics(Advance const& flow, MultiFab const& initial, MultiFab const& mask,
                 MultiFab& audit, int n, double h, MultiFab const* previous = nullptr)
{
    for (amrex::MFIter mfi(audit); mfi.isValid(); ++mfi) {
        auto const u = flow.velocity().const_array(mfi);
        auto const old = initial.const_array(mfi);
        auto const prev = previous ? previous->const_array(mfi) : old;
        bool const reaction = previous != nullptr;
        auto const t = flow.tags().const_array(mfi);
        auto const t0 = mask.const_array(mfi);
        auto const a = audit.array(mfi);
        amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            amrex::IntVect const point(i,j,k);
            a(point,0) = t(point)-t0(point);
            bool const fluid = t(point)!=solid_cell;
            double const w = u(point,2);
            a(point,1) = fluid ? w-old(point,2) : 0;
            a(point,2) = fluid ? .5*w*w : 0;
            double grad2 = 0;
            for (int d=0; d<2 && fluid; ++d) {
                auto left=point, right=point;
                --left[d]; ++right[d];
                if (left[d]>=0 && t(left)==solid_cell) left=point;
                if (right[d]<n && t(right)==solid_cell) right=point;
                int const width = right[d]-left[d];
                double const g = width ? (u(right,2)-u(left,2))/(h*width) : 0;
                grad2 += g*g;
            }
            a(point,3) = grad2;
            double error = 0;
            if (i==0) error += std::abs(w+u(-1,j,k,2));
            if (i==n-1) error += std::abs(w-u(n,j,k,2));
            if (j==0) error += std::abs(w-u(i,-1,k,2));
            if (j==n-1) error += std::abs(w-u(i,n,k,2));
            a(point,4) = error;
            if (reaction) {
                a(point,5) = fluid ? w-prev(point,2) : 0;
                a(point,6) = i==0 && fluid ? prev(point,2) : 0;
            }
        });
    }
    require(audit.norm0(0)==0 && audit.norm0(4)<1.e-13,"moving mask or wrong physical halos");
}

void run()
{
    int n=0;
    double speed=0;
    amrex::ParmParse pp("axial");
    pp.get("n",n);
    pp.get("speed",speed);
    int reaction = 0;
    pp.query("reaction",reaction);
    require(reaction == 0 || reaction == 1,"axial.reaction requires 0 or 1");
    require((n==32 || n==64 || n==128) && (speed==0 || std::abs(speed)==.2),"unsupported axial case");
    int uniform_dt = 0;
    pp.query("uniform_dt",uniform_dt);
    require(uniform_dt == 0 || uniform_dt == 1,"axial.uniform_dt requires 0 or 1");
    require(!uniform_dt || reaction,"axial.uniform_dt=1 requires axial.reaction=1");
    int wall_extrapolation = 0;
    pp.query("wall_extrapolation",wall_extrapolation);
    require(wall_extrapolation == 0 || wall_extrapolation == 1,"axial.wall_extrapolation requires 0 or 1");
    require(!wall_extrapolation || reaction,"axial.wall_extrapolation=1 requires axial.reaction=1");
    int const steps = uniform_dt ? 32 : 2*(n/32)*(n/32);
    double const h = 4./n, dt = 1./(32*steps);
    amrex::Box const domain({0,0,0},{n-1,n-1,n/8-1});
    amrex::RealBox const bounds({0.,-2.,0.},{4.,2.,.5});
    amrex::Geometry const grid(domain,&bounds,0,amrex::Array<int,3>{0,0,1}.data());
    amrex::BoxArray cells(domain);
    cells.maxSize(16);
    amrex::DistributionMapping const mapping(cells);
    SurfaceSearch const mesh(read_ucd("section.ucd"));
    require(mesh.closed(),"open axial surface");
    AdvanceOptions options;
    options.inlet_velocity = 0;
    options.viscosity = .1;
    options.mirror_remap = reaction != 0;
    options.interface_reaction = reaction != 0;
    options.wall_extrapolation = wall_extrapolation != 0;
    Advance flow(grid,cells,mapping,mesh,options);
    auto state = seed(grid,cells,mapping,mesh,options,flow,dt,speed);
    if (!reaction && n==32 && speed==0) setup_checks(grid,cells,mapping,mesh,options);
    MultiFab initial(cells,mapping,3,0), mask(cells,mapping,1,0), audit(cells,mapping,reaction ? 7 : 5,0);
    MultiFab previous;
    if (reaction) previous.define(cells,mapping,3,0);
    MultiFab::Copy(initial,flow.velocity(),0,0,3,0);
    MultiFab::Copy(mask,flow.tags(),0,0,1,0);
    std::ofstream out;
    bool const io = amrex::ParallelDescriptor::IOProcessor();
    if (io) {
        out.open("history.csv");
        out << std::setprecision(17) << "n,t,z,speed,regular,forced,solid,fallback,div,wall_flux,inlet,outlet,"
            << "transverse,pmax,error_l2,error_max,kinetic,dissipation";
        if (reaction) {
            out << ",newly_covered,newly_revealed,momentum_delta_z,external_impulse_z,reaction_recorded";
            for (auto const name : {"force","transport","pressure","constraint","geometry","boundary"})
                for (char axis : std::string("xyz")) out << ",reaction_" << name << '_' << axis;
        } else {
            for (auto const method : {"linear","quadratic","faces"}) {
                for (auto const column : {"area","fz","fp","fxy","mx","my","mz"})
                    out << ',' << method << '_' << column;
            }
        }
        out << '\n';
    }
    Vec const wall{0,0,speed};
    std::vector<Vec> const centers{{2,0,.25}};
    for (int step=0; step<=steps; ++step) {
        if (reaction) MultiFab::Copy(previous,flow.velocity(),0,0,3,0);
        if (step) {
            state = flow.advance(dt,Vec{0,0,speed*dt*step},wall);
            require(!state.newly_revealed && !state.newly_covered,"tag crossing in z translation");
        }
        diagnostics(flow,initial,mask,audit,n,h,reaction ? &previous : nullptr);
        double momentum_delta = 0, external_impulse = 0;
        if (reaction && step) {
            momentum_delta = audit.sum(5)*h*h*h;
            // The x-low velocity ghost is the negative of its first interior
            // value. All other physical faces have zero axial viscous flux.
            external_impulse = -2*options.viscosity*dt*h*audit.sum(6);
        }
        double const transverse = std::max(flow.velocity().norm0(0),flow.velocity().norm0(1));
        double const pmax = flow.pressure().norm0(0);
        double const e2 = audit.norm2(1)*std::sqrt(h*h*h);
        double const emax = audit.norm0(1);
        double const energy = audit.sum(2)*h*h*h;
        double const dissipated = options.viscosity*audit.sum(3)*h*h*h;
        auto const& b = state.projection;
        if (io) {
            out << step << ',' << dt*step << ',' << flow.displacement()[2] << ',' << flow.wall_velocity()[2]
                << ',' << state.fluid << ',' << state.forced << ',' << state.solid << ',' << state.fallback_stencils
                << ',' << b.divergence << ',' << b.wall_flux_error << ',' << b.inlet_flux << ',' << b.outlet_flux
                << ',' << transverse << ',' << pmax << ',' << e2 << ',' << emax << ',' << energy << ',' << dissipated;
        }
        if (reaction) {
            if (io) {
                auto const& r = state.reaction;
                out << ',' << state.newly_covered << ',' << state.newly_revealed
                    << ',' << momentum_delta << ',' << external_impulse << ',' << r.recorded;
                for (auto const* values : {&r.force,&r.transport,&r.pressure,&r.constraint,&r.geometry,&r.boundary})
                    for (double component : *values) out << ',' << component;
            }
        } else {
            for (int m=0; m<3; ++m) {
                auto const loads = flow.body_loads(centers,m==1 ? ShearScheme::Quadratic : ShearScheme::LinearFit,
                    m==2 ? LoadScheme::LegacyFaces : LoadScheme::Triangles).front();
                double const fp = std::hypot(loads.pressure_force[0],loads.pressure_force[1],loads.pressure_force[2]);
                require(std::abs(loads.pressure_force[2]) < 1.e-14,"unexpected axial pressure force");
                if (io) {
                    out << ',' << loads.area << ',' << loads.viscous_force[2] << ',' << fp
                        << ',' << std::hypot(loads.viscous_force[0],loads.viscous_force[1]);
                    for (double value : loads.viscous_moment) out << ',' << value;
                }
            }
        }
        if (io) out << '\n' << std::flush;
    }
    if (io) {
        out.close();
        require(!out.fail(),"failed to write axial history");
    }
}
} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int status = 0;
    try {
        run();
    } catch (std::exception const& failure) {
        amrex::Print() << "Exact axial load: " << failure.what() << '\n';
        status = 1;
    }
    amrex::Finalize();
    return status;
}
