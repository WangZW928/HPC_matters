#include "AVWiSCompatibleAdvance.H"
#include "AVWiSGeneralCheckpoint.H"
#include "AVWiSLegacyGrid.H"
#include "AVWiSMetricData.H"
#include "AVWiSLESWallDistance.H"
#include "AVWiSOutputPaths.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
using namespace amrex;
using Faces = Array<MultiFab,3>;
using FaceView = Array<MultiFab const*,3>;
using Vec = GpuArray<Real,3>;
constexpr Real pi = 3.1415926535897932384626433832795;

void require(bool condition, char const* message)
{
    if (!condition) throw std::runtime_error(message);
}

void check_io(bool good)
{
    int ok = good;
    ParallelDescriptor::ReduceIntMin(ok);
    require(ok != 0, "cannot write general-flow case output");
}

void check_output_paths(std::string const& report, std::string const& field,
                        std::string const& checkpoint, std::string const& restart,
                        std::string const& grid, std::string const& topology)
{
    enum {overlap, ready, linked_field};
    int result = overlap;
    if (ParallelDescriptor::IOProcessor()) {
        try {
            auto const resolve = [](std::string const& name) {
                return name.empty() ? std::filesystem::path{} : avwis::resolved_path(name);
            };
            const auto field_destination = resolve(field);
            const std::filesystem::path outputs[]{resolve(report),field_destination,resolve(checkpoint)};
            const std::filesystem::path inputs[]{resolve(restart),resolve(grid),resolve(topology)};
            bool distinct = true;
            for (int i = 0; i < 3 && distinct; ++i) {
                for (int j = 0; j < i && distinct; ++j) {
                    distinct = !avwis::paths_overlap(outputs[i],outputs[j]);
                }
                for (auto const& input : inputs) {
                    distinct = distinct && !avwis::paths_overlap(outputs[i],input);
                }
            }
            if (distinct) {
                // The field writer truncates the file in place.
                const bool has_hard_links = !field_destination.empty() &&
                    std::filesystem::is_regular_file(field_destination) &&
                    std::filesystem::hard_link_count(field_destination) > 1;
                result = has_hard_links ? linked_field : ready;
            }
        } catch (std::exception const&) {
            result = overlap;
        }
    }
    ParallelDescriptor::Bcast(&result, 1, ParallelDescriptor::IOProcessorNumber());
    require(result != overlap, "invalid or overlapping general-flow input/output paths");
    require(result != linked_field, "general-flow field_file cannot overwrite a file with multiple hard links");
}

class WarpedChannel final : public CoordinateMapping {
public:
    std::string id() const override { return "warped_periodic_channel"; }

    void fill_nodes(MultiFab& nodes, LogicalGrid const& logical) const override
    {
        Vec const h{logical.spacing[0],logical.spacing[1],logical.spacing[2]};
        for (MFIter mfi(nodes); mfi.isValid(); ++mfi) {
            auto const a = nodes.array(mfi);
            ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept {
                auto const x=i*h[0], y=j*h[1], z=k*h[2];
                auto const wall = std::sin(pi*y);
                auto const sx=std::sin(2*pi*x), cx=std::cos(2*pi*x);
                auto const sz=std::sin(2*pi*z), cz=std::cos(2*pi*z);
                a(i,j,k,0) = x + .024*wall*cx*sz;
                a(i,j,k,1) = y + .018*wall*cx*sz;
                a(i,j,k,2) = z + .020*wall*sx*cz;
            });
        }
        Gpu::streamSynchronize();
    }
};

AMREX_GPU_HOST_DEVICE Real edge_integral(int d, int i, int j, int k, Vec const& h) noexcept
{
    // Line integral of a logical vector potential along an edge. Curling
    // these edge values makes the net face flux telescope in every cell.
    auto const x=2*pi*(i+(d==0 ? .5 : 0))*h[0];
    auto const y=pi*(j+(d==1 ? .5 : 0))*h[1];
    auto const z=2*pi*(k+(d==2 ? .5 : 0))*h[2];
    auto const f=std::sin(y)*std::sin(y);
    if (d==0) return .016*h[0]*f*std::cos(x)*std::sin(z);
    if (d==1) return .012*h[1]*f*std::sin(x)*std::cos(z);
    return .020*h[2]*f*std::sin(x)*std::cos(z);
}

AMREX_GPU_HOST_DEVICE Vec cross(Vec const& a, Vec const& b) noexcept
{
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}

AMREX_GPU_HOST_DEVICE Real dot(Vec const& a, Vec const& b) noexcept
{
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

void initialize(Geometry const& geometry, FaceView const& area, Faces& flux, MultiFab& velocity)
{
    auto const h=geometry.CellSizeArray();
    auto const ny=geometry.Domain().length(1);
    for (int d=0; d<3; ++d) {
        for (MFIter mfi(flux[d]); mfi.isValid(); ++mfi) {
            auto const a=flux[d].array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                if (d==0) {
                    a(i,j,k) = (edge_integral(2,i,j+1,k,h)-edge_integral(2,i,j,k,h)) -
                               (edge_integral(1,i,j,k+1,h)-edge_integral(1,i,j,k,h));
                } else if (d==1) {
                    a(i,j,k) = j==0 || j==ny ? 0 :
                        (edge_integral(0,i,j,k+1,h)-edge_integral(0,i,j,k,h)) -
                        (edge_integral(2,i+1,j,k,h)-edge_integral(2,i,j,k,h));
                } else {
                    a(i,j,k) = (edge_integral(1,i+1,j,k,h)-edge_integral(1,i,j,k,h)) -
                               (edge_integral(0,i,j+1,k,h)-edge_integral(0,i,j,k,h));
                }
            });
        }
        flux[d].OverrideSync(geometry.periodicity());
    }
    for (MFIter mfi(velocity); mfi.isValid(); ++mfi) {
        GpuArray<Array4<Real const>,3> const s{
            area[0]->const_array(mfi),area[1]->const_array(mfi),area[2]->const_array(mfi)};
        GpuArray<Array4<Real const>,3> const f{
            flux[0].const_array(mfi),flux[1].const_array(mfi),flux[2].const_array(mfi)};
        auto const u=velocity.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            GpuArray<Vec,3> a{};
            Vec b{};
            for (int d=0; d<3; ++d) {
                auto const ii=i+(d==0), jj=j+(d==1), kk=k+(d==2);
                for (int c=0; c<3; ++c)
                    a[d][c]=s[d](i,j,k,c)+s[d](ii,jj,kk,c);
                b[d]=f[d](i,j,k)+f[d](ii,jj,kk);
            }
            auto const ax=cross(a[1],a[2]), ay=cross(a[2],a[0]), az=cross(a[0],a[1]);
            auto const determinant=dot(a[0],ax);
            for (int c=0; c<3; ++c)
                u(i,j,k,c)=(b[0]*ax[c]+b[1]*ay[c]+b[2]*az[c])/determinant;
        });
    }
}

Real kinetic_energy(MultiFab const& velocity, MultiFab const& volume)
{
    ReduceOps<ReduceOpSum> reduce;
    ReduceData<Real> data(reduce);
    using Tuple = decltype(data)::Type;
    for (MFIter mfi(velocity,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const u=velocity.const_array(mfi), v=volume.const_array(mfi);
        reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE (int i,int j,int k) noexcept -> Tuple {
            Vec const cell{u(i,j,k,0),u(i,j,k,1),u(i,j,k,2)};
            return {.5*v(i,j,k)*dot(cell,cell)};
        });
    }
    Real total = amrex::get<0>(data.value());
    ParallelDescriptor::ReduceRealSum(total);
    return total;
}

struct FlowMeasure {
    Real energy, pressure_rms, pressure_mean, net_flux, divergence, wall_flux, wall_velocity;
};

FlowMeasure measure(Faces const& flux, MultiFab const& velocity, MultiFab const& pressure,
                    MultiFab const& volume, FaceView const& area, Geometry const& geometry,
                    GeneralVelocityBoundaryData const& boundary, MultiFab& work, Real total_volume)
{
    GpuArray<int,3> lo{}, hi{}, periodic{};
    GpuArray<bool,6> slip{};
    for (int d=0; d<3; ++d) {
        lo[d]=geometry.Domain().smallEnd(d);
        hi[d]=geometry.Domain().bigEnd(d);
        periodic[d]=geometry.isPeriodic(d);
        for (int side=0; side<2; ++side)
            slip[2*d+side]=boundary.type[2*d+side] == GeneralVelocityBoundary::SlipWall;
    }
    for (MFIter mfi(work); mfi.isValid(); ++mfi) {
        auto const x=flux[0].const_array(mfi), y=flux[1].const_array(mfi);
        auto const z=flux[2].const_array(mfi), u=velocity.const_array(mfi);
        auto const p=pressure.const_array(mfi), v=volume.const_array(mfi);
        auto const a=work.array(mfi);
        GpuArray<Array4<Real const>,3> const f{x,y,z};
        GpuArray<Array4<Real const>,3> const s{
            area[0]->const_array(mfi),area[1]->const_array(mfi),area[2]->const_array(mfi)};
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            auto const net=(x(i+1,j,k)-x(i,j,k))+(y(i,j+1,k)-y(i,j,k))+
                           (z(i,j,k+1)-z(i,j,k));
            auto const cell_volume=v(i,j,k);
            a(i,j,k,0)=.5*cell_volume*(u(i,j,k,0)*u(i,j,k,0)+u(i,j,k,1)*u(i,j,k,1)+
                                     u(i,j,k,2)*u(i,j,k,2));
            a(i,j,k,1)=cell_volume*p(i,j,k)*p(i,j,k);
            a(i,j,k,2)=cell_volume*p(i,j,k);
            a(i,j,k,3)=net;
            a(i,j,k,4)=net/cell_volume;
            Real max_flux=0, max_trace=0;
            GpuArray<int,3> const cell{i,j,k};
            for (int d=0; d<3; ++d) {
                if (periodic[d]) continue;
                for (int side=0; side<2; ++side) {
                    if (cell[d] != (side ? hi[d] : lo[d])) continue;
                    auto face=cell, ghost=cell;
                    face[d]+=side;
                    ghost[d]+=2*side-1;
                    max_flux=amrex::max(max_flux,std::abs(f[d](face[0],face[1],face[2])));
                    Vec trace{}, normal{};
                    for (int c=0; c<3; ++c) {
                        trace[c]=.5*(u(i,j,k,c)+u(ghost[0],ghost[1],ghost[2],c));
                        normal[c]=s[d](face[0],face[1],face[2],c);
                    }
                    if (slip[2*d+side]) {
                        max_trace=amrex::max(max_trace,std::abs(dot(trace,normal))/std::sqrt(dot(normal,normal)));
                    } else {
                        for (int c=0; c<3; ++c) max_trace=amrex::max(max_trace,std::abs(trace[c]));
                    }
                }
            }
            a(i,j,k,5)=max_flux;
            a(i,j,k,6)=max_trace;
        });
    }
    require(work.is_finite(0,7,0), "nonfinite flow diagnostics");
    return {work.sum(0), std::sqrt(work.sum(1)/total_volume), work.sum(2)/total_volume,
            work.sum(3), work.norm0(4), work.norm0(5), work.norm0(6)};
}

void write_measure(std::ostream& out, FlowMeasure const& a)
{
    out << "\"energy\":" << a.energy << ",\"pressure_rms\":" << a.pressure_rms
        << ",\"pressure_mean\":" << a.pressure_mean << ",\"net_volume_flux\":" << a.net_flux
        << ",\"max_divergence\":" << a.divergence << ",\"max_wall_flux\":" << a.wall_flux << ",\"max_wall_velocity\":" << a.wall_velocity;
}

void write_fields(std::string const& path, Box const& domain, Faces const& flux,
                  MultiFab const& velocity, MultiFab const& pressure,
                  MultiFab const& sampled_pressure, GeneralTimeMethod time_method)
{
    MultiFab packed(velocity.boxArray(),velocity.DistributionMap(),9,0);
    auto const top=domain.bigEnd(1);
    for (MFIter mfi(packed); mfi.isValid(); ++mfi) {
        auto const a=packed.array(mfi);
        auto const u=velocity.const_array(mfi);
        auto const p=pressure.const_array(mfi), sampled=sampled_pressure.const_array(mfi);
        auto const fx=flux[0].const_array(mfi), fy=flux[1].const_array(mfi), fz=flux[2].const_array(mfi);
        ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            a(i,j,k,0)=fx(i,j,k);
            a(i,j,k,1)=fy(i,j,k);
            a(i,j,k,2)=fz(i,j,k);
            for (int c=0; c<3; ++c) a(i,j,k,3+c)=u(i,j,k,c);
            a(i,j,k,6)=p(i,j,k);
            a(i,j,k,7)=sampled(i,j,k);
            a(i,j,k,8)=j==top ? fy(i,j+1,k) : 0;
        });
    }
    DistributionMapping io(Vector<int>{ParallelDescriptor::IOProcessorNumber()});
    MultiFab gathered(BoxArray(domain),io,9,0);
    gathered.ParallelCopy(packed);
    Gpu::streamSynchronize();
    bool ok=true;
    if (ParallelDescriptor::IOProcessor()) {
        FArrayBox host(domain,9,The_Pinned_Arena());
        Gpu::dtoh_memcpy(host.dataPtr(),gathered[0].dataPtr(),host.size()*sizeof(Real));
        auto const a=host.const_array();
        std::ofstream out(path);
        auto const* pressure_name = time_method == GeneralTimeMethod::VWiSBDF2 ? "P_accepted" : "P_half";
        out << std::setprecision(17) << "i,j,k,Fx,Fy,Fz,u,v,w," << pressure_name << ",P_aligned,Fy_top\n";
        for (int k=0; k<=domain.bigEnd(2); ++k)
            for (int j=0; j<=domain.bigEnd(1); ++j)
                for (int i=0; i<=domain.bigEnd(0); ++i) {
                    out << i << ',' << j << ',' << k;
                    for (int c=0; c<9; ++c) out << ',' << a(i,j,k,c);
                    out << '\n';
                }
        out.close();
        ok=bool(out);
    }
    check_io(ok);
}

bool unchanged(MultiFab const& current, MultiFab const& original, bool with_halos = true)
{
    int const ghosts = with_halos ? current.nGrow() : 0;
    MultiFab difference(current.boxArray(),current.DistributionMap(),current.nComp(),ghosts);
    MultiFab::Copy(difference,current,0,0,current.nComp(),ghosts);
    MultiFab::Subtract(difference,original,0,0,current.nComp(),ghosts);
    for (int c=0; c<current.nComp(); ++c)
        if (difference.norm0(c,ghosts)!=0) return false;
    return true;
}

MultiFab snapshot(MultiFab const& field, bool with_halos = true)
{
    if (!field.isDefined()) return {};
    MultiFab copy(field.boxArray(),field.DistributionMap(),field.nComp(),field.nGrow());
    MultiFab::Copy(copy,field,0,0,field.nComp(),with_halos ? field.nGrow() : 0);
    return copy;
}

bool same_snapshot_field(MultiFab const& current, MultiFab const& previous, bool with_halos = true)
{
    return current.isDefined() == previous.isDefined() &&
           (!current.isDefined() || (current.boxArray() == previous.boxArray() &&
           current.DistributionMap() == previous.DistributionMap() &&
           current.nGrowVect() == previous.nGrowVect() &&
           current.nComp() == previous.nComp() && unchanged(current, previous, with_halos)));
}

template<class Step>
void verify_rollback(GeneralAdvanceState& state, GeneralAdvanceOptions options,
                     VWiSIncrementalHistory const* history, LESDiagnostics const* les,
                     Step const& advance)
{
    auto const old_p=snapshot(state.pressure), old_u=snapshot(state.velocity);
    Faces const old_f{snapshot(*state.flux[0]),snapshot(*state.flux[1]),snapshot(*state.flux[2])};
    auto const time=state.time;
    auto const step=state.step;
    auto const pressure_time=state.pressure_time;
    MultiFab const old_inlet = history ? snapshot(history->previous_velocity) : MultiFab{};
    Faces old_history;
    int const previous_step = history ? history->previous_step : -1;
    Real const previous_time = history ? history->previous_time : 0;
    Real const previous_dt = history ? history->previous_dt : 0;
    bool const zero_padding = history && history->zero_padded_restart;
    bool const zero_padded_outlet_corners = history && history->zero_padded_outlet_corners;
    if (history) {
        for (int d = 0; d < 3; ++d) old_history[d] = snapshot(history->previous_flux[d]);
    }
    auto const les_fields = [](LESDiagnostics const& output) {
        return Array<MultiFab const*,9>{&output.cs2, &output.eddy_viscosity, &output.strain_magnitude,
            &output.stress, &output.traction[0], &output.traction[1], &output.traction[2],
            &output.lm, &output.mm};
    };
    std::optional<Array<MultiFab,9>> old_les;
    if (les) {
        old_les.emplace();
        auto const fields = les_fields(*les);
        // Only valid LES fields are published. The eddy-viscosity scratch
        // halo can contain unused exterior cells.
        for (std::size_t i = 0; i < fields.size(); ++i) (*old_les)[i] = snapshot(*fields[i], false);
    }
    options.max_iterations=1;
    options.absolute_tolerance=1e-30;
    options.relative_tolerance=1e-30;
    auto const failed=advance(options);
    using Status = GeneralAdvanceResult::Status;
    bool const newton = options.nonlinear_solver == GeneralNonlinearSolver::NewtonGMRES;
    bool const met_limit = failed.status == Status::IterationLimit && failed.iterations == 1;
    bool const newton_failure = newton &&
        (failed.status == Status::LinearFailure || failed.status == Status::LineSearchFailure);
    Real const offset = options.vwis_time_scheme == VWiSTimeScheme::BDF2 && step > 0 ? 1 : .5;
    if (failed.converged || failed.les || !(met_limit || newton_failure) ||
        failed.pressure_time != time+offset*options.dt)
        throw std::runtime_error("rollback did not reach its nonlinear rejection: "+
                                 advance_failure_message(step+1,failed));
    require(state.time==time && state.step==step && state.pressure_time==pressure_time &&
            unchanged(state.pressure,old_p) && unchanged(state.velocity,old_u),
            "general-flow failed step changed pressure, velocity, time, or step");
    for (int d=0; d<3; ++d)
        require(unchanged(*state.flux[d],old_f[d]), "general-flow failed step changed flux");
    if (les) {
        auto const fields = les_fields(*les);
        for (std::size_t i = 0; i < fields.size(); ++i) {
            require(same_snapshot_field(*fields[i],(*old_les)[i],false), "failed step changed accepted LES fields");
        }
    }
    if (history) {
        require(same_snapshot_field(history->previous_velocity,old_inlet) &&
                history->previous_step == previous_step && history->previous_time == previous_time &&
                history->previous_dt == previous_dt && history->zero_padded_restart == zero_padding &&
                history->zero_padded_outlet_corners == zero_padded_outlet_corners,
                "general-flow failed step changed native history");
        for (int d = 0; d < 3; ++d)
            require(same_snapshot_field(history->previous_flux[d],old_history[d]),
                    "general-flow failed step changed flux history");
    }
}

void run()
{
    ParmParse pp("avwis");
    int steps = 8, max_grid_size = 4, stop_after = -1;
    std::string checkpoint_file, restart_file, grid_file, grid_topology, grid_format = "text";
    Real characteristic_length = 1;
    Vector<int> n{6,6,6};
    std::string report_path="general_flow.json", field_path;
    Real sample_time=-1, max_initial_projection_energy_loss=1;
    bool rollback=false, local_conservation=false, zero_padded_restart=false;
    bool les_statistics = true;
    GeneralAdvanceOptions options;
    options.dt=.01;
    options.viscosity=.01;
    options.absolute_tolerance=1e-14;
    options.relative_tolerance=1e-12;
    options.divergence_tolerance=1e-10;
    options.pressure.relative_tolerance=1e-12;
    options.pressure.absolute_tolerance=1e-16;
    pp.query("steps", steps);
    pp.query("stop_after", stop_after);
    pp.query("checkpoint_file", checkpoint_file);
    pp.query("restart_file", restart_file);
    pp.query("grid_file", grid_file);
    pp.query("grid_format", grid_format);
    pp.query("grid_topology", grid_topology);
    pp.query("characteristic_length", characteristic_length);
    pp.query("dt",options.dt);
    pp.query("viscosity",options.viscosity);
    pp.query("energy_constraint",options.energy_constraint);
    pp.query("local_conservation",local_conservation);
    auto const time_method = read_general_time_options(pp, options);
    options.les = read_general_les_options(pp);
    pp.query("les_statistics",les_statistics);
    bool const native = time_method != GeneralTimeMethod::CoupledCN;
    pp.query("vwis_zero_padded_restart",zero_padded_restart);
    require(!zero_padded_restart || native, "vwis_zero_padded_restart requires a native time_scheme");
    bool const projection_energy_limit =
        pp.query("max_initial_projection_energy_loss",max_initial_projection_energy_loss);
    require(!projection_energy_limit ||
            (local_conservation && std::isfinite(max_initial_projection_energy_loss) &&
             max_initial_projection_energy_loss>=0 && max_initial_projection_energy_loss<=1),
            "avwis.max_initial_projection_energy_loss requires compatible flow and a fraction in [0,1]");
    require(!(local_conservation && options.energy_constraint),
            "avwis.local_conservation requires avwis.energy_constraint=0");
    pp.query("max_iterations",options.max_iterations);
    pp.query("absolute_tolerance",options.absolute_tolerance);
    pp.query("relative_tolerance",options.relative_tolerance);
    pp.query("divergence_tolerance",options.divergence_tolerance);
    pp.query("pressure_relative_tolerance",options.pressure.relative_tolerance);
    pp.query("pressure_absolute_tolerance",options.pressure.absolute_tolerance);
    pp.query("audit_energy_budget",options.audit_energy_budget);
    pp.query("pressure_max_iterations", options.pressure.max_iterations);
    require(options.les.model == LESModel::None ||
            !(local_conservation || options.energy_constraint || options.audit_energy_budget),
            "LES requires face-authoritative flow without the coupled energy constraint or power audit");
    require(!native || !(local_conservation || options.energy_constraint || options.audit_energy_budget),
            "native time_scheme requires face-authoritative flow without the coupled energy accounting");
    require(!local_conservation || options.nonlinear_solver == GeneralNonlinearSolver::Picard,
            "local_conservation supports nonlinear_solver=picard");
    require(!options.energy_constraint || options.nonlinear_solver != GeneralNonlinearSolver::Anderson,
            "anderson requires energy_constraint=0");
    std::string pressure_preconditioner = "diagonal";
    pp.query("pressure_preconditioner", pressure_preconditioner);
    if (pressure_preconditioner == "normal_ldlt") {
#ifdef AVWIS_HAVE_NORMAL_LDLT
        options.pressure.preconditioner = GeneralPressurePreconditioner::NormalLDLT;
#else
        throw std::invalid_argument("avwis.pressure_preconditioner=normal_ldlt requires an Eigen3 build");
#endif
    } else if (pressure_preconditioner == "boomer_amg") {
#ifdef AVWIS_HAVE_BOOMERAMG
        options.pressure.preconditioner = GeneralPressurePreconditioner::BoomerAMG;
#else
        throw std::invalid_argument("avwis.pressure_preconditioner=boomer_amg requires a hypre build");
#endif
    } else if (pressure_preconditioner == "geometric_mg") {
        options.pressure.preconditioner = GeneralPressurePreconditioner::GeometricMG;
    } else {
        require(pressure_preconditioner == "diagonal",
                "avwis.pressure_preconditioner must be diagonal, normal_ldlt, boomer_amg or geometric_mg");
    }
    pp.query("max_grid_size",max_grid_size);
    pp.queryarr("n_cell",n);
    pp.query("report_file",report_path);
    pp.query("field_file",field_path);
    pp.query("pressure_sample_time",sample_time);
    pp.query("verify_rollback",rollback);
    if (stop_after == -1) stop_after = steps;
    require(steps > 0 && steps < std::numeric_limits<int>::max() && stop_after > 0 && stop_after <= steps &&
            (stop_after == steps || !checkpoint_file.empty()) &&
            max_grid_size > 0 &&
            options.pressure.max_iterations > 0 &&
            std::isfinite(options.dt) && options.dt>0 && std::isfinite(steps*options.dt) &&
            std::isfinite(options.viscosity) && options.viscosity>=0 &&
            std::isfinite(sample_time) && !report_path.empty(),
            "invalid general-flow run controls");
    check_output_paths(report_path, field_path, checkpoint_file, restart_file, grid_file, grid_topology);
    bool const sample_final_pressure = sample_time < 0;
    if (sample_final_pressure) sample_time = -1;
    Real const requested_sample_time = sample_time;
    require(sample_final_pressure || (sample_time>=.5*options.dt && sample_time<=accepted_pressure_time(time_method, steps, options.dt)),
            "requested pressure sample is outside computed pressure times");

    std::unique_ptr<CoordinateMapping> mapping;
    std::string grid_fingerprint = "warped-periodic-channel-v1";
    std::vector<LegacyGridBlock> imported_blocks;
    Vector<int> boundary_periodicity{1, 0, 1};
    Vector<std::string> boundary_sides{"periodic", "periodic", "no_slip", "no_slip",
                                        "periodic", "periodic"};
    Vector<int> declared_periodicity;
    Vector<std::string> declared_sides;
    bool const has_periodicity = pp.queryarr("periodic", declared_periodicity);
    bool const has_sides = pp.queryarr("velocity_boundary", declared_sides);
    if (local_conservation) {
        if (has_periodicity) boundary_periodicity = declared_periodicity;
        require(boundary_periodicity.size()==3, "avwis.periodic requires three entries");
        if (has_sides) {
            boundary_sides = declared_sides;
        } else {
            for (int d=0; d<3; ++d)
                for (int side=0; side<2; ++side)
                    boundary_sides[2*d+side] = boundary_periodicity[d] ? "periodic" : "no_slip";
        }
        require(boundary_sides.size()==6, "avwis.velocity_boundary requires six entries");
        for (int d=0; d<3; ++d) {
            require(boundary_periodicity[d]==0 || boundary_periodicity[d]==1,
                    "avwis.periodic entries must be 0 or 1");
            for (int side=0; side<2; ++side) {
                auto const& kind=boundary_sides[2*d+side];
                require(boundary_periodicity[d] ? kind=="periodic" : (kind=="slip" || kind=="no_slip"),
                        "compatible boundaries require periodic axes or stationary slip/no_slip sides");
            }
        }
    } else {
        require((!has_periodicity || declared_periodicity == boundary_periodicity) &&
                (!has_sides || declared_sides == boundary_sides),
                "general flow grid boundary mismatch: driver supports x/z periodic and stationary no-slip y walls");
    }
    if (!grid_file.empty()) {
        require(has_periodicity && has_sides,
                "external grid requires explicit periodic and velocity_boundary declarations");
        LegacyGridFormat format = LegacyGridFormat::Text;
        if (grid_format == "native_binary") format = LegacyGridFormat::NativeBinary;
        else if (grid_format == "xyz") format = LegacyGridFormat::SeparableXYZ;
        else if (grid_format == "plot3d_text") format = LegacyGridFormat::Plot3DText;
        else if (grid_format == "plot3d_fortran") format = LegacyGridFormat::Plot3DFortran;
        else require(grid_format == "text", "unsupported external grid format");
        auto imported = std::make_unique<LegacyGridMapping>(grid_file, format, characteristic_length, grid_topology);
        auto const sizes = imported->cell_counts();
        Vector<int> const imported_n{sizes[0], sizes[1], sizes[2]};
        require(!pp.contains("n_cell") || n == imported_n, "external grid cell count mismatch");
        n = imported_n;
        grid_fingerprint = imported->fingerprint();
        imported_blocks = imported->blocks();
        mapping = std::move(imported);
    } else {
        require(!pp.contains("grid_format") && !pp.contains("characteristic_length") && grid_topology.empty(),
                "grid_format, grid_topology and characteristic_length require an external grid_file");
        mapping = std::make_unique<WarpedChannel>();
    }
    require(n.size() == 3 && n[0] >= 3 && n[1] >= 3 && n[2] >= 3,
            "general flow requires at least three cells in every direction");
    Box const domain(IntVect(0), IntVect(n[0]-1, n[1]-1, n[2]-1));
    RealBox const unit({0, 0, 0}, {1, 1, 1});
    int const* periodic=boundary_periodicity.data();
    Geometry const geometry(domain,&unit,CoordSys::cartesian,periodic);
    BoxArray boxes(domain);
    if (!imported_blocks.empty()) {
        Vector<Box> original_boxes;
        for (auto const& block : imported_blocks) {
            IntVect const origin(block.lower[0],block.lower[1],block.lower[2]);
            auto high = origin;
            for (int d = 0; d < 3; ++d) {
                high[std::abs(block.axes[d])-1] += block.node_counts[d]-2;
            }
            original_boxes.emplace_back(origin,high);
        }
        boxes = BoxArray(original_boxes.data(),static_cast<int>(original_boxes.size()));
    }
    boxes.maxSize(max_grid_size);
    DistributionMapping distribution(boxes);
    MetricData metric;
    metric.define(boxes,distribution,2);
    metric.build(*mapping, LogicalGrid::from_cartesian_geometry(geometry), geometry);
    auto const metric_checks=metric.validate();
    require(metric_checks.passed, "invalid warped-channel discrete metric");
    auto const& volume=metric.cell_volume_cc();
    Real const total_volume=volume.sum(0);
    auto const volume_range=volume.max(0)-volume.min(0);

    // Use the native face arithmetic for reconstruction and LES when the
    // momentum stencil is native. Keep MetricData for conservative metrics.
    std::optional<Faces> native_areas;
    if (native && options.les.model != LESModel::None) {
        native_areas.emplace(build_vwis_reconstruction_areas(metric));
    }
    FaceView areas{}, coefficients{};
    Faces flux, wall_targets;
    Real max_cross_coefficient=0;
    for (int d=0; d<3; ++d) {
        areas[d]=native_areas ? &(*native_areas)[d] : &metric.face_area_vector_fc(d);
        coefficients[d]=&metric.face_gradient_metric_fc(d);
        flux[d].define(areas[d]->boxArray(),distribution,1,0);
        wall_targets[d].define(areas[d]->boxArray(),distribution,1,0);
        for (int c=0; c<3; ++c)
            if (c!=d) max_cross_coefficient=std::max(max_cross_coefficient,coefficients[d]->norm0(c));
    }
    require(!grid_file.empty() || (volume_range > 0 && max_cross_coefficient > 0),
            "general-flow fixture lacks variation or nonorthogonality");
    MultiFab velocity(boxes,distribution,3,2), pressure(boxes,distribution,1,2);
    MultiFab work(boxes,distribution,7,0);
    MultiFab preceding_pressure(boxes,distribution,1,0), sampled_pressure(boxes,distribution,1,0);
    velocity.setVal(0);
    pressure.setVal(0);
    sampled_pressure.setVal(0);

    GeneralVelocityBoundaryData velocity_bc;
    Array<std::string,6> boundary_identity;
    for (int d=0; d<3; ++d) {
        for (int side=0; side<2; ++side) {
            int const at=2*d+side;
            if (periodic[d]) {
                boundary_identity[at]="periodic";
            } else {
                bool const slip=boundary_sides[at]=="slip";
                velocity_bc.type[at]=slip ? GeneralVelocityBoundary::SlipWall : GeneralVelocityBoundary::NoSlipWall;
                boundary_identity[at]=slip ? "stationary-slip" : "stationary-no-slip";
                boundary_identity[at]+=local_conservation ? "/compatible-pressure" : "/derived-neumann";
            }
        }
    }
    GeneralPressureBoundaryData pressure_bc;
    GeneralAdvanceState state{{&flux[0], &flux[1], &flux[2]}, velocity, pressure, 0, 0};
    std::optional<VWiSFaceMetrics> native_metrics;
    if (native) native_metrics.emplace(build_vwis_face_metrics(metric));
    std::optional<MultiFab> wall_distance;
    if (options.les.wall_treatment == LESWallTreatment::MixingLength) {
        wall_distance.emplace(build_les_wall_distance(metric, geometry, velocity_bc));
    }
    GeneralAdvanceGeometry grid{geometry, volume, areas, coefficients,
        native_metrics ? &*native_metrics : nullptr, wall_distance ? &*wall_distance : nullptr};
    VWiSIncrementalHistory native_history;
    native_history.zero_padded_restart = zero_padded_restart;
    auto* history = native ? &native_history : nullptr;
    GeneralCheckpointIdentity const checkpoint_identity{
        metric.mapping_id(), grid_fingerprint, {n[0], n[1], n[2]}, {periodic[0], periodic[1], periodic[2]},
        boundary_identity, options.dt, options.viscosity, requested_sample_time, options.energy_constraint,
        local_conservation, time_method, native, false, zero_padded_restart, true, false, options.les};
    GeneralPressureSample sample;
    GeneralAdvanceResult projection;
    Real unprojected_energy=0;
    CompatibleAdvanceWorkspace compatible_workspace;
    if (restart_file.empty()) {
        initialize(geometry, areas, flux, velocity);
        if (local_conservation) {
            unprojected_energy=kinetic_energy(velocity,volume);
            projection=project_compatible_flow(state,grid,velocity_bc,options,compatible_workspace);
            if (!projection.converged) throw std::runtime_error(advance_failure_message(0,projection));
        }
    } else {
        sample = read_general_checkpoint(restart_file, checkpoint_identity, geometry, state,
                                         sampled_pressure, history, stop_after);
        // A default final pressure sample belongs to the former horizon. An explicit
        // sample belongs to the trajectory and remains available on restart.
        if (sample_final_pressure && state.step < steps) {
            sample = {};
            sampled_pressure.setVal(0);
        }
        if (sample_final_pressure && state.step == steps && !sample.ready) {
            sample = {true, state.pressure_time, state.pressure_time};
            MultiFab::Copy(sampled_pressure, pressure, 0, 0, 1, 0);
        }
        if (local_conservation) {
            auto const checked=check_compatible_flow(state,grid,velocity_bc,options,compatible_workspace);
            if (!checked.converged) throw std::runtime_error(advance_failure_message(state.step,checked));
        } else {
            for (auto& face : flux) face.OverrideSync(geometry.periodicity());
        }
        pressure.FillBoundary(geometry.periodicity());
    }
    fill_general_velocity_boundary(velocity, areas, geometry, velocity_bc,
        {&wall_targets[0], &wall_targets[1], &wall_targets[2]});
    auto const initial=measure(flux,velocity,pressure,volume,areas,geometry,velocity_bc,work,total_volume);
    require(initial.divergence <= (local_conservation || native ? options.divergence_tolerance : 1e-10) &&
            initial.wall_flux == 0 && initial.energy > 0,
            "invalid initial vortex fluxes");
    Real const projection_energy_loss = projection.converged ? unprojected_energy-initial.energy : 0;
    Real const relative_projection_energy_loss = projection.converged ? projection_energy_loss/unprojected_energy : 0;
    require(!projection.converged ||
            (std::isfinite(relative_projection_energy_loss) &&
             relative_projection_energy_loss<=max_initial_projection_energy_loss),
            "compatible initial projection exceeded avwis.max_initial_projection_energy_loss");
    int const initial_step = state.step;
    bool rollback_verified = false;
    if (sample.ready && sample_final_pressure) sample_time = sample.upper_time;
    Real previous_pressure_time = -1;
    if (!sample.ready && state.step > 0) {
        previous_pressure_time = state.pressure_time;
        MultiFab::Copy(preceding_pressure, pressure, 0, 0, 1, 0);
    }

#ifdef AMREX_USE_CUDA
    constexpr char backend[]="CUDA";
#else
    constexpr char backend[]="CPU";
#endif
    GeneralRunReport run_report(report_path);
    run_report.check();
    auto& report = run_report.stream();
    auto const io=ParallelDescriptor::IOProcessor();
    if (io) {
        auto const* schema = time_method == GeneralTimeMethod::VWiSBDF2 ?
            "avwis-general-flow-v2" : "avwis-general-flow-v1";
        report << std::setprecision(17)
            << "{\"schema\":\"" << schema << "\",\"mapping\":\"" << metric.mapping_id()
            << "\",\"backend\":\"" << backend << "\",\"box_count\":" << boxes.size()
            << ",\"ranks\":" << ParallelDescriptor::NProcs()
            << ",\"n_cell\":[" << n[0] << ',' << n[1] << ',' << n[2] << ']'
            << ",\"dt\":" << options.dt << ",\"viscosity\":" << options.viscosity
            << ",\"energy_constraint\":" << (options.energy_constraint ? "true" : "false")
            << ",\"local_conservation\":" << (local_conservation ? "true" : "false")
            << ",\"time_scheme\":\"" << time_method_name(time_method) << '"'
            << ",\"nonlinear_solver\":\"" << nonlinear_solver_name(options.nonlinear_solver) << '"'
            << ",\"vwis_zero_padded_restart\":" << (zero_padded_restart ? "true" : "false")
            << ",\"velocity_authority\":\"" << (local_conservation ? "cell" : "integrated_face_flux") << '"'
            << ",\"pressure_operator\":\"" << (local_conservation ? "compatible_schur" : "general_face") << '"'
            << ",\"pressure_max_iterations\":" << options.pressure.max_iterations
            << ",\"max_iterations\":" << options.max_iterations
            << ",\"relative_tolerance\":" << options.relative_tolerance
            << ",\"absolute_tolerance\":" << options.absolute_tolerance
            << ",\"divergence_tolerance\":" << options.divergence_tolerance
            << ",\"pressure_preconditioner\":\"" << pressure_preconditioner << '"'
            << ",\"steps\":" << steps << ",\"initial_step\":" << initial_step
            << ",\"stop_after\":" << stop_after << ",\"grid_fingerprint\":\"" << grid_fingerprint << '\"'
            << ",\"grid_blocks\":[";
        for (std::size_t b = 0; b < imported_blocks.size(); ++b) {
            if (b) report << ',';
            auto const& block = imported_blocks[b];
            report << "{\"lower\":[" << block.lower[0] << ',' << block.lower[1] << ',' << block.lower[2]
                   << "],\"axes\":[" << block.axes[0] << ',' << block.axes[1] << ',' << block.axes[2]
                   << "],\"node_counts\":[" << block.node_counts[0] << ',' << block.node_counts[1]
                   << ',' << block.node_counts[2] << "]}";
        }
        report << ']';
        if (native) report << ",\"st\":1";
        report << ",\"relative_area_closure\":" << metric_checks.maximum_gcl_relative_error
            << ",\"cell_volume_range\":" << volume_range
            << ",\"max_cross_coefficient\":" << max_cross_coefficient;
        if (local_conservation) {
            report << ",\"initial_projection\":{\"performed\":" << (projection.converged ? "true" : "false");
            if (projection.converged) {
                report << ",\"energy_before\":" << unprojected_energy
                       << ",\"energy_after\":" << initial.energy
                       << ",\"energy_loss\":" << projection_energy_loss
                       << ",\"relative_energy_loss\":" << relative_projection_energy_loss
                       << ",\"pressure_iterations\":" << projection.pressure.iterations
                       << ",\"pressure_residual_l2\":" << projection.pressure.residual_l2;
            }
            report << '}';
        }
        if (options.nonlinear_solver == GeneralNonlinearSolver::NewtonGMRES)
            report << ",\"krylov_restart\":" << options.krylov_restart
                   << ",\"max_linear_iterations\":" << options.max_linear_iterations;
        if (options.nonlinear_solver == GeneralNonlinearSolver::Anderson)
            report << ",\"anderson_depth\":" << options.krylov_restart;
        write_les_options(report,options.les);
        report << ",\"initial\":{";
        write_measure(report,initial);
        report << "},\"series\":[";
    }
    run_report.check();
    // The timestamps are advanced by repeated additions. Bound their
    // accumulated rounding without ever confusing adjacent pressure samples.
    auto const time_slop=std::min(options.dt/8,
        8*std::numeric_limits<Real>::epsilon()*steps*(steps*options.dt));
    GeneralPressureWorkspace pressure_workspace;
    auto const advance=[&](GeneralAdvanceOptions const& controls, CompatibleAdvanceDiagnostics* diagnostics,
                           LESDiagnostics* les_diagnostics) {
        if (local_conservation)
            return advance_compatible_flow(state,grid,velocity_bc,controls,compatible_workspace,diagnostics);
        if (history)
            return GeneralAdvanceResult(advance_vwis_incremental_flow(
                state,grid,velocity_bc,controls,*history,{},&pressure_workspace,nullptr,les_diagnostics));
        return advance_general_flow(state,grid,velocity_bc,pressure_bc,controls,
                                    {},&pressure_workspace,les_diagnostics);
    };
    for (int nstep = initial_step+1; nstep <= stop_after; ++nstep) {
        CompatibleAdvanceDiagnostics local;
        std::optional<LESDiagnostics> les_probe;
        if (rollback && nstep == initial_step+1 && options.les.model != LESModel::None) {
            les_probe.emplace();
        }
        auto* les_diagnostics = les_probe ? &*les_probe : nullptr;
        auto const update=advance(options,&local,les_diagnostics);
        if (!update.converged || update.status!=GeneralAdvanceResult::Status::Converged)
            throw std::runtime_error(advance_failure_message(nstep,update));
        validate_accepted_time_step(time_method,state,update,options.dt);
        if (!sample.ready && (sample_final_pressure ? nstep==steps :
                        update.pressure_time>=sample_time-time_slop)) {
            sample.upper_time=update.pressure_time;
            MultiFab::Copy(sampled_pressure,pressure,0,0,1,0);
            if (sample_final_pressure || std::abs(update.pressure_time-sample_time)<=time_slop) {
                sample.lower_time=sample.upper_time;
                if (sample_final_pressure) sample_time=update.pressure_time;
            } else {
                require(previous_pressure_time>=0 && previous_pressure_time<sample_time,
                        "missing lower pressure sample");
                sample.lower_time=previous_pressure_time;
                auto const alpha=(sample_time-sample.lower_time)/(sample.upper_time-sample.lower_time);
                sampled_pressure.mult(alpha,0,1,0);
                MultiFab::Saxpy(sampled_pressure,1-alpha,preceding_pressure,0,0,1,0);
            }
            sample.ready = true;
        }
        if (!sample.ready) {
            MultiFab::Copy(preceding_pressure,pressure,0,0,1,0);
            previous_pressure_time=update.pressure_time;
        }
        if (rollback && nstep == initial_step+1) {
            verify_rollback(state,options,history,les_diagnostics,[&](GeneralAdvanceOptions const& controls) {
                return advance(controls,nullptr,les_diagnostics);
            });
            rollback_verified = true;
        }
        auto const diagnostics=measure(flux,velocity,pressure,volume,areas,geometry,velocity_bc,work,total_volume);
        if (io) {
            if (nstep > initial_step+1) report << ',';
            report << "{\"step\":" << state.step << ",\"time\":" << state.time
                << ",\"pressure_time\":" << update.pressure_time
                << ",\"iterations\":" << update.iterations
                << ",\"fixed_point_error\":" << update.fixed_point_error
                << ",\"momentum_defect\":" << update.momentum_defect
                << ",\"pressure_iterations\":" << update.pressure.iterations
                << ",\"pressure_preconditioner_builds\":" << update.pressure_preconditioner_builds
                << ",\"pressure_preconditioner_reuses\":" << update.pressure_preconditioner_reuses
                << ",\"pressure_preconditioner_setup_seconds\":" << update.pressure_preconditioner_setup_seconds
                << ",\"pressure_residual_l2\":" << update.pressure.residual_l2
                << ",\"solver_max_divergence\":" << update.max_divergence
                << ",\"solver_max_boundary_flux_error\":" << update.max_boundary_flux_error;
            write_time_diagnostics(report,time_method,update);
            if (les_statistics && update.les) {
                report << ",\"les\":{";
                write_les_statistics(report,*update.les);
                report << '}';
            }
            if (local_conservation) {
                report << ",\"max_momentum_residual\":" << local.max_momentum_residual
                       << ",\"max_kinetic_residual\":" << local.max_kinetic_residual
                       << ",\"max_flux_mismatch\":" << local.max_flux_mismatch
                       << ",\"wall_force\":[" << local.wall_force[0] << ',' << local.wall_force[1]
                       << ',' << local.wall_force[2] << ']'
                       << ",\"momentum_rate\":[" << local.momentum_rate[0] << ',' << local.momentum_rate[1]
                       << ',' << local.momentum_rate[2] << ']';
            }
            if (local_conservation || options.energy_constraint || options.audit_energy_budget) {
                const auto& budget = update.energy;
                report << ",\"kinetic_energy_rate\":" << budget.kinetic_energy_rate
                       << ",\"convective_power\":" << budget.convective_power
                       << ",\"viscous_power\":" << budget.viscous_power
                       << ",\"pressure_power\":" << budget.pressure_power
                       << ",\"constraint_power\":" << budget.constraint_power
                       << ",\"viscous_dissipation\":" << budget.viscous_dissipation
                       << ",\"energy_budget_residual\":" << budget.budget_residual
                       << ",\"energy_multiplier\":" << budget.multiplier;
            }
            report << ',';
            write_measure(report,diagnostics);
            report << '}';
        }
    }
    if (stop_after == steps) require(sample.ready, "pressure sample was never reached");
    if (!checkpoint_file.empty())
        write_general_checkpoint(checkpoint_file, checkpoint_identity, state, sample, sampled_pressure, history);
    if (io) {
        report << "],\"accepted_time\":" << state.time
            << ",\"rollback_verified\":" << (rollback_verified ? "true" : "false")
            << ",\"accepted_pressure_time\":" << state.pressure_time
            << ",\"pressure_sample_time\":" << sample_time
            << ",\"pressure_sample_bracket\":[" << sample.lower_time << ',' << sample.upper_time
            << "],\"pressure_sample_ready\":" << (sample.ready ? "true" : "false")
            << ",\"status\":\"" << (stop_after == steps ? "COMPLETED" : "CHECKPOINTED") << "\"}\n";
    }
    if (!field_path.empty())
        write_fields(field_path,domain,flux,velocity,pressure,sampled_pressure,time_method);
    run_report.publish();
}
}

int main(int argc,char** argv)
{
    amrex::Initialize(argc,argv);
    int result=0;
    try {
        run();
    } catch (std::exception const& error) {
        amrex::Print() << "avwis_general_flow: " << error.what() << '\n';
        result=1;
    }
    amrex::Finalize();
    return result;
}
