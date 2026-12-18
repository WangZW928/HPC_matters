#include "AVWiSChannelDiagnostics.H"
#include "AVWiSChannelFlux.H"
#include "AVWiSChannelSlab.H"

#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <ostream>

namespace avwis::channel {
namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real maximum(Real a, Real b) noexcept
{
    return a < b ? b : a;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void add_cell(CellDiagnosticPartial& p, Velocity u, EddyViscosity nut, MeshView g,
              int i, int j, int k, Real dt) noexcept
{
    const Real ul = u(i,j,k,x);
    const Real ur = u(i+1,j,k,x);
    const Real vl = u(i,j,k,y);
    const Real vr = u(i,j+1,k,y);
    const Real wl = u(i,j,k,z);
    const Real wr = u(i,j,k+1,z);
    const Real uc = average(ul,ur);
    const Real vc = average(vl,vr);
    const Real wc = average(wl,wr);

    p.moments[0] += uc;
    p.moments[1] += vc;
    p.moments[2] += wc;
    p.moments[3] += square(uc);
    p.moments[4] += square(vc);
    p.moments[5] += square(wc);
    p.moments[6] += uc*vc;
    p.mac_energy += 0.25*(square(ul)+square(ur)+square(vl)+square(vr)+square(wl)+square(wr));

    const Real div = divergence(u,g,i,j,k);
    const Real cfl = dt*(maximum(std::abs(ul),std::abs(ur))*g.inv_dx
        +maximum(std::abs(vl),std::abs(vr))*g.inv_dy[j]
        +maximum(std::abs(wl),std::abs(wr))*g.inv_dz);

    const Real local_nut = nut(i,j,k);
    Real nearby_nut = maximum(local_nut,maximum(nut(i-1,j,k),nut(i+1,j,k)));
    nearby_nut = maximum(nearby_nut,maximum(nut(i,j,k-1),nut(i,j,k+1)));
    nearby_nut = maximum(nearby_nut,nut(i,j > 0 ? j-1 : j,k));
    nearby_nut = maximum(nearby_nut,nut(i,j+1 < g.ny ? j+1 : j,k));
    const Real lower_weight = j == 0 ? 2.0 : 1.0;
    const Real upper_weight = j+1 == g.ny ? 2.0 : 1.0;
    const Real wall_normal_diffusion = 0.5*g.inv_dy[j]
        *(lower_weight*g.inv_dc[j]+upper_weight*g.inv_dc[j+1]);
    const Real diffusion = dt*(g.nu+nearby_nut)
        *(square(g.inv_dx)+wall_normal_diffusion+square(g.inv_dz));

    p.max_div = maximum(p.max_div,std::abs(div));
    p.div2 += square(div);
    p.cfl = maximum(p.cfl,cfl);
    p.diffusion = maximum(p.diffusion,diffusion);
    p.nut = maximum(p.nut,local_nut);
    p.invalid |= !(std::isfinite(p.mac_energy) && std::isfinite(p.div2)
        && std::isfinite(cfl) && std::isfinite(diffusion)
        && local_nut >= 0.0 && std::isfinite(local_nut));
}

#ifdef AMREX_USE_MPI
template <typename Partial>
void gather_strips(std::vector<Partial>& host, int strips, const ChannelSlab& slab,
                   bool include_top_face)
{
    // Gather complete planes into global y order. The existing strip
    // reduction then has the same summation order at every rank count.
    MPI_Datatype plane = MPI_DATATYPE_NULL;
    BL_MPI_REQUIRE(MPI_Type_contiguous(strips*sizeof(Partial),MPI_BYTE,&plane));
    BL_MPI_REQUIRE(MPI_Type_commit(&plane));
    std::vector<int> counts(slab.ranks()), offsets(slab.ranks());
    for (int rank = 0; rank < slab.ranks(); ++rank) {
        offsets[rank] = slab.boundary(rank);
        counts[rank] = slab.boundary(rank+1)-offsets[rank];
    }
    counts.back() += include_top_face ? 1 : 0;
    BL_MPI_REQUIRE(MPI_Allgatherv(MPI_IN_PLACE,0,plane,host.data(),counts.data(),
                                  offsets.data(),plane,amrex::ParallelDescriptor::Communicator()));
    BL_MPI_REQUIRE(MPI_Type_free(&plane));
}
#endif

void write_face(std::ostream& out, const std::array<std::vector<Real>,3>& face)
{
    out << "{\"uv\":";
    write_array(out,face[0]);
    out << ",\"viscous\":";
    write_array(out,face[1]);
    out << ",\"sgs\":";
    write_array(out,face[2]);
    out << ",\"total\":[";
    for (std::size_t j = 0; j < face[0].size(); ++j) {
        if (j > 0) {
            out << ',';
        }
        out << face[1][j]+face[2][j]-face[0][j];
    }
    out << "]}";
}

} // namespace

ChannelDiagnostics::ChannelDiagnostics(const Mesh& mesh)
    : strips_(std::min(128,mesh.cells.length(x)*mesh.cells.length(z))),
      cell_host_(std::size_t(strips_)*mesh.cells.length(y)),
      face_host_(std::size_t(strips_)*(mesh.cells.length(y)+1))
{}

Statistics ChannelDiagnostics::measure(const amrex::FArrayBox& velocity,
                                       const amrex::FArrayBox& eddy,
                                       const amrex::FArrayBox* budget, int budget_steps,
                                       const Mesh& mesh, Real dt, const ChannelSlab* slab)
{
    const auto u = velocity.const_array();
    const auto nut = eddy.const_array();
    const auto g = mesh.view();
    const int strips = strips_;
    const int count = g.nx*g.nz;
    const bool split = slab != nullptr && slab->split();
    const int begin_y = split ? slab->begin() : 0;
    const int end_y = split ? slab->end() : g.ny;
    // A face follows the cell owning it as its lower face. The last slab
    // also owns the top wall.
    const int end_face = end_y+(end_y == g.ny ? 1 : 0);
    const bool have_budget = budget != nullptr && budget_steps > 0;
    const auto integrated = have_budget ? budget->const_array() : EddyViscosity{};
    cell_device_.resize(std::size_t(end_y-begin_y)*strips);
    face_device_.resize(std::size_t(end_face-begin_y)*strips);
    auto* cells = cell_device_.data();
    auto* faces = face_device_.data();

    const amrex::Box cell_strips({0,begin_y,0},{strips-1,end_y-1,0});
    amrex::ParallelFor(cell_strips,[=] AMREX_GPU_DEVICE(int strip, int j, int) noexcept {
        CellDiagnosticPartial local{};
        for (int q = strip; q < count; q += strips) {
            const int i = q%g.nx;
            const int k = q/g.nx;
            add_cell(local,u,nut,g,i,j,k,dt);
        }
        cells[std::size_t(j-begin_y)*strips+strip] = local;
    });

    const amrex::Box face_strips({0,begin_y,0},{strips-1,end_face-1,0});
    amrex::ParallelFor(face_strips,[=] AMREX_GPU_DEVICE(int strip, int j, int) noexcept {
        FaceDiagnosticPartial local{};
        const bool wall = j == 0 || j == g.ny;
        for (int q = strip; q < count; q += strips) {
            const int i = q%g.nx;
            const int k = q/g.nx;
            const StreamwiseFlux flux = streamwise_y_flux(u,nut,g,i,j,k);
            local.flux[0] += flux.transport;
            local.flux[1] += flux.molecular;
            local.flux[2] += flux.sgs;
            local.invalid |= !(std::isfinite(local.flux[0]) && std::isfinite(local.flux[1])
                               && std::isfinite(local.flux[2]));
            if (wall) {
                const Real uy = u(i,j,k,y);
                const Real ux = average(u(i,j-1,k,x),u(i,j,k,x));
                const Real uz = average(u(i,j-1,k,z),u(i,j,k,z));
                local.invalid |= !(std::isfinite(ux) && std::isfinite(uy) && std::isfinite(uz));
                local.wall_normal = maximum(local.wall_normal,std::abs(uy));
                local.wall_tangent = maximum(local.wall_tangent,maximum(std::abs(ux),std::abs(uz)));
            }
            if (have_budget) {
                for (int m = 0; m < 3; ++m) {
                    local.integrated[m] += integrated(i,j,k,m);
                    local.invalid |= !std::isfinite(local.integrated[m]);
                }
            }
        }
        faces[std::size_t(j-begin_y)*strips+strip] = local;
    });

    const std::size_t start = std::size_t(begin_y)*strips;
    amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost,cell_device_.begin(),
                          cell_device_.end(),cell_host_.begin()+start);
    amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost,face_device_.begin(),
                          face_device_.end(),face_host_.begin()+start);
    amrex::Gpu::streamSynchronize();
#ifdef AMREX_USE_MPI
    if (split) {
        gather_strips(cell_host_,strips,*slab,false);
        gather_strips(face_host_,strips,*slab,true);
    }
#endif

    Statistics statistics;
    for (auto& plane : statistics.center) {
        plane.resize(g.ny);
    }
    for (auto& plane : statistics.face) {
        plane.resize(g.ny+1);
    }
    if (have_budget) {
        for (auto& plane : statistics.budget) {
            plane.resize(g.ny+1);
        }
    }

    const Real inverse_count = 1.0/count;
    for (int j = 0; j < g.ny; ++j) {
        const Real volume_weight = mesh.dy[j]/height;
        for (int strip = 0; strip < strips; ++strip) {
            const auto& p = cell_host_[std::size_t(j)*strips+strip];
            for (int m = 0; m < 7; ++m) {
                statistics.center[m][j] += inverse_count*p.moments[m];
            }
            statistics.mac_kinetic_energy += volume_weight*inverse_count*p.mac_energy;
            statistics.l2_divergence += volume_weight*inverse_count*p.div2;
            statistics.max_abs_divergence = std::max(statistics.max_abs_divergence,p.max_div);
            statistics.cfl = std::max(statistics.cfl,p.cfl);
            statistics.diffusive_cfl = std::max(statistics.diffusive_cfl,p.diffusion);
            statistics.max_eddy_viscosity = std::max(statistics.max_eddy_viscosity,p.nut);
            statistics.finite = statistics.finite && p.invalid == 0;
        }
        statistics.bulk_velocity += volume_weight*statistics.center[0][j];
        for (int m = 0; m < 3; ++m) {
            const Real variance = statistics.center[m+3][j]-square(statistics.center[m][j]);
            statistics.kinetic_energy += 0.5*volume_weight*statistics.center[m+3][j];
            statistics.fluctuation_kinetic_energy += 0.5*volume_weight*std::max(0.0,variance);
        }
    }
    statistics.l2_divergence = std::sqrt(statistics.l2_divergence);

    for (int j = 0; j <= g.ny; ++j) {
        for (int strip = 0; strip < strips; ++strip) {
            const auto& p = face_host_[std::size_t(j)*strips+strip];
            for (int m = 0; m < 3; ++m) {
                statistics.face[m][j] += inverse_count*p.flux[m];
                if (have_budget) {
                    statistics.budget[m][j] += inverse_count*p.integrated[m]/budget_steps;
                }
            }
            statistics.max_abs_wall_normal_velocity =
                std::max(statistics.max_abs_wall_normal_velocity,p.wall_normal);
            statistics.max_abs_wall_tangential_velocity =
                std::max(statistics.max_abs_wall_tangential_velocity,p.wall_tangent);
            statistics.finite = statistics.finite && p.invalid == 0;
        }
    }
    return statistics;
}

void write_array(std::ostream& out, const std::vector<Real>& values)
{
    out << '[';
    for (std::size_t j = 0; j < values.size(); ++j) {
        if (j > 0) {
            out << ',';
        }
        out << values[j];
    }
    out << ']';
}

void write_statistics(std::ostream& out, const Statistics& s, const Options& o,
                      std::uint64_t run_id, const char* kind, int step, int sample_index,
                      int window_start_step)
{
    const Real bottom = s.face[1].front();
    const Real top = s.face[1].back();
    const Real friction = std::sqrt(std::max(0.0,0.5*(bottom-top)));
    out << "{\"schema_version\":1,\"run_id\":\"" << run_id << "\",\"step\":" << step
        << ",\"time\":" << step*o.dt << ",\"kind\":\"" << kind
        << "\",\"sample_index\":" << sample_index
        << ",\"window_start_step\":" << window_start_step
        << ",\"window_steps\":" << step-window_start_step
        << ",\"bulk_velocity\":" << s.bulk_velocity
        << ",\"kinetic_energy\":" << s.kinetic_energy
        << ",\"mac_kinetic_energy\":" << s.mac_kinetic_energy
        << ",\"fluctuation_kinetic_energy\":" << s.fluctuation_kinetic_energy
        << ",\"wall_shear_lower\":" << bottom << ",\"wall_shear_upper\":" << top
        << ",\"wall_gradient_lower\":" << bottom*o.retau
        << ",\"wall_gradient_upper\":" << top*o.retau
        << ",\"friction_velocity\":" << friction
        << ",\"retau_measured\":" << o.retau*friction
        << ",\"max_abs_divergence\":" << s.max_abs_divergence
        << ",\"l2_divergence\":" << s.l2_divergence
        << ",\"max_abs_wall_normal_velocity\":" << s.max_abs_wall_normal_velocity
        << ",\"max_abs_wall_tangential_velocity\":" << s.max_abs_wall_tangential_velocity
        << ",\"cfl\":" << s.cfl << ",\"diffusive_cfl\":" << s.diffusive_cfl
        << ",\"max_eddy_viscosity\":" << s.max_eddy_viscosity
        << ",\"center\":{";
    constexpr const char* names[] = {"u","v","w","uu","vv","ww","uv"};
    for (int m = 0; m < 7; ++m) {
        if (m > 0) {
            out << ',';
        }
        out << '"' << names[m] << "\":";
        write_array(out,s.center[m]);
    }
    out << "},\"face\":";
    write_face(out,s.face);
    out << ",\"budget\":";
    if (s.budget[0].empty()) {
        out << "null";
    } else {
        write_face(out,s.budget);
    }
    out << '}';
}

} // namespace avwis::channel
