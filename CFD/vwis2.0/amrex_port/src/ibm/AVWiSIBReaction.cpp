#include "AVWiSIBReaction.H"

#include "AVWiSIBInterpolation.H"
#include "AVWiSIBMomentumBudget.H"
#include "AVWiSIBWall.H"

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace avwis::ibm::detail {
namespace {

using amrex::IntVect;
using amrex::MultiFab;
using amrex::Real;
using Faces = amrex::Array<MultiFab,3>;
using Vector = amrex::GpuArray<Real,3>;
using FaceViews = amrex::GpuArray<amrex::Array4<Real const>,3>;
using Impulse = amrex::GpuArray<double,3>;
using Sum = amrex::ReduceOpSum;

} // namespace

InterfaceReaction record_interface_reaction(
    amrex::Geometry const& geometry, ReactionState const& old_state, ReactionState const& new_state,
    MultiFab const& start, MultiFab const& predicted, MultiFab const& pressure,
    MultiFab const& distance, Faces const& mobility,
    Vector const& face_area, Vec const& spacing, Vector const& inverse_spacing,
    Real viscosity, Real dt, bool wall_extrapolation)
{
    const auto lo = geometry.Domain().smallEnd();
    const auto hi = geometry.Domain().bigEnd();
    const auto area = face_area;
    const auto inv_h = inverse_spacing;
    const Real band = std::min({spacing[0],spacing[1],spacing[2]});
    const double volume = spacing[0]*spacing[1]*spacing[2];
    const double half_volume = 0.5*volume;
    const Vector old_wall{Real(old_state.wall_velocity[0]), Real(old_state.wall_velocity[1]),
                          Real(old_state.wall_velocity[2])};
    const Vector wall{Real(new_state.wall_velocity[0]), Real(new_state.wall_velocity[1]),
                      Real(new_state.wall_velocity[2])};
    amrex::ReduceOps<Sum,Sum,Sum, Sum,Sum,Sum, Sum,Sum,Sum, Sum,Sum,Sum, Sum,Sum,Sum> reduce;
    amrex::ReduceData<double,double,double, double,double,double, double,double,double,
                      double,double,double, double,double,double> data(reduce);
    using Tuple = decltype(data)::Type;
    for (amrex::MFIter mfi(new_state.tags,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto old_tags = old_state.tags.const_array(mfi);
        const auto tags = new_state.tags.const_array(mfi);
        const auto u0 = start.const_array(mfi);
        const auto u1 = predicted.const_array(mfi);
        const auto p = pressure.const_array(mfi);
        const auto gap = distance.const_array(mfi);
        const FaceViews q0{old_state.flux[0].const_array(mfi), old_state.flux[1].const_array(mfi),
                           old_state.flux[2].const_array(mfi)};
        const FaceViews q1{new_state.flux[0].const_array(mfi), new_state.flux[1].const_array(mfi),
                           new_state.flux[2].const_array(mfi)};
        const FaceViews xi{mobility[0].const_array(mfi), mobility[1].const_array(mfi),
                           mobility[2].const_array(mfi)};
        reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Tuple {
            const IntVect cell(i,j,k);
            const bool fluid = tags(cell) != solid_cell;
            const bool was_fluid = old_tags(cell) != solid_cell;
            Impulse transport{}, pressure_part{}, constraint{}, geometry_part{}, boundary{};
            if (fluid != was_fluid) {
                const auto& moving_wall = fluid ? wall : old_wall;
                const double sign = fluid ? 1 : -1;
                for (int d = 0; d < 3; ++d) {
                    // Use the accepted faces even when both old neighbors were solid.
                    // Projection can store rigid-wall flux on those faces.
                    const Real old_velocity = cartesian_cell_velocity(q0[d],cell,d,area[d]);
                    geometry_part[d] = sign*volume*(old_velocity-moving_wall[d]);
                }
            }
            if (fluid) {
                for (int d = 0; d < 3; ++d) {
                    const Real du = u1(cell,d)-u0(cell,d);
                    for (int side = -1; side <= 1; side += 2) {
                        auto other = cell;
                        other[d] += side;
                        const auto& face = side > 0 ? other : cell;
                        if (d < 2 && (other[d] < lo[d] || other[d] > hi[d])) {
                            if (d == 1 || side < 0) {
                                // A prescribed normal face discards its half-cell increment.
                                boundary[d] -= half_volume*du;
                            } else if (tags(cell) != regular_cell || old_tags(cell) != regular_cell) {
                                // Undo the outlet pressure correction to isolate the extrapolated trace.
                                const Real dq_pressure = -dt*inv_h[d]*(p(other)-p(cell));
                                boundary[d] += half_volume*((q1[d](face)-q0[d](face))/area[d]
                                                          -dq_pressure-du);
                            }
                        } else if (tags(other) == solid_cell) {
                            for (int n = 0; n < 3; ++n) {
                                Real neighbor = u0(other,n);
                                if (wall_extrapolation) {
                                    neighbor = extrapolated_wall_neighbor(tags,u0,gap,cell,d,side,n,
                                                                          wall[n],neighbor,lo,hi);
                                }
                                const Real viscous = viscosity*inv_h[d]*(neighbor-u0(cell,n));
                                transport[n] += dt*area[d]*(viscous-side*wall[d]*wall[n]);
                            }
                            pressure_part[d] -= dt*area[d]*side*p(cell);
                            constraint[d] += half_volume*((q1[d](face)-q0[d](face))/area[d]-du);
                        } else if (amrex::min(gap(cell),gap(other)) < band) {
                            // Each fluid center owns one half of its face dual volume.
                            // Continue through the halos for shared and periodic faces.
                            const Real jump = side*(p(other)-p(cell));
                            const Real inverse = xi[d](face);
                            const Real other_du = u1(other,d)-u0(other,d);
                            pressure_part[d] += 0.5*dt*area[d]*(1-inverse)*jump;
                            constraint[d] += half_volume*((q1[d](face)-q0[d](face))/area[d]
                                                          -Real(0.5)*(du+other_du)
                                                          +dt*inverse*jump*inv_h[d]);
                        }
                    }
                }
            }
            return {transport[0],transport[1],transport[2],
                    pressure_part[0],pressure_part[1],pressure_part[2],
                    constraint[0],constraint[1],constraint[2],
                    geometry_part[0],geometry_part[1],geometry_part[2],
                    boundary[0],boundary[1],boundary[2]};
        });
    }
    const auto totals = data.value();
    double sums[]{amrex::get<0>(totals),amrex::get<1>(totals),amrex::get<2>(totals),
                  amrex::get<3>(totals),amrex::get<4>(totals),amrex::get<5>(totals),
                  amrex::get<6>(totals),amrex::get<7>(totals),amrex::get<8>(totals),
                  amrex::get<9>(totals),amrex::get<10>(totals),amrex::get<11>(totals),
                  amrex::get<12>(totals),amrex::get<13>(totals),amrex::get<14>(totals)};
    amrex::ParallelDescriptor::ReduceRealSum(sums,15);
    for (const double value : sums) {
        if (!std::isfinite(value)) throw std::runtime_error("Nonfinite IBM interface impulse");
    }
    InterfaceReaction reaction;
    for (int d = 0; d < 3; ++d) {
        reaction.transport[d] = sums[d];
        reaction.pressure[d] = sums[3+d];
        reaction.constraint[d] = sums[6+d];
        reaction.geometry[d] = sums[9+d];
        reaction.boundary[d] = sums[12+d];
        reaction.force[d] = -(reaction.transport[d]+reaction.pressure[d]+reaction.constraint[d]
                             +reaction.geometry[d])/dt;
        if (!std::isfinite(reaction.force[d])) throw std::runtime_error("Nonfinite IBM interface force");
    }
    reaction.recorded = true;
    return reaction;
}

} // namespace avwis::ibm::detail
