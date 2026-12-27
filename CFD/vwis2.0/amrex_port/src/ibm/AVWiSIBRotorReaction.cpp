#include "AVWiSIBRotorReaction.H"

#include "AVWiSIBMomentumBudget.H"

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

#include <cmath>
#include <stdexcept>

namespace avwis::ibm::detail {

RotorReaction record_rotor_reaction(
    amrex::Geometry const& geometry, RotorReactionState const& old_state,
    RotorReactionState const& new_state, amrex::MultiFab const& start,
    amrex::MultiFab const& predicted, amrex::MultiFab const& pressure,
    Vec const& shaft, amrex::GpuArray<amrex::Real,3> const& face_area,
    amrex::GpuArray<amrex::Real,3> const& inverse_spacing, amrex::Real viscosity, amrex::Real dt)
{
    using amrex::IntVect;
    using amrex::Real;
    using Sum = amrex::ReduceOpSum;
    using FaceViews = amrex::GpuArray<amrex::Array4<Real const>,3>;
    const auto lo = geometry.Domain().smallEnd();
    const auto hi = geometry.Domain().bigEnd();
    const auto h = geometry.CellSizeArray();
    const auto area = face_area;
    const auto inv_h = inverse_spacing;
    const auto old_wall = old_state.wall;
    const auto wall = new_state.wall;
    const double y0 = geometry.ProbLo(1) - shaft[1];
    const double z0 = geometry.ProbLo(2) - shaft[2];
    const double span_z = double(h[2])*geometry.Domain().length(2);
    const double volume = double(h[0])*h[1]*h[2];
    const double half_volume = 0.5*volume;
    amrex::ReduceOps<Sum,Sum,Sum,Sum,Sum,Sum,Sum,Sum,Sum,Sum,Sum,Sum,Sum,Sum,Sum> reduce;
    amrex::ReduceData<double,double,double,double,double,double,double,double,
                      double,double,double,double,double,double,double> data(reduce);
    using Tuple = decltype(data)::Type;

    for (amrex::MFIter mfi(new_state.tags,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto tags0 = old_state.tags.const_array(mfi);
        const auto tags1 = new_state.tags.const_array(mfi);
        const auto u0 = start.const_array(mfi);
        const auto u1 = predicted.const_array(mfi);
        const auto p = pressure.const_array(mfi);
        const FaceViews q0{old_state.flux[0].const_array(mfi), old_state.flux[1].const_array(mfi),
                           old_state.flux[2].const_array(mfi)};
        const FaceViews q1{new_state.flux[0].const_array(mfi), new_state.flux[1].const_array(mfi),
                           new_state.flux[2].const_array(mfi)};

        reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Tuple {
            const IntVect cell(i,j,k);
            const bool fluid0 = tags0(cell) != solid_cell;
            const bool fluid1 = tags1(cell) != solid_cell;
            if (!fluid0 && !fluid1) return {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};

            // Coefficients of the momentum components in (r x u)_x.
            const double lever[3]{0, -(z0+(k-lo[2]+0.5)*h[2]), y0+(j-lo[1]+0.5)*h[1]};
            double angular0 = 0, angular1 = 0, capacity = 0, geometric = 0;
            // Keep the total used by the shaft in the original face traversal order.
            double advection = 0, diffusion = 0, surface_pressure = 0, constraint = 0;
            double outer = 0, interior = 0, seam = 0, boundary = 0;
            double constraint_wall = 0, constraint_opened = 0, constraint_persistent = 0;
            for (int n = 1; n < 3; ++n) {
                const Real old_velocity = cartesian_cell_velocity(q0[n],cell,n,area[n]);
                const double weight = volume*lever[n];
                if (fluid0) angular0 += weight*old_velocity;
                if (fluid1) angular1 += weight*cartesian_cell_velocity(q1[n],cell,n,area[n]);
                // The face increment below starts from accepted fluxes even
                // on a revealed cell. Use the same reference here. Recovery
                // enters transport and the constraint, never a second time.
                if (fluid0 != fluid1) {
                    const auto& switching_wall = fluid1 ? wall : old_wall;
                    const Real speed = switching_wall.at(i,j,k,n);
                    const double signed_weight = fluid1 ? weight : -weight;
                    capacity += signed_weight*speed;
                    geometric += signed_weight*(double(old_velocity)-speed);
                }
            }

            if (fluid1) {
                for (int d = 0; d < 3; ++d) {
                    const Real du = u1(cell,d)-u0(cell,d);
                    const double normal_weight = half_volume*lever[d];
                    const double impulse_area = double(dt)*area[d];
                    for (int side = -1; side <= 1; side += 2) {
                        auto other = cell;
                        other[d] += side;
                        const auto face = side > 0 ? other : cell;
                        const bool physical = d != 2 && (other[d] < lo[d] || other[d] > hi[d]);
                        const bool solid = !physical && tags1(other) == solid_cell;
                        if (solid) {
                            const Real speed = wall.at(face[0],face[1],face[2],d);
                            for (int n = 1; n < 3; ++n) {
                                const Real trace = wall.at(face[0],face[1],face[2],n,d);
                                const Real adv = speed*trace;
                                const Real visc = viscosity*inv_h[d]*(u0(other,n)-u0(cell,n));
                                advection -= impulse_area*side*lever[n]*adv;
                                diffusion += impulse_area*lever[n]*visc;
                            }
                            surface_pressure -= impulse_area*side*lever[d]*p(cell);
                            const Real residual = (q1[d](face)-q0[d](face))/area[d]-du;
                            constraint += normal_weight*residual;
                            constraint_wall += normal_weight*residual;
                        } else {
                            // These traces match the standard Cartesian predictor.
                            // Count each interior face once, from its lower cell.
                            if (physical || (side > 0 && d != 0)) {
                                const bool inlet = physical && d == 0 && side < 0;
                                const bool opened = !fluid0 || tags0(other) == solid_cell;
                                const Real speed = opened ? Real(0.5)*(u0(cell,d)+u0(other,d))
                                                          : q0[d](face)/area[d];
                                for (int n = 1; n < 3; ++n) {
                                    const Real adv = inlet ? Real(0)
                                        : speed*(speed*side >= 0 ? u0(cell,n) : u0(other,n));
                                    const Real visc = viscosity*inv_h[d]*(u0(other,n)-u0(cell,n));
                                    if (physical) {
                                        outer += impulse_area*lever[n]*(visc-side*adv);
                                    } else if (n != d) {
                                        const double lever_delta = d == 1 ? double(h[1]) : -double(h[2]);
                                        interior += impulse_area*lever_delta*(adv-visc);
                                        if (d == 2 && k == hi[2]) seam += impulse_area*span_z*(adv-visc);
                                    }
                                }
                            }
                            if (physical) {
                                outer -= impulse_area*side*lever[d]*p(cell);
                                if (d == 1) boundary -= normal_weight*du;
                            } else if (d != 0 &&
                                       (tags0(cell) != regular_cell || tags0(other) != regular_cell ||
                                        tags1(cell) != regular_cell || tags1(other) != regular_cell)) {
                                const Real other_du = u1(other,d)-u0(other,d);
                                const Real jump = side*(p(other)-p(cell));
                                const Real residual = (q1[d](face)-q0[d](face))/area[d]
                                                      -Real(0.5)*(du+other_du)+dt*jump*inv_h[d];
                                constraint += normal_weight*residual;
                                if (!fluid0 || tags0(other) == solid_cell) {
                                    constraint_opened += normal_weight*residual;
                                } else {
                                    constraint_persistent += normal_weight*residual;
                                }
                            }
                        }
                    }
                }
            }
            return {angular0,angular1,capacity,geometric,advection,diffusion,surface_pressure,
                    constraint,outer,interior,seam,boundary,
                    constraint_wall,constraint_opened,constraint_persistent};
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
        if (!std::isfinite(value)) throw std::runtime_error("Nonfinite IBM rotor angular impulse");
    }
    RotorReaction result;
    result.angular_before = sums[0];
    result.angular_after = sums[1];
    result.capacity = sums[2];
    result.geometry = sums[3];
    result.advection = sums[4];
    result.diffusion = sums[5];
    result.pressure = sums[6];
    result.constraint = sums[7];
    result.outer = sums[8];
    result.interior = sums[9];
    result.seam = sums[10];
    result.boundary = sums[11];
    result.constraint_wall = sums[12];
    result.constraint_opened = sums[13];
    result.constraint_persistent = sums[14];
    result.torque = -(result.advection+result.diffusion+result.pressure+result.constraint+result.geometry)/dt;
    if (!std::isfinite(result.torque)) throw std::runtime_error("Nonfinite IBM rotor torque");
    result.recorded = true;
    return result;
}

} // namespace avwis::ibm::detail
