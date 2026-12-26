#include "AVWiSIBRegularMomentum.H"
#include "AVWiSIBRegularWall.H"
#include "AVWiSIBRegularInterpolation.H"

#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace avwis::ibm::detail {
namespace {

using amrex::IntVect;
using amrex::MFIter;
using amrex::MultiFab;
using amrex::Real;
using Values = amrex::Array4<Real const>;
using Faces = amrex::Array<MultiFab,3>;
using FaceViews = amrex::GpuArray<Values,3>;

// Evaluate a face of a regular center. The adjacent cell may be a forcing
// point. Transverse derivatives follow functions.c::Compute_du_i/j/k,
// including the original I=-z priority when both sides are obstructed.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real momentum_flux(IntVect const& center, int d, int side, int n, Values const& u,
                   Values const& tags, Values const& q, Real nu_h, bool centered_blocked,
                   amrex::Box const& domain, Real h, Values const& eddy, Values const& wall) noexcept
{
    auto left = center;
    auto right = center;
    if (side < 0) --left[d]; else ++right[d];
    Real const speed = q(right);
    Real const ul = u(left,n), ur = u(right,n);
    Real advected = Real(.5)*(ul+ur);
    if (tags(side < 0 ? left : right) != regular_cell) {
        auto opposite = center;
        opposite[d] -= side;
        if (speed >= 0) {
            Real const prev = side < 0 ? ul : u(opposite,n);
            advected = ul+Real(.125)*(-prev-2*ul+3*ur);
        } else {
            Real const next = side > 0 ? ur : u(opposite,n);
            advected = ur+Real(.125)*(-next-2*ur+3*ul);
        }
    }
    if (eddy) nu_h += h*regular_eddy_face(left,right,d,tags,eddy,domain);
    auto const base = regular_stress(left,right,d,n,u,tags,nu_h,centered_blocked);
    // Integrator::SolveFunction adds a full wall correction after the
    // CN average. Multiply by two on the trial endpoint only. Reapply
    // fallback to this candidate without modifying the raw traction.
    if (wall) return -speed*advected+base+2*regular_wall_difference(wall(right,n),base);
    return -speed*advected+base;
}

// Integrated transport and symmetric viscous stress, then a single halo
// exchange to average adjacent Cartesian balances onto contravariant faces.
void cell_rhs(amrex::Geometry const& geometry, MultiFab const& tags,
              MultiFab const& velocity, Faces const& flux, Real nu_h, MultiFab& rhs,
              bool centered_blocked, MultiFab const* eddy, RegularWall const* wall)
{
    auto const domain = geometry.Domain();
    auto const h = geometry.CellSize(0);
    for (MFIter mfi(rhs); mfi.isValid(); ++mfi) {
        auto const u = velocity.const_array(mfi);
        auto const t = tags.const_array(mfi);
        auto const f = rhs.array(mfi);
        auto const nut = eddy ? eddy->const_array(mfi) : Values{};
        FaceViews w{};
        if (wall) {
            auto const& stress = wall->stress();
            for (int d=0; d<3; ++d) w[d] = stress[d].const_array(mfi);
        }
        FaceViews const q{flux[0].const_array(mfi),flux[1].const_array(mfi),flux[2].const_array(mfi)};
        amrex::ParallelFor(mfi.validbox(),3,[=] AMREX_GPU_DEVICE(int i,int j,int k,int n) noexcept {
            IntVect const p(i,j,k);
            Real balance = 0;
            if (t(p) == regular_cell) {
                for (int d = 0; d < 3; ++d) {
                    balance += momentum_flux(p,d,1,n,u,t,q[d],nu_h,centered_blocked,domain,h,nut,w[d])
                             - momentum_flux(p,d,-1,n,u,t,q[d],nu_h,centered_blocked,domain,h,nut,w[d]);
                }
            }
            f(p,n) = balance;
        });
    }
    rhs.FillBoundary(0,3,IntVect(1),geometry.periodicity());
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real residual(IntVect const& right, int d, int lo, int hi, Values const& t,
              Values const& old_q, Values const& q, Values const& pressure,
              Values const& from, Values const& to, Real h, Real dt) noexcept
{
    if (d != 2 && (right[d] == lo || right[d] == hi)) return 0;
    auto left = right;
    --left[d];
    if (t(left) != regular_cell || t(right) != regular_cell) return 0;
    Real const cn = Real(.25)/h*(from(left,d)+from(right,d)+to(left,d)+to(right,d));
    return (old_q(right)-q(right))/dt + cn - h*(pressure(right)-pressure(left));
}

// Check the residual on the actual candidate. Update only after the
// distributed acceptance test, and never advance an unchecked final iterate.
Real evaluate(amrex::Geometry const& geometry, MultiFab const& tags, Faces const& old_flux,
              MultiFab const& pressure, MultiFab const& from, MultiFab const& to,
              Faces const& flux, Real dt, Faces& defect)
{
    amrex::ReduceOps<amrex::ReduceOpMax> op;
    amrex::ReduceData<Real> data(op);
    using Tuple = decltype(data)::Type;
    auto const h = geometry.CellSize(0);
    for (int d = 0; d < 3; ++d) {
        int const lo = geometry.Domain().smallEnd(d);
        int const hi = geometry.Domain().bigEnd(d)+1;
        for (MFIter mfi(flux[d]); mfi.isValid(); ++mfi) {
            auto const t = tags.const_array(mfi);
            auto const old = old_flux[d].const_array(mfi);
            auto const q = flux[d].const_array(mfi);
            auto const p = pressure.const_array(mfi);
            auto const a = from.const_array(mfi);
            auto const b = to.const_array(mfi);
            auto const r = defect[d].array(mfi);
            amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                r(i,j,k) = residual(IntVect(i,j,k),d,lo,hi,t,old,q,p,a,b,h,dt);
            });
            op.eval(mfi.validbox(),data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
                Real const v = r(i,j,k);
                return {amrex::Math::isfinite(v) ? std::abs(v) : std::numeric_limits<Real>::infinity()};
            });
        }
    }
    Real norm = amrex::get<0>(data.value());
    amrex::ParallelDescriptor::ReduceRealMax(norm);
    return norm;
}

} // namespace

void regular_cn_halos(amrex::Geometry const& geometry, MultiFab& velocity, MultiFab const& previous,
                      Real inlet, bool seed, bool restore, bool symmetric_corner)
{
    velocity.FillBoundary(0,3,IntVect(1),geometry.periodicity());
    auto const lo = geometry.Domain().smallEnd();
    auto const hi = geometry.Domain().bigEnd();
    for (MFIter mfi(velocity); mfi.isValid(); ++mfi) {
        auto const v = velocity.array(mfi);
        auto const old = previous.const_array(mfi);
        amrex::ParallelFor(amrex::grow(mfi.validbox(),1),3,
            [=] AMREX_GPU_DEVICE(int i,int j,int k,int n) noexcept {
                bool const slip = j < lo[1] || j > hi[1];
                if (i < lo[0]) {
                    // FormBcs zeros corners before the SNES solve.
                    if (slip) v(i,j,k,n) = 0;
                    else if (!restore) {
                        Real const uniform = n == 0 ? inlet : 0;
                        v(i,j,k,n) = seed ? uniform : 2*uniform-old(lo[0],j,k,n);
                    }
                } else if (seed && !symmetric_corner && i > hi[0] && j < lo[1]) {
                    // The initial Contra2Cart sweep visits the low-J slip
                    // wall before refreshing the high-K outlet. Reflect the
                    // supplied exterior value, as in the native K,J,I loop.
                    v(i,j,k,n) = (n == 1 ? -1 : 1)*old(i,lo[1],k,n);
                } else if (i > hi[0] || slip) {
                    int const x = amrex::min(i,hi[0]);
                    int const y = amrex::max(lo[1],amrex::min(hi[1],j));
                    v(i,j,k,n) = (slip && n == 1 ? -1 : 1)*v(x,y,k,n);
                }
            });
    }
}

void predict_regular_cn(amrex::Geometry const& geometry, MultiFab const& tags,
                        Faces const& old_flux, MultiFab const& old_velocity, MultiFab const& old_pressure,
                        bool from_seed, AdvanceOptions const& options, Real dt,
                        MultiFab& old_rhs, MultiFab& trial_rhs, Faces& flux,
                        MultiFab& velocity, AdvanceReport& report, RegularWall const* wall)
{
    Real const h = geometry.CellSize(0);
    Real const nu_h = h*options.viscosity;
    bool const centered_blocked = options.regular_symmetry;
    Faces defect;
    for (int d = 0; d < 3; ++d) {
        defect[d].define(flux[d].boxArray(),flux[d].DistributionMap(),1,0);
    }
    if (bool(wall) != (options.regular_wall != RegularWallModel::Disabled)) {
        throw std::invalid_argument("regular_wall requires a prepared wall operator");
    }
    MultiFab frozen;
    if (options.regular_les && !wall) {
        frozen.define(tags.boxArray(),tags.DistributionMap(),1,1);
        regular_eddy_viscosity(geometry,tags,old_velocity,frozen);
    }
    auto const* eddy = wall ? &wall->eddy() : options.regular_les ? &frozen : nullptr;
    cell_rhs(geometry,tags,old_velocity,old_flux,nu_h,old_rhs,centered_blocked,eddy,nullptr);
    for (int it = 1; ; ++it) {
        recover_regular(geometry,tags,flux,velocity,
                        options.regular_translation != RegularTranslation::Disabled);
        regular_cn_halos(geometry,velocity,old_velocity,options.inlet_velocity,false);
        cell_rhs(geometry,tags,velocity,flux,nu_h,trial_rhs,centered_blocked,eddy,wall);
        Real const norm = evaluate(geometry,tags,old_flux,old_pressure,old_rhs,trial_rhs,flux,dt,defect);
        if (!std::isfinite(norm)) throw std::runtime_error("Nonfinite legacy_cn momentum residual");
        if (norm <= options.momentum_tolerance) {
            report.momentum_iterations = it;
            report.momentum_residual = norm;
            break;
        }
        if (it >= options.momentum_max_iterations) {
            throw std::runtime_error("legacy_cn momentum did not converge within the iteration limit");
        }
        for (int d = 0; d < 3; ++d) MultiFab::Saxpy(flux[d],dt,defect[d],0,0,1,0);
    }
    // Integrator.C clips only after the nonlinear solve. At ti=0 it
    // retains the supplied outlet until the global flux correction.
    if (!from_seed) {
        int const outlet = geometry.Domain().bigEnd(0)+1;
        for (MFIter mfi(flux[0]); mfi.isValid(); ++mfi) {
            auto box = mfi.validbox();
            if (box.bigEnd(0) != outlet) continue;
            box.setSmall(0,outlet);
            auto const q = flux[0].array(mfi);
            auto const u = velocity.const_array(mfi);
            amrex::ParallelFor(box,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                q(i,j,k) = h*h*amrex::max(Real(0),u(i-1,j,k,0));
            });
        }
    }
    for (auto& q : flux) q.OverrideSync(geometry.periodicity());
}

} // namespace avwis::ibm::detail
