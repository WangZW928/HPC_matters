#include "conditions/Boundary.H"
#include "state/FlowState.H"

#include <AMReX_Reduce.H>
#include <algorithm>
#include <limits>

namespace avwis {
namespace {

using I = amrex::IntVect;
using V = amrex::RealVect;
namespace pd = amrex::ParallelDescriptor;

amrex::Box strip(amrex::Box box, int d, int index)
{
    if (index < box.smallEnd(d) || index > box.bigEnd(d)) { return {}; }
    return box.setRange(d,index);
}

// An exterior d-face belongs to just one cell Box. Tangential indices are
// cell centered, including when a tangential direction is periodic.
void prescribe(const Hierarchy& mesh, LevelFields& fields, int b, const BoundarySide& side)
{
    const int d = b/2, sign = b%2 ? 1 : -1;
    const int end = b%2 ? mesh.Geom(0).Domain().length(d) : 0;
    const auto& u = side.value.velocity;
    const V velocity(u[0],u[1],u[2]);
    const auto kind = side.kind;
    const I step = I::TheDimensionVector(d)*sign;
    auto& flux = fields.flux[d];
    for (amrex::MFIter it(flux); it.isValid(); ++it) {
        const auto box = strip(it.validbox(),d,end);
        if (!box.ok()) { continue; }
        const auto q = flux.array(it);
        const auto m = mesh.metrics(0).view(it);
        amrex::ParallelFor(box,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            const I p(i,j,k);
            if (kind == BoundaryKind::balance) {
                q(p) = sign * amrex::max(0.,sign*q(p-step));
            } else if (kind == BoundaryKind::inlet) {
                q(p) = velocity.dotProduct(m.area(d,p));
            } else {
                q(p) = 0.;
            }
        });
    }
}

// AMReX accumulates many CPU faces or many GPU blocks from consecutive
// Boxes into the same slot. Keep a compensated sum in either case.
struct Integral {
    double sum, remainder = 0.;
    AMREX_GPU_HOST_DEVICE constexpr Integral(double x = 0.) noexcept : sum(x) {}
    AMREX_GPU_HOST_DEVICE constexpr operator double() const noexcept { return sum+remainder; }

    AMREX_GPU_HOST_DEVICE void operator+=(const Integral& x) noexcept
    {
        const double total = sum+x.sum;
        remainder += std::abs(sum) >= std::abs(x.sum) ? (sum-total)+x.sum : (x.sum-total)+sum;
        remainder += x.remainder;
        sum = total;
    }
};

struct SumIntegral : amrex::ReduceOpSum {
#ifdef AMREX_USE_GPU
    AMREX_GPU_DEVICE void parallel_update(Integral& dst, const Integral& src) const noexcept
    {
        const double block = amrex::Gpu::blockReduceSum<AMREX_GPU_MAX_THREADS>(double(src));
        if (threadIdx.x == 0) { dst += Integral(block); }
    }
#endif
};

struct Totals {
    double incoming, outgoing, area, invalid;
};

Totals measure(const Hierarchy& mesh, const LevelFields& fields, const Boundary& bc)
{
    amrex::ReduceOps<SumIntegral,SumIntegral,SumIntegral,amrex::ReduceOpSum> ops;
    amrex::ReduceData<Integral,Integral,Integral,double> data(ops);
    using Result = decltype(data)::Type;
    for (int b = 0; b < 6; ++b) {
        const int d = b/2, sign = b%2 ? 1 : -1;
        if (mesh.Geom(0).isPeriodic(d)) { continue; }
        const int end = b%2 ? mesh.Geom(0).Domain().length(d) : 0;
        const auto kind = bc[b].kind;
        const auto& u = bc[b].value.velocity;
        // Test direction, without squaring a possibly very large wall speed.
        const double speed = std::max({std::abs(u[0]),std::abs(u[1]),std::abs(u[2])});
        const V v = speed > 0. ? V(u[0]/speed,u[1]/speed,u[2]/speed) : V(0.);
        const auto& flux = fields.flux[d];
        for (amrex::MFIter it(flux); it.isValid(); ++it) {
            const auto box = strip(it.validbox(),d,end);
            if (!box.ok()) { continue; }
            const auto q = flux.const_array(it);
            const auto m = mesh.metrics(0).view(it);
            ops.eval(box,data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Result {
                const I p(i,j,k);
                const auto s = m.area(d,p);
                const double f = sign*q(p);
                const bool bad = kind == BoundaryKind::wall && std::abs(v.dotProduct(s)) >
                    128.*std::numeric_limits<double>::epsilon()*v.vectorLength()*s.vectorLength();
                return {Integral(amrex::max(0.,-f)),Integral(amrex::max(0.,f)),
                        Integral(kind == BoundaryKind::balance ? s.vectorLength() : 0.),bad ? 1. : 0.};
            });
        }
    }
    const auto r = data.value(ops);
    double sums[]{amrex::get<0>(r),amrex::get<1>(r),amrex::get<2>(r),amrex::get<3>(r)};
    pd::ReduceRealSum(sums,4);
    return {sums[0],sums[1],sums[2],sums[3]};
}

void correct(const Hierarchy& mesh, LevelFields& fields, int b, double correction)
{
    const int d = b/2, sign = b%2 ? 1 : -1;
    auto& flux = fields.flux[d];
    const int end = b%2 ? mesh.Geom(0).Domain().length(d) : 0;
    for (amrex::MFIter it(flux); it.isValid(); ++it) {
        const auto box = strip(it.validbox(),d,end);
        if (!box.ok()) { continue; }
        const auto q = flux.array(it);
        const auto m = mesh.metrics(0).view(it);
        amrex::ParallelFor(box,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            q(i,j,k) += sign*correction*m.area(d,I(i,j,k)).vectorLength();
        });
    }
}

} // namespace

const char* impose(const Hierarchy& mesh, LevelFields& fields, const Boundary& bc, FluxBudget& budget)
{
    budget = {};
    int outlet = -1;
    bool free = false;
    if (mesh.Geom(0).isAllPeriodic()) { return nullptr; }
    for (int b = 0; b < 6; ++b) {
        if (mesh.Geom(0).isPeriodic(b/2)) { continue; }
        const auto kind = bc[b].kind;
        if (kind == BoundaryKind::pressure || kind == BoundaryKind::extrapolate) {
            free = true; // Retain the independent flux for the future projection.
            continue;
        }
        if (kind == BoundaryKind::balance) {
            if (outlet >= 0 || mesh.Geom(0).Domain().length(b/2) < 2) {
                return "balance requires one outlet and an interior face";
            }
            outlet = b;
        }
        prescribe(mesh,fields,b,bc[b]);
    }
    auto totals = measure(mesh,fields,bc);
    // When the requested flow vanishes, the post-correction budget may
    // consist solely of cancellation noise. Keep the scale of the operands.
    const double scale = totals.incoming+totals.outgoing;
    if (!std::isfinite(scale)) { return "nonfinite uncorrected boundary flux"; }
    if (totals.invalid) { return "wall velocity must be tangential to every physical face"; }
    if (outlet >= 0) {
        if (free || !(totals.area > 0.) || !std::isfinite(totals.area)) {
            return "invalid balance outlet or incompatible free boundary";
        }
        budget.correction = (totals.incoming-totals.outgoing)/totals.area;
        correct(mesh,fields,outlet,budget.correction);
        totals = measure(mesh,fields,bc);
    }
    budget.inflow = totals.incoming;
    budget.outflow = totals.outgoing;
    if (!std::isfinite(budget.inflow+budget.outflow)) { return "nonfinite boundary flux"; }
    if (!free && std::abs(budget.inflow-budget.outflow) >
        1.e-12*std::max(budget.inflow+budget.outflow,scale)) {
        return "incompatible prescribed boundary flux";
    }
    return nullptr;
}

} // namespace avwis
