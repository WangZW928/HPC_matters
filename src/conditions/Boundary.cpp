#include "conditions/Profiles.H"
#include "conditions/Boundary.H"
#include "state/FlowState.H"

#include <AMReX_Reduce.H>
#include <algorithm>
#include <limits>

namespace avwis {
namespace {

using amrex::IntVect;
using amrex::RealVect;

amrex::Box strip(amrex::Box box, int dir, int index)
{
    if (index < box.smallEnd(dir) || index > box.bigEnd(dir)) {
        return {};
    }
    return box.setRange(dir, index);
}

// Each exterior face belongs to just one cell Box. Tangential indices
// are cell centered, including when a tangential direction is periodic.
void prescribe(const Hierarchy& mesh, LevelFields& fields, int level, int side,
               const BoundarySide& condition)
{
    const int dir = side / 2;
    const int outward_sign = side % 2 ? 1 : -1;
    const int boundary_index = side % 2 ? mesh.Geom(level).Domain().length(dir) : 0;
    const auto& u = condition.value.velocity;
    const RealVect velocity(u[0], u[1], u[2]);
    const auto kind = condition.kind;
    const bool parabolic = condition.parabolic;
    const IntVect step = IntVect::TheDimensionVector(dir) * outward_sign;
    auto& flux = fields.flux[dir];

    for (amrex::MFIter it(flux); it.isValid(); ++it) {
        const auto box = strip(it.validbox(), dir, boundary_index);
        if (!box.ok()) {
            continue;
        }
        const auto q = flux.array(it);
        const auto metrics = mesh.metrics(level).view(it);
        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const IntVect face(i, j, k);
            if (kind == BoundaryKind::balance) {
                q(face) = outward_sign * amrex::max(0.0, outward_sign * q(face - step));
            } else if (kind == BoundaryKind::inlet) {
                const double factor =
                    parabolic ? profiles::inlet(metrics.axis[1][j] + 0.5 * metrics.width(1, face))
                              : 1.0;
                q(face) = factor * velocity.dotProduct(metrics.area(dir, face));
            } else {
                q(face) = 0.0;
            }
        });
    }
}

// AMReX accumulates many CPU faces or many GPU blocks from consecutive
// Boxes into the same slot. Keep a compensated sum in either case.
struct Integral {
    double sum;
    double remainder = 0.0;

    AMREX_GPU_HOST_DEVICE constexpr Integral(double x = 0.0) noexcept : sum(x) {}
    AMREX_GPU_HOST_DEVICE constexpr operator double() const noexcept { return sum + remainder; }

    AMREX_GPU_HOST_DEVICE void operator+=(const Integral& x) noexcept
    {
        const double total = sum + x.sum;
        remainder +=
            std::abs(sum) >= std::abs(x.sum) ? (sum - total) + x.sum : (x.sum - total) + sum;
        remainder += x.remainder;
        sum = total;
    }
};

struct SumIntegral : amrex::ReduceOpSum {
#ifdef AMREX_USE_GPU
    AMREX_GPU_DEVICE void parallel_update(Integral& dst, const Integral& src) const noexcept
    {
        const double block = amrex::Gpu::blockReduceSum<AMREX_GPU_MAX_THREADS>(double(src));
        if (threadIdx.x == 0) {
            dst += Integral(block);
        }
    }
#endif
};

struct Totals {
    double incoming;
    double outgoing;
    double active_area;
    double invalid;
    double total_area;
    double fixed_outflow;
};

Totals measure(const Hierarchy& mesh, const LevelFields* fields, const Boundary& bc)
{
    const bool fields_present = fields != nullptr;
    amrex::ReduceOps<SumIntegral, SumIntegral, SumIntegral, amrex::ReduceOpSum, SumIntegral,
                     SumIntegral>
        ops;
    amrex::ReduceData<Integral, Integral, Integral, double, Integral, Integral> data(ops);
    using Result = decltype(data)::Type;
    for (int side = 0; side < 6; ++side) {
        const int dir = side / 2;
        const int outward_sign = side % 2 ? 1 : -1;
        if (mesh.Geom(0).isPeriodic(dir)) {
            continue;
        }
        const int boundary_index = side % 2 ? mesh.Geom(0).Domain().length(dir) : 0;
        const auto kind = bc[side].kind;
        const auto& u = bc[side].value.velocity;

        // Test direction, without squaring a possibly very large wall speed.
        const double speed_scale = std::max({std::abs(u[0]), std::abs(u[1]), std::abs(u[2])});
        const RealVect scaled_velocity =
            speed_scale > 0.0 ? RealVect(u[0] / speed_scale, u[1] / speed_scale, u[2] / speed_scale)
                              : RealVect(0.0);
        if (kind == BoundaryKind::slip || (kind == BoundaryKind::wall && speed_scale == 0.0)) {
            continue;
        }
        for (amrex::MFIter it(mesh.boxArray(0), mesh.DistributionMap(0)); it.isValid(); ++it) {
            const auto box =
                strip(amrex::surroundingNodes(it.validbox(), dir), dir, boundary_index);
            if (!box.ok()) {
                continue;
            }
            const auto q = fields ? fields->flux[dir].const_array(it) : MetricView::Field{};
            const auto metrics = mesh.metrics(0).view(it);
            ops.eval(box, data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
                const IntVect face(i, j, k);
                const auto area_vector = metrics.area(dir, face);
                const double outward_flux = fields_present ? outward_sign * q(face) : 0.0;
                const double area = MetricView::norm(area_vector);
                const bool penetrating_wall =
                    kind == BoundaryKind::wall
                    && std::abs(scaled_velocity.dotProduct(area_vector / area))
                           > 128.0 * std::numeric_limits<double>::epsilon()
                                 * scaled_velocity.vectorLength();
                return {
                    Integral(amrex::max(0.0, -outward_flux)),
                    Integral(amrex::max(0.0, outward_flux)),
                    Integral(kind == BoundaryKind::balance ? (outward_flux > 0.0 ? area : 0.0)
                                                           : 0.0),
                    penetrating_wall || !amrex::Math::isfinite(outward_flux) ? 1.0 : 0.0,
                    Integral(kind == BoundaryKind::balance ? area : 0.0),
                    Integral(kind == BoundaryKind::balance ? 0.0 : amrex::max(0.0, outward_flux))};
            });
        }
    }

    const auto result = data.value(ops);
    double sums[]{amrex::get<0>(result), amrex::get<1>(result), amrex::get<2>(result),
                  amrex::get<3>(result), amrex::get<4>(result), amrex::get<5>(result)};
    amrex::ParallelDescriptor::ReduceRealSum(sums, 6);
    return {sums[0], sums[1], sums[2], sums[3], sums[4], sums[5]};
}

void correct(const Hierarchy& mesh, LevelFields& fields, int side, double correction)
{
    const int dir = side / 2;
    const int outward_sign = side % 2 ? 1 : -1;
    auto& flux = fields.flux[dir];
    const int boundary_index = side % 2 ? mesh.Geom(0).Domain().length(dir) : 0;

    for (amrex::MFIter it(flux); it.isValid(); ++it) {
        const auto box = strip(it.validbox(), dir, boundary_index);
        if (!box.ok()) {
            continue;
        }
        const auto q = flux.array(it);
        const auto metrics = mesh.metrics(0).view(it);
        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const double trial =
                outward_sign * q(i, j, k)
                + correction * MetricView::norm(metrics.area(dir, IntVect(i, j, k)));
            q(i, j, k) = outward_sign * (trial < 0.0 ? 0.0 : trial);
        });
    }
}

} // namespace

bool valid_walls(const Hierarchy& mesh, const Boundary& bc)
{
    return !measure(mesh, nullptr, bc).invalid;
}

void impose_fine_walls(const Hierarchy& mesh, LevelFields& fields, const Boundary& bc)
{
    for (int side = 0; side < 6; ++side) {
        const auto kind = bc[side].kind;
        if (kind == BoundaryKind::wall || kind == BoundaryKind::slip) {
            prescribe(mesh, fields, 1, side, bc[side]);
        }
    }
}

const char* impose(const Hierarchy& mesh, LevelFields& fields, const Boundary& bc,
                   FluxBudget& budget)
{
    budget = {};
    int outlet = -1;
    bool has_free_boundary = false;
    bool need_budget = false;
    if (mesh.Geom(0).isAllPeriodic()) {
        return nullptr;
    }
    for (int side = 0; side < 6; ++side) {
        if (mesh.Geom(0).isPeriodic(side / 2)) {
            continue;
        }
        const auto kind = bc[side].kind;
        need_budget |= kind != BoundaryKind::slip
                       && (kind != BoundaryKind::wall || bc[side].value.velocity != Point{});
        if (kind == BoundaryKind::pressure || kind == BoundaryKind::extrapolate) {
            has_free_boundary = true; // Retain the independent flux for the future projection.
            continue;
        }
        if (kind == BoundaryKind::balance) {
            if (outlet >= 0 || mesh.Geom(0).Domain().length(side / 2) < 2) {
                return "balance requires one outlet and an interior face";
            }
            outlet = side;
        }
        prescribe(mesh, fields, 0, side, bc[side]);
    }

    if (!need_budget) {
        return nullptr;
    }

    auto totals = measure(mesh, &fields, bc);
    // When the requested flow vanishes, the post-correction budget may
    // consist solely of cancellation noise. Keep the scale of the operands.
    const double scale = totals.incoming + totals.outgoing;
    if (!std::isfinite(scale)) {
        return "nonfinite uncorrected boundary flux";
    }
    if (totals.invalid) {
        return "wall velocity must be tangential to every physical face";
    }
    if (outlet >= 0) {
        if (has_free_boundary || !(totals.total_area > 0.0) || !std::isfinite(totals.total_area)) {
            return "invalid balance outlet or incompatible free boundary";
        }

        // The target depends only on prescribed faces. A large prediction
        // at the outlet must not increase the tolerance on this decision.
        if (totals.fixed_outflow - totals.incoming
            > 1.0e-12 * (totals.fixed_outflow + totals.incoming)) {
            return "negative balance target";
        }

        // Solve sum max(0, q_extrapolated + A*c) = target. After clipping,
        // only faces still flowing out may absorb a further reduction.
        double area = totals.total_area;
        while (true) {
            const double delta = (totals.incoming - totals.outgoing) / area;
            if (!std::isfinite(delta) || !std::isfinite(budget.correction + delta)) {
                return "nonfinite balance correction";
            }
            budget.correction += delta;
            correct(mesh, fields, outlet, delta);
            totals = measure(mesh, &fields, bc);
            if (totals.invalid) {
                return "invalid corrected outlet";
            }
            if (totals.outgoing - totals.incoming <= 1.0e-12 * scale
                || !(totals.active_area > 0.0 && totals.active_area < area)) {
                break;
            }
            area = totals.active_area;
        }
    }

    budget.inflow = totals.incoming;
    budget.outflow = totals.outgoing;
    if (!std::isfinite(budget.inflow + budget.outflow)) {
        return "nonfinite boundary flux";
    }
    if (!has_free_boundary
        && std::abs(budget.inflow - budget.outflow)
               > 1.0e-12 * std::max(budget.inflow + budget.outflow, scale)) {
        return "incompatible prescribed boundary flux";
    }
    return nullptr;
}

} // namespace avwis
