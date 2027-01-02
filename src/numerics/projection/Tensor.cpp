#include "numerics/projection/Projection.H"
#include "numerics/operators/Momentum.H"
#include "execution/Collective.H"
#include <AMReX_Reduce.H>

namespace avwis {
namespace {
using amrex::IntVect;
using Affine = amrex::GpuArray<double, 4>;
using Rows = std::array<amrex::MultiFab, 3>;
using Field = MetricView::Field;

#ifdef AMREX_USE_CUDA
// Once a whole coarse grid fits in one block there are no off-rank
// neighbors. Damped Jacobi also works across odd-length periodic seams.
// The diagonal operator here has periodic and zero-flux boundaries only.
void smooth_block(const amrex::MLABecLaplacian& op, int level, amrex::MultiFab& update,
                  const amrex::MultiFab& rhs, int sweeps)
{
    if (update.local_size() == 0) {
        return;
    }
    const auto& geom = op.Geom(0, level);
    const auto n = geom.Domain().length();
    const auto h = geom.InvCellSizeArray();
    const auto periodic = geom.isPeriodicArray();
    const auto b = op.getBCoeffs(0, level);
    const amrex::GpuArray<Field, 3> beta{
        b[0]->const_array(0), b[1]->const_array(0), b[2]->const_array(0)};
    const auto u = update.array(0);
    const auto f = rhs.const_array(0);
    const int cells = static_cast<int>(geom.Domain().numPts());
    amrex::launch(1, cells, amrex::Gpu::gpuStream(), [=] AMREX_GPU_DEVICE() noexcept {
        __shared__ double values[2][512];
        const int id = threadIdx.x;
        const IntVect c(id % n[0], id / n[0] % n[1], id / (n[0] * n[1]));
        int neighbor[6];
        double weight[6];
        double diagonal = 0.;
        int stride = 1;
        for (int d = 0; d < 3; ++d) {
            for (int side = 0; side < 2; ++side) {
                const int m = 2 * d + side;
                const int offset = 2 * side - 1;
                const bool end = c[d] == (side ? n[d] - 1 : 0);
                const auto face = c + side * IntVect::TheDimensionVector(d);
                neighbor[m] = id + offset * stride * (end ? 1 - n[d] : 1);
                weight[m] = end && !periodic[d] ? 0. : h[d] * h[d] * beta[d](face);
                diagonal += weight[m];
            }
            stride *= n[d];
        }
        values[0][id] = u(c);
        for (int s = 0; s < sweeps; ++s) {
            __syncthreads();
            const auto* old = values[s % 2];
            double sum = f(c);
            for (int m = 0; m < 6; ++m) {
                sum += weight[m] * old[neighbor[m]];
            }
            values[1 - s % 2][id] = (old[id] + 2. * (sum / diagonal)) / 3.;
        }
        u(c) = values[sweeps % 2][id];
    });
}
#endif

Affine affine_weights(const Hierarchy& mesh)
{
    const double slope = mesh.metrics(0).affine_shear();
    const auto width = [&](int d) {
        const auto& axis = mesh.metrics(0).axis(d);
        const int n = mesh.Geom(0).Domain().length(d);
        const double h = (axis.back() - axis.front()) / n;
        // A large translation can quantize equal logical intervals into
        // unequal stored widths. The constant tensor must match those used by MetricView.
        constexpr double spacing_rtol = 1.e-12;
        for (int i = 0; i < n; ++i) {
            if (!(std::abs((axis[i + 1] - axis[i]) - h) <= spacing_rtol * h)) {
                throw CollectiveError("affine projection requires uniform stored spacing");
            }
        }
        return h;
    };
    // x = X + slope * Y, y = Y. The off-diagonal metric is -slope.
    const double hx = width(0);
    const double hy = width(1);
    const double hz = width(2);
    return {(1 + slope * slope) * hy * hz / hx, hx * hz / hy, hx * hy / hz, -0.25 * slope * hz};
}

// Derivative in logical cell units. A wall prescribes the normal *flux*,
// not the logical pressure difference. Stay inside on transverse stencils.
AMREX_GPU_DEVICE bool at_wall(IntVect c, int t, int end) noexcept
{
    return end && (c[t] == 0 || c[t] == end - 1);
}

// Extra row components follow the nonperiodic transverse axes in index order.
AMREX_GPU_DEVICE int wall_slot(int d, int t, IntVect walls) noexcept
{
    const int other = 3 - d - t;
    return 3 + int(other < t && walls[other] != 0);
}

AMREX_GPU_DEVICE double derivative(Field p, IntVect c, int t, int end, double weight) noexcept
{
    const auto e = IntVect::TheDimensionVector(t);
    if (at_wall(c, t, end)) {
        const int sign = c[t] == 0 ? 1 : -1;
        const auto next = c + sign * e;
        const double first = p(next) - p(c);
        const double second = p(next + sign * e) - p(next);
        return sign * (first - weight * second);
    }
    return 0.5 * (p(c + e) - p(c - e));
}

struct Stencil {
    Affine affine;
    amrex::GpuArray<Field, 3> row{};
    IntVect walls;
    Field low{};
    double reference = 0.;

    AMREX_GPU_DEVICE double gradient(Field p, int d, IntVect face) const noexcept
    {
        const double high = component(p, d, face, reference);
        return low ? high + component(low, d, face, 0.) : high;
    }

    AMREX_GPU_DEVICE double component(Field p, int d, IntVect face, double trace) const noexcept
    {
        if (walls[d] && (face[d] == 0 || face[d] == walls[d])) {
            if (face[d] && row[d](face, d) != 0.) {
                return row[d](face, d) * (trace - p(face - IntVect::TheDimensionVector(d)));
            }
            return 0.0;
        }
        const auto lo = face - IntVect::TheDimensionVector(d);
        if (!row[d]) {
            double flux = affine[d] * (p(face) - p(lo));
            if (d < 2) {
                const auto t = IntVect::TheDimensionVector(1 - d);
                flux += affine[3] * ((p(face + t) - p(face - t)) + (p(lo + t) - p(lo - t)));
            }
            return flux;
        }
        double flux = row[d](face, d) * (p(face) - p(lo));
        for (int t = 0; t < 3; ++t) {
            if (d != t && row[d](face, t) != 0.) {
                const double weight =
                    at_wall(face, t, walls[t]) ? row[d](face, wall_slot(d, t, walls)) : 0.;
                flux += row[d](face, t) * 0.5
                        * (derivative(p, face, t, walls[t], weight)
                           + derivative(p, lo, t, walls[t], weight));
            }
        }
        return flux;
    }
};

Stencil stencil(const amrex::MFIter& it, const amrex::MultiFab& pressure, Affine affine,
                const Rows& rows, IntVect walls)
{
    Stencil result{affine, {}, walls};
    if (pressure.nComp() == 2) {
        result.low = pressure.const_array(it, 1);
    }
    if (rows[0].isDefined()) {
        for (int d = 0; d < 3; ++d) {
            result.row[d] = rows[d].const_array(it);
        }
    }
    return result;
}

std::array<double, 2> residual_norm(amrex::MultiFab& residual, const amrex::MultiFab& pressure,
                                    const amrex::MultiFab& rhs, Affine affine, const Rows& rows,
                                    IntVect walls, const Metrics& metrics)
{
    amrex::ReduceOps<amrex::ReduceOpMax, amrex::ReduceOpMax> ops;
    amrex::ReduceData<double, double> data(ops);
    using Result = decltype(data)::Type;
    for (amrex::MFIter it(residual); it.isValid(); ++it) {
        const auto g = stencil(it, pressure, affine, rows, walls);
        const auto r = residual.array(it);
        const auto b = rhs.const_array(it);
        const auto p = pressure.const_array(it);
        const auto cells = metrics.has_inlet() ? metrics.view(it).cells : Field{};
        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const IntVect cell(i, j, k);
            double value = b(cell);
            for (int d = 0; d < 3; ++d) {
                const auto hi = cell + IntVect::TheDimensionVector(d);
                value += g.gradient(p, d, hi) - g.gradient(p, d, cell);
            }
            r(cell) = value;
            return {finite_magnitude(value), cells ? finite_magnitude(value / cells(cell, 3)) : 0.};
        });
    }
    const auto local = data.value(ops);
    std::array<double, 2> norm{amrex::get<0>(local), amrex::get<1>(local)};
    amrex::ParallelDescriptor::ReduceRealMax(norm.data(), metrics.has_inlet() ? 2 : 1);
    return norm;
}

using Vec = amrex::RealVect;

// Store directed distances between opposite face centers. Unlike absolute
// coordinates, these vectors are periodic even across a translated seam.
void build_edges(const Hierarchy& mesh, amrex::MultiFab& edges,
                 const amrex::MultiFab* acceleration = nullptr)
{
    const auto periodic = mesh.Geom(0).isPeriodicArray();
    const auto extent = mesh.Geom(0).Domain().length();
    if (!edges.isDefined()) {
        edges.define(mesh.boxArray(0), mesh.DistributionMap(0), acceleration ? 3 : 9, 1);
    }
    for (amrex::MFIter it(edges); it.isValid(); ++it) {
        const auto m = mesh.metrics(0).view(it);
        const auto out = edges.array(it);
        const auto a_cell = acceleration ? acceleration->const_array(it) : Field{};
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const IntVect c(i, j, k);
            for (int d = 0; d < 3; ++d) {
                const auto a = IntVect::TheDimensionVector((d + 1) % 3);
                const auto b = IntVect::TheDimensionVector((d + 2) % 3);
                const auto e = IntVect::TheDimensionVector(d);
                const auto dx = 0.25
                                * ((m.node(c + e) - m.node(c)) + (m.node(c + e + a) - m.node(c + a))
                                   + (m.node(c + e + b) - m.node(c + b))
                                   + (m.node(c + e + a + b) - m.node(c + a + b)));
                if (a_cell) {
                    auto value = MetricView::vector(a_cell, c);
                    if (!periodic[d] && at_wall(c, d, extent[d])) {
                        // Fit the endpoint to the one-sided transverse derivative.
                        // For equal spacing it uses (b0 + 2 b1/3 - b2/3)/2.
                        // With b1,b2 corrected by -D2/12, b0 needs +13 D2/36
                        // to reproduce a quadratic acceleration on a straight line.
                        const auto next = c[d] == 0 ? e : -e;
                        const auto a1 = MetricView::vector(a_cell, c + next);
                        const auto a2 = MetricView::vector(a_cell, c + 2 * next);
                        value += (13. / 36.) * ((a2 - a1) - (a1 - value));
                    } else {
                        // On a uniform line the trapezoidal integral exceeds the
                        // exact one by h^3 a''/12. Use equal and opposite volume
                        // transfers at each interface, including width jumps.
                        const double v = m.volume(c);
                        const double l = m.volume(c - e);
                        const double r = m.volume(c + e);
                        const auto left = MetricView::vector(a_cell, c - e) - value;
                        const auto right = MetricView::vector(a_cell, c + e) - value;
                        value -= ((l / (v + l)) * left + (r / (v + r)) * right) / 6.;
                    }
                    out(c, d) = dx.dotProduct(value);
                } else {
                    for (int t = 0; t < 3; ++t) {
                        out(c, 3 * d + t) = dx[t];
                    }
                }
            }
        });
    }
    edges.FillBoundary(mesh.Geom(0).periodicity());
}

// A center-to-center line integral uses half of each cell's work. Average
// the same two adjacent differences as the transverse pressure stencil.
AMREX_GPU_DEVICE double transverse_work(Field work, IntVect c, int t, int end, double w) noexcept
{
    const auto e = IntVect::TheDimensionVector(t);
    if (at_wall(c, t, end)) {
        const auto next = c[t] == 0 ? e : -e;
        const double first = work(c, t) + work(c + next, t);
        const double second = work(c + next, t) + work(c + 2 * next, t);
        return 0.5 * (first - w * second);
    }
    return 0.25 * (work(c - e, t) + 2.0 * work(c, t) + work(c + e, t));
}

void predict_nodes(const Rows& rows, IntVect walls, const amrex::MultiFab& work,
                   const LevelFields* current, LevelFields& trial, double dt, double weight)
{
    for (int d = 0; d < 3; ++d) {
        const auto e = IntVect::TheDimensionVector(d);
        for (amrex::MFIter it(rows[d]); it.isValid(); ++it) {
            const auto a = work.const_array(it);
            const auto w = rows[d].const_array(it);
            const auto old = current ? current->flux[d].const_array(it) : Field{};
            const auto q = trial.flux[d].array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect f(i, j, k);
                const double base = old ? old(f) : 0.;
                if (walls[d] && (f[d] == 0 || f[d] == walls[d])) {
                    q(f) = base;
                    return;
                }
                const auto lo = f - e;
                double rate = w(f, d) * (0.5 * (a(lo, d) + a(f, d)));
                for (int t = 0; t < 3; ++t) {
                    if (t != d && w(f, t) != 0.) {
                        const double factor =
                            at_wall(f, t, walls[t]) ? w(f, wall_slot(d, t, walls)) : 0.;
                        rate += w(f, t) * 0.5
                                * (transverse_work(a, lo, t, walls[t], factor)
                                   + transverse_work(a, f, t, walls[t], factor));
                    }
                }
                q(f) =
                    weight == 1. ? base + dt * rate : base + weight * ((q(f) - base) + dt * rate);
            });
        }
    }
}

AMREX_GPU_DEVICE Vec edge(Field edges, IntVect c, int d) noexcept
{
    return {edges(c, 3 * d), edges(c, 3 * d + 1), edges(c, 3 * d + 2)};
}

// Apply the pressure difference to the position vector. A cell center
// lies halfway between its two face centers, so a center-to-center
// displacement uses half of each incident edge.
AMREX_GPU_DEVICE Vec tangent(Field edges, IntVect l, IntVect f, int t, int end,
                             double& weight) noexcept
{
    const auto e = IntVect::TheDimensionVector(t);
    const auto average = [=] AMREX_GPU_DEVICE(IntVect offset) noexcept {
        return 0.5 * (edge(edges, l + offset, t) + edge(edges, f + offset, t));
    };
    if (at_wall(f, t, end)) {
        const auto next = (f[t] == 0 ? 1 : -1) * e;
        const auto center = average(IntVect(0));
        const auto middle = average(next);
        const auto first = 0.5 * (center + middle);
        const auto second = 0.5 * (middle + average(2 * next));
        // The one-sided quadratic derivative has coefficients proportional
        // to 1 and -a²/(b(2a+b)). Its scale cancels against the metric.
        const double ratio = MetricView::norm(first) / MetricView::norm(second);
        weight = ratio * (ratio / (1.0 + 2.0 * ratio));
        return first - weight * second;
    }
    const auto centered = [=] AMREX_GPU_DEVICE(IntVect c) noexcept {
        return 0.25 * (edge(edges, c - e, t) + 2.0 * edge(edges, c, t) + edge(edges, c + e, t));
    };
    return 0.5 * (centered(l) + centered(f));
}

using Peaks = amrex::GpuTuple<double, double, double>;

AMREX_GPU_DEVICE Peaks coupling(int d, double value, bool valid) noexcept
{
    const double weight = valid ? value : std::numeric_limits<double>::infinity();
    return {d == 0 ? weight : 0., d == 1 ? weight : 0., d == 2 ? weight : 0.};
}

void prepare(const Hierarchy& mesh, Rows& beta, Affine& affine, Rows& rows, IntVect& walls,
             std::array<double, 3>& peak, bool outlet)
{
    const auto& metrics = mesh.metrics(0);
    const auto& geom = mesh.Geom(0);
    if (!metrics.valid_wall_stencil()) {
        throw CollectiveError("mapped projection requires two ordered wall samples per Box");
    }
    amrex::MultiFab edges;
    if (!metrics.has_nodes()) {
        affine = affine_weights(mesh);
    } else {
        build_edges(mesh, edges);
        for (int d = 0; d < 3; ++d) {
            walls[d] = geom.isPeriodic(d) ? 0 : geom.Domain().length(d);
        }
    }
    amrex::ReduceOps<amrex::ReduceOpMax, amrex::ReduceOpMax, amrex::ReduceOpMax> ops;
    amrex::ReduceData<double, double, double> data(ops);
    for (int d = 0; d < 3; ++d) {
        const auto e = IntVect::TheDimensionVector(d);
        const auto layout = amrex::convert(mesh.boxArray(0), e);
        beta[d].define(layout, mesh.DistributionMap(0), 1, 0);
        const double dx = geom.CellSize(d);
        if (!metrics.has_nodes()) {
            beta[d].setVal(dx * dx * affine[d]);
            continue;
        }
        const int end = walls[d];
        const int extra = int(walls[(d + 1) % 3] != 0) + int(walls[(d + 2) % 3] != 0);
        rows[d].define(layout, mesh.DistributionMap(0), 3 + extra, 0);
        for (amrex::MFIter it(beta[d]); it.isValid(); ++it) {
            const auto m = metrics.view(it);
            const auto w = rows[d].array(it);
            const auto lengths = edges.const_array(it);
            const auto diagonal = beta[d].array(it);
            ops.eval(
                it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Peaks {
                    const IntVect f(i, j, k);
                    const auto area = m.area(d, f);
                    if (end && (f[d] == 0 || f[d] == end)) {
                        for (int t = 0; t < 3; ++t) {
                            w(f, t) = 0.0;
                        }
                        double normal = area.dotProduct(area) / m.volume(f[d] ? f - e : f);
                        if (outlet && d == 2 && f[d] == end) {
                            // A constant trace has zero tangential derivative.
                            // The preconditioner itself doubles the half-cell weight.
                            w(f, d) = MetricView::norm(area) / m.wall_distances(f, d, -1)[0];
                            normal = 0.5 * w(f, d);
                        }
                        diagonal(f) = dx * dx * normal;
                        return coupling(
                            d, normal, diagonal(f) > 0 && amrex::Math::isfinite(diagonal(f)));
                    }
                    const auto l = f - e;
                    Vec basis[3];
                    for (int t = 0; t < 3; ++t) {
                        if (t == d) {
                            basis[t] = 0.5 * (edge(lengths, l, t) + edge(lengths, f, t));
                        } else {
                            double weight = 0.;
                            basis[t] = tangent(lengths, l, f, t, walls[t], weight);
                            if (at_wall(f, t, walls[t])) {
                                w(f, wall_slot(d, t, walls)) = weight;
                            }
                        }
                    }
                    const double det = basis[0].dotProduct(basis[1].crossProduct(basis[2]));
                    if (!(det > 0 && amrex::Math::isfinite(det))) {
                        return coupling(d, 0.0, false);
                    }
                    for (int t = 0; t < 3; ++t) {
                        const auto cofactor = basis[(t + 1) % 3].crossProduct(basis[(t + 2) % 3]);
                        w(f, t) = area.dotProduct(cofactor) / det;
                    }
                    diagonal(f) = dx * dx * w(f, d);
                    return coupling(d, w(f, d),
                                    diagonal(f) > 0 && amrex::Math::isfinite(diagonal(f))
                                        && amrex::Math::isfinite(w(f, 0))
                                        && amrex::Math::isfinite(w(f, 1))
                                        && amrex::Math::isfinite(w(f, 2)));
                });
        }
    }
    if (!metrics.has_nodes()) {
        return;
    }
    const auto local = data.value(ops);
    peak = {amrex::get<0>(local), amrex::get<1>(local), amrex::get<2>(local)};
    amrex::ParallelDescriptor::ReduceRealMax(peak.data(), 3);
    for (double v : peak) {
        if (!(v > 0. && std::isfinite(v))) {
            throw CollectiveError("invalid mapped pressure metric");
        }
    }
}

// Keep the roundoff from the pressure update. On thin cells even an
// ulp in the long-wave pressure can exceed the requested flux residual.
void accumulate(amrex::MultiFab& pressure, const amrex::MultiFab& correction)
{
    if (pressure.nComp() == 1) {
        amrex::MultiFab::Add(pressure, correction, 0, 0, 1, 0);
        return;
    }
    for (amrex::MFIter it(pressure); it.isValid(); ++it) {
        const auto p = pressure.array(it);
        const auto dp = correction.const_array(it);
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            CompensatedSum sum(p(i, j, k, 0));
            sum += CompensatedSum(dp(i, j, k));
            CompensatedSum normalized(sum.sum);
            normalized += CompensatedSum(sum.correction + p(i, j, k, 1));
            p(i, j, k, 0) = normalized.sum;
            p(i, j, k, 1) = normalized.correction;
        });
    }
}

void correct_tensor(Rows& fluxes, const amrex::MultiFab& phi, double dt, Affine affine,
                    const Rows& rows, IntVect walls, double reference)
{
    for (int d = 0; d < 3; ++d) {
        for (amrex::MFIter it(fluxes[d]); it.isValid(); ++it) {
            auto g = stencil(it, phi, affine, rows, walls);
            g.reference = reference;
            const auto p = phi.const_array(it);
            const auto q = fluxes[d].array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect face(i, j, k);
                q(face) -= dt * g.gradient(p, d, face);
            });
        }
    }
}
} // namespace

void Projection::predict_centers(const amrex::MultiFab& acceleration, const LevelFields* current,
                                 LevelFields& trial, double dt, double weight)
{
    if (!mesh_.metrics(0).has_nodes()) {
        predict(mesh_, acceleration, current, trial, dt, weight);
        return;
    }
    if (acceleration.nGrowVect().min() < 1) {
        throw CollectiveError("mapped prediction requires one acceleration halo");
    }
    build_edges(mesh_, impulse_, &acceleration);
    predict_nodes(tensor_->rows, tensor_->walls, impulse_, current, trial, dt, weight);
}

Projection::Tensor::Tensor(const Hierarchy& mesh, Rows& beta, std::array<double, 3>& peak,
                           bool outlet)
    : residual(mesh.boxArray(0), mesh.DistributionMap(0), 1, 0),
      closed(!mesh.metrics(0).has_inlet())
{
    prepare(mesh, beta, affine, rows, walls, peak, outlet);
}

void Projection::Tensor::prepare_cycle(const amrex::MLABecLaplacian& op, bool compensated)
{
    work.define(residual.boxArray(), residual.DistributionMap(), compensated ? 2 : 1, 1);
    const int bottom = op.NMGLevels(0) - 1;
    // Only use a fixed bottom relaxation on a genuinely small domain.
    if (bottom == 0 || op.Geom(0, bottom).Domain().longside() > 4) {
        return;
    }
    transfers.resize(bottom);
    for (int level = 0; level < bottom; ++level) {
        auto& t = transfers[level];
        const auto& fine = *op.getACoeffs(0, level);
        const auto& coarse = *op.getACoeffs(0, level + 1);
        t.defect.define(fine.boxArray(), fine.DistributionMap(), 1, 0);
        t.coarse_rhs.define(coarse.boxArray(), coarse.DistributionMap(), 1, 0);
        t.coarse_update.define(coarse.boxArray(), coarse.DistributionMap(), 1, 1);
        if (!op.isMFIterSafe(0, level, level + 1)) {
            const auto ratio =
                op.Geom(0, level).Domain().length() / op.Geom(0, level + 1).Domain().length();
            t.local_coarse.define(
                amrex::coarsen(fine.boxArray(), ratio), fine.DistributionMap(), 1, 0);
        }
    }
}

#ifndef AMREX_USE_GPU
void Projection::Tensor::Band::prepare(const amrex::Geometry& geom, const Rows& rows, bool outlet)
{
    // x is periodic. Cutting between z planes gives a half bandwidth
    // of nx*ny, including the wrap in x. Bound setup work and storage.
    const auto domain = geom.Domain();
    const auto n = domain.length();
    const auto plane = amrex::Long(n[0]) * n[1];
    if (!geom.isPeriodic(0) || geom.isPeriodic(1) || geom.isPeriodic(2) || plane > 128
        || domain.numPts() > (1 << 20) / (plane + 1)) {
        return;
    }
    const int size = static_cast<int>(domain.numPts());
    width = static_cast<int>(plane) + 1;
    lower.assign(size * width, 0.);
    // With a balanced outlet remove the first row and column to fix the gauge.
    first = outlet ? 0 : 1;
    const auto entry = [&](int i, int j) -> double& {
        return lower[i * width + i - j];
    };
    for (int d = 0; d < 3; ++d) {
        const auto w = rows[d].const_array(0);
        const auto e = IntVect::TheDimensionVector(d);
        for (int i = 0; i < size; ++i) {
            const auto cell = domain.atOffset(i);
            auto face = cell + e;
            const double a = w(face, d);
            if (face[d] == n[d]) {
                if (d != 0) {
                    entry(i, i) += a;
                    continue;
                }
                face[d] = 0;
            }
            const int j = static_cast<int>(domain.index(face));
            entry(i, i) += a;
            entry(j, j) += a;
            entry(std::max(i, j), std::min(i, j)) -= a;
        }
    }
    for (int i = first; i < size; ++i) {
        const int start = std::max(first, i - width + 1);
        for (int j = start; j <= i; ++j) {
            double v = entry(i, j);
            for (int k = start; k < j; ++k) {
                v -= entry(i, k) * entry(j, k);
            }
            if (i == j && !(v > 0. && std::isfinite(v))) {
                lower.clear();
                return;
            }
            entry(i, j) = i == j ? std::sqrt(v) : v / entry(j, j);
        }
    }
    values.resize(size);
}

void Projection::Tensor::Band::solve(amrex::MultiFab& update, const amrex::MultiFab& rhs)
{
    const auto box = rhs.boxArray()[0];
    const auto f = rhs.const_array(0);
    const auto u = update.array(0);
    const int size = static_cast<int>(box.numPts());
    // Project the preconditioner RHS off the null space. Otherwise the
    // pinned cell absorbs the entire rounding error in the global sum.
    CompensatedSum total(0.);
    if (first) {
        for (int i = 0; i < size; ++i) {
            total += f(box.atOffset(i));
        }
    }
    const double mean = (total.sum + total.correction) / size;
    for (int i = first; i < size; ++i) {
        const auto* row = lower.data() + i * width;
        double v = f(box.atOffset(i)) - mean;
        for (int j = std::max(first, i - width + 1); j < i; ++j) {
            v -= row[i - j] * values[j];
        }
        values[i] = v / row[0];
    }
    for (int i = size - 1; i >= first; --i) {
        const auto* row = lower.data() + i * width;
        values[i] /= row[0];
        for (int j = std::max(first, i - width + 1); j < i; ++j) {
            values[j] -= row[i - j] * values[i];
        }
    }
    for (int i = 0; i < size; ++i) {
        u(box.atOffset(i)) = values[i];
    }
}
#endif

// A single diagonal V-cycle preconditions the *full* residual. No inner
// norms or Krylov reductions. The constant mode is never inverted: smooth
// from zero, test the original equation and fix the gauge after convergence.
void Projection::Tensor::cycle(amrex::MLABecLaplacian& op, int level, amrex::MultiFab& update,
                               const amrex::MultiFab& rhs)
{
    update.setVal(0.0);
    const auto smooth = [&](bool first, int count) {
#ifdef AMREX_USE_CUDA
        const auto& domain = op.Geom(0, level).Domain();
        if (work.nComp() == 1 && op.isSingular(0) && update.boxArray().size() == 1
            && domain.numPts() <= 512 && domain.shortside() > 1) {
            smooth_block(op, level, update, rhs, 3 * count);
            return;
        }
#endif
        op.smooth(0, level, update, rhs, first, count);
    };
    if (level == transfers.size()) {
        // AMReX's default bottom smoother on a small coarse domain.
        smooth(true, 8);
        return;
    }

    auto& t = transfers[level];
    int sweeps = level == 0 && work.nComp() == 1 ? 1 : 2;
#ifdef AMREX_USE_GPU
    // A single coarse Box up to the default GPU agglomeration size is
    // launch-bound. Retain two sweeps on the newly consolidated level.
    if (closed && work.nComp() == 1 && op.isSingular(0) && update.boxArray().size() == 1
        && op.Geom(0, level).Domain().longside()
               <= amrex::LPInfo::getDefaultAgglomerationGridSize()) {
        sweeps = 1;
    }
#endif
    smooth(true, sweeps);
    op.correctionResidual(0, level, t.defect, update, rhs, amrex::MLLinOp::BCMode::Homogeneous);
    // Coarsen on the fine owners. Reuse the same staging field on the
    // return trip so average_down needs no temporary after agglomeration.
    if (t.local_coarse.isDefined()) {
        op.restriction(0, level + 1, t.local_coarse, t.defect);
        t.coarse_rhs.ParallelCopy(t.local_coarse);
    } else {
        op.restriction(0, level + 1, t.coarse_rhs, t.defect);
    }
    cycle(op, level + 1, t.coarse_update, t.coarse_rhs);

    // Agglomeration can change both the Box layout and the owning ranks.
    if (t.local_coarse.isDefined()) {
        t.local_coarse.ParallelCopy(t.coarse_update);
        op.interpolation(0, level, update, t.local_coarse);
    } else {
        op.interpolation(0, level, update, t.coarse_update);
    }
    smooth(false, sweeps);
}

SolveInfo Projection::Tensor::solve_tensor(Projection& projection, amrex::MultiFab& output,
                                           const amrex::MultiFab& rhs, double norm,
                                           const RunOptions& options,
                                           const amrex::Periodicity& periodicity, bool trial_guess)
{
    // Defect correction. MLMG inverts only the diagonal metric. Charge all
    // inner cycles to the same budget and check b + DGp against the original b.
    // The caller supplies a single-component field. With compensation
    // it holds the correction while both pressure parts travel in one halo.
    const bool compensated = work.nComp() == 2;
    auto& pressure = compensated ? work : output;
    auto& correction = compensated ? output : work;
    auto& solver = *projection.solver_;
    const bool packed = projection.line_rhs_.isDefined();
    auto& defect = packed ? projection.line_rhs_ : residual;
    auto& update = packed ? projection.line_pressure_ : correction;
    if (compensated) {
        pressure.setVal(0.);
    }
    double remaining = norm;
    SolveInfo result;
    const auto& metrics = projection.mesh_.metrics(0);
    if (trial_guess) {
        const auto norms = residual_norm(residual, pressure, rhs, affine, rows, walls, metrics);
        if (norms[0] < norm) {
            remaining = norms[0];
            result.pressure_reuses = 1;
            result.relative_residual = remaining / norm;
            if (result.relative_residual <= options.rtol
                && options.dt * norms[1] <= 0.5 * options.div_tol) {
                return result;
            }
        } else {
            pressure.setVal(0.);
        }
    }
    if (!result.pressure_reuses) {
        amrex::MultiFab::Copy(residual, rhs, 0, 0, 1, 0);
    }
    auto& op = *projection.op_;
    bool use_cycle = !transfers.empty();
#ifndef AMREX_USE_GPU
    bool use_band = !band.values.empty();
    double pair_start = norm;
#else
    constexpr bool use_band = false;
#endif
    if (use_cycle) {
        solver.prepareLinOp();
    }
    RunOptions inner = options;
    // Only the full tensor residual controls acceptance of the projection.
    // For the elongated open channel a loose inner solve leaves the
    // streamwise pressure mode almost unchanged across defect iterations.
    inner.rtol = metrics.has_inlet() ? std::min(0.1, std::sqrt(std::sqrt(options.rtol))) : 0.1;
    while (result.iterations < options.max_iter) {
        if (packed && !use_band) {
            defect.ParallelCopy(residual);
        }
        if (use_band) {
#ifndef AMREX_USE_GPU
            band.solve(correction, residual);
            ++result.iterations;
#endif
        } else if (use_cycle) {
#ifdef AMREX_USE_GPU
            amrex::Gpu::SingleStreamRegion single_stream;
            amrex::Gpu::NoSyncRegion defer_sync;
#endif
            cycle(op, 0, update, defect);
            amrex::Gpu::streamSynchronize();
            ++result.iterations;
        } else {
            inner.max_iter = options.max_iter - static_cast<int>(result.iterations);
            update.setVal(0.0);
            const auto step = solve(solver, update, defect, remaining, inner);
            if (step.iterations == 0) {
                throw CollectiveError("mapped projection inner solve made no progress");
            }
            result.iterations += step.iterations;
        }
        if (packed && !use_band) {
            correction.ParallelCopy(update);
        }
        accumulate(pressure, correction);
        pressure.FillBoundary(periodicity);
        const double before = remaining;
        const auto norms = residual_norm(residual, pressure, rhs, affine, rows, walls, metrics);
        remaining = norms[0];
        // Switch to a converged diagonal solve if a cycle fails to contract.
        use_cycle = use_cycle && remaining < before;
#ifndef AMREX_USE_GPU
        // Mixed derivatives can move the maximum between alternating
        // cells. Test contraction over a pair of normal solves.
        if (use_band && result.iterations % 2 == 0) {
            use_band = remaining < pair_start;
            pair_start = remaining;
        }
#endif
        result.relative_residual = remaining / norm;
        if (!std::isfinite(result.relative_residual)) {
            throw CollectiveError("nonfinite mapped projection residual");
        }
        if (result.relative_residual <= options.rtol
            && options.dt * norms[1] <= 0.5 * options.div_tol) {
            if (compensated) {
                amrex::MultiFab::Copy(output, pressure, 0, 0, 1, 0);
            }
            return result;
        }
    }
    throw CollectiveError("mapped projection iteration limit reached");
}

void Projection::Tensor::correct(Rows& fluxes, const amrex::MultiFab& phi, double dt,
                                 double reference) const
{
    correct_tensor(fluxes, phi, dt, affine, rows, walls, reference);
}
} // namespace avwis
