#include "numerics/projection/Projection.H"
#include "execution/Collective.H"
#include "numerics/operators/Divergence.H"
#include <AMReX_Reduce.H>
#include <algorithm>
#include <limits>

namespace avwis {

using amrex::IntVect;

namespace {

using FaceFields = std::array<amrex::MultiFab, 3>;

// For nodes the diagonal conductance scales as V / h_d^2. Compare the
// three peak couplings, not the extents of a skewed bounding box.
struct Lines {
    int axis;
    bool cyclic;
    bool whole = false;
};

Lines configure_coarsening(const Hierarchy& mesh, const std::array<double, 3>& peak,
                           amrex::LPInfo& info)
{
    const auto& metrics = mesh.metrics(0);
    std::array<double, 3> h{};
    for (int d = 0; d < 3; ++d) {
        if (metrics.has_nodes()) {
            h[d] = 1.0 / std::sqrt(peak[d]);
            continue;
        }
        const auto& x = metrics.axis(d);
        h[d] = x[1] - x[0];
        for (int i = 2; i < x.size(); ++i) {
            h[d] = std::min(h[d], x[i] - x[i - 1]);
        }
    }
    const int d = static_cast<int>(std::min_element(h.begin(), h.end()) - h.begin());
    // If two axes are fine, coarsen them together while leaving the weak
    // direction intact. Stop as soon as another doubling would overshoot.
    const int weak = static_cast<int>(std::max_element(h.begin(), h.end()) - h.begin());
    double transverse = std::max(h[(weak + 1) % 3], h[(weak + 2) % 3]);
    int levels = 0;
    while (transverse <= 0.5 * h[weak]) {
        transverse *= 2.0;
        ++levels;
    }
    if (levels > 0) {
        info.setSemicoarsening(true).setSemicoarseningDirection(weak).setMaxSemicoarseningLevel(
            levels);
    }
    const double a = h[d] / h[(d + 1) % 3];
    const double b = h[d] / h[(d + 2) % 3];
    if (a * a + b * b >= 1.0) {
        return {levels > 0 ? d : -1, false};
    }
    if (mesh.Geom(0).isPeriodic(d)) {
        // One coupling exceeds the other two combined. Coarsen whole
        // lines even when the transverse directions also need semicoarsening.
        // Agglomeration can cut them again on the first coarse grid.
        info.setAgglomeration(false);
        return {d, true, true};
    }
    if (!metrics.skew() && mesh.Geom(0).Domain().length(d) > mesh.maxGridSize(0)[d]) {
        // If neither transverse stencil fits in the wall-to-wall span,
        // freezing the cut ends dominates relaxation even on small grids.
        const auto& axis = metrics.axis(d);
        if (2. * std::min(h[(d + 1) % 3], h[(d + 2) % 3]) >= axis.back() - axis.front()) {
            info.setAgglomeration(false);
            return {d, false, true};
        }
    }
    if (metrics.has_nodes() && levels == 0) {
        // Split wall lines freeze both end ghosts.
        // A coarse transverse spacing must fit twice along a strong line.
        const double span = h[d] * mesh.Geom(0).Domain().length(d);
        double spacing = h[weak];
        int depth = 0;
        while (depth < info.max_coarsening_level && 2.0 * spacing <= 0.5 * span) {
            spacing *= 2.0;
            ++depth;
        }
        info.setMaxCoarseningLevel(depth);
    }
    return {d, false};
}

// Keep every strong line on one rank. Split transversely to
// retain parallelism even when the flow is stored in a single Box.
void whole_line_layout(const Hierarchy& mesh, int axis, amrex::MultiFab& rhs,
                       amrex::MultiFab& update)
{
    const auto domain = mesh.Geom(0).Domain();
    IntVect tile = domain.length();
    for (int d = 0; d < 3; ++d) {
        if (d != axis) {
            tile[d] = std::min(
                amrex::LPInfo::getDefaultAgglomerationGridSize(), std::max(4, (tile[d] + 1) / 2));
        }
    }
    amrex::BoxArray boxes(domain);
    boxes.maxSize(tile);
    if (boxes == mesh.boxArray(0)) {
        return;
    }
    const amrex::DistributionMapping owners(boxes);
    rhs.define(boxes, owners, 1, 0);
    update.define(boxes, owners, 1, 1);
}

#ifdef AMREX_USE_GPU
// Size the first coarse grid before allocating the solver. Keep the requested
// flow layout for all physical operators, output and acceptance checks.
void configure_line_layout(const Hierarchy& mesh, int axis, amrex::LPInfo& info,
                           amrex::MultiFab& rhs, amrex::MultiFab& pressure)
{
    const auto& geom = mesh.Geom(0);
    const auto& domain = geom.Domain();
    constexpr int edge = 2 * amrex::LPInfo::getDefaultAgglomerationGridSize();
    const int ranks = amrex::ParallelDescriptor::NProcs();
    const auto coarse_cells = domain.numPts() / 8;
    if (info.do_semicoarsening || info.max_coarsening_level == 0
        || domain.length(axis) / 2 <= edge / 2 || coarse_cells / ranks < edge * edge * edge) {
        return;
    }
    info.setAgglomerationGridSize(edge);
    if (ranks == 1 || !domain.coarsenable(2)) {
        return;
    }

    // A full strong line is preferable to splitting it at every color.
    // Require capacity for one first-coarse tile per rank.
    constexpr int size = 2 * edge;
    amrex::BoxArray first(amrex::coarsen(domain, 2));
    first.maxSize(size);
    if (first.size() < ranks || mesh.metrics(0).skew() || geom.isPeriodic(axis)
        || domain.length(axis) > size) {
        return;
    }
    info.setAgglomerationGridSize(size);
    if (domain.length(axis) <= mesh.maxGridSize(0)[axis]) {
        return;
    }

    // Exchange the RHS, optional guess and result once per projection.
    // A complete strong line then stays on one rank throughout every sweep.
    amrex::BoxArray boxes(domain);
    boxes.maxSize(size);
    const amrex::DistributionMapping owners(boxes);
    rhs.define(boxes, owners, 1, 0);
    pressure.define(boxes, owners, 1, 1);
}
#endif

// MLMG supplies fresh Box halos before each color. Only split lines
// keep the two end ghosts fixed. A full periodic line includes the seam.
class LineRelaxation final : public amrex::MLABecLaplacian {
public:
    LineRelaxation(const amrex::Geometry& geom, const amrex::MultiFab& layout, Lines lines,
                   const amrex::LPInfo& info, bool outlet)
        : amrex::MLABecLaplacian({geom}, {layout.boxArray()}, {layout.DistributionMap()}, info),
          axis_(lines.axis), outlet_(outlet)
    {
        for (int m = 0; m < NMGLevels(0); ++m) {
            const auto& layout = *getACoeffs(0, m);
            upper_.emplace_back(
                layout.boxArray(), layout.DistributionMap(), lines.cyclic ? 2 : 1, 0);
#ifdef AMREX_USE_GPU
            // Each local Box gets one rectangular launch range per color.
            // The last row can be short, and coarse Boxes need not be equal.
            amrex::Long stride = 0;
            for (int index : layout.IndexArray()) {
                const auto size = layout.box(index).length();
                const amrex::Long columns = size[axis_ == 0 ? 1 : 0];
                const int rows = size[axis_ == 2 ? 1 : 2];
                stride = std::max(stride, columns * ((rows + 1) / 2));
            }
            strides_.push_back(stride);
#endif
        }
    }

    void Fsmooth(int level, int m, amrex::MultiFab& sol, const amrex::MultiFab& rhs,
                 int color) const override
    {
        const auto& geom = Geom(level, m);
        if (geom.Domain().shortside() < 2) {
            amrex::MLABecLaplacian::Fsmooth(level, m, sol, rhs, color);
            return;
        }
        switch (axis_) {
        case 0:
            sweep<0>(level, m, sol, rhs, color);
            break;
        case 1:
            sweep<1>(level, m, sol, rhs, color);
            break;
        case 2:
            sweep<2>(level, m, sol, rhs, color);
            break;
        }
    }

    // NVCC requires a public enclosing function for the device lambda.
    template <int axis>
    void sweep(int level, int m, amrex::MultiFab& sol, const amrex::MultiFab& rhs, int color) const
    {
        const auto& geom = Geom(level, m);
        const auto periodic = geom.isPeriodicArray();
        const auto domain = geom.Domain();
        const auto h = geom.InvCellSizeArray();
        const auto coeff = getBCoeffs(level, m);
        const amrex::GpuArray<amrex::MultiArray4<const double>, 3> beta{
            coeff[0]->const_arrays(), coeff[1]->const_arrays(), coeff[2]->const_arrays()};
        const auto phi = sol.arrays();
        const auto f = rhs.const_arrays();
        const auto upper = upper_[m].arrays();
        const bool cyclic = upper_[m].nComp() == 2;
        const bool outlet = outlet_;
#ifdef AMREX_USE_GPU
        const auto stride = strides_[m];
        if (stride == 0) {
            return;
        }
        amrex::ParallelFor(
            stride * sol.local_size(), [=] AMREX_GPU_DEVICE(amrex::Long index) noexcept {
                // One thread per active line. Color uses global transverse indices,
                // even when the Box starts on an odd row or column.
                constexpr int a = axis == 0 ? 1 : 0;
                constexpr int b = axis == 2 ? 1 : 2;
                const int n = static_cast<int>(index / stride);
                const auto& c = upper[n];
                IntVect cell(amrex::lbound(c));
                const IntVect last(amrex::ubound(c));
                const int lo = cell[axis];
                const int hi = last[axis];
                const int width = last[a] - cell[a] + 1;
                const auto line = index % stride;
                const auto row = 2 * (line / width);
                if (row > last[b] - cell[b]) {
                    return;
                }
                cell[a] += static_cast<int>(line % width);
                cell[b] += static_cast<int>(row) + ((cell[a] + cell[b] + color) & 1);
                if (cell[b] > last[b]) {
                    return;
                }
#else
        // MFIter owns CPU thread tiling and shared-memory team partitioning.
        amrex::ParallelFor(
            sol, IntVect(0), [=] AMREX_GPU_DEVICE(int n, int i, int j, int k) noexcept {
                IntVect cell(i, j, k);
                const auto& c = upper[n];
                const int lo = IntVect(amrex::lbound(c))[axis];
                const int hi = IntVect(amrex::ubound(c))[axis];
                if (cell[axis] != lo || ((i + j + k - lo + color) & 1)) {
                    return;
                }
#endif
                const auto& p = phi[n];
                AMREX_ASSERT(!cyclic || hi - lo + 1 == domain.length(axis));
                cell[axis] = lo;
                const double seam = cyclic ? beta[axis][n](cell) * h[axis] * h[axis] : 0.;
                double previous = 0.0;
                double reduced = 0.0;
                double response = 0.0;
                for (int t = lo; t <= hi; ++t) {
                    cell[axis] = t;
                    double diagonal = 0.0;
                    double value = f[n](cell);
                    double lower = 0.0;
                    double next = 0.0;
                    for (int d = 0; d < 3; ++d) {
                        const auto e = IntVect::TheDimensionVector(d);
                        // Homogeneous Neumann ends contribute neither a diagonal nor a neighbor.
                        if (cell[d] > domain.smallEnd(d)
                            || (periodic[d] && !(cyclic && d == axis))) {
                            const double w = beta[d][n](cell) * h[d] * h[d];
                            diagonal += w;
                            value += w * (d == axis && t > lo ? reduced : p(cell - e));
                            if (d == axis) {
                                lower = w;
                            }
                        }
                        if (outlet && d == 2 && cell[d] == domain.bigEnd(d)) {
                            diagonal += 2. * beta[d][n](cell + e) * h[d] * h[d];
                        } else if (cell[d] < domain.bigEnd(d)
                                   || (periodic[d] && !(cyclic && d == axis))) {
                            const double w = beta[d][n](cell + e) * h[d] * h[d];
                            diagonal += w;
                            if (d == axis && t < hi) {
                                next = w;
                            } else {
                                value += w * p(cell + e);
                            }
                        }
                    }
                    // Thomas elimination. Store the modified RHS in place and
                    // reuse one upper-diagonal field per level for any Box length.
                    diagonal -= lower * previous;
                    reduced = value / diagonal;
                    p(cell) = reduced;
                    previous = next / diagonal;
                    c(cell) = previous;
                    if (cyclic) {
                        // A = T + seam*v*v^T, v = e_lo - e_hi. Solve T
                        // for both the physical RHS and seam*v in one pass.
                        const double rhs_seam = t == lo ? seam : (t == hi ? -seam : 0.);
                        response = (rhs_seam + lower * response) / diagonal;
                        c(cell, 1) = response;
                    }
                }
                const double last_value = reduced;
                const double last_response = response;
                for (int t = hi - 1; t >= lo; --t) {
                    cell[axis] = t;
                    reduced = p(cell) + c(cell) * reduced;
                    p(cell) = reduced;
                    if (cyclic) {
                        response = c(cell, 1) + c(cell) * response;
                        c(cell, 1) = response;
                    }
                }
                if (cyclic) {
                    const double scale = (reduced - last_value) / (1. + response - last_response);
                    for (int t = lo; t <= hi; ++t) {
                        cell[axis] = t;
                        p(cell) -= scale * c(cell, 1);
                    }
                }
            });
    }

private:
    int axis_;
    bool outlet_;
#ifdef AMREX_USE_GPU
    amrex::Vector<amrex::Long> strides_;
#endif
    mutable amrex::Vector<amrex::MultiFab> upper_;
};

void coefficients(const Hierarchy& mesh, FaceFields& conductance,
                  amrex::Array<amrex::LinOpBCType, 3>& bc, amrex::Array<amrex::MultiFab, 3>& beta)
{
    const auto& geom = mesh.Geom(0);
    for (int d = 0; d < 3; ++d) {
        const bool periodic = geom.isPeriodic(d);
        bc[d] = periodic ? amrex::LinOpBCType::Periodic : amrex::LinOpBCType::Neumann;
        const auto step = IntVect::TheDimensionVector(d);
        const auto n = geom.Domain().length(d);
        const auto layout = amrex::convert(mesh.boxArray(0), step);

        beta[d].define(layout, mesh.DistributionMap(0), 1, 0);
        auto& faces = conductance[d];
        faces.define(layout, mesh.DistributionMap(0), 1, 0);
        const double dx = geom.CellSize(d);
        for (amrex::MFIter it(faces); it.isValid(); ++it) {
            const auto metrics = mesh.metrics(0).view(it);
            const auto weight = faces.array(it);
            const auto coefficient = beta[d].array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect face(i, j, k);
                auto lo = face - step;
                auto hi = face;
                if (face[d] == 0) {
                    lo[d] = periodic ? n - 1 : 0;
                }
                if (face[d] == n) {
                    hi[d] = periodic ? 0 : n - 1;
                }

                const auto area = metrics.area(d, face);
                weight(face) = 2.0 * area[d] / (metrics.width(d, lo) + metrics.width(d, hi));

                // MLMG differentiates in logical coordinates twice. Solve
                // for the integrated flux difference, without a volume factor.
                coefficient(face) = dx * dx * weight(face);
                if (!periodic && (face[d] == 0 || face[d] == n)) {
                    weight(face) = 0.0;
                }
            });
        }
    }
}

void synchronize_fluxes(FaceFields& fluxes, const amrex::Geometry& geom)
{
    for (auto& flux : fluxes) {
        flux.OverrideSync(geom.periodicity());
    }
}

using Weights = amrex::GpuArray<amrex::Array4<const double>, 3>;

// Same integrated -DG stencil as the correction. The prescribed normal flux
// has zero pressure correction, so never read an exterior pressure there.
AMREX_GPU_DEVICE inline double initial_residual(const amrex::Array4<const double>& p,
                                                const Weights& weight, IntVect cell,
                                                double rhs) noexcept
{
    double applied = 0;
    for (int d = 0; d < 3; ++d) {
        const auto step = IntVect::TheDimensionVector(d);
        const auto lo = weight[d](cell);
        const auto hi = weight[d](cell + step);
        if (lo != 0.0) {
            applied += lo * (p(cell) - p(cell - step));
        }
        if (hi != 0.0) {
            applied += hi * (p(cell) - p(cell + step));
        }
    }
    return finite_magnitude(rhs - applied);
}

MaxAndSums::Values assemble_rhs(const FaceFields& fluxes, amrex::MultiFab& rhs_field, double dt,
                                const MaxAndSums& reduction, const FaceFields& conductance,
                                const amrex::MultiFab* previous, bool trial_pressure)
{
    amrex::ReduceOps<amrex::ReduceOpMax, amrex::ReduceOpSum, amrex::ReduceOpMax> ops;
    amrex::ReduceData<double, CompensatedSum, double> data(ops);
    using Result = decltype(data)::Type;

    // MLMG applies -DG. Use the net outward volume flux, without dividing by cell volume.
    for (amrex::MFIter it(rhs_field); it.isValid(); ++it) {
        const auto qx = fluxes[0].const_array(it);
        const auto qy = fluxes[1].const_array(it);
        const auto qz = fluxes[2].const_array(it);
        const auto rhs = rhs_field.array(it);
        const auto p = previous ? previous->const_array(it) : amrex::Array4<const double>{};
        Weights weight{};
        if (previous) {
            for (int d = 0; d < 3; ++d) {
                weight[d] = conductance[d].const_array(it);
            }
        }

        ops.eval(it.validbox(), data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
            const double net = net_outflow(qx, qy, qz, i, j, k);
            const double value = -net / dt;
            rhs(i, j, k) = value;
            const double residual = p ? initial_residual(p, weight, {i, j, k}, value) : 0.0;
            // Construct both parts on device. NVCC 11.8 can leave the tuple's
            // correction uninitialized on implicit conversion from double.
            return {finite_magnitude(value),
                    CompensatedSum(amrex::Math::isfinite(value) ? value : 0.0), residual};
        });
    }
    const auto local = data.value(ops);
    // Include ranks without cells. A missing candidate anywhere vetoes
    // reuse on every rank before any conditional halo exchange or reduction.
    const double screen =
        previous || trial_pressure ? amrex::get<2>(local) : std::numeric_limits<double>::infinity();
    return reduction.reduce(amrex::get<0>(local), amrex::get<1>(local), screen);
}

double compatibility_limit(double rhs_norm, amrex::Long cells)
{
    // Allow roundoff in the global sum on the square-root scale. A coherent
    // imbalance grows linearly with the number of cells and must be rejected.
    constexpr double compatibility_tol = 1.0e-13;
    return compatibility_tol * std::sqrt(double(cells)) * rhs_norm;
}

bool compatible(double rhs_norm, double sum, amrex::Long cells)
{
    if (!std::isfinite(rhs_norm) || !std::isfinite(sum)) {
        throw CollectiveError("nonfinite projection RHS");
    }
    return std::abs(sum) <= compatibility_limit(rhs_norm, cells);
}

// The area correction at a balanced exit rounds each discharge separately.
// Put the remaining roundoff on one active face that can represent it, in
// global index order. Never repair a physical mismatch or change the RHS alone.
void close_roundoff(const Hierarchy& mesh, amrex::MultiFab& flux, double correction,
                    double tolerance, double bulk)
{
    const auto& x = mesh.metrics(0).axis(0);
    const auto& y = mesh.metrics(0).axis(1);
    const double flow = bulk * (x.back() - x.front()) * (y.back() - y.front());
    const bool compatible_flow =
        std::isfinite(flow)
        && std::abs(correction) <= 16. * std::numeric_limits<double>::epsilon() * flow;
    const auto domain = mesh.Geom(0).Domain();
    const int end = domain.length(2);
    const int nx = domain.length(0);
    constexpr auto missing = std::numeric_limits<int>::max();
    amrex::ReduceOps<amrex::ReduceOpMin> ops;
    amrex::ReduceData<int> data(ops);
    using Result = decltype(data)::Type;
    for (amrex::MFIter it(flux); it.isValid(); ++it) {
        auto box = it.validbox();
        if (box.bigEnd(2) != end) {
            continue;
        }
        const auto q = flux.const_array(it);
        ops.eval(
            box.setRange(2, end), data,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
                const double old = q(i, j, k);
                const double next = old + correction;
                return {old > 0. && next > 0. && std::abs((next - old) - correction) <= tolerance
                            ? i + j * nx
                            : missing};
            });
    }
    // A direct caller can supply a different flow scale on one rank. An
    // invalid correction must win the same reduction as every candidate.
    int index = amrex::get<0>(data.value(ops));
    if (!compatible_flow) {
        index = -1;
    }
    amrex::ParallelDescriptor::ReduceIntMin(index);
    if (index < 0) {
        throw CollectiveError("incompatible outlet flux");
    }
    if (index == missing) {
        throw CollectiveError("unrepresentable outlet flux correction");
    }
    const IntVect pivot(index % nx, index / nx, end);
    for (amrex::MFIter it(flux); it.isValid(); ++it) {
        if (it.validbox().contains(pivot)) {
            const auto q = flux.array(it);
            amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int) noexcept {
                q(pivot) += correction;
            });
        }
    }
}

void remove_mean_pressure(amrex::MultiFab& pressure, amrex::Long cells)
{
    pressure.plus(-pressure.sum(0) / cells, 0, 1, 0);
}

void correct_orthogonal(FaceFields& fluxes, const amrex::MultiFab& phi,
                        const FaceFields& conductance, const amrex::Geometry& geom, double dt)
{
    for (int d = 0; d < 3; ++d) {
        const auto step = IntVect::TheDimensionVector(d);
        auto interior = amrex::surroundingNodes(geom.Domain(), d);
        if (!geom.isPeriodic(d)) {
            // Preserve the prescribed normal flux at both physical boundaries.
            interior.grow(d, -1);
        }
        auto& flux = fluxes[d];
        for (amrex::MFIter it(flux); it.isValid(); ++it) {
            const auto pressure = phi.const_array(it);
            const auto weight = conductance[d].const_array(it);
            const auto q = flux.array(it);
            amrex::ParallelFor(
                it.validbox() & interior, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    const IntVect face(i, j, k);
                    q(face) -= dt * weight(face) * (pressure(face) - pressure(face - step));
                });
        }
    }
}

// Direct callers may not have a FlowState. Agree on the pressure trace
// before constructing different kinds of linear operator on different ranks.
std::optional<double> outlet_pressure(const Metrics& metrics, const Boundary& boundary)
{
    const auto& side = boundary[5];
    const bool pressure = side.kind == BoundaryKind::pressure;
    const double value = pressure ? side.value.pressure : 0.;
    const bool inlet = boundary[4].kind == BoundaryKind::inlet;
    const bool outlet = pressure || side.kind == BoundaryKind::balance;
    const bool valid = metrics.has_inlet() ? inlet && outlet && std::isfinite(value)
                                           : !metrics.check_only_inlet() && !inlet && !outlet;
    const double level = valid ? value : 0.;
    // Maxima of x and -x give the full range in one setup collective.
    double range[]{double(!valid), double(pressure), -double(pressure), level, -level};
    amrex::ParallelDescriptor::ReduceRealMax(range, 5);
    if (range[0] != 0. || range[1] != -range[2] || range[3] != -range[4]) {
        throw CollectiveError("invalid or inconsistent mapped pressure boundary");
    }
    return pressure ? std::optional<double>{value} : std::nullopt;
}

} // namespace

void Projection::correct_fluxes(FaceFields& fluxes, const amrex::MultiFab& phi, double dt,
                                double reference) const
{
    if (tensor_) {
        tensor_->correct(fluxes, phi, dt, reference);
    } else {
        correct_orthogonal(fluxes, phi, conductance_, mesh_.Geom(0), dt);
    }
}

Projection::Projection(const Hierarchy& mesh, const Boundary& boundary)
    : mesh_(mesh), rhs_(mesh.boxArray(0), mesh.DistributionMap(0), 1, 0)
{
    if (mesh.finestLevel() != 0) {
        throw CollectiveError("projection requires a single level");
    }
    const auto& metrics = mesh.metrics(0);
    amrex::LPInfo info;
    amrex::Array<amrex::LinOpBCType, 3> bc;
    amrex::Array<amrex::MultiFab, 3> beta;
    std::array<double, 3> peak{};
    if (metrics.skew()) {
        const auto& geom = mesh.Geom(0);
        if (geom.Domain().shortside() < 4
            || (!metrics.has_nodes() && (!geom.isAllPeriodic() || metrics.affine_shear() == 0.0))) {
            throw CollectiveError(
                "mapped projection requires nodes or periodic uniform affine shear");
        }
        for (int d = 0; d < 3; ++d) {
            bc[d] = geom.isPeriodic(d) ? amrex::LinOpBCType::Periodic : amrex::LinOpBCType::Neumann;
        }
        if (metrics.has_nodes()) {
            outlet_ = outlet_pressure(metrics, boundary);
        }
        tensor_ = std::make_unique<Tensor>(mesh, beta, peak, outlet_.has_value());
    } else {
        coefficients(mesh, conductance_, bc, beta);
    }

    const auto lines = configure_coarsening(mesh, peak, info);
    const int axis = lines.axis;
    if (axis >= 0) {
        if (lines.whole) {
            whole_line_layout(mesh, axis, line_rhs_, line_pressure_);
        }
#ifdef AMREX_USE_GPU
        if (!lines.whole && !metrics.has_nodes()) {
            configure_line_layout(mesh, axis, info, line_rhs_, line_pressure_);
        }
#endif
        const auto& layout = line_rhs_.isDefined() ? line_rhs_ : rhs_;
        op_ = std::make_unique<LineRelaxation>(
            mesh.Geom(0), layout, lines, info, outlet_.has_value());
    } else {
        amrex::LPInfo point;
#ifdef AMREX_USE_GPU
        if (tensor_ && !metrics.has_inlet() && amrex::ParallelDescriptor::NProcs() > 1) {
            // Gather one level earlier instead of exchanging small halos
            // after every red and black pass on a distributed coarse grid.
            point.setAgglomerationGridSize(2 * amrex::LPInfo::getDefaultAgglomerationGridSize());
        }
#endif
        op_.reset(new amrex::MLABecLaplacian(
            {mesh.Geom(0)}, {mesh.boxArray(0)}, {mesh.DistributionMap(0)}, point));
    }
    if (line_rhs_.isDefined()) {
        for (int d = 0; d < 3; ++d) {
            const auto layout =
                amrex::convert(line_rhs_.boxArray(), IntVect::TheDimensionVector(d));
            amrex::MultiFab packed(layout, line_rhs_.DistributionMap(), 1, 0);
            packed.ParallelCopy(beta[d]);
            beta[d] = std::move(packed);
        }
    }
    auto high = bc;
    if (outlet_) {
        high[2] = amrex::LinOpBCType::Dirichlet;
    }
    op_->setDomainBC(bc, high);
    op_->setLevelBC(0, nullptr);
    op_->setScalars(0.0, 1.0);
    op_->setBCoeffs(0, amrex::GetArrOfConstPtrs(beta));

    if (tensor_) {
        tensor_->prepare_cycle(*op_, axis >= 0 && metrics.has_nodes());
#ifndef AMREX_USE_GPU
        if (metrics.has_inlet() && tensor_->transfers.empty() && rhs_.boxArray().size() == 1
            && amrex::ParallelDescriptor::NProcs() == 1) {
            tensor_->band.prepare(mesh.Geom(0), tensor_->rows, outlet_.has_value());
        }
#endif
    }
    solver_ = std::make_unique<amrex::MLMG>(*op_);
    solver_->setVerbose(0);
    solver_->setConvergenceNormType(amrex::MLMGNormType::bnorm);
    solver_->setBottomVerbose(0);
    solver_->setThrowException(true);
    if (metrics.has_inlet()) {
        // A thin block may not coarsen at all. Give CG one iteration per
        // bottom unknown on small blocks, falling back to BiCGStab.
        solver_->setBottomSolver(amrex::BottomSolver::cgbicg);
        const auto count = op_->Geom(0, op_->NMGLevels(0) - 1).Domain().numPts();
        solver_->setBottomMaxIter(static_cast<int>(std::clamp<amrex::Long>(count, 200, 4096)));
    }
    if (axis >= 0) {
#ifdef AMREX_USE_GPU
        // The orthogonal -DG is positive on the mean-free subspace. CG
        // needs fewer bottom-level reductions. MLMG retries with BiCGStab.
        solver_->setBottomSolver(amrex::BottomSolver::cgbicg);
#endif
        // Three line sweeps per side gave 9, 10, 10 cycles on the channel
        // refinement study. See experiments/channel_projection.
        solver_->setPreSmooth(3);
        solver_->setPostSmooth(3);
    }
}

std::optional<SolveInfo> Projection::solve_pressure(LevelFields& predictor,
                                                    const RunOptions& options,
                                                    const amrex::MultiFab* previous)
{
    const double dt = options.dt;
    const auto& geom = mesh_.Geom(0);
    const auto cells = geom.Domain().numPts();
    auto& pressure = predictor.pressure;

    synchronize_fluxes(predictor.flux, geom);
    const bool candidate = tensor_ && !mesh_.metrics(0).has_inlet() && tensor_->work.nComp() == 1
                           && options.integrator == Integrator::imex && previous == &pressure;
    if (tensor_) {
        // The orthogonal initial-residual screen omits the mixed derivatives.
        previous = nullptr;
    }
    auto stats =
        assemble_rhs(predictor.flux, rhs_, dt, reduction_, conductance_, previous, candidate);
    if (mesh_.metrics(0).has_inlet() && !outlet_ && !compatible(stats[0], stats[1], cells)) {
        close_roundoff(mesh_, predictor.flux[2], dt * stats[1],
                       0.5 * compatibility_limit(stats[0], cells) * dt, options.bulk);
        stats =
            assemble_rhs(predictor.flux, rhs_, dt, reduction_, conductance_, previous, candidate);
    }
    const auto [rhs_norm, sum, residual] = stats;
    if (!compatible(rhs_norm, sum, cells) && !outlet_) {
        throw CollectiveError("incompatible projection RHS");
    }
    const bool trial_guess = tensor_ && std::isfinite(residual);
    const bool reuse = previous && residual < rhs_norm;
    if (!tensor_ && line_rhs_.isDefined() && rhs_norm > 0.0) {
        line_rhs_.ParallelCopy(rhs_);
        if (reuse) {
            line_pressure_.ParallelCopy(*previous);
            line_pressure_.setBndry(0.0);
        } else {
            line_pressure_.setVal(0.0);
        }
        auto result = solve(*solver_, line_pressure_, line_rhs_, rhs_norm, options);
        result.pressure_reuses = reuse;
        pressure.ParallelCopy(line_pressure_);
        return result;
    }
    if (reuse) {
        amrex::MultiFab::Copy(pressure, *previous, 0, 0, 1, 0);
        pressure.setBndry(0.0);
    } else if (!trial_guess || rhs_norm == 0.) {
        pressure.setVal(0.0);
    }
    if (rhs_norm == 0.0) {
        return std::nullopt;
    }

    if (tensor_) {
        return tensor_->solve_tensor(
            *this, pressure, rhs_, rhs_norm, options, geom.periodicity(), trial_guess);
    }
    auto result = solve(*solver_, pressure, rhs_, rhs_norm, options);
    result.pressure_reuses = reuse;
    return result;
}

SolveInfo Projection::apply(LevelFields& predictor, const RunOptions& options,
                            const amrex::MultiFab* previous)
{
    const auto result = solve_pressure(predictor, options, previous);
    if (outlet_) {
        // Solve for p - p_exit. Restore the absolute level only after the
        // correction, including the zero-RHS case.
        auto& pressure = predictor.pressure;
        if (result) {
            correct_fluxes(predictor.flux, tensor_->solution(pressure), options.dt);
        }
        pressure.plus(*outlet_, 0, 1, 0);
        return result.value_or(SolveInfo{});
    }
    if (!result) {
        return {};
    }
    const auto& geom = mesh_.Geom(0);
    auto& pressure = predictor.pressure;
    remove_mean_pressure(pressure, geom.Domain().numPts());
    pressure.FillBoundary(geom.periodicity());
    correct_fluxes(predictor.flux, tensor_ ? tensor_->solution(pressure) : pressure, options.dt);
    return *result;
}

SolveInfo Projection::increment(LevelFields& predictor, const RunOptions& options,
                                const amrex::MultiFab& base)
{
    const auto& geom = mesh_.Geom(0);
    correct_fluxes(predictor.flux, base, options.dt, outlet_.value_or(0.));
    const auto result = solve_pressure(predictor, options, nullptr);
    auto& delta = predictor.pressure;
    if (result) {
        if (!tensor_) {
            delta.FillBoundary(geom.periodicity());
        }
        correct_fluxes(predictor.flux, tensor_ ? tensor_->solution(delta) : delta, options.dt);
    }

    // Reuse the increment storage. The trial refresh will fill the full pressure halos.
    amrex::MultiFab::Add(delta, base, 0, 0, 1, 0);
    if (!outlet_) {
        remove_mean_pressure(delta, geom.Domain().numPts());
    }
    return result.value_or(SolveInfo{});
}

} // namespace avwis
