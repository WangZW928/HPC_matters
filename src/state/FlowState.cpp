#include "state/FlowState.H"
#include "execution/Collective.H"
#include "numerics/operators/Halo.H"

#include <AMReX_Reduce.H>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace avwis {
namespace {

using amrex::IntVect;
using amrex::RealVect;
using Field = amrex::MultiFab;

// The fine BoxArray was split on coarse cell boundaries. First restrict on
// its owners, then let ParallelCopy transfer just the covered coarse indices.
void restrict_level(const Metrics& metrics, const LevelFields& fine, LevelFields& tmp,
                    LevelFields& coarse)
{
    for (amrex::MFIter it(tmp.pressure); it.isValid(); ++it) {
        const auto out = tmp.pressure.array(it);
        const auto src = fine.pressure.const_array(it);
        const auto fine_metrics = metrics.view(it);
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            // Divide volumes before weighting pressures. Neither p*V nor
            // its reciprocal need be representable on the chosen unit scale.
            double volume = 0.0;
            double weight[8];
            double value[8];
            for (int b = 0; b < 8; ++b) {
                const IntVect child(
                    2 * i + (b & 1), 2 * j + ((b >> 1) & 1), 2 * k + ((b >> 2) & 1));
                weight[b] = fine_metrics.volume(child);
                volume += weight[b];
                value[b] = src(child);
            }

            // Preserve constants even when an individual weighted term
            // would underflow, e.g. a subnormal pressure on a uniform mesh.
            bool constant = true;
            double mean = 0.0;
            for (int b = 0; b < 8; ++b) {
                constant = constant && value[b] == value[0];
                mean += (weight[b] / volume) * value[b];
            }
            out(i, j, k) = constant ? value[0] : mean;
        });
    }
    coarse.pressure.ParallelCopy(tmp.pressure, 0, 0, 1);

    for (int d = 0; d < 3; ++d) {
        const auto a = IntVect::TheDimensionVector((d + 1) % 3);
        const auto b = IntVect::TheDimensionVector((d + 2) % 3);
        for (amrex::MFIter it(tmp.flux[d]); it.isValid(); ++it) {
            const auto out = tmp.flux[d].array(it);
            const auto src = fine.flux[d].const_array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect child(2 * i, 2 * j, 2 * k);
                out(i, j, k) = src(child) + src(child + a) + src(child + b) + src(child + a + b);
            });
        }
        coarse.flux[d].ParallelCopy(tmp.flux[d], 0, 0, 1);
    }
}

void initialize(const Hierarchy& mesh, int lev, LevelFields& fields, RealVect u, double pressure)
{
    // Poison all halos before the first synchronization.
    const double missing = std::numeric_limits<double>::quiet_NaN();
    fields.pressure.setBndry(missing);
    fields.pressure.setVal(pressure, 0, 1, 0);
    for (int d = 0; d < 3; ++d) {
        fields.flux[d].setBndry(missing);
        for (amrex::MFIter it(fields.flux[d]); it.isValid(); ++it) {
            const auto metrics = mesh.metrics(lev).view(it);
            const auto flux = fields.flux[d].array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                flux(i, j, k) = u.dotProduct(metrics.area(d, IntVect(i, j, k)));
            });
        }
    }
}

} // namespace

void reconstruct(const Hierarchy& mesh, int level, const LevelFields& fields, Field& velocity)
{
    const auto& metrics = mesh.metrics(level);
    const auto& geom = mesh.Geom(level);
    auto domain = geom.Domain();
    IntVect period(0);
    for (int d = 0; d < 3; ++d) {
        if (geom.isPeriodic(d)) {
            period[d] = domain.length(d);
            domain.grow(d, 1);
        }
    }
    for (amrex::MFIter it(velocity); it.isValid(); ++it) {
        const auto metric = metrics.view(it);
        const auto out = velocity.array(it);
        amrex::GpuArray<amrex::Array4<const double>, 3> faces;
        for (int d = 0; d < 3; ++d) {
            faces[d] = fields.flux[d].const_array(it);
        }

        // Fine fluxes include coarse donors. Reconstruct these centers too.
        // Physical ghosts are filled later from the Cartesian reflection.
        amrex::ParallelFor(
            level ? (it.fabbox() & domain) : it.validbox(),
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const IntVect cell(i, j, k);
                RealVect mean_flux;
                for (int d = 0; d < 3; ++d) {
                    mean_flux[d] =
                        0.5 * (faces[d](cell) + faces[d](cell + IntVect::TheDimensionVector(d)));
                }

                // VWiS averages opposite fluxes. Use the matching average area
                // rows so that a constant Cartesian velocity is reconstructed exactly.
                IntVect p = cell;
                for (int d = 0; d < 3; ++d) {
                    if (period[d] && p[d] < 0) {
                        p[d] += period[d];
                    }
                    if (period[d] && p[d] >= period[d]) {
                        p[d] -= period[d];
                    }
                }
                if (!metric.nodes) {
                    const double dx = metric.width(0, p);
                    const double dy = metric.width(1, p);
                    const double dz = metric.width(2, p);
                    const double velocity_y = mean_flux[1] / (dx * dz);
                    out(cell, 0) = mean_flux[0] / (dy * dz) + metric.shear * velocity_y;
                    out(cell, 1) = velocity_y;
                    out(cell, 2) = mean_flux[2] / (dx * dy);
                    return;
                }

                const auto cell_velocity = metric.cartesian(p, mean_flux);
                for (int d = 0; d < 3; ++d) {
                    out(cell, d) = cell_velocity[d];
                }
            });
    }
}

namespace {
bool finite_state(int finest, const Snapshot& state, const std::vector<Field>* velocity = nullptr)
{
    // One device reduction over all local levels. Visit each face at its low
    // corner, and include the extra high face along each staggered axis.
    amrex::ReduceOps<amrex::ReduceOpMin> ops;
    amrex::ReduceData<int> data(ops);
    using Result = decltype(data)::Type;
    for (int lev = 0; lev <= finest; ++lev) {
        const auto& fields = state.level(lev);
        for (amrex::MFIter it(fields.pressure); it.isValid(); ++it) {
            const auto box = velocity ? it.fabbox() : it.validbox();
            const auto hi = box.bigEnd();
            const auto pressure = fields.pressure.const_array(it);
            const auto components =
                velocity ? velocity->at(lev).const_array(it) : MetricView::Field{};
            amrex::GpuArray<MetricView::Field, 3> flux;
            for (int d = 0; d < 3; ++d) {
                flux[d] = fields.flux[d].const_array(it);
            }

            ops.eval(box, data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Result {
                const IntVect cell(i, j, k);
                bool good = amrex::Math::isfinite(pressure(cell));
                for (int d = 0; d < 3; ++d) {
                    good = good && amrex::Math::isfinite(flux[d](cell))
                           && (!components || amrex::Math::isfinite(components(cell, d)));
                    if (cell[d] == hi[d]) {
                        good = good
                               && amrex::Math::isfinite(
                                   flux[d](cell + IntVect::TheDimensionVector(d)));
                    }
                }
                return {int(good)};
            });
        }
    }
    int ok = amrex::get<0>(data.value(ops));
    amrex::ParallelDescriptor::ReduceIntMin(ok);
    return ok != 0;
}

void check_boundary(const Boundary& boundary, bool profile, bool seed)
{
    // Compare data and participation, never function addresses across processes.
    // This must precede both the initial field callback and the first sample.
    std::array<double, 2 + 6 * 6> local{double(profile), double(seed)};
    int n = 2;
    for (const auto& side : boundary) {
        local[n++] = double(side.kind);
        local[n++] = double(side.profile);
        for (double v : side.value.velocity) {
            local[n++] = v;
        }
        local[n++] = side.value.pressure;
    }
    auto reference = local;
    amrex::ParallelDescriptor::Bcast(reference.data(), static_cast<int>(reference.size()),
                                     amrex::ParallelDescriptor::IOProcessorNumber());
    int mismatch = reference != local;
    amrex::ParallelDescriptor::ReduceIntMax(mismatch);
    if (mismatch) {
        throw CollectiveError("inconsistent boundary or callback configuration");
    }
}

const char* sample_boundary(BoundaryFunction profile, const Boundary& base, const Clock& clock,
                            Boundary& boundary)
{
    double values[24]{};
    if (amrex::ParallelDescriptor::IOProcessor()) {
        for (int side = 0; side < 6; ++side) {
            const auto kind = base[side].kind;
            if (kind != BoundaryKind::wall && kind != BoundaryKind::inlet
                && kind != BoundaryKind::pressure) {
                continue;
            }
            const auto value = profile(side, base[side], clock.time, clock.pressure_time);
            for (int d = 0; d < 3; ++d) {
                values[4 * side + d] = value.velocity[d];
            }
            values[4 * side + 3] = value.pressure;
        }
    }

    amrex::ParallelDescriptor::Bcast(values, 24, amrex::ParallelDescriptor::IOProcessorNumber());
    for (double v : values) {
        if (!std::isfinite(v)) {
            return "nonfinite boundary data";
        }
    }

    for (int side = 0; side < 6; ++side) {
        auto& value = boundary[side].value;
        for (int d = 0; d < 3; ++d) {
            value.velocity[d] = values[4 * side + d];
        }
        value.pressure = values[4 * side + 3];
    }
    return nullptr;
}

} // namespace

LevelFields::LevelFields(const amrex::BoxArray& cells, const amrex::DistributionMapping& owners,
                         int ghosts, int flux_extra)
    : pressure(cells, owners, 1, ghosts)
{
    for (int d = 0; d < 3; ++d) {
        flux[d].define(
            amrex::convert(cells, IntVect::TheDimensionVector(d)), owners, 1, ghosts + flux_extra);
    }
}

Snapshot::Snapshot(const Hierarchy& mesh, int ghosts)
{
    if (ghosts != 1) {
        throw std::invalid_argument("FlowState requires one ghost layer");
    }
    for (int lev = 0; lev <= mesh.finestLevel(); ++lev) {
        fields_.emplace_back(mesh.boxArray(lev), mesh.DistributionMap(lev), ghosts);
    }
}

FlowState::FlowState(const Hierarchy& mesh, Point velocity, double pressure, int ghosts,
                     Boundary boundary, BoundaryFunction profile, InitialField seed)
    : mesh_(mesh), ghosts_(ghosts), base_(boundary), profile_(profile),
      current_(std::make_unique<Snapshot>(mesh, ghosts)), slip_(mesh.finestLevel() + 1),
      velocity_(mesh.finestLevel() + 1), trial_velocity_(mesh.finestLevel() + 1)
{
    check_boundary(base_, profile_ != nullptr, bool(seed));
    if (mesh.finestLevel() == 1) {
        restricted_ = std::make_unique<LevelFields>(
            amrex::coarsen(mesh.boxArray(1), 2), mesh.DistributionMap(1), 1, 1);
    }
    const RealVect initial_velocity(velocity[0], velocity[1], velocity[2]);
    for (int lev = 0; lev <= mesh.finestLevel(); ++lev) {
        initialize(mesh, lev, current_->fields_[lev], initial_velocity, pressure);
        if (seed) {
            seed(mesh, lev, current_->fields_[lev], current_->clock_);
        }
    }
    if (const auto error = synchronize(*current_, velocity_, bool(seed))) {
        throw CollectiveError(error);
    }
}

const char* FlowState::synchronize(Snapshot& state, Velocities& velocity, bool supplied_flux)
{
    state.boundary_ = base_;
    if (profile_) {
        if (const auto error = sample_boundary(profile_, base_, state.clock_, state.boundary_)) {
            return error;
        }
    }

    for (int lev = mesh_.finestLevel(); lev >= 0; --lev) {
        auto& fields = state.fields_[lev];
        const auto period = mesh_.Geom(lev).periodicity();
        if (lev == 0 && restricted_) {
            restrict_level(mesh_.metrics(1), state.level(1), *restricted_, fields);
        }

        fields.pressure.FillBoundary(period);
        for (auto& q : fields.flux) {
            q.OverrideSync(period);
        }

        if (lev == 1) {
            impose_fine_walls(mesh_, fields, state.boundary_);
        } else {
            if (auto error = impose(mesh_, fields, state.boundary_, state.budget_,
                                    supplied_flux && mesh_.metrics(0).has_inlet())) {
                return error;
            }
        }
        for (auto& q : fields.flux) {
            q.FillBoundary(period);
        }
    }

    if (restricted_) {
        prolong_ghosts(mesh_, state.level(0), *restricted_, state.fields_[1]);
    }

    // Validate derived data before publishing any part of the snapshot.
    // A rejected trial must not overwrite outstanding current velocity views.
    for (int lev = 0; lev <= mesh_.finestLevel(); ++lev) {
        auto& level_velocity = velocity[lev];
        if (!level_velocity.isDefined()) {
            level_velocity.define(mesh_.boxArray(lev), mesh_.DistributionMap(lev), 3, ghosts_);
        }
        reconstruct(mesh_, lev, state.level(lev), level_velocity);
        fill_velocity(mesh_, lev, level_velocity, state.boundary_);
        fill_physical(mesh_, lev, state.fields_[lev], state.boundary_, level_velocity, slip_[lev]);
    }
    return finite_state(mesh_.finestLevel(), state, &velocity) ? nullptr
                                                               : "nonfinite state or halo";
}

void FlowState::begin_trial(double dt, double pressure_time, TrialStart start)
{
    const auto& now = current_->clock();
    const double next = now.time + dt;
    double args[]{dt, pressure_time, double(start), next};
    amrex::ParallelDescriptor::Bcast(args, 4, amrex::ParallelDescriptor::IOProcessorNumber());
    int bad = !(dt > 0.0 && next > now.time && std::isfinite(next) && std::isfinite(pressure_time)
                && args[0] == dt && args[1] == pressure_time && args[2] == double(start)
                && args[3] == next);
    amrex::ParallelDescriptor::ReduceIntMax(bad);
    if (bad) {
        throw CollectiveError("invalid or inconsistent trial times");
    }

    start_trial({now.step + 1, next, dt, pressure_time}, start);
}

void FlowState::start_trial(const Clock& next, TrialStart start)
{
    if (active_) {
        throw std::logic_error("a trial is already active");
    }
    if (!spare_) {
        spare_ = std::make_unique<Snapshot>(mesh_, ghosts_);
    }
    spare_->clock_ = next;
    if (start == TrialStart::copy_valid) {
        for (int lev = 0; lev <= mesh_.finestLevel(); ++lev) {
            const auto& src = current_->level(lev);
            auto& dst = spare_->fields_[lev];
            Field::Copy(dst.pressure, src.pressure, 0, 0, 1, 0);
            for (int d = 0; d < 3; ++d) {
                Field::Copy(dst.flux[d], src.flux[d], 0, 0, 1, 0);
            }
        }
    }
    active_ = true;
    prepared_ = false;
}

const LevelFields& FlowState::trial(int lev) const
{
    if (!active_) {
        throw std::logic_error("no active trial");
    }
    return spare_->fields_.at(lev);
}

LevelFields& FlowState::edit_trial(int lev)
{
    if (!active_) {
        throw std::logic_error("no active trial");
    }
    prepared_ = false;
    return spare_->fields_.at(lev);
}

void FlowState::check_intermediate_values(bool enable)
{
    int count = enable ? 1 : 0;
    amrex::ParallelDescriptor::ReduceIntSum(count);
    if (count != 0 && count != amrex::ParallelDescriptor::NProcs()) {
        throw CollectiveError("inconsistent intermediate checks");
    }
    check_intermediate_ = enable;
}

bool FlowState::refresh_trial()
{
    if (!active_) {
        throw std::logic_error("no active trial");
    }
    prepared_ = (!check_intermediate_ || finite_state(mesh_.finestLevel(), *spare_))
                && !synchronize(*spare_, trial_velocity_, true);
    return prepared_;
}

const Field& FlowState::trial_velocity(int lev) const
{
    if (!active_ || !prepared_) {
        throw std::logic_error("refresh the trial before reading velocity");
    }
    return trial_velocity_.at(lev);
}

bool FlowState::finish_trial(bool local_success)
{
    if (!active_) {
        throw std::logic_error("no active trial");
    }

    int ok = local_success ? (prepared_ ? 2 : 1) : 0;
    amrex::ParallelDescriptor::ReduceIntMin(ok);
    const bool accepted = ok == 2 || (ok == 1 && refresh_trial());
    active_ = false;
    if (!accepted) {
        return false;
    }

    previous_.swap(current_);
    current_.swap(spare_);
    velocity_.swap(trial_velocity_);
    return true;
}

} // namespace avwis
