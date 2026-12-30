#include "state/FlowState.H"
#include "execution/Collective.H"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace avwis {
namespace {

namespace pd = amrex::ParallelDescriptor;
using I = amrex::IntVect;
using V = amrex::RealVect;
using Field = amrex::MultiFab;

// The fine BoxArray was split on coarse cell boundaries. First restrict on
// its owners, then let ParallelCopy transfer just the covered coarse indices.
void restrict_level(const Metrics& metrics, const LevelFields& fine, LevelFields& tmp,
                    LevelFields& coarse)
{
    for (amrex::MFIter it(tmp.pressure); it.isValid(); ++it) {
        const auto out = tmp.pressure.array(it);
        const auto src = fine.pressure.const_array(it);
        const auto m = metrics.view(it);
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            double sum = 0., volume = 0.;
            for (int b = 0; b < 8; ++b) {
                const I p(2*i+(b&1), 2*j+((b>>1)&1), 2*k+((b>>2)&1));
                const double dv = m.volume(p);
                sum += dv*src(p);
                volume += dv;
            }
            out(i,j,k) = sum/volume;
        });
    }
    coarse.pressure.ParallelCopy(tmp.pressure,0,0,1);
    for (int d = 0; d < 3; ++d) {
        const auto a = I::TheDimensionVector((d+1)%3);
        const auto b = I::TheDimensionVector((d+2)%3);
        for (amrex::MFIter it(tmp.flux[d]); it.isValid(); ++it) {
            const auto out = tmp.flux[d].array(it);
            const auto src = fine.flux[d].const_array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                const I p(2*i,2*j,2*k);
                out(i,j,k) = src(p)+src(p+a)+src(p+b)+src(p+a+b);
            });
        }
        coarse.flux[d].ParallelCopy(tmp.flux[d],0,0,1);
    }
}

void initialize(const Hierarchy& mesh, int lev, LevelFields& fields, V u, double pressure)
{
    // Leave physical and coarse-fine ghosts visibly invalid until a boundary
    // operator supplies them. FillBoundary handles same-level and periodic data.
    const double missing = std::numeric_limits<double>::quiet_NaN();
    fields.pressure.setBndry(missing);
    fields.pressure.setVal(pressure,0,1,0);
    for (int d = 0; d < 3; ++d) {
        fields.flux[d].setBndry(missing);
        for (amrex::MFIter it(fields.flux[d]); it.isValid(); ++it) {
            const auto m = mesh.metrics(lev).view(it);
            const auto q = fields.flux[d].array(it);
            amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                q(i,j,k) = u.dotProduct(m.area(d,I(i,j,k)));
            });
        }
    }
}

void reconstruct(const Metrics& metrics, const LevelFields& fields, Field& velocity)
{
    for (amrex::MFIter it(velocity); it.isValid(); ++it) {
        const auto m = metrics.view(it);
        const auto out = velocity.array(it);
        amrex::GpuArray<amrex::Array4<const double>,3> faces;
        for (int d = 0; d < 3; ++d) { faces[d] = fields.flux[d].const_array(it); }
        amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            const I p(i,j,k);
            V q;
            for (int d = 0; d < 3; ++d) {
                q[d] = 0.5*(faces[d](p)+faces[d](p+I::TheDimensionVector(d)));
            }
            // VWiS averages opposite fluxes. Use the matching average area
            // rows so that a constant Cartesian velocity is reconstructed exactly.
            const V a = m.row(0,p), b = m.row(1,p), c = m.row(2,p);
            const V bc = b.crossProduct(c);
            const double det = a.dotProduct(bc);
            const V u = (q[0]*bc + q[1]*c.crossProduct(a) + q[2]*a.crossProduct(b))/det;
            for (int d = 0; d < 3; ++d) { out(p,d) = u[d]; }
        });
    }
}

} // namespace

LevelFields::LevelFields(const amrex::BoxArray& cells, const amrex::DistributionMapping& owners,
                         int ghosts)
    : pressure(cells, owners, 1, ghosts)
{
    for (int d = 0; d < 3; ++d) {
        flux[d].define(amrex::convert(cells,I::TheDimensionVector(d)),owners,1,ghosts);
    }
}

Snapshot::Snapshot(const Hierarchy& mesh, int ghosts)
{
    if (ghosts < 0) { throw std::invalid_argument("negative ghost width"); }
    for (int lev = 0; lev <= mesh.finestLevel(); ++lev) {
        fields_.emplace_back(mesh.boxArray(lev), mesh.DistributionMap(lev), ghosts);
    }
}

FlowState::FlowState(const Hierarchy& mesh, Point velocity, double pressure, int ghosts)
    : mesh_(mesh), ghosts_(ghosts), current_(std::make_unique<Snapshot>(mesh,ghosts)),
      velocity_(mesh.finestLevel()+1), fresh_(mesh.finestLevel()+1,false)
{
    if (mesh.finestLevel() == 1) {
        restricted_ = std::make_unique<LevelFields>(amrex::coarsen(mesh.boxArray(1),2),
                                                    mesh.DistributionMap(1),0);
    }
    const V u(velocity[0],velocity[1],velocity[2]);
    for (int lev = 0; lev <= mesh.finestLevel(); ++lev) {
        initialize(mesh,lev,current_->fields_[lev],u,pressure);
    }
    synchronize(*current_);
    if (!finite(*current_)) { throw CollectiveError("nonfinite initial state"); }
}

void FlowState::synchronize(Snapshot& state)
{
    for (int lev = mesh_.finestLevel(); lev >= 0; --lev) {
        auto& fields = state.fields_[lev];
        const auto period = mesh_.Geom(lev).periodicity();
        if (lev == 0 && restricted_) {
            restrict_level(mesh_.metrics(1), state.level(1), *restricted_, fields);
        }
        fields.pressure.FillBoundary(period);
        for (auto& q : fields.flux) {
            q.OverrideSync(period);
            q.FillBoundary(period);
        }
    }
}

const Field& FlowState::velocity(int lev) const
{
    auto& u = velocity_.at(lev);
    if (!fresh_[lev]) {
        if (!u.isDefined()) { u.define(mesh_.boxArray(lev),mesh_.DistributionMap(lev),3,0); }
        reconstruct(mesh_.metrics(lev),current_->level(lev),u);
        fresh_[lev] = true;
    }
    return u;
}

void FlowState::begin_trial(double dt, double pressure_time)
{
    if (active_) { throw std::logic_error("a trial is already active"); }
    const auto& now = current_->clock();
    const double next = now.time + dt;
    double args[]{dt,pressure_time};
    pd::Bcast(args,2,pd::IOProcessorNumber());
    int bad = !(dt > 0. && next > now.time && std::isfinite(next) && std::isfinite(pressure_time)
                && args[0] == dt && args[1] == pressure_time);
    pd::ReduceIntMax(bad);
    if (bad) { throw CollectiveError("invalid or inconsistent trial times"); }
    if (!spare_) { spare_ = std::make_unique<Snapshot>(mesh_,ghosts_); }
    spare_->clock_ = {now.step+1,next,dt,pressure_time};
    for (int lev = 0; lev <= mesh_.finestLevel(); ++lev) {
        const auto& src = current_->level(lev);
        auto& dst = spare_->fields_[lev];
        Field::Copy(dst.pressure,src.pressure,0,0,1,ghosts_);
        for (int d = 0; d < 3; ++d) { Field::Copy(dst.flux[d],src.flux[d],0,0,1,ghosts_); }
    }
    active_ = true;
}

LevelFields& FlowState::trial(int lev)
{
    if (!active_) { throw std::logic_error("no active trial"); }
    return spare_->fields_.at(lev);
}

bool FlowState::finite(const Snapshot& state) const
{
    int ok = 1;
    for (const auto& fields : state.fields_) {
        ok &= fields.pressure.is_finite(0,1,0,true);
        for (const auto& q : fields.flux) { ok &= q.is_finite(0,1,0,true); }
    }
    pd::ReduceIntMin(ok);
    return ok != 0;
}

bool FlowState::finish_trial(bool local_success)
{
    if (!active_) { throw std::logic_error("no active trial"); }
    active_ = false;
    int ok = local_success;
    pd::ReduceIntMin(ok);
    if (!ok || !finite(*spare_)) { return false; }
    synchronize(*spare_);
    if (restricted_ && !finite(*spare_)) { return false; }
    previous_.swap(current_);
    current_.swap(spare_);
    std::fill(fresh_.begin(),fresh_.end(),false);
    return true;
}

} // namespace avwis
