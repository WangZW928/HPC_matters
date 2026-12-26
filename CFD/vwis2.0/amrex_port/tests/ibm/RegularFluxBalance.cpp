// Controlled static-wall experiment on the same geometry as RegularFluxStage.
#include "RegularFluxDiagnostic.H"
#include <AMReX_ParmParse.H>

namespace {
using Views = amrex::GpuArray<amrex::Array4<double const>,3>;
struct Change {
    int iterations = 0;
    double residual = 0;
    Vec regular_impulse{};
    Vec layer_impulse{};
    double peak_change = 0;
};

// B sums outward integrated fluxes over forced cells, excluding faces
// touching a solid. On a cube grid the minimum L2 change of open face
// fluxes under B q'=0 is q'=q-B^T lambda, (B B^T) lambda = B q.
// This multiplier has dimensions of volume/time. It is not a pressure.
Change constrain(amrex::Geometry const& grid, MultiFab const& tags, Faces& q)
{
    auto const& cells = tags.boxArray();
    auto const& mapping = tags.DistributionMap();
    double const h = grid.CellSize(0), volume = h*h*h;
    MultiFab rhs(cells,mapping,2,0), defect(cells,mapping,1,0);
    MultiFab a(cells,mapping,1,1), b(cells,mapping,1,1);
    a.setVal(0);
    b.setVal(0);
    for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const t = tags.const_array(mfi);
        auto const r = rhs.array(mfi);
        Views const f{q[0].const_array(mfi),q[1].const_array(mfi),q[2].const_array(mfi)};
        amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
            IntVect const c(i,j,k);
            if (t(c) != forced_cell) return;
            double sum = 0;
            int open = 0;
            for (int d=0; d<3; ++d) {
                auto lo = c, hi = c;
                --lo[d]; ++hi[d];
                if (t(lo) != solid_cell) { sum -= f[d](c); ++open; }
                if (t(hi) != solid_cell) { sum += f[d](hi); ++open; }
            }
            r(c,0) = sum;
            r(c,1) = open;
        });
    }
    Change change;
    auto* old = &a;
    auto* next = &b;
    for (int pass=1; ; ++pass) {
        old->FillBoundary(grid.periodicity());
        for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
            auto const t = tags.const_array(mfi);
            auto const r = rhs.const_array(mfi);
            auto const v = old->const_array(mfi);
            auto const w = next->array(mfi);
            auto const e = defect.array(mfi);
            amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                IntVect const c(i,j,k);
                e(c) = 0;
                if (t(c) != forced_cell) return;
                double rhs_value = r(c,0);
                for (int d=0; d<3; ++d) {
                    auto lo = c, hi = c;
                    --lo[d]; ++hi[d];
                    rhs_value += v(lo)+v(hi);
                }
                e(c) = r(c,1) > 0 ? (rhs_value-r(c,1)*v(c))/volume : 1.e30;
                w(c) = r(c,1) > 0 ? rhs_value/r(c,1) : 0;
            });
        }
        if (pass%8 == 0) {
            require(defect.is_finite(0,1,0),"nonfinite forced continuity defect");
            change.residual = defect.norm0();
            change.iterations = pass-1;
            if (change.residual < 5.e-13) break;
            require(pass < 384,"forced-layer projection did not converge");
        }
        std::swap(old,next);
    }
    Faces delta;
    for (int d=0; d<3; ++d) {
        delta[d].define(q[d].boxArray(),mapping,1,0);
        int const hi = grid.Domain().bigEnd(d)+1;
        for (amrex::MFIter mfi(q[d]); mfi.isValid(); ++mfi) {
            auto const t = tags.const_array(mfi);
            auto const lambda = old->const_array(mfi);
            auto const f = q[d].array(mfi);
            auto const df = delta[d].array(mfi);
            amrex::ParallelFor(mfi.validbox(),[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
                IntVect const r(i,j,k);
                df(r) = 0;
                if (d != 2 && (r[d] == 0 || r[d] == hi)) return;
                auto l = r;
                --l[d];
                if (t(l) != forced_cell && t(r) != forced_cell) return;
                double const new_flux = t(l) == solid_cell || t(r) == solid_cell ? 0. :
                                        f(r)-(lambda(l)-lambda(r));
                df(r) = new_flux-f(r);
                f(r) = new_flux;
            });
        }
        q[d].OverrideSync(grid.periodicity());
        change.peak_change = std::max(change.peak_change,delta[d].norm0());
    }
    // Momentum change inferred from adjacent face averages. The regular
    // change enters recovery. Forced velocities still use IBM interpolation,
    // so their face estimate is a separate diagnostic, never a wall load.
    MultiFab moment(cells,mapping,6,0);
    for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
        auto const t = tags.const_array(mfi);
        auto const m = moment.array(mfi);
        Views const df{delta[0].const_array(mfi),delta[1].const_array(mfi),delta[2].const_array(mfi)};
        amrex::ParallelFor(mfi.validbox(),3,[=] AMREX_GPU_DEVICE(int i,int j,int k,int d) noexcept {
            IntVect const c(i,j,k);
            auto hi = c;
            ++hi[d];
            double const value = .5*h*(df[d](c)+df[d](hi));
            m(c,d) = t(c) == regular_cell ? value : 0;
            m(c,3+d) = t(c) == forced_cell ? value : 0;
        });
    }
    for (int d=0; d<3; ++d) {
        change.regular_impulse[d] = moment.sum(d);
        change.layer_impulse[d] = moment.sum(3+d);
    }
    return change;
}

struct State {
    MultiFab u, p;
    Faces q;
    State(amrex::BoxArray const& cells, amrex::DistributionMapping const& dm)
        : u(cells,dm,3,2), p(cells,dm,1,1) {}
};

void trial(std::string const& mode, bool corner, bool balance, bool centered,
           std::ostream& out, int diameter = 8)
{
    Cylinder const model(diameter);
    auto const& grid = model.grid;
    auto const& cells = model.cells;
    auto const& mapping = model.mapping;
    auto const& mesh = model.mesh;
    AdvanceOptions options;
    options.legacy_regular = options.legacy_cn = options.regular_refresh = true;
    options.regular_symmetry = centered;
    Advance flow(grid,cells,mapping,mesh,options);
    auto const init = flow.initialize(dt);
    auto const& tags = flow.tags();
    State a(cells,mapping), b(cells,mapping);
    auto* old = &a;
    auto* next = &b;
    old->u.setVal(0); // Native exterior padding for the seed-only corner.
    MultiFab rhs(cells,mapping,3,1), candidate(cells,mapping,3,1);
    for (int k=0; k<=24; ++k) {
        copy(next->q,k ? old->q : flow.flux());
        MultiFab::Copy(next->u,k ? old->u : flow.velocity(),0,0,3,1);
        if (k) {
            auto const s = detail::initialize_regular(grid,tags,next->q,next->u,mesh);
            require(s.rejected == init.regular_rejected_stencils && s.rejected+s.triangles == init.forced,
                    "mismatched interpolation");
        }
        auto const raw = observe(grid,tags,next->q);
        auto const change = balance ? constrain(grid,tags,next->q) : Change{};
        auto const fixed = observe(grid,tags,next->q);
        AdvanceReport cn{};
        if (k) {
            detail::predict_regular_cn(grid,tags,old->q,old->u,old->p,k == 1,options,dt,
                                       rhs,candidate,next->q,next->u,cn);
        }
        auto const before = observe(grid,tags,next->q);
        next->p.setVal(0);
        auto const budget = detail::project_regular(grid,tags,next->q,next->p,dt,
            options.projection_tolerance,options.projection_max_iterations);
        if (k) MultiFab::Add(next->p,old->p,0,0,1,0);
        next->p.FillBoundary(grid.periodicity());
        detail::recover_regular(grid,tags,next->q,next->u);
        // Preserve the inlet history. Only the low-y / high-x corner uses
        // the native padded input when corner=false at startup.
        detail::regular_cn_halos(grid,next->u,old->u,options.inlet_velocity,!k,!k,corner);
        auto const post = observe(grid,tags,next->q);
        auto const force = legacy_face_loads(grid,{0,0,.25},tags,next->u,next->p,options.viscosity).cartesian;
        auto const& r = budget.projection;
        out << mode << ',' << k << ',' << k*dt << ',' << raw.regular_div << ',' << raw.forced_div
            << ',' << raw.wall << ',' << fixed.regular_div << ',' << fixed.forced_div << ','
            << fixed.interface_abs << ',' << fixed.near_asymmetry << ',' << before.regular_div
            << ',' << before.asymmetry << ',' << before.exit_asymmetry << ',' << post.regular_div
            << ',' << post.forced_div << ',' << post.wall << ',' << post.interface_abs << ','
            << post.asymmetry << ',' << post.near_asymmetry << ',' << post.exit_asymmetry << ','
            << r.initial_divergence << ',' << r.divergence << ',' << r.wall_flux_error << ','
            << r.inlet_flux << ',' << r.outlet_flux << ',' << budget.net_before_solve << ','
            << cn.momentum_iterations << ',' << cn.momentum_residual << ',' << change.iterations
            << ',' << change.residual << ',' << change.peak_change;
        for (auto const& v : {force.pressure_force,force.viscous_force,change.regular_impulse,
                              change.layer_impulse}) {
            for (double x : v) out << ',' << x;
        }
        out << '\n';
        if (!k) next->p.setVal(0); // Record the initial impulse before clearing pressure history.
        std::swap(old,next);
    }
}
} // namespace

int main(int argc, char** argv)
{
    amrex::Initialize(argc,argv);
    int failed = 0;
    try {
        std::ostringstream out;
        out << std::setprecision(17)
            << "mode,step,time,raw_div,raw_forced,raw_wall,fixed_div,fixed_forced,fixed_interface,"
            << "fixed_near_asymmetry,predict_div,predict_asymmetry,predict_exit,post_div,post_forced,"
            << "post_wall,post_interface,post_asymmetry,post_near,post_exit,after_repair,divergence,"
            << "wall_flux_error,inlet,outlet,net,cn_iterations,cn_residual,balance_iterations,"
            << "balance_residual,peak_change";
        for (auto const* group : {"pressure","viscous","regular_impulse","layer_impulse"}) {
            for (char d : std::string("xyz")) out << ',' << group << '_' << d;
        }
        out << '\n';
        int diameter = 8;
        amrex::ParmParse("study").query("diameter",diameter);
        require(diameter == 8 || diameter == 12 || diameter == 18,"unknown cylinder refinement level");
        trial("control",false,false,false,out,diameter);
        if (diameter == 8) {
            trial("corner",true,false,false,out);
            trial("layer",false,true,false,out);
            trial("both",true,true,false,out);
            trial("centered",true,false,true,out);
        }
        trial("combined",true,true,true,out,diameter);
        if (amrex::ParallelDescriptor::IOProcessor()) {
            std::ofstream stream("balance.csv");
            stream << out.str();
            stream.close();
            failed = stream.fail();
        }
        amrex::ParallelDescriptor::ReduceIntMax(failed);
    } catch (std::exception const& e) {
        amrex::Print() << "Static wall balance failed: " << e.what() << '\n';
        failed = 1;
    }
    amrex::Finalize();
    return failed;
}
