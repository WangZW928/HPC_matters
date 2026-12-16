#include "AVWiSFaceNonlinear.H"

#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace avwis::nonlinear {

Faces make_faces(Faces const& layout)
{
    Faces result;
    for (int d = 0; d < 3; ++d) {
        result[d].define(layout[d].boxArray(),layout[d].DistributionMap(),1,0);
    }
    return result;
}

void assign(Faces& out, Faces const& in)
{
    for (int d = 0; d < 3; ++d) amrex::MultiFab::Copy(out[d],in[d],0,0,1,0);
}

void axpy(Faces& out, Real a, Faces const& in)
{
    for (int d = 0; d < 3; ++d) amrex::MultiFab::Saxpy(out[d],a,in[d],0,0,1,0);
}

bool finite(Faces const& x)
{
    for (auto const& f : x) {
        if (!f.is_finite(0,1,0)) return false;
    }
    return true;
}

namespace {
void scale(Faces& x, Real alpha)
{
    for (auto& f : x) f.mult(alpha,0,1,0);
}

Real max_norm(Faces const& x)
{
    Real maximum = 0;
    for (auto const& f : x) maximum = std::max(maximum,f.norm0(0,0,true));
    amrex::ParallelDescriptor::ReduceRealMax(maximum);
    return maximum;
}
}

FaceSpace::FaceSpace(Faces const& layout, amrex::Periodicity const& period)
{
    for (int d = 0; d < 3; ++d) m_owner[d] = layout[d].OwnerMask(period);
}

Real FaceSpace::dot(Faces const& a, Faces const& b) const
{
    amrex::ReduceOps<amrex::ReduceOpSum> reduce;
    amrex::ReduceData<Real> data(reduce);
    using Tuple = decltype(data)::Type;
    for (int d = 0; d < 3; ++d) {
        for (amrex::MFIter mfi(a[d],amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto const left = a[d].const_array(mfi);
            auto const right = b[d].const_array(mfi);
            auto const owner = m_owner[d]->const_array(mfi);
            reduce.eval(mfi.tilebox(),data,[=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept -> Tuple {
                return {owner(i,j,k) ? left(i,j,k)*right(i,j,k) : Real(0)};
            });
        }
    }
    Real inner_product = amrex::get<0>(data.value());
    amrex::ParallelDescriptor::ReduceRealSum(inner_product);
    return inner_product;
}

Real FaceSpace::norm(Faces const& a) const
{
    return std::sqrt(dot(a,a));
}

bool centered_jacobian(Faces const& x, Faces const& direction, Real perturbation,
                       Real impulse, FaceOperator const& momentum,
                       Faces& sample, Faces& plus, Faces& out)
{
    if (!(perturbation > 0) || !std::isfinite(perturbation)) return false;
    assign(sample,x);
    axpy(sample,perturbation,direction);
    if (!momentum(sample,plus)) return false;
    assign(sample,x);
    axpy(sample,-perturbation,direction);
    if (!momentum(sample,out)) return false;
    for (int d = 0; d < 3; ++d) amrex::MultiFab::Subtract(plus[d],out[d],0,0,1,0);
    assign(out,direction);
    axpy(out,-0.5*impulse/perturbation,plus);
    return finite(out);
}

namespace {

// Small Hessenberg systems and Givens rotations reside on the host. Only
// global scalar inner products cross the device boundary.
class Gmres {
public:
    Gmres(Faces const& layout, FaceSpace const& space, int restart);
    bool solve(FaceOperator const& apply, Faces const& residual, Faces& correction,
               Real tolerance, int max_iterations, int& iterations);

private:
    Real orthogonalize(int col);
    Real rotate(int col);
    bool update(int columns, Faces& correction);

    FaceSpace const& m_space;
    int m_restart;
    Faces m_work;
    std::vector<Faces> m_basis;
    std::vector<std::vector<Real>> m_h;  // Column-major upper Hessenberg.
    std::vector<Real> m_cs, m_sn, m_rhs;
};

Gmres::Gmres(Faces const& layout, FaceSpace const& space, int restart)
    : m_space(space), m_restart(restart), m_work(make_faces(layout)),
      m_h(restart,std::vector<Real>(restart+1)), m_cs(restart), m_sn(restart),
      m_rhs(restart+1)
{
    m_basis.reserve(restart+1);
    for (int i = 0; i <= restart; ++i) m_basis.push_back(make_faces(layout));
}

Real Gmres::orthogonalize(int col)
{
    auto& h = m_h[col];
    Real const initial_norm = m_space.norm(m_work);
    for (int row = 0; row <= col; ++row) {
        h[row] = m_space.dot(m_work,m_basis[row]);
        axpy(m_work,-h[row],m_basis[row]);
    }
    Real norm = m_space.norm(m_work);
    // Reorthogonalize when the first pass loses significant digits to
    // cancellation, including at an exact Krylov breakdown.
    if (norm < 0.5*initial_norm) {
        for (int row = 0; row <= col; ++row) {
            Real const remainder = m_space.dot(m_work,m_basis[row]);
            h[row] += remainder;
            axpy(m_work,-remainder,m_basis[row]);
        }
        norm = m_space.norm(m_work);
    }
    h[col+1] = norm;
    return norm;
}

Real Gmres::rotate(int col)
{
    auto& h = m_h[col];
    for (int row = 0; row < col; ++row) {
        Real const top = m_cs[row]*h[row]+m_sn[row]*h[row+1];
        h[row+1] = -m_sn[row]*h[row]+m_cs[row]*h[row+1];
        h[row] = top;
    }
    Real const diagonal = std::hypot(h[col],h[col+1]);
    if (!(diagonal > 0) || !std::isfinite(diagonal)) return diagonal;
    m_cs[col] = h[col]/diagonal;
    m_sn[col] = h[col+1]/diagonal;
    h[col] = diagonal;
    m_rhs[col+1] = -m_sn[col]*m_rhs[col];
    m_rhs[col] *= m_cs[col];
    return diagonal;
}

bool Gmres::update(int columns, Faces& correction)
{
    for (int row = columns-1; row >= 0; --row) {
        Real coefficient = m_rhs[row]/m_h[row][row];
        if (!std::isfinite(coefficient)) return false;
        for (int i = 0; i < row; ++i) m_rhs[i] -= coefficient*m_h[row][i];
        axpy(correction,coefficient,m_basis[row]);
    }
    return true;
}

bool Gmres::solve(FaceOperator const& apply, Faces const& residual, Faces& correction,
                  Real tolerance, int max_iterations, int& iterations)
{
    for (auto& field : correction) field.setVal(0);
    assign(m_work,residual);
    scale(m_work,-1);
    int spent = 0;
    for (;;) {
        Real const beta = m_space.norm(m_work);
        if (!std::isfinite(beta)) return false;
        if (beta <= tolerance) return true;
        if (spent == max_iterations) return false;
        assign(m_basis.front(),m_work);
        scale(m_basis.front(),1/beta);
        m_rhs.front() = beta;
        int columns = 0;
        while (columns < m_restart && spent < max_iterations) {
            ++spent;
            ++iterations;
            if (!apply(m_basis[columns],m_work)) return false;
            Real const remaining = orthogonalize(columns);
            Real const diagonal = rotate(columns);
            if (!(diagonal > 0) || !std::isfinite(diagonal) || !std::isfinite(remaining)) return false;
            ++columns;
            if (std::abs(m_rhs[columns]) <= tolerance ||
                remaining <= std::numeric_limits<Real>::epsilon()*diagonal) break;
            assign(m_basis[columns],m_work);
            scale(m_basis[columns],1/remaining);
        }
        if (!update(columns,correction) || !apply(correction,m_work)) return false;
        // Check the actual residual after every restart, including a
        // convergence estimate or happy breakdown within the restart.
        axpy(m_work,1,residual);
        scale(m_work,-1);
    }
}
}

bool newton_gmres(Faces& x, FaceSpace const& space, FaceOperator const& residual,
                  FaceOperator const& jacobian,
                  Real old_scale, GeneralAdvanceOptions const& options,
                  GeneralAdvanceResult& report)
{
    if (options.max_iterations == 0) return false;
    auto r = make_faces(x);
    auto step = make_faces(x);
    auto trial = make_faces(x);
    auto trial_r = make_faces(x);
    ++report.nonlinear_evaluations;
    if (!residual(x,r)) return false;
    Real norm = space.norm(r);
    report.initial_residual_l2 = report.final_residual_l2 = norm;
    auto const acceptable = [&](Faces const& endpoint, Real error, Real l2) {
        Real const scale = std::max(old_scale,max_norm(endpoint));
        return std::isfinite(l2) && error <= options.absolute_tolerance+options.relative_tolerance*scale &&
            l2 <= options.absolute_tolerance+options.relative_tolerance*report.initial_residual_l2;
    };
    int const restart = std::min(options.krylov_restart,options.max_linear_iterations);
    std::unique_ptr<Gmres> gmres;
    for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
        report.iterations = iteration;
        report.fixed_point_error = report.momentum_defect = max_norm(r);
        report.final_residual_l2 = norm;
        if (acceptable(x,report.momentum_defect,norm)) return true;
        if (!std::isfinite(norm)) return false;
        if (!gmres) gmres = std::make_unique<Gmres>(x,space,restart);

        // Tighten the inexact-Newton forcing as the nonlinear residual
        // contracts. Cap it from below to avoid oversolving the linearization.
        Real const forcing = std::clamp(Real(0.1)*norm/report.initial_residual_l2,Real(1e-3),Real(0.1));
        if (!gmres->solve(jacobian,r,step,forcing*norm,options.max_linear_iterations,
                          report.linear_iterations)) {
            report.status = GeneralAdvanceResult::Status::LinearFailure;
            return false;
        }
        bool accepted = false;
        Real alpha = 1;
        for (int trial_id = 0; trial_id < max_line_search_trials; ++trial_id) {
            assign(trial,x);
            axpy(trial,alpha,step);
            ++report.nonlinear_evaluations;
            if (residual(trial,trial_r)) {
                Real const trial_norm = space.norm(trial_r);
                // Sufficient decrease of the independently evaluated
                // residual is required before publishing the next iterate.
                if (trial_norm <= (1-Real(1e-4)*alpha)*norm) {
                    std::swap(x,trial);
                    std::swap(r,trial_r);
                    norm = trial_norm;
                    accepted = true;
                    break;
                }
            }
            ++report.rejected_steps;
            alpha *= 0.5;
        }
        if (!accepted) {
            report.status = GeneralAdvanceResult::Status::LineSearchFailure;
            return false;
        }
        report.fixed_point_error = report.momentum_defect = max_norm(r);
        report.final_residual_l2 = norm;
        if (acceptable(x,report.momentum_defect,norm)) return true;
    }
    return false;
}

Anderson::Anderson(Faces const& layout, FaceSpace const& space, int depth)
    : m_space(space), m_depth(depth), m_previous_g(make_faces(layout)),
      m_previous_step(make_faces(layout))
{
    m_q.reserve(depth);
    m_y.reserve(depth);
}

void Anderson::mix(Faces& g, Faces const& step)
{
    if (m_has_previous) {
        // Build paired bases for delta(g-x) and delta(g). Transform both
        // with the same QR operations, so the least squares solution
        // needs only the projection of the current residual onto Q.
        if (m_columns == static_cast<std::size_t>(m_depth)) m_columns = 0;
        if (m_columns == m_q.size()) {
            m_q.push_back(make_faces(step));
            m_y.push_back(make_faces(step));
        }
        auto& q = m_q[m_columns];
        auto& y = m_y[m_columns];
        assign(q,step);
        axpy(q,-1,m_previous_step);
        assign(y,g);
        axpy(y,-1,m_previous_g);
        Real const original_norm = m_space.norm(q);
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t i = 0; i < m_columns; ++i) {
                Real const coefficient = m_space.dot(q,m_q[i]);
                axpy(q,-coefficient,m_q[i]);
                axpy(y,-coefficient,m_y[i]);
            }
        }
        Real const norm = m_space.norm(q);
        if (norm > std::sqrt(std::numeric_limits<Real>::epsilon())*original_norm &&
            std::isfinite(norm)) {
            scale(q,1/norm);
            scale(y,1/norm);
            ++m_columns;
        }
    }
    assign(m_previous_g,g);
    assign(m_previous_step,step);
    m_has_previous = true;
    for (std::size_t i = 0; i < m_columns; ++i) {
        Real const coefficient = m_space.dot(step,m_q[i]);
        axpy(g,-coefficient,m_y[i]);
    }
}

} // namespace avwis::nonlinear
