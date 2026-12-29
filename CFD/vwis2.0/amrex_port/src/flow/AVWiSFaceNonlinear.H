#ifndef AVWIS_FACE_NONLINEAR_H_
#define AVWIS_FACE_NONLINEAR_H_

#include "AVWiSGeneralAdvance.H"

#include <AMReX_iMultiFab.H>
#include <functional>
#include <memory>
#include <vector>

namespace avwis::nonlinear {

using Real = amrex::Real;
using Faces = amrex::Array<amrex::MultiFab,3>;
using FaceOperator = std::function<bool(Faces const&, Faces&)>;

constexpr int max_line_search_trials = 12;

Faces make_faces(Faces const& layout);
void assign(Faces& out, Faces const& in);
void axpy(Faces& out, Real a, Faces const& in);
bool finite(Faces const& x);

// One entry per physical face, including one representative of each periodic
// seam. Arithmetic kernels write all valid copies of the synchronized fields.
class FaceSpace {
public:
    FaceSpace(Faces const& layout, amrex::Periodicity const& period);
    Real dot(Faces const& a, Faces const& b) const;
    Real norm(Faces const& a) const;

private:
    amrex::Array<std::unique_ptr<amrex::iMultiFab>,3> m_owner;
};

// F(x) = x - base - impulse*R(x) with fixed face values, frozen metrics and
// inlet ghosts. Frozen R is quadratic along a homogeneous face direction,
// allowing an exact central difference with a macroscopic perturbation.
// An implicit SGS closure requires a local finite difference. The caller
// supplies scratch for two momentum evaluations and one sample.
bool centered_jacobian(Faces const& x, Faces const& direction, Real perturbation,
                       Real impulse, FaceOperator const& momentum,
                       Faces& sample, Faces& plus, Faces& out);

// On success x is the tested endpoint; the final evaluation leaves any
// operator diagnostics at x. The report records cumulative Krylov iterations
// and every direct residual evaluation, including rejected trial points.
bool newton_gmres(Faces& x, FaceSpace const& space, FaceOperator const& residual,
                  FaceOperator const& jacobian,
                  Real old_scale, GeneralAdvanceOptions const& options,
                  GeneralAdvanceResult& report);

// Restarted type-II Anderson acceleration of the projected fixed-point map.
class Anderson {
public:
    Anderson(Faces const& layout, FaceSpace const& space, int depth);
    // Input step is g-x. Store g before changing it to the next trial point.
    void mix(Faces& g, Faces const& step);

private:
    FaceSpace const& m_space;
    int m_depth;
    bool m_has_previous = false;
    Faces m_previous_g, m_previous_step;
    std::vector<Faces> m_q, m_y;
    std::size_t m_columns = 0;
};

} // namespace avwis::nonlinear

#endif
