#ifndef AVWIS_GENERAL_PRESSURE_SOLVE_H_
#define AVWIS_GENERAL_PRESSURE_SOLVE_H_

#include "AVWiSGeneralPressureOperator.H"

#include <memory>

enum class GeneralPressureBoundary { Neumann, Dirichlet };
enum class GeneralPressureTangentialStencil { SecondOrder, VWiS };

struct GeneralPressureBoundaryData {
    // Sides are ordered x-low, x-high, y-low, y-high, z-low, z-high.
    // Geometry determines periodicity and supersedes the entries on periodic axes.
    amrex::Array<GeneralPressureBoundary,6> type{};
    // One component on the corresponding complete face layout. A null pointer
    // prescribes zero. Dirichlet data are pressure at the face, with two fresh
    // tangential ghost layers across boxes and periodic seams. Neumann data are
    // outward integrated pressure-gradient flux, including all cross terms.
    amrex::Array<amrex::MultiFab const*,6> value{};
    // At the first and last tangential cell along a physical side, native
    // VWiS takes a one-cell difference of the two face-adjacent pressures.
    GeneralPressureTangentialStencil tangential = GeneralPressureTangentialStencil::SecondOrder;
};

enum class GeneralPressurePreconditioner { Diagonal, NormalLDLT, BoomerAMG, GeometricMG };

struct GeneralPressureSolveOptions {
    int max_iterations = 500;
    amrex::Real relative_tolerance = 1e-10;
    amrex::Real absolute_tolerance = 0;
    GeneralPressurePreconditioner preconditioner = GeneralPressurePreconditioner::Diagonal;
};

struct GeneralPressureSolveResult {
    enum class Status { Converged, Incompatible, Breakdown, IterationLimit };
    Status status = Status::IterationLimit;
    int iterations = 0;
    amrex::Real residual_l2 = 0;
    amrex::Real integrated_compatibility_defect = 0;
    amrex::Real outward_boundary_flux = 0;
    int preconditioner_builds = 0;
    int preconditioner_reuses = 0;
    amrex::Real preconditioner_setup_seconds = 0;
    // Both recovery stages count against the total iteration limit.
    int refinement_iterations = 0;
    int rounding_trials = 0;
    // Only a successful compensated fallback sets these fields.
    bool compensated_increment = false;
    amrex::Real single_residual_l2 = 0;
    amrex::Real residual_limit = 0;
};

// Optional, single-use result of a native pure-Neumann pressure solve.
// The caller supplies an empty object. A compensated success publishes the
// high field through pressure and the normalized low field here, together
// with the synchronized positive face gradient used by the residual audit.
struct VWiSPressureCompensation {
    amrex::MultiFab low;
    amrex::Array<amrex::MultiFab,3> gradient;
};

/** Caller-owned pressure preconditioner. Reuse requires the same domain,
 * spacing, periodicity, layout, physical boundary types and valid face
 * coefficients. Boundary values, cell volume and RHS may change. A workspace
 * belongs to one sequence of solves and must not be used concurrently.
 */
class GeneralPressureWorkspace {
public:
    GeneralPressureWorkspace();
    ~GeneralPressureWorkspace();
    GeneralPressureWorkspace(GeneralPressureWorkspace const&) = delete;
    GeneralPressureWorkspace& operator=(GeneralPressureWorkspace const&) = delete;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    friend GeneralPressureSolveResult solve_general_pressure(
        amrex::MultiFab const&, amrex::MultiFab const&,
        amrex::Array<amrex::MultiFab const*,3> const&, amrex::Geometry const&,
        GeneralPressureBoundaryData const&, GeneralPressureSolveOptions const&,
        amrex::MultiFab&, GeneralPressureWorkspace*, VWiSPressureCompensation*);
};

/** Apply -N G to valid values with prescribed boundary data. Nonperiodic axes
 * require three or more cells. Two corner halos across internal box boundaries
 * and periodic seams must be ready; physical ghost values are never read.
 * The result is integrated and affine when boundary data are inhomogeneous.
 * Coefficients use the same layout and units as apply_general_pressure_operator.
 */
void apply_general_pressure_boundary_operator(
    amrex::MultiFab const& pressure,
    amrex::Array<amrex::MultiFab const*,3> const& coefficients,
    amrex::Geometry const& geometry, GeneralPressureBoundaryData const& boundary,
    amrex::MultiFab& integrated_result);

/** Solve -N G p = integrated_rhs with preconditioned BiCGStab.
 * NormalLDLT factors a symmetric seven-point normal approximation on one
 * MPI rank, requires Eigen at build time, and is limited to 100,000 cells.
 * BoomerAMG builds a distributed multigrid hierarchy when built with hypre.
 * GeometricMG uses a distributed geometric hierarchy with device kernels.
 * An optional workspace retains the preconditioner across solves.
 * Starts from zero. The physical cell volume fixes the volume-weighted zero
 * gauge for systems without Dirichlet boundaries. Input fields remain read-only.
 * The solve checks compatibility in integrated units, including imposed outward
 * pressure-gradient flux, and does not alter the RHS to force compatibility.
 * Relative tolerance is measured against the RHS after subtracting the affine
 * boundary term. Only a converged result overwrites valid destination cells;
 * ghosts are untouched. An empty compensation enables a two-part increment
 * only after scalar recovery fails on a VWiS pure-Neumann solve with budget
 * remaining. Other results leave the compensation empty.
 */
GeneralPressureSolveResult solve_general_pressure(
    amrex::MultiFab const& integrated_rhs, amrex::MultiFab const& cell_volume,
    amrex::Array<amrex::MultiFab const*,3> const& coefficients,
    amrex::Geometry const& geometry, GeneralPressureBoundaryData const& boundary,
    GeneralPressureSolveOptions const& options, amrex::MultiFab& pressure,
    GeneralPressureWorkspace* workspace = nullptr,
    VWiSPressureCompensation* compensation = nullptr);

/** Apply the accepted native pressure increment to valid cell pressure and
 * synchronized predicted face fluxes. The high and low parts and gradient
 * must belong to the same accepted solve; high does not require halos.
 * Predicted may alias its respective corrected face. All other fields are
 * disjoint, finite, and use the corresponding cell and converted face
 * layouts. The impulse is finite and positive.
 */
void apply_compensated_vwis_increment(
    amrex::MultiFab const& high, VWiSPressureCompensation const& compensation,
    amrex::Array<amrex::MultiFab const*,3> const& predicted, amrex::Real impulse,
    amrex::Geometry const& geometry, amrex::Array<amrex::MultiFab*,3> const& corrected,
    amrex::MultiFab& pressure);

/** Fill one physical side with outward pressure-gradient flux needed to
 * transform predicted into target integrated volume flux after correction.
 * Input volume fluxes use the positive logical face direction, as does the
 * correction output. Only the designated side of neumann is written. This
 * imposes normal volumetric flux; tangential velocity conditions belong to
 * the application velocity boundary closure.
 */
void set_general_pressure_neumann_flux(
    amrex::MultiFab const& predicted, amrex::MultiFab const& target,
    amrex::Geometry const& geometry, int direction, bool high,
    amrex::Real dt, amrex::MultiFab& neumann);

/** Write F = F* - dt G(p) on all valid faces using the same pressure closure
 * as the solve. Pressure must have two fresh corner halos. Predicted and
 * corrected may be the same respective face field. Neither may alias metric
 * or boundary data.
 */
void correct_general_pressure_flux(
    amrex::MultiFab const& pressure,
    amrex::Array<amrex::MultiFab const*,3> const& coefficients,
    amrex::Geometry const& geometry, GeneralPressureBoundaryData const& boundary,
    amrex::Array<amrex::MultiFab const*,3> const& predicted, amrex::Real dt,
    amrex::Array<amrex::MultiFab*,3> const& corrected);

#endif
