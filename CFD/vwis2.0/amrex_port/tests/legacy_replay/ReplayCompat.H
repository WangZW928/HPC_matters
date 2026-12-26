#ifndef AVWIS_REPLAY_COMPAT_H_
#define AVWIS_REPLAY_COMPAT_H_

#include "../legacy_snes/Petsc34Compat.H"
#include <HYPRE.h>
#include <HYPRE_parcsr_ls.h>
#include <HYPRE_parcsr_mv.h>
#include <HYPRE_IJ_mv.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

inline PetscErrorCode PetscOptionsInsertFile(MPI_Comm comm, const char* file, PetscBool required)
{
    return PetscOptionsInsertFile(comm, nullptr, file, required);
}

// Observe the drivers' library return status without replacing either solve.
inline PetscErrorCode replay_snes_solve(SNES snes, Vec rhs, Vec solution)
{
    PetscReal step_tolerance = 0;
    PetscBool set = PETSC_FALSE;
    PetscErrorCode error = PetscOptionsGetReal(nullptr, nullptr, "-replay_snes_step_tolerance",
                                               &step_tolerance, &set);
    PetscReal target = 0;
    PetscBool use_absolute = PETSC_FALSE;
    if (!error) error = PetscOptionsGetReal(nullptr, nullptr, "-replay_snes_absolute_tolerance",
                                            &target, &use_absolute);
    if (!error && (set || use_absolute)) {
        PetscReal absolute, relative, step;
        PetscInt iterations, evaluations;
        error = SNESGetTolerances(snes, &absolute, &relative, &step, &iterations, &evaluations);
        if (!error)
            error = SNESSetTolerances(snes, use_absolute ? target : absolute, relative,
                                      set ? step_tolerance : step, iterations, evaluations);
        if (!error && use_absolute) {
            error = SNESGetTolerances(snes, &absolute, nullptr, nullptr, nullptr, nullptr);
            if (!error) PetscPrintf(PETSC_COMM_WORLD, "REPLAY_SNES_ATOL %.17g\n",
                                    static_cast<double>(absolute));
        }
    }
    if (!error) error = solve_observed_legacy_snes(snes, rhs, solution);
    PetscReal norm = -1;
    if (!error) SNESGetFunctionNorm(snes, &norm);
    PetscPrintf(PETSC_COMM_WORLD, "REPLAY_SNES code=%d reason=%d iterations=%d residual=%.17g\n",
                static_cast<int>(error), static_cast<int>(legacy_snes::reason),
                static_cast<int>(legacy_snes::iterations), static_cast<double>(norm));
    return error;
}
#undef SNESSolve
#define SNESSolve replay_snes_solve

namespace replay_observation {
inline HYPRE_Int preconditioner_error = 0;
inline int failed_preconditioner_calls = 0;
}

inline HYPRE_Int replay_amg_apply(
    HYPRE_Solver solver, HYPRE_ParCSRMatrix matrix, HYPRE_ParVector rhs, HYPRE_ParVector solution)
{
    auto const error = HYPRE_BoomerAMGSolve(solver, matrix, rhs, solution);
    replay_observation::preconditioner_error |= error;
    if (error) ++replay_observation::failed_preconditioner_calls;
    return error;
}
#define HYPRE_BoomerAMGSolve replay_amg_apply

inline HYPRE_Int replay_amg_set_tolerance(HYPRE_Solver solver, HYPRE_Real tolerance)
{
    PetscBool fixed_cycle = PETSC_FALSE;
    PetscOptionsGetBool(nullptr, nullptr, "-replay_amg_fixed_cycle", &fixed_cycle, nullptr);
    return HYPRE_BoomerAMGSetTol(solver, fixed_cycle ? 0 : tolerance);
}
#define HYPRE_BoomerAMGSetTol replay_amg_set_tolerance

struct ReplayPressureObservation {
    double residual = 0;
    double rhs_norm = 0;
    double rhs_sum = 0;
    double pressure_mean = 0;
    HYPRE_BigInt first = 0;
    std::vector<HYPRE_Complex> solution_values;
};

inline ReplayPressureObservation replay_pressure_residual(
    HYPRE_ParCSRMatrix matrix, HYPRE_ParVector rhs, HYPRE_ParVector solution)
{
    // The native fixture uses one rank. Read the actual assembled matrix and
    // vectors to measure the true residual before any subsequent projection.
    HYPRE_BigInt first, last, col_first, col_last;
    HYPRE_ParCSRMatrixGetLocalRange(matrix, &first, &last, &col_first, &col_last);
    auto const count = last - first + 1;
    std::vector<HYPRE_BigInt> indices(count);
    std::iota(indices.begin(), indices.end(), first);
    std::vector<HYPRE_Complex> x(count), b(count);
    HYPRE_ParVectorGetValues(solution, count, indices.data(), x.data());
    HYPRE_ParVectorGetValues(rhs, count, indices.data(), b.data());
    long double residual_sq = 0, rhs_sq = 0, rhs_sum = 0, pressure_sum = 0;
    for (HYPRE_BigInt row = first; row <= last; ++row) {
        HYPRE_Int entries = 0;
        HYPRE_BigInt* cols = nullptr;
        HYPRE_Complex* values = nullptr;
        HYPRE_ParCSRMatrixGetRow(matrix, row, &entries, &cols, &values);
        long double action = 0;
        for (HYPRE_Int e = 0; e < entries; ++e) {
            if (cols[e] < first || cols[e] > last)
                MPI_Abort(PETSC_COMM_WORLD, PETSC_ERR_SUP);
            action += static_cast<long double>(values[e]) * x[cols[e] - first];
        }
        HYPRE_ParCSRMatrixRestoreRow(matrix, row, &entries, &cols, &values);
        long double const value = b[row - first], residual = value - action;
        residual_sq += residual * residual;
        rhs_sq += value * value;
        rhs_sum += value;
        pressure_sum += x[row - first];
    }
    return {static_cast<double>(std::sqrt(residual_sq)), static_cast<double>(std::sqrt(rhs_sq)),
            static_cast<double>(rhs_sum), static_cast<double>(pressure_sum / count),
            first, std::move(x)};
}

class ReplayPressureVector {
public:
    ReplayPressureVector(HYPRE_BigInt first, std::vector<HYPRE_Complex> const& values)
    {
        auto const count = values.size();
        std::vector<HYPRE_BigInt> indices(count);
        std::iota(indices.begin(), indices.end(), first);
        HYPRE_IJVectorCreate(PETSC_COMM_WORLD, first, first + count - 1, &owner);
        HYPRE_IJVectorSetObjectType(owner, HYPRE_PARCSR);
        HYPRE_IJVectorInitialize(owner);
        HYPRE_IJVectorSetValues(owner, count, indices.data(), values.data());
        HYPRE_IJVectorAssemble(owner);
        void* object = nullptr;
        HYPRE_IJVectorGetObject(owner, &object);
        value = static_cast<HYPRE_ParVector>(object);
    }

    ~ReplayPressureVector() { HYPRE_IJVectorDestroy(owner); }
    ReplayPressureVector(ReplayPressureVector const&) = delete;
    ReplayPressureVector& operator=(ReplayPressureVector const&) = delete;

    HYPRE_ParVector value = nullptr;
private:
    HYPRE_IJVector owner = nullptr;
};

inline void replay_center_pressure_guess(
    ReplayPressureObservation& observation, HYPRE_ParVector solution)
{
    for (auto& value : observation.solution_values) value -= observation.pressure_mean;
    ReplayPressureVector centered(observation.first, observation.solution_values);
    HYPRE_ParVectorCopy(centered.value, solution);
}

inline HYPRE_Int replay_gmres(
    HYPRE_Solver solver, HYPRE_ParCSRMatrix matrix, HYPRE_ParVector rhs, HYPRE_ParVector solution)
{
    replay_observation::preconditioner_error = 0;
    replay_observation::failed_preconditioner_calls = 0;
    PetscBool zero_guess = PETSC_FALSE;
    PetscInt retries = 0;
    PetscOptionsGetBool(nullptr, nullptr, "-replay_zero_pressure_guess", &zero_guess, nullptr);
    PetscOptionsGetInt(nullptr, nullptr, "-replay_pressure_retries", &retries, nullptr);
    PetscReal absolute_tolerance = 0;
    PetscOptionsGetReal(nullptr, nullptr, "-replay_pressure_absolute_tolerance",
                        &absolute_tolerance, nullptr);
    if (absolute_tolerance > 0) HYPRE_GMRESSetAbsoluteTol(solver, absolute_tolerance);
    if (zero_guess) HYPRE_ParVectorSetConstantValues(solution, 0);
    auto const previous_error = HYPRE_GetError();
    HYPRE_Int iterations = 0, total_iterations = 0, converged = 0, budget = 0, error = 0;
    HYPRE_Real norm = -1, threshold = 0;
    HYPRE_GMRESGetMaxIter(solver, &budget);
    HYPRE_GMRESGetTol(solver, &threshold);
    ReplayPressureObservation observation;
    int restarts = 0;
    double first_relative = 0, first_mean = 0;
    for (;;) {
        error = HYPRE_ParCSRGMRESSolve(solver, matrix, rhs, solution);
        HYPRE_ParCSRGMRESGetNumIterations(solver, &iterations);
        HYPRE_GMRESGetConverged(solver, &converged);
        HYPRE_ParCSRGMRESGetFinalRelativeResidualNorm(solver, &norm);
        observation = replay_pressure_residual(matrix, rhs, solution);
        total_iterations += iterations;
        if (restarts == 0) {
            first_relative = observation.residual / observation.rhs_norm;
            first_mean = observation.pressure_mean;
        }
        if (error || !converged || observation.residual <= std::max<double>(absolute_tolerance, threshold * observation.rhs_norm) ||
            restarts >= retries || total_iterations >= budget)
            break;
        // Start another Krylov solve on the same A and b. The original
        // pressure gauge removes a constant, so the next initial guess can
        // be recentered without altering the physical equation or source.
        replay_center_pressure_guess(observation, solution);
        HYPRE_GMRESSetMaxIter(solver, budget - total_iterations);
        ++restarts;
    }
    HYPRE_GMRESSetMaxIter(solver, budget);
    PetscPrintf(PETSC_COMM_WORLD,
        "REPLAY_HYPRE code=%d previous_error=%d preconditioner_error=%d failed_preconditioner_calls=%d "
        "converged=%d iterations=%d restarts=%d relative_residual=%.17g true_residual=%.17g "
        "rhs_norm=%.17g rhs_sum=%.17g first_relative=%.17g first_pressure_mean=%.17g\n",
        static_cast<int>(error), static_cast<int>(previous_error),
        static_cast<int>(replay_observation::preconditioner_error),
        replay_observation::failed_preconditioner_calls, static_cast<int>(converged),
        static_cast<int>(total_iterations), restarts, static_cast<double>(norm), observation.residual,
        observation.rhs_norm, observation.rhs_sum, first_relative, first_mean);
    return error;
}
#define HYPRE_ParCSRGMRESSolve replay_gmres

#endif
