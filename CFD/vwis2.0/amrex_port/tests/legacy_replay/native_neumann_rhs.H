#ifndef AVWIS_REPLAY_NATIVE_NEUMANN_RHS_H_
#define AVWIS_REPLAY_NATIVE_NEUMANN_RHS_H_

#include "ReplayCompat.H"
#include "native_stage.H"

#include <limits>

inline void replay_write_pressure_rhs(const char* label, PetscInt ti,
                                      std::vector<HYPRE_Complex> const& values)
{
    const auto check = [](PetscErrorCode error) { CHKERRABORT(PETSC_COMM_WORLD, error); };
    Vec snapshot;
    check(VecCreateSeq(PETSC_COMM_SELF, values.size(), &snapshot));
    PetscScalar* data = nullptr;
    check(VecGetArray(snapshot, &data));
    std::copy(values.begin(), values.end(), data);
    check(VecRestoreArray(snapshot, &data));
    replay_write_stage(label, ti, snapshot);
    check(VecDestroy(&snapshot));
}

// Project the constant component only in the separately built full NASA
// Neumann fixture. Keep its original vector for the raw true-residual check.
inline HYPRE_Int replay_project_neumann_rhs(
    HYPRE_Solver solver, HYPRE_ParCSRMatrix matrix, HYPRE_ParVector rhs,
    HYPRE_ParVector solution, PetscInt ti, PetscReal dt, PetscReal coefficient,
    PetscReal st, bool channel_boundary)
{
    PetscBool enabled = PETSC_FALSE;
    CHKERRABORT(PETSC_COMM_WORLD,
        PetscOptionsGetBool(nullptr, nullptr, "-replay_project_neumann_rhs", &enabled, nullptr));
    int ranks = 0;
    MPI_Comm_size(PETSC_COMM_WORLD, &ranks);
    if (!enabled || !channel_boundary || ranks != 1 || st != 1 ||
        !std::isfinite(dt) || dt <= 0 || (coefficient != 1 && coefficient != 1.5)) {
        PetscPrintf(PETSC_COMM_WORLD, "REPLAY_NEUMANN_RHS requires the opted-in single-rank full Neumann channel\n");
        MPI_Abort(PETSC_COMM_WORLD, PETSC_ERR_ARG_INCOMP);
    }

    HYPRE_BigInt first, last, first_col, last_col;
    auto const range_error = HYPRE_ParCSRMatrixGetLocalRange(matrix, &first, &last, &first_col, &last_col);
    if (range_error || first != first_col || last != last_col || last <= first ||
        last - first >= std::numeric_limits<HYPRE_Int>::max()) {
        MPI_Abort(PETSC_COMM_WORLD, PETSC_ERR_ARG_INCOMP);
    }
    HYPRE_Int const count = static_cast<HYPRE_Int>(last - first + 1);
    std::vector<HYPRE_BigInt> indices(count);
    std::iota(indices.begin(), indices.end(), first);
    std::vector<HYPRE_Complex> values(count);
    if (HYPRE_ParVectorGetValues(rhs, count, indices.data(), values.data()))
        MPI_Abort(PETSC_COMM_WORLD, PETSC_ERR_ARG_INCOMP);

    long double sum = 0, norm1 = 0;
    for (auto const entry : values) {
        sum += entry;
        norm1 += std::abs(entry);
    }
    constexpr double throughflow = 5.0; // Prescribed and checked by the full NASA seed.
    long double const compatibility_bound = 64 * std::numeric_limits<double>::epsilon() *
        (norm1 + throughflow * coefficient / dt);
    if (!std::isfinite(sum) || !std::isfinite(norm1) || std::abs(sum) > compatibility_bound) {
        PetscPrintf(PETSC_COMM_WORLD,
                    "REPLAY_NEUMANN_RHS_REJECTED ti=%d raw_sum=%.17g compatibility_bound=%.17g\n",
                    static_cast<int>(ti), static_cast<double>(sum), static_cast<double>(compatibility_bound));
        MPI_Abort(PETSC_COMM_WORLD, PETSC_ERR_ARG_INCOMP);
    }

    replay_write_pressure_rhs("pressure-rhs-raw", ti, values);
    double const mean = static_cast<double>(sum / count);
    for (auto& entry : values) entry -= mean;
    replay_write_pressure_rhs("pressure-rhs-projected", ti, values);
    ReplayPressureVector projected(first, values);
    auto const status = replay_gmres(solver, matrix, projected.value, solution);
    auto const raw = replay_pressure_residual(matrix, rhs, solution);
    auto const centered = replay_pressure_residual(matrix, projected.value, solution);
    PetscPrintf(PETSC_COMM_WORLD,
                "REPLAY_NEUMANN_RHS ti=%d count=%d raw_sum=%.17g raw_rhs_l2=%.17g raw_rhs_l1=%.17g "
                "compatibility_bound=%.17g removed_mean=%.17g projected_sum=%.17g projected_rhs_l2=%.17g "
                "raw_true_residual=%.17g projected_true_residual=%.17g\n",
                static_cast<int>(ti), static_cast<int>(count), raw.rhs_sum, raw.rhs_norm,
                static_cast<double>(norm1), static_cast<double>(compatibility_bound), mean,
                centered.rhs_sum, centered.rhs_norm, raw.residual, centered.residual);
    return status;
}

#endif
