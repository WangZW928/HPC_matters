#ifndef AVWIS_FULL_NATIVE_PRESSURE_H_
#define AVWIS_FULL_NATIVE_PRESSURE_H_

#include "ReplayCompat.H"

#include <Eigen/Sparse>
#include <Eigen/SparseLU>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

// A single-rank diagnostic for the native Neumann system. A uniform border
// and a zero-mean constraint expose the right-hand-side compatibility error
// without altering the matrix or source used in the residual check.
inline HYPRE_Int full_native_direct_pressure(
    HYPRE_Solver solver, HYPRE_ParCSRMatrix matrix,
    HYPRE_ParVector rhs, HYPRE_ParVector solution)
{
    constexpr HYPRE_Int failure = HYPRE_ERROR_CONV;
    int ranks = 0;
    MPI_Comm_size(PETSC_COMM_WORLD, &ranks);
    if (ranks != 1) {
        PetscPrintf(PETSC_COMM_WORLD, "REPLAY_NATIVE_DIRECT requires exactly one rank\n");
        return failure;
    }

    using SparseMatrix = Eigen::SparseMatrix<double>;
    using Triplet = Eigen::Triplet<double>;
    HYPRE_BigInt first, last, first_col, last_col;
    HYPRE_Int error =
        HYPRE_ParCSRMatrixGetLocalRange(matrix, &first, &last, &first_col, &last_col);
    if (error || first != first_col || last != last_col || last <= first ||
        last - first >= std::numeric_limits<int>::max() - 1) {
        PetscPrintf(PETSC_COMM_WORLD, "REPLAY_NATIVE_DIRECT has invalid native matrix ownership\n");
        return failure;
    }
    int const size = static_cast<int>(last - first + 1);
    std::vector<HYPRE_BigInt> rows(size);
    std::iota(rows.begin(), rows.end(), first);
    std::vector<HYPRE_Complex> rhs_values(size);
    error = HYPRE_ParVectorGetValues(rhs, size, rows.data(), rhs_values.data());
    if (error) return error;
    int const gauge = size / 2;
    auto const reduced_index = [gauge](int i) { return i - (i > gauge); };
    Eigen::Matrix<double, Eigen::Dynamic, 2> reduced_rhs(size - 1, 2);
    Eigen::VectorXd gauge_row = Eigen::VectorXd::Zero(size - 1);
    std::vector<Triplet> entries;
    for (int row = 0; row < size; ++row) {
        if (row != gauge) {
            reduced_rhs(reduced_index(row), 0) = rhs_values[row];
            reduced_rhs(reduced_index(row), 1) = 1;
        }
        HYPRE_Int columns = 0;
        HYPRE_BigInt* indices = nullptr;
        HYPRE_Complex* values = nullptr;
        error = HYPRE_ParCSRMatrixGetRow(matrix, rows[row], &columns, &indices, &values);
        if (error) return error;
        for (int column = 0; column < columns; ++column) {
            if (indices[column] < first || indices[column] > last) {
                HYPRE_ParCSRMatrixRestoreRow(matrix, rows[row], &columns, &indices, &values);
                return failure;
            }
            int const col = static_cast<int>(indices[column] - first);
            if (col == gauge) continue;
            if (row == gauge) {
                gauge_row[reduced_index(col)] += values[column];
            } else {
                entries.emplace_back(reduced_index(row), reduced_index(col), values[column]);
            }
        }
        error = HYPRE_ParCSRMatrixRestoreRow(matrix, rows[row], &columns, &indices, &values);
        if (error) return error;
    }
    SparseMatrix reduced(size - 1, size - 1);
    reduced.setFromTriplets(entries.begin(), entries.end());
    Eigen::SparseLU<SparseMatrix> direct;
    direct.compute(reduced);
    if (direct.info() != Eigen::Success) {
        PetscPrintf(PETSC_COMM_WORLD, "REPLAY_NATIVE_DIRECT sparse factorization failed\n");
        return failure;
    }
    Eigen::Matrix<double, Eigen::Dynamic, 2> const result = direct.solve(reduced_rhs);
    if (direct.info() != Eigen::Success || !result.allFinite()) {
        PetscPrintf(PETSC_COMM_WORLD, "REPLAY_NATIVE_DIRECT sparse triangular solve failed\n");
        return failure;
    }

    // Eliminate the uniform border through the omitted native equation.
    // Solving the two reduced right-hand sides keeps factorization sparse.
    double const denominator = 1 - gauge_row.dot(result.col(1));
    if (!std::isfinite(denominator) || denominator == 0) return failure;
    double const uniform_rhs = (rhs_values[gauge] - gauge_row.dot(result.col(0))) / denominator;
    Eigen::VectorXd centered(size);
    Eigen::VectorXd const reduced_pressure = result.col(0) - uniform_rhs * result.col(1);
    centered.head(gauge) = reduced_pressure.head(gauge);
    centered[gauge] = 0;
    centered.tail(size - gauge - 1) = reduced_pressure.tail(size - gauge - 1);
    centered.array() -= centered.mean();
    std::vector<HYPRE_Complex> pressure(centered.data(), centered.data() + size);
    ReplayPressureVector native_pressure(first, pressure);
    error = HYPRE_ParVectorCopy(native_pressure.value, solution);
    if (error) return error;

    auto const observed = replay_pressure_residual(matrix, rhs, solution);
    HYPRE_Real relative_tolerance = 0;
    HYPRE_Real absolute_tolerance = 0;
    HYPRE_GMRESGetTol(solver, &relative_tolerance);
    PetscOptionsGetReal(nullptr, nullptr, "-replay_pressure_absolute_tolerance",
                        &absolute_tolerance, nullptr);
    auto const limit = std::max<double>(absolute_tolerance, relative_tolerance * observed.rhs_norm);
    HYPRE_Int const status = std::isfinite(observed.residual) && observed.residual <= limit ? 0 : failure;
    PetscPrintf(PETSC_COMM_WORLD,
        "REPLAY_NATIVE_DIRECT code=%d true_residual=%.17g rhs_norm=%.17g rhs_sum=%.17g "
        "uniform_border_rhs=%.17g pressure_mean=%.17g residual_limit=%.17g\n",
        static_cast<int>(status), observed.residual, observed.rhs_norm, observed.rhs_sum,
        uniform_rhs, observed.pressure_mean, limit);
    return status;
}

#undef HYPRE_ParCSRGMRESSolve
#define HYPRE_ParCSRGMRESSolve full_native_direct_pressure

#endif
