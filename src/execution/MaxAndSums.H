#pragma once

#include <AMReX_ParallelDescriptor.H>
#include <algorithm>
#include <array>
#include <cmath>

namespace avwis {

// Neumaier accumulation. Keep the low part separate until after ranks with
// large, opposite partial sums have combined their contributions.
struct CompensatedSum {
    double sum;
    double correction;

    // AMReX uses trivial, uninitialized shared storage for a block reduction.
    // ReduceOpSum supplies the zero identity before accumulation.
    CompensatedSum() = default;
    AMREX_GPU_HOST_DEVICE CompensatedSum(double value, double low = 0.0) noexcept
        : sum(value), correction(low)
    {}

    AMREX_GPU_HOST_DEVICE CompensatedSum& operator+=(const CompensatedSum& other) noexcept
    {
        const double next = sum + other.sum;
        const double error = std::abs(sum) >= std::abs(other.sum) ? (sum - next) + other.sum
                                                                  : (other.sum - next) + sum;
        correction = (correction + other.correction) + error;
        sum = next;
        return *this;
    }
};

AMREX_GPU_HOST_DEVICE inline CompensatedSum operator+(CompensatedSum lhs,
                                                      const CompensatedSum& rhs) noexcept
{
    lhs += rhs;
    return lhs;
}

// One collective for a maximum and two sums. Keep the MPI handles for the
// lifetime of the operator or time loop, entirely inside AMReX initialization.
class MaxAndSums {
public:
    using Values = std::array<double, 3>;

    MaxAndSums()
    {
#ifdef AMREX_USE_MPI
        MPI_Type_contiguous(4, MPI_DOUBLE, &record_);
        MPI_Type_commit(&record_);
        MPI_Op_create(combine, 1, &op_);
#endif
    }
    ~MaxAndSums()
    {
#ifdef AMREX_USE_MPI
        MPI_Op_free(&op_);
        MPI_Type_free(&record_);
#endif
    }
    MaxAndSums(const MaxAndSums&) = delete;
    MaxAndSums& operator=(const MaxAndSums&) = delete;

    Values reduce(double maximum, CompensatedSum first, double second) const
    {
        std::array<double, 4> values{maximum, first.sum, first.correction, second};
#ifdef AMREX_USE_MPI
        if (amrex::ParallelDescriptor::NProcs() > 1) {
            MPI_Allreduce(MPI_IN_PLACE, values.data(), 1, record_, op_,
                          amrex::ParallelDescriptor::Communicator());
        }
#endif
        return {values[0], values[1] + values[2], values[3]};
    }

private:
#ifdef AMREX_USE_MPI
    MPI_Datatype record_ = MPI_DATATYPE_NULL;
    MPI_Op op_ = MPI_OP_NULL;

    static void combine(void* input, void* output, int* count, MPI_Datatype*) noexcept
    {
        const auto* src = static_cast<const double*>(input);
        auto* dst = static_cast<double*>(output);
        for (int i = 0; i < *count; ++i) {
            dst[0] = std::max(dst[0], src[0]);
            CompensatedSum first(dst[1], dst[2]);
            first += CompensatedSum(src[1], src[2]);
            dst[1] = first.sum;
            dst[2] = first.correction;
            dst[3] += src[3];
            src += 4;
            dst += 4;
        }
    }
#endif
};

} // namespace avwis
