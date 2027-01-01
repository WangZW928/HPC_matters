#pragma once

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Math.H>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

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

// A NaN can disappear in either the device tree or MPI's max comparison.
AMREX_GPU_HOST_DEVICE inline double finite_magnitude(double value) noexcept
{
    return amrex::Math::isfinite(value) ? std::abs(value) : std::numeric_limits<double>::infinity();
}

// One collective for a maximum, a compensated sum and a final scalar. Keep the MPI handles for the
// lifetime of the operator or time loop, entirely inside AMReX initialization.
class MaxAndSums {
public:
    using Values = std::array<double, 3>;

    enum class Last { sum, maximum };
    explicit MaxAndSums(Last last = Last::sum) : last_(last)
    {
#ifdef AMREX_USE_MPI
        MPI_Type_contiguous(4, MPI_DOUBLE, &record_);
        MPI_Type_commit(&record_);
        MPI_Op_create(last == Last::sum ? combine<Last::sum> : combine<Last::maximum>, 1, &op_);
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
        // Preserve ReduceOpMax's lowest() identity on ranks without Boxes.
        const auto checked = [](double x) {
            return std::isfinite(x) ? x : std::numeric_limits<double>::infinity();
        };
        std::array<double, 4> values{checked(maximum), first.sum, first.correction,
                                     last_ == Last::sum ? second : checked(second)};
#ifdef AMREX_USE_MPI
        if (amrex::ParallelDescriptor::NProcs() > 1) {
            MPI_Allreduce(MPI_IN_PLACE, values.data(), 1, record_, op_,
                          amrex::ParallelDescriptor::Communicator());
        }
#endif
        return {values[0], values[1] + values[2], values[3]};
    }

private:
    Last last_;
#ifdef AMREX_USE_MPI
    MPI_Datatype record_ = MPI_DATATYPE_NULL;
    MPI_Op op_ = MPI_OP_NULL;

    template <Last last>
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
            if constexpr (last == Last::sum) {
                dst[3] += src[3];
            } else {
                dst[3] = std::max(dst[3], src[3]);
            }
            src += 4;
            dst += 4;
        }
    }
#endif
};

} // namespace avwis
