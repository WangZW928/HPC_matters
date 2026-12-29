#ifndef AVWIS_GENERAL_PRESSURE_NORMAL_FACTOR_H_
#define AVWIS_GENERAL_PRESSURE_NORMAL_FACTOR_H_

#include <AMReX_REAL.H>
#include <array>
#include <memory>
#include <vector>

// Host factor of the integrated normal approximation. Face weights use
// component-major storage (x-low, x-high, y-low, y-high, z-low, z-high).
// Within each component the ordering is x-fastest, as in an AMReX FAB.
class GeneralPressureNormalFactor {
public:
    GeneralPressureNormalFactor(
        std::array<int,3> const& lengths, std::array<bool,3> const& periodic,
        std::array<bool,6> const& dirichlet, bool singular,
        std::vector<amrex::Real> const& weights);
    ~GeneralPressureNormalFactor();

    bool valid() const;
    // Replace the search vector with the preconditioned result.
    bool solve(std::vector<amrex::Real>& values) const;

private:
    struct Factor;
    std::unique_ptr<Factor> factor_;
    bool singular_;
};

#endif
