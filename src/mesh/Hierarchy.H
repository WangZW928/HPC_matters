#pragma once

#include <AMReX_AmrCore.H>

namespace avwis {

struct Inputs;

// Geometry and distribution only. Allocate fields separately after layout creation.
class Hierarchy final : public amrex::AmrCore {
public:
    explicit Hierarchy(const Inputs& inputs);
    void describe(std::ostream& report) const;

private:
    void MakeNewLevelFromScratch(int, amrex::Real, const amrex::BoxArray&,
                                 const amrex::DistributionMapping&) override;
    void MakeNewLevelFromCoarse(int, amrex::Real, const amrex::BoxArray&,
                                const amrex::DistributionMapping&) override;
    void RemakeLevel(int, amrex::Real, const amrex::BoxArray&,
                     const amrex::DistributionMapping&) override;
    void ClearLevel(int) override;
    void ErrorEst(int, amrex::TagBoxArray&, amrex::Real, int) override;
};

void check_mesh(const Inputs& inputs, std::ostream& report);

} // namespace avwis
