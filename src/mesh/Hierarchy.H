#pragma once

#include "mesh/Metrics.H"
#include <AMReX_AmrCore.H>
#include <memory>

namespace avwis {

// Geometry and distribution only. Allocate fields separately after layout creation.
class Hierarchy final : public amrex::AmrCore {
public:
    explicit Hierarchy(const Inputs& inputs);
    const Metrics& metrics(int level) const { return *metrics_.at(level); }
    const amrex::Box& covered() const { return covered_; }
    void describe(std::ostream& report) const;

private:
    amrex::Box covered_;
    std::vector<std::unique_ptr<Metrics>> metrics_;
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
