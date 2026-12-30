#pragma once

#include "mesh/Hierarchy.H"

namespace avwis {

struct LevelFields {
    LevelFields(const amrex::BoxArray& cells, const amrex::DistributionMapping& owners, int ghosts);
    amrex::MultiFab pressure;
    std::array<amrex::MultiFab, 3> flux;
};

struct Clock {
    amrex::Long step = 0;
    double time = 0., dt = 0., pressure_time = 0.;
};

class Snapshot {
public:
    Snapshot(const Hierarchy& mesh, int ghosts);
    const LevelFields& level(int lev) const { return fields_.at(lev); }
    const Clock& clock() const { return clock_; }
private:
    friend class FlowState;
    Clock clock_;
    std::vector<LevelFields> fields_;
};

// The immutable mesh outlives the state. Views expire at the next accepted step.
class FlowState {
public:
    FlowState(const Hierarchy& mesh, Point velocity, double pressure, int ghosts = 1);
    const Snapshot& current() const { return *current_; }
    const Snapshot* previous() const { return previous_.get(); }
    const amrex::MultiFab& velocity(int lev) const;

    // All ranks enter together. Only the trial can be edited.
    void begin_trial(double dt, double pressure_time);
    LevelFields& trial(int lev);
    bool finish_trial(bool local_success);

private:
    const Hierarchy& mesh_;
    int ghosts_;
    std::unique_ptr<Snapshot> current_, previous_, spare_;
    std::unique_ptr<LevelFields> restricted_;
    bool active_ = false;
    mutable std::vector<amrex::MultiFab> velocity_;
    mutable std::vector<bool> fresh_;

    void synchronize(Snapshot& state);
    bool finite(const Snapshot& state) const;
};

} // namespace avwis
