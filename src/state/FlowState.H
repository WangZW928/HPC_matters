#pragma once

#include "mesh/Hierarchy.H"
#include <functional>

namespace avwis {

struct LevelFields {
    LevelFields(const amrex::BoxArray& cells, const amrex::DistributionMapping& owners, int ghosts,
                int flux_extra = 0);
    amrex::MultiFab pressure;
    std::array<amrex::MultiFab, 3> flux;
};

struct SlipData {
    bool initialized = false;
    std::vector<int> index;
    amrex::MultiFab values;
    void prepare(const Hierarchy&, int, const Boundary&, const amrex::MultiFab&);
};

struct Clock {
    amrex::Long step = 0;
    double time = 0.0;
    double dt = 0.0;
    double pressure_time = 0.0;
};

class Snapshot {
public:
    Snapshot(const Hierarchy& mesh, int ghosts);
    const LevelFields& level(int lev) const { return fields_.at(lev); }
    const FluxBudget& budget() const { return budget_; }
    const Boundary& boundary() const { return boundary_; }
    const Clock& clock() const { return clock_; }

private:
    friend class FlowState;
    Clock clock_;
    Boundary boundary_{};
    FluxBudget budget_;
    std::vector<LevelFields> fields_;
};

// The immutable mesh outlives the state. Views expire at the next accepted step.
enum class TrialStart { copy_valid, overwrite };
// Only during construction. A checkpoint may also supply the accepted clock.
using InitialField = std::function<void(const Hierarchy&, int, LevelFields&, Clock&)>;

class FlowState {
public:
    FlowState(const Hierarchy& mesh, Point velocity, double pressure, int ghosts = 1,
              Boundary boundary = {}, BoundaryFunction profile = nullptr,
              InitialField seed = nullptr);
    FlowState(const Hierarchy& mesh, const Inputs& in, BoundaryFunction profile = nullptr)
        : FlowState(mesh, in.velocity, in.pressure, 1, in.boundary, profile)
    {}

    const Snapshot& current() const { return *current_; }
    const Snapshot* previous() const { return previous_.get(); }
    bool has_boundary_callback() const { return profile_ != nullptr; }
    const amrex::MultiFab& velocity(int lev) const { return velocity_.at(lev); }

    // All ranks enter together. Only the trial can be edited.
    void begin_trial(double dt, double pressure_time, TrialStart start = TrialStart::copy_valid);
    // A mutable view expires on refresh or finish. Reacquire before editing.
    LevelFields& edit_trial(int lev);
    const LevelFields& trial(int lev) const;
    void check_intermediate_values(bool enable);
    bool refresh_trial(); // Refresh after a stage edits valid data.
    const amrex::MultiFab& trial_velocity(int lev) const;
    bool finish_trial(bool local_success);

private:
    friend class FixedSteps;
    const Hierarchy& mesh_;
    int ghosts_;
    Boundary base_;
    BoundaryFunction profile_;
    std::unique_ptr<Snapshot> current_;
    std::unique_ptr<Snapshot> previous_;
    std::unique_ptr<Snapshot> spare_;
    std::unique_ptr<LevelFields> restricted_;
    std::vector<SlipData> slip_;
    bool check_intermediate_ = true;
    bool active_ = false;
    bool prepared_ = false;

    using Velocities = std::vector<amrex::MultiFab>;
    Velocities velocity_;
    Velocities trial_velocity_;

    void start_trial(const Clock& next, TrialStart start);
    const char* synchronize(Snapshot& state, Velocities& velocity, bool supplied_flux);
};

} // namespace avwis
