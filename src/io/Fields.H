#pragma once
#include "state/FlowState.H"

namespace avwis {

// One run keeps the original seed metadata across subsequent saves.
class FieldIO {
public:
    FieldIO() = default;
    // Experiment drivers must identify any additional evolution law.
    // An untagged driver cannot resume such a checkpoint and vice versa.
    explicit FieldIO(const std::string& experiment) : experiment_(experiment) {}

    void save_fields(const Hierarchy&, const FlowState&, const Inputs&, const std::string& prefix,
                     bool checkpoint) const;
    void load_checkpoint(const Hierarchy&, LevelFields&, Clock&, const Inputs&);

private:
    std::string experiment_;
    std::string provenance_;
};

} // namespace avwis
