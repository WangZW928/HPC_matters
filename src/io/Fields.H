#pragma once
#include "state/FlowState.H"

namespace avwis {

// One run keeps the original seed metadata across subsequent saves.
class FieldIO {
public:
    void save_fields(const Hierarchy&, const FlowState&, const Inputs&, const std::string& prefix,
                     bool checkpoint) const;
    void load_checkpoint(const Hierarchy&, LevelFields&, Clock&, const Inputs&);

private:
    std::string provenance_;
};

} // namespace avwis
