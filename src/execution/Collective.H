#pragma once

#include <stdexcept>
#include <string>

namespace avwis {

// Only after an all-rank decision (broadcast or reduction). A local throw
// cannot safely rendezvous with peers that may already be in another MPI call.
struct CollectiveError final : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

// Call on every rank at the end of a local, communication-free phase.
void reject_if_any(std::string message);

} // namespace avwis
