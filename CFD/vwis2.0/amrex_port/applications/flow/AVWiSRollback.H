#ifndef AVWIS_ROLLBACK_H_
#define AVWIS_ROLLBACK_H_

#include "AVWiSGeneralRunOptions.H"
#include <functional>

namespace avwis {

using AdvanceProbe = std::function<GeneralAdvanceResult(GeneralAdvanceOptions const&)>;

// Optional diagnostic. Snapshot accepted fields and history, then force
// rejection on a trial advance. Requires additional full-size field copies.
void verify_rollback(GeneralAdvanceState& state, GeneralAdvanceOptions options,
                     VWiSIncrementalHistory const* history, LESDiagnostics const* les,
                     AdvanceProbe const& advance);

} // namespace avwis
#endif
