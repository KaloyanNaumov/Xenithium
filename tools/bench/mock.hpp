// A synthetic run for the report gate: sections filled by hand, no server (mock.cpp). The `mock` command runs a full
// suite against the fake endpoint instead (mock_endpoint.hpp).
#pragma once

#include "report.hpp"

namespace xenithium::bench {

// A run that fills every section of the report: two scenarios (decode with its category rows and both mixes, prefill
// by depth), notes and power readings. decode_tps sets the decode rates.
[[nodiscard]] Run mock_run(double decode_tps);

}  // namespace xenithium::bench
