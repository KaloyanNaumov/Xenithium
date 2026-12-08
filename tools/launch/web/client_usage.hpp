// Xenithium · what one client (an API key's name, a console job, an address) did today, as the power module's ledger
// counts it: the Keys screen shows it beside each key (requests today, their cost, the last request).
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace xenithium::launch::web {

struct ClientUsage {
  int64_t requests_today = 0;
  std::optional<double> cost_today{};  // by the cost method in use; nullopt when nothing prices it
  std::optional<int64_t> last_request_ms{};  // today's, else the newest in the energy log
};

// The usage of the named clients (each name has an entry).
using ClientUsageSource = std::function<std::map<std::string, ClientUsage>(const std::vector<std::string> &names)>;

}  // namespace xenithium::launch::web
