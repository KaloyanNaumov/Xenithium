// Xenithium · the engine's admin token as the console uses it: XEN_ADMIN_TOKEN of the launcher's environment wins;
// else the `admin` section of console.json (set under Keys). The console passes it to the server it launches and sends
// it with its own requests; "" = none (the engine then trusts loopback peers only).
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "store.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

struct AdminTokenRecord {
  static constexpr std::string_view kSection = "admin";
  std::string token{};
  std::optional<int64_t> changed_at_ms{};  // when it was set or removed under Keys
  [[nodiscard]] static AdminTokenRecord from_json(const json::Value &v);
  [[nodiscard]] json::Value to_json() const;
};

[[nodiscard]] std::string admin_token(const ConsoleStore &store);
// Whether the environment decides it (Keys then shows it and cannot change it).
[[nodiscard]] bool admin_token_from_environment();

}  // namespace xenithium::launch::web
