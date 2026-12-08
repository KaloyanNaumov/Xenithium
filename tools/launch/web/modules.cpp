// Xenithium · the console's modules, in one list (modules.hpp). A new module is one function in its own file and one
// line here.
#include "modules.hpp"

#include <string>

#include "api_error.hpp"

namespace xenithium::launch::web {

void add_all_routes(Router &router, Console &c) {
  add_access_routes(router, c);
  add_events_routes(router, c);
  add_machine_routes(router, c);
  add_server_routes(router, c);
  add_logs_routes(router, c);
  add_settings_routes(router, c);
  add_presets_routes(router, c);
  add_power_routes(router, c);
  add_keys_routes(router, c);
  add_bench_routes(router, c);
  add_lab_routes(router, c);
  add_engine_proxy_routes(router, c);  // last: its catch-all answers 404 for every /engine path not forwarded
}

void add_not_built(Router &router, std::string_view prefix, std::string_view what) {
  const std::string message = std::string(what) + " is not built into this console yet, so its screen stays empty. The rest of the console works.";
  const RouteHandler not_built = [message](Call &) { throw ApiError(status::kNotFound, "not_found", message); };
  for (const std::string_view method : {"GET", "POST", "PUT", "PATCH", "DELETE"}) {
    router.add(method, prefix, not_built);
    router.add(method, std::string(prefix) + "/{rest...}", not_built);
  }
}

}  // namespace xenithium::launch::web
