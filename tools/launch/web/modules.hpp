// Xenithium · the console's modules: one function each, adding its routes (console.hpp shows one). add_all_routes()
// in modules.cpp is the one list; a module not built yet answers 404 under its paths, saying so.
#pragma once

#include <string_view>

#include "router.hpp"

namespace xenithium::launch::web {

class Console;

// The core (this backend's own).
void add_access_routes(Router &router, Console &c);  // GET/PUT /api/access, POST/DELETE /api/session
void add_engine_proxy_routes(Router &router, Console &c);  // /engine/* (engine-endpoints.md's list)
void add_events_routes(Router &router, Console &c);  // GET /api/events, GET /api/history
void add_machine_routes(Router &router, Console &c);  // GET /api/machine, /api/models, /api/storage
void add_server_routes(Router &router, Console &c);  // GET /api/server, POST /api/server/{launch,restart,stop,cancel}
void add_logs_routes(Router &router, Console &c);  // GET /api/logs, /api/activity

// Settings and presets: the catalogue, settings files with versions, the plan, presets.
void add_settings_routes(Router &router, Console &c);
void add_presets_routes(Router &router, Console &c);
// Power and cost; API keys and the admin token.
void add_power_routes(Router &router, Console &c);
void add_keys_routes(Router &router, Console &c);
// Benchmarks (and their step-time bands); Lab experiments.
void add_bench_routes(Router &router, Console &c);
void add_lab_routes(Router &router, Console &c);

void add_all_routes(Router &router, Console &c);

// For a module not built yet: every method on `prefix` and below answers 404 not_found naming `what`.
void add_not_built(Router &router, std::string_view prefix, std::string_view what);

}  // namespace xenithium::launch::web
