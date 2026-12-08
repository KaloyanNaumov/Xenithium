// Xenithium · the machine and what it can serve: GET /api/machine, GET /api/models, GET /api/storage.
#include <cstdlib>
#include <mutex>

#include "build_rev.hpp"
#include "console.hpp"
#include "json_out.hpp"
#include "launching.hpp"
#include "machine.hpp"
#include "modules.hpp"

namespace xenithium::launch::web {

namespace {

constexpr double kBytesPerGb = 1e9;
// The card count a model without a setup value starts with (scripts/start-server.sh's default setup).
constexpr int64_t kDefaultSetupCards = 2;

// The weights id of the model a server serves, asked once per server process (it does not change while it runs).
class WeightsIds {
 public:
  std::optional<std::string> of(Console &c, const std::string &model_id) {
    if (c.server.state() != ServerState::serving || c.server.model_id() != model_id) return std::nullopt;
    const std::optional<EngineEndpoint> e = c.engine.endpoint();
    if (!e) return std::nullopt;
    {
      std::lock_guard<std::mutex> g(mu_);
      if (pid_ == e->pid) return id_;
    }
    std::optional<std::string> id;
    const json::Value models = c.engine.get("/v1/models").json();
    if (const json::Value *data = models.is_object() ? models.get_array("data") : nullptr; data && !data->arr.empty())
      id = string_at(data->arr.front(), "weights_id");  // null from an engine that does not report one
    std::lock_guard<std::mutex> g(mu_);
    pid_ = e->pid;
    id_ = id;
    return id;
  }

 private:
  std::mutex mu_;
  int pid_ = 0;
  std::optional<std::string> id_;
};

std::string relative_to(const std::string &root, const std::string &path) { return path.starts_with(root + "/") ? path.substr(root.size() + 1) : tilde(path); }

json::Value model_json(Console &c, WeightsIds &weights, const Values &defaults, const ModelInfo &m) {
  const std::string id = ModelShelf::id_of(m);
  const ModelSettings ms = read_model_settings(c.catalog, defaults, c.paths.model_envs_dir, m);
  int64_t cards = 1;
  if (const std::string key = setup_key_of(m.arch); !key.empty()) {
    const auto it = ms.values.find(key);
    cards = it == ms.values.end() || it->second.empty() ? kDefaultSetupCards : std::atoll(it->second.c_str());
  }
  const int64_t max_context = max_context_of(m) > 0 ? max_context_of(m) : m.max_positions;
  std::optional<std::string> reason;
  if (m.arch.empty()) reason = m.error.empty() ? "This engine does not serve " + (m.model_type.empty() ? std::string("this checkpoint") : m.model_type + " checkpoints") + "." : m.error;
  return jobj({{"id", jstr(id)},
               {"arch", jstr(m.arch.empty() ? m.model_type : m.arch)},
               {"path", jstr(tilde(m.path))},
               {"settings_file", jstr(relative_to(c.paths.root, ms.file))},
               {"weights_id", jstr_or_null(weights.of(c, id))},
               {"size_gb", jround(static_cast<double>(m.bytes) / kBytesPerGb, 1)},
               {"max_context_tokens", jint(max_context)},
               {"cards", jint(cards)},
               {"servable", jbool(!m.arch.empty())},
               {"reason", jstr_or_null(reason)}});
}

}  // namespace

void add_machine_routes(Router &router, Console &c) {
  router.add("GET", "/api/machine", [](Call &call) { reply_json(call.res, status::kOk, machine_info(build_rev())); });

  router.add("GET", "/api/models", [&c, weights = std::make_shared<WeightsIds>()](Call &call) {
    const Values defaults = defaults_of(c.catalog);
    json::Value list = jarr();
    for (const ModelInfo &m : c.models.scan()) list.push(model_json(c, *weights, defaults, m));
    reply_json(call.res, status::kOk, jobj({{"models", list}}));
  });

  router.add("GET", "/api/storage", [&c](Call &call) { reply_json(call.res, status::kOk, jobj({{"items", storage_items(c.paths)}})); });
}

}  // namespace xenithium::launch::web
