// Xenithium · the serving backend registry: one line per runtime (serve/backend.hpp).
#include <algorithm>
#include <stdexcept>
#include <string>

#include "xenithium/arch/qwen35/serve.hpp"
#include "xenithium/arch/qwen38/serve.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/serve/backend.hpp"
#include "xenithium/settings/check.hpp"

namespace xenithium::serve {

const std::vector<BackendEntry> &backend_registry() {
  static const std::vector<BackendEntry> entries = {
      arch::qwen38::serve_entry(),
      arch::qwen35::serve_entry(),  // also the llama and flint archs
  };
  return entries;
}

namespace {

// --lora on an arch whose runtime has no adapter path: refused here, once, for every runtime.
void check_lora(const BackendEntry &e, const Options &opt, std::string_view arch_id) {
  if (opt.lora.empty() || std::find(e.lora_archs.begin(), e.lora_archs.end(), arch_id) != e.lora_archs.end()) return;
  std::string have;
  for (const auto &entry : backend_registry())
    for (const auto a : entry.lora_archs) have += (have.empty() ? "" : ", ") + std::string(a);
  throw OptionError(settings::engine_rule(settings::EngineRule::no_adapter_path),
                    "--lora: arch " + std::string(arch_id) + " has no LoRA adapter path (archs that do: " + (have.empty() ? "none" : have) + ")");
}

// The options against the arch's settings profile up to the model stage (every caller of a backend, not only the
// server's command line): the first error is the refusal.
void check_options(const Options &opt, const model::ModelConfig &cfg, std::string_view arch_id) {
  const settings::Values values = settings::values_of(opt);
  const settings::Profile profile = model::arch_settings(arch_id, &cfg);
  const settings::Report report = settings::check({.values = values, .profile = profile, .spelling = settings::Spelling::flag});
  if (const settings::Finding *f = report.first_error()) throw OptionError(*f, settings::headline_of(*f, settings::Spelling::flag));
}

}  // namespace

std::unique_ptr<Backend> open_backend(const Options &opt, const model::ModelConfig &cfg, std::string_view arch_id) {
  for (const auto &e : backend_registry())
    for (const auto a : e.archs)
      if (a == arch_id) {
        check_options(opt, cfg, arch_id);
        check_lora(e, opt, arch_id);
        return e.open(opt, cfg, arch_id);
      }
  throw OptionError(settings::engine_rule(settings::EngineRule::no_runtime), "no serving adapter for arch " + std::string(arch_id));
}

std::string plan_backend(const Options &opt, const model::ModelConfig &cfg, std::string_view arch_id) {
  for (const auto &e : backend_registry())
    for (const auto a : e.archs)
      if (a == arch_id) {
        if (!e.plan) throw OptionError(settings::engine_rule(settings::EngineRule::no_plan), "--plan: the " + std::string(e.name) + " runtime has no memory plan (its weights are all in VRAM)");
        check_options(opt, cfg, arch_id);
        check_lora(e, opt, arch_id);
        return e.plan(opt, cfg, arch_id);
      }
  throw OptionError(settings::engine_rule(settings::EngineRule::no_runtime), "no serving adapter for arch " + std::string(arch_id));
}

}  // namespace xenithium:serve
