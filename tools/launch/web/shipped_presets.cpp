// Xenithium · a model's built-in presets, the shipped settings files (shipped_presets.hpp).
#include "shipped_presets.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>

#include "models.hpp"
#include "xenithium/settings/catalog.hpp"

namespace xenithium::launch::web {

namespace {

constexpr std::string_view kSetupInfix = ".tp";
constexpr std::string_view kEnvSuffix = ".env";

bool all_digits(std::string_view s) {
  return !s.empty() && std::ranges::all_of(s, [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; });
}

// The catalog keys of a file's values that a preset carries; setup_only keeps a setup file's part (its shared keys
// belong to the model's file).
enum class Part { all, setup_only };
Values preset_values(const Catalog &cat, const Values &file_values, Part part) {
  Values out;
  for (const auto &[key, value] : file_values) {
    const Spec *s = cat.find(key);
    if (!s || kept_out_of_presets(*s) || (part == Part::setup_only && is_shared_setting(*s))) continue;
    out[key] = value;
  }
  return out;
}

// A file's leading comment, the "# " of each line taken off, as one paragraph.
std::optional<std::string> leading_comment(const std::string &text) {
  std::string out;
  for (size_t at = 0; at < text.size() && text[at] == '#';) {
    const size_t nl = std::min(text.find('\n', at), text.size());
    std::string_view line = std::string_view(text).substr(at + 1, nl - at - 1);
    while (!line.empty() && line.front() == ' ') line.remove_prefix(1);
    if (!line.empty()) out += (out.empty() ? "" : " ") + std::string(line);
    at = nl + 1;
  }
  return out.empty() ? std::nullopt : std::optional<std::string>(out);
}

// The shipped setups of `file_id` in `dir`, ascending: "1", "2", "4".
std::vector<std::string> shipped_setups(const std::string &dir, const std::string &file_id) {
  std::vector<std::string> out;
  std::error_code ec;
  for (const auto &entry : std::filesystem::directory_iterator(dir, ec)) {
    const std::string name = entry.path().filename().string();
    const std::string prefix = file_id + std::string(kSetupInfix);
    if (!name.starts_with(prefix) || !name.ends_with(kEnvSuffix)) continue;
    const std::string n = name.substr(prefix.size(), name.size() - prefix.size() - kEnvSuffix.size());
    if (all_digits(n)) out.push_back(n);
  }
  std::ranges::sort(out, [](const std::string &a, const std::string &b) { return std::stoll(a) < std::stoll(b); });
  return out;
}

std::string cards_name(const std::string &setup) { return "Shipped, " + setup + (setup == "1" ? " card" : " cards"); }

}  // namespace

bool kept_out_of_presets(const Spec &s) {
  const settings::Setting *e = catalog_entry(s);
  return s.key == "XEN_MODELS_DIR" || (e && e->path == settings::PathRole::checkpoint);
}

std::string setup_of_file(const std::string &setup_file) {
  const std::string name = setup_file.substr(setup_file.find_last_of('/') + 1);
  const size_t at = name.rfind(kSetupInfix);
  if (at == std::string::npos || !name.ends_with(kEnvSuffix)) return "";
  const std::string n = name.substr(at + kSetupInfix.size(), name.size() - at - kSetupInfix.size() - kEnvSuffix.size());
  return all_digits(n) ? n : "";
}

std::vector<ShippedPreset> shipped_presets(const Catalog &cat, const std::string &model_file, const ModelInfo &model) {
  std::vector<ShippedPreset> out;
  const std::string base = shipped_env_of(model_file);
  std::string text;
  if (base.empty() || !read_text(base, text)) return out;
  const std::string file_id = model_env_id(base);
  const Values model_values = preset_values(cat, EnvFile::parse(text).values(), Part::all);
  const std::string key = setup_key_of(model.arch);
  const std::vector<std::string> setups = key.empty() ? std::vector<std::string>{} : shipped_setups(base.substr(0, base.find_last_of('/')), file_id);
  if (setups.empty()) {
    out.push_back({.id = "builtin:" + ModelShelf::id_of(model), .name = "Shipped", .description = std::nullopt, .setup = "", .settings = model_values});
    return out;
  }
  for (const std::string &n : setups) {
    std::string setup_text;
    read_text(setup_env_path(base, n), setup_text);
    Values v = model_values;
    for (auto &[k, value] : preset_values(cat, EnvFile::parse(setup_text).values(), Part::setup_only)) v[k] = std::move(value);
    v[key] = n;
    out.push_back({.id = "builtin:" + ModelShelf::id_of(model) + ":tp" + n, .name = cards_name(n), .description = leading_comment(setup_text), .setup = n, .settings = v});
  }
  return out;
}

std::optional<ShippedPreset> shipped_preset_of_setup(const Catalog &cat, const std::string &model_file, const ModelInfo &model, const std::string &setup) {
  for (ShippedPreset &p : shipped_presets(cat, model_file, model))
    if (p.setup == setup || p.setup.empty()) return std::move(p);
  return std::nullopt;
}

}  // namespace xenithium::launch::web
