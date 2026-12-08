// Xenithium · benchmark presets (bench_presets.hpp).
#include "bench_presets.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>

#include "api_error.hpp"
#include "json_out.hpp"
#include "settings.hpp"

namespace xenithium::launch::web {

namespace {

namespace fs = std::filesystem;

constexpr std::string_view kFormat = "xenithium.bench-preset/1";
constexpr std::string_view kUserPrefix = "user:";
constexpr std::string_view kDefaultCorpus = "engine";  // the bench tool's default set

// The contract's built-in presets: a quick look (one repeat, one depth) and the full set (three repeats, depths to 128K).
const std::vector<BenchPreset> &builtin_presets() {
  static const std::vector<BenchPreset> presets = {
      {.id = "builtin:quick",
       .name = "Quick",
       .builtin = true,
       .spec = {.corpus_id = std::string(kDefaultCorpus),
                .form = SimpleForm{.streams = {1, 2, 4, 8, 16},
                                   .documents = {.prompt_tokens = 2048, .output_tokens = 256},
                                   .depths_tokens = {8192},
                                   .repeats = 1}}},
      {.id = "builtin:full",
       .name = "Full",
       .builtin = true,
       .spec = {.corpus_id = std::string(kDefaultCorpus),
                .form = SimpleForm{.streams = {1, 2, 4, 8, 16},
                                   .documents = {.prompt_tokens = 2048, .output_tokens = 512},
                                   .depths_tokens = {8192, 32768, 131072},
                                   .repeats = 3}}},
  };
  return presets;
}

// A file name from a preset's name: letters and digits in lower case, anything else one '-'.
std::string stem_of(std::string_view name) {
  std::string stem;
  for (const char c : name) {
    const auto u = static_cast<unsigned char>(c);
    if (std::isalnum(u)) stem += static_cast<char>(std::tolower(u));
    else if (!stem.empty() && stem.back() != '-') stem += '-';
  }
  while (!stem.empty() && stem.back() == '-') stem.pop_back();
  return stem.empty() ? std::string("preset") : stem;
}

std::string trimmed(std::string s) {
  const auto space = [](unsigned char c) { return std::isspace(c) != 0; };
  while (!s.empty() && space(static_cast<unsigned char>(s.back()))) s.pop_back();
  const auto first = std::ranges::find_if_not(s, [&](char c) { return space(static_cast<unsigned char>(c)); });
  return std::string(first, s.end());
}

std::string checked_name(std::string name) {
  name = trimmed(std::move(name));
  if (name.empty()) throw ApiError(status::kBadRequest, "invalid", "Enter a name for the benchmark preset.");
  return name;
}

}  // namespace

json::Value BenchPreset::to_json(const Estimate &estimate) const {
  json::Value out = jobj({{"id", jstr(id)}, {"source", jstr(builtin ? "builtin" : "user")}, {"name", jstr(name)}, {"spec", spec.to_json()}});
  for (const json::Member &m : estimate_json(estimate).obj) out.set(m.first, m.second);
  return out;
}

BenchPresetStore::BenchPresetStore(std::string dir) : dir_(std::move(dir)) {}

std::vector<BenchPreset> BenchPresetStore::user_presets() const {
  std::vector<BenchPreset> out;
  std::error_code ec;
  for (const fs::directory_entry &e : fs::directory_iterator(dir_, ec)) {
    if (e.path().extension() != ".json") continue;
    std::string text;
    json::Value v;
    if (!read_text(e.path().string(), text) || !json::parse(text, v) || string_at(v, "format") != kFormat) continue;
    try {
      out.push_back({.id = std::string(kUserPrefix) + e.path().stem().string(),
                     .name = string_at(v, "name").value_or(e.path().stem().string()),
                     .builtin = false,
                     .spec = spec_from_json(v.get("spec") ? *v.get("spec") : json::Value())});
    } catch (const ApiError &) {  // a file edited by hand into something else: not a preset
    }
  }
  std::ranges::sort(out, [](const BenchPreset &a, const BenchPreset &b) { return a.name < b.name; });
  return out;
}

std::vector<BenchPreset> BenchPresetStore::all() const {
  std::lock_guard<std::mutex> g(mu_);
  std::vector<BenchPreset> out = builtin_presets();
  for (BenchPreset &p : user_presets()) out.push_back(std::move(p));
  return out;
}

std::optional<BenchPreset> BenchPresetStore::find(std::string_view id) const {
  for (BenchPreset &p : all())
    if (p.id == id) return std::move(p);
  return std::nullopt;
}

void BenchPresetStore::check_name_free(const std::string &name, std::string_view except_id) const {
  const auto taken = [&](const BenchPreset &p) { return p.name == name && p.id != except_id; };
  if (std::ranges::any_of(builtin_presets(), taken) || std::ranges::any_of(user_presets(), taken))
    throw ApiError(status::kConflict, "exists", "A benchmark preset named \"" + name + "\" exists. Choose another name.");
}

void BenchPresetStore::write(const std::string &stem, const BenchPreset &p) const {
  std::error_code ec;
  fs::create_directories(dir_, ec);
  const json::Value file = jobj({{"format", jstr(kFormat)}, {"name", jstr(p.name)}, {"spec", p.spec.to_json()}});
  std::string err;
  if (!write_text_atomic(join_path(dir_, stem + ".json"), json::dump(file) + "\n", &err))
    throw ApiError(status::kInternal, "write_failed", "The preset was not saved: " + err + ". Check the folder's permissions.");
}

BenchPreset BenchPresetStore::create(std::string name, const BenchSpec &spec) {
  name = checked_name(std::move(name));
  std::lock_guard<std::mutex> g(mu_);
  check_name_free(name, "");
  std::string stem = stem_of(name);
  for (int n = 2; fs::exists(join_path(dir_, stem + ".json")); ++n) stem = stem_of(name) + "-" + std::to_string(n);
  BenchPreset p{.id = std::string(kUserPrefix) + stem, .name = name, .builtin = false, .spec = spec};
  write(stem, p);
  return p;
}

BenchPreset BenchPresetStore::update(std::string_view id, std::string name, const BenchSpec &spec) {
  name = checked_name(std::move(name));
  if (std::ranges::any_of(builtin_presets(), [&](const BenchPreset &p) { return p.id == id; }))
    throw ApiError(status::kConflict, "read_only", "Built-in benchmark presets can be copied, not changed.");
  std::lock_guard<std::mutex> g(mu_);
  const std::vector<BenchPreset> mine = user_presets();
  if (std::ranges::none_of(mine, [&](const BenchPreset &p) { return p.id == id; }))
    throw ApiError(status::kNotFound, "not_found", "This benchmark preset no longer exists.");
  check_name_free(name, id);
  BenchPreset p{.id = std::string(id), .name = name, .builtin = false, .spec = spec};
  write(std::string(id.substr(kUserPrefix.size())), p);
  return p;
}

void BenchPresetStore::remove(std::string_view id) {
  if (std::ranges::any_of(builtin_presets(), [&](const BenchPreset &p) { return p.id == id; }))
    throw ApiError(status::kConflict, "read_only", "Built-in benchmark presets stay.");
  if (!id.starts_with(kUserPrefix)) return;
  const std::string stem(id.substr(kUserPrefix.size()));
  if (stem.find('/') != std::string::npos || stem.starts_with('.')) return;  // never a path outside the folder
  std::lock_guard<std::mutex> g(mu_);
  std::error_code ec;
  fs::remove(join_path(dir_, stem + ".json"), ec);
}

}  // namespace xenithium::launch::web
