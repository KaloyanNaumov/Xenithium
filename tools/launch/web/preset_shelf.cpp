// Xenithium · a model's presets (preset_shelf.hpp).
#include "preset_shelf.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <iterator>

#include "api_error.hpp"
#include "clock.hpp"
#include "console.hpp"
#include "json_out.hpp"
#include "settings_files.hpp"
#include "shipped_presets.hpp"

namespace xenithium::launch::web {

namespace {

constexpr std::string_view kPresetFormat = "xenithium.preset/1";
constexpr std::string_view kBenchFormatPrefix = "xenithium.bench/";
// A run's settings not saved as a preset: "bench:<model>:run_<id>" (a saved file's stem never holds '_': slug_of).
constexpr std::string_view kRunPrefix = "run_";
constexpr std::string_view kSetupSuffix = ":tp";
constexpr std::string_view kJsonSuffix = ".json";

// ---- reading a file (presets.ts parsePresetFile's rules)

std::optional<std::string> text_at(const json::Value *o, std::string_view key) {
  const json::Value *v = o && o->is_object() ? o->get(key) : nullptr;
  return v && v->is_string() && !v->str.empty() ? std::optional<std::string>(v->str) : std::nullopt;
}

std::optional<double> number_of(const json::Value *v) { return v && v->is_number() && std::isfinite(v->num) ? std::optional<double>(v->num) : std::nullopt; }

json::Value number_or_null(const std::optional<double> &v) {
  if (!v) return jnull();
  return std::floor(*v) == *v && std::fabs(*v) < 9e15 ? jint(static_cast<int64_t>(*v)) : jnum(*v);
}

// A value as a settings file writes it: text as it is, a number by its lexeme, a switch as 1 / 0.
std::optional<std::string> scalar_text(const json::Value &v) {
  if (v.is_string() || v.is_number()) return v.str;
  if (v.is_bool()) return std::string(v.b ? "1" : "0");
  return std::nullopt;
}

// Settings as an object, or as the config endpoint's list of {key, value, source} (the defaults left out).
std::optional<Values> read_settings(const json::Value *raw) {
  if (!raw) return std::nullopt;
  if (raw->is_array()) {
    Values out;
    for (const json::Value &e : raw->arr) {
      const std::optional<std::string> key = text_at(&e, "key");
      const json::Value *value = e.is_object() ? e.get("value") : nullptr;
      const std::optional<std::string> text = value ? scalar_text(*value) : std::nullopt;
      if (key && text && string_at(e, "source") != "default") out[*key] = *text;
    }
    return out.empty() ? std::nullopt : std::optional<Values>(out);
  }
  if (!raw->is_object()) return std::nullopt;
  Values out;
  for (const auto &[k, v] : raw->obj)
    if (const std::optional<std::string> text = scalar_text(v)) out[k] = *text;
  return out;
}

// Throughput by stream count from a results object: `streams`, or the flat keys older files use.
json::Value read_streams(const json::Value &raw) {
  std::vector<std::pair<double, double>> streams;
  if (const json::Value *list = raw.get_array("streams"))
    for (const json::Value &s : list->arr) {
      const std::optional<double> n = s.is_object() ? number_of(s.get("streams")) : std::nullopt;
      const std::optional<double> r = s.is_object() ? number_of(s.get("all_tok_s")) : std::nullopt;
      if (n && r) streams.emplace_back(*n, *r);
    }
  if (const std::optional<double> one = number_of(raw.get("decode_1_stream_tok_s")); one && std::ranges::none_of(streams, [](const auto &s) { return s.first == 1; }))
    streams.emplace_back(1, *one);
  constexpr std::string_view kFlatPrefix = "all_streams_", kFlatSuffix = "_tok_s";
  for (const auto &[k, v] : raw.obj) {
    if (!k.starts_with(kFlatPrefix) || !k.ends_with(kFlatSuffix) || k.size() <= kFlatPrefix.size() + kFlatSuffix.size()) continue;
    const std::string n = k.substr(kFlatPrefix.size(), k.size() - kFlatPrefix.size() - kFlatSuffix.size());
    if (std::ranges::all_of(n, [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; }))
      if (const std::optional<double> r = number_of(&v)) streams.emplace_back(std::stod(n), *r);
  }
  std::ranges::sort(streams, {}, &std::pair<double, double>::first);
  json::Value out = jarr();
  for (const auto &[n, r] : streams) out.push(jobj({{"streams", number_or_null(n)}, {"all_tok_s", number_or_null(r)}}));
  return out;
}

json::Value read_results(const json::Value *raw) {
  if (!raw || !raw->is_object()) return jnull();
  return jobj({{"corpus", jstr(text_at(raw, "corpus").value_or("unknown corpus"))},
               {"run_id", number_or_null(number_of(raw->get("run_id")))},
               {"tokens_per_step", number_or_null(number_of(raw->get("tokens_per_step")))},
               {"streams", read_streams(*raw)}});
}

std::string without_json_suffix(std::string_view name) {
  std::string n(name);
  if (n.size() >= kJsonSuffix.size()) {
    std::string tail = n.substr(n.size() - kJsonSuffix.size());
    for (char &c : tail) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (tail == kJsonSuffix) n.resize(n.size() - kJsonSuffix.size());
  }
  return n;
}

// ---- files

std::string slug_of(std::string_view name) {
  std::string out;
  for (const char c : name) {
    const auto u = static_cast<unsigned char>(c);
    if (std::isalnum(u) || c == '.') out += static_cast<char>(std::tolower(u));
    else if (!out.empty() && out.back() != '-') out += '-';
  }
  while (!out.empty() && (out.back() == '-' || out.back() == '.')) out.pop_back();
  while (!out.empty() && out.front() == '.') out.erase(out.begin());
  return out.empty() ? std::string("preset") : out;
}

std::string stem_of(const std::string &path) { return without_json_suffix(std::filesystem::path(path).filename().string()); }

std::optional<PresetOrigin> source_named(std::string_view s) {
  for (const PresetOrigin p : {PresetOrigin::builtin, PresetOrigin::user, PresetOrigin::bench, PresetOrigin::import})
    if (name_of(p) == s) return p;
  return std::nullopt;
}

json::Value settings_json(const Values &v) {
  json::Value o = json::Value::object();
  for (const auto &[k, value] : v) o.set(k, jstr(value));
  return o;
}

// The model a preset id names: the part between the source and the file / setup part.
std::optional<std::string> model_of_id(std::string_view id) {
  const size_t colon = id.find(':');
  if (colon == std::string_view::npos) return std::nullopt;
  const std::string_view source = id.substr(0, colon);
  std::string_view rest = id.substr(colon + 1);
  if (source == name_of(PresetOrigin::builtin)) {
    if (const size_t tp = rest.rfind(kSetupSuffix); tp != std::string_view::npos && tp + kSetupSuffix.size() < rest.size() &&
                                                    std::ranges::all_of(rest.substr(tp + kSetupSuffix.size()), [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; }))
      rest = rest.substr(0, tp);
    return std::string(rest);
  }
  const size_t last = rest.rfind(':');
  return last == std::string_view::npos ? std::nullopt : std::optional<std::string>(rest.substr(0, last));
}

[[noreturn]] void refuse_read_only(const Preset &p) {
  if (p.source == PresetOrigin::builtin)
    throw ApiError(status::kConflict, "read_only", "Built-in presets can be copied or hidden, not changed or deleted. Save a copy to edit it.");
  throw ApiError(status::kConflict, "read_only", "A benchmark run's settings stay with the run. Save them as a preset to rename them.");
}

}  // namespace

std::string_view name_of(PresetOrigin s) {
  switch (s) {
    case PresetOrigin::builtin: return "builtin";
    case PresetOrigin::user: return "user";
    case PresetOrigin::bench: return "bench";
    case PresetOrigin::import: return "import";
  }
  return "user";
}

json::Value to_json(const Preset &p) {
  return jobj({{"id", jstr(p.id)},
               {"source", jstr(name_of(p.source))},
               {"name", jstr(p.name)},
               {"description", jstr_or_null(p.description)},
               {"tag", jstr_or_null(p.tag)},
               {"file_name", jstr_or_null(p.file_name)},
               {"saved_at_ms", jint_or_null(p.saved_at_ms)},
               {"run_id", jint_or_null(p.run_id)},
               {"hidden", jbool(p.hidden)},
               {"foreign_model", jstr_or_null(p.foreign_model)},
               {"model", p.model},
               {"machine", p.machine},
               {"engine", p.engine},
               {"settings", settings_json(p.settings)},
               {"results", p.results}});
}

json::Value export_json(const Preset &p) {
  json::Value v = to_json(p);
  for (const std::string_view k : {"id", "source", "hidden", "saved_at_ms"}) v.erase(k);
  json::Value out = jobj({{"format", jstr(kPresetFormat)}});
  for (auto &[k, value] : v.obj) out.set(k, std::move(value));
  return out;
}

std::variant<PresetFile, std::string> parse_preset_file(const json::Value &content, std::string_view file_name) {
  if (!content.is_object()) return std::string(file_name) + " is not a preset: a preset file is one JSON object. Nothing was imported.";
  PresetFile f = preset_fields(content, file_name);
  if (f.settings.empty())
    return std::string(file_name) + " has no \"settings\" object. " +
           (f.bench ? "This benchmark did not record its server settings (\"server_config\"), so there is nothing to apply. Choose another file."
                    : "A preset or benchmark file lists its settings under \"settings\", so there is nothing to apply. Choose another file.");
  return f;
}

PresetFile preset_fields(const json::Value &content, std::string_view file_name) {
  const json::Value *server = content.get_object("server_config");
  const std::optional<std::string> format = text_at(&content, "format");
  std::optional<Values> settings = read_settings(content.get("settings"));
  if (!settings) settings = read_settings(server ? server->get("settings") : nullptr);
  PresetFile f{.name = text_at(&content, "name").value_or(without_json_suffix(file_name)), .bench = format && format->starts_with(kBenchFormatPrefix)};
  const json::Value *m = content.get("model");
  if (!m || m->is_null()) m = server ? server->get("model") : nullptr;
  f.model_id = m && m->is_object() ? text_at(m, "id") : m && m->is_string() && !m->str.empty() ? std::optional<std::string>(m->str) : std::nullopt;
  if (f.model_id) {
    const std::optional<std::string> weights = m->is_object() ? (text_at(m, "weights_id") ? text_at(m, "weights_id") : text_at(m, "weights_sha256")) : std::nullopt;
    f.model = jobj({{"id", jstr(*f.model_id)}, {"arch", jstr_or_null(m->is_object() ? text_at(m, "arch") : std::nullopt)}, {"weights_id", jstr_or_null(weights)}});
  }
  if (const json::Value *machine = content.get_object("machine"); machine && text_at(machine, "gpu"))
    f.machine = jobj({{"cards", number_or_null(number_of(machine->get("cards")).value_or(1))},
                      {"gpu", jstr(*text_at(machine, "gpu"))},
                      {"vram_gib", number_or_null(number_of(machine->get("vram_gib")))}});
  if (const json::Value *engine = content.get_object("engine"))
    f.engine = jobj({{"version", jstr_or_null(text_at(engine, "version"))}, {"commit", jstr_or_null(text_at(engine, "commit"))}});
  f.settings = std::move(settings).value_or(Values{});
  f.results = read_results(content.get("results"));
  return f;
}

HiddenPresets HiddenPresets::from_json(const json::Value &v) {
  HiddenPresets h;
  if (const json::Value *list = v.is_object() ? v.get_array("hidden") : nullptr)
    for (const json::Value &id : list->arr)
      if (id.is_string()) h.hidden.push_back(id.str);
  return h;
}

json::Value HiddenPresets::to_json() const {
  json::Value list = jarr();
  for (const std::string &id : hidden) list.push(jstr(id));
  return jobj({{"hidden", list}});
}

// ---- the shelf

PresetShelf::PresetShelf(const ConsolePaths &paths, const Catalog &cat, ConsoleStore &store, SettingsFiles &files)
    : user_presets_dir_(join_path(paths.model_envs_dir, "user-presets")), runs_dir_(join_path(paths.console_dir, "bench/runs")), cat_(cat), store_(store), files_(files) {}

std::string PresetShelf::folder_of(std::string_view model_id) const { return join_path(user_presets_dir_, std::string(model_id)); }

void PresetShelf::mark_hidden(Preset &p) const {
  const HiddenPresets h = store_.get<HiddenPresets>();
  p.hidden = std::ranges::find(h.hidden, p.id) != h.hidden.end();
}

std::vector<Preset> PresetShelf::saved(std::string_view model_id) const {
  std::vector<std::string> paths;
  std::error_code ec;
  for (const auto &entry : std::filesystem::directory_iterator(folder_of(model_id), ec))
    if (entry.path().extension() == kJsonSuffix) paths.push_back(entry.path().string());
  std::ranges::sort(paths);
  std::vector<Preset> out;
  for (const std::string &path : paths) {
    std::string text;
    json::Value v;
    if (!read_text(path, text) || !json::parse(text, v)) continue;
    const std::variant<PresetFile, std::string> parsed = parse_preset_file(v, stem_of(path));
    const PresetFile *f = std::get_if<PresetFile>(&parsed);
    if (!f) continue;
    const PresetOrigin source = source_named(text_at(&v, "source").value_or("")).value_or(PresetOrigin::user);
    Preset p{.id = std::string(name_of(source)) + ":" + std::string(model_id) + ":" + stem_of(path),
             .source = source,
             .name = f->name,
             .description = text_at(&v, "description"),
             .tag = text_at(&v, "tag"),
             .file_name = text_at(&v, "file_name"),
             .saved_at_ms = int_at(v, "saved_at_ms"),
             .run_id = int_at(v, "run_id"),
             .hidden = false,
             .foreign_model = text_at(&v, "foreign_model"),
             .model = f->model,
             .machine = f->machine,
             .engine = f->engine,
             .settings = f->settings,
             .results = f->results,
             .model_id = std::string(model_id),
             .file = path};
    out.push_back(std::move(p));
  }
  return out;
}

// A benchmark run's settings, from its results.json, while no saved preset carries the run.
std::vector<Preset> PresetShelf::runs(std::string_view model_id, const std::vector<Preset> &saved_presets) const {
  std::vector<Preset> out;
  std::error_code ec;
  for (const auto &entry : std::filesystem::directory_iterator(runs_dir_, ec)) {
    std::string text;
    json::Value v;
    if (!read_text((entry.path() / "results.json").string(), text) || !json::parse(text, v)) continue;
    const std::variant<PresetFile, std::string> parsed = parse_preset_file(v, "results.json");
    const PresetFile *f = std::get_if<PresetFile>(&parsed);
    if (!f || f->model_id != model_id) continue;
    const std::string folder = entry.path().filename().string();
    std::optional<int64_t> run = int_at(v, "id");
    if (!run && !folder.empty() && std::ranges::all_of(folder, [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; })) run = std::stoll(folder);
    if (!run || std::ranges::any_of(saved_presets, [&](const Preset &p) { return p.run_id == run; })) continue;
    json::Value results = f->results;
    if (results.is_object()) results.set("run_id", jint(*run));
    out.push_back({.id = std::string(name_of(PresetOrigin::bench)) + ":" + std::string(model_id) + ":" + std::string(kRunPrefix) + std::to_string(*run),
                   .source = PresetOrigin::bench,
                   .name = text_at(&v, "name").value_or("Run " + std::to_string(*run)),
                   .saved_at_ms = int_at(v, "finished_at_ms"),
                   .run_id = run,
                   .model = f->model,
                   .machine = f->machine,
                   .engine = f->engine,
                   .settings = f->settings,
                   .results = results,
                   .model_id = std::string(model_id)});
  }
  std::ranges::sort(out, [](const Preset &a, const Preset &b) { return a.run_id > b.run_id; });  // newest run first
  return out;
}

std::vector<Preset> PresetShelf::list(std::string_view model_id) {
  const ModelInfo m = files_.model(model_id);
  std::vector<Preset> out;
  for (const ShippedPreset &s : shipped_presets(cat_, files_.model_file(m), m))
    out.push_back({.id = s.id,
                   .source = PresetOrigin::builtin,
                   .name = s.name,
                   .description = s.description,
                   .model = jobj({{"id", jstr(model_id)}, {"arch", m.arch.empty() ? jnull() : jstr(m.arch)}, {"weights_id", jnull()}}),
                   .settings = s.settings,
                   .model_id = std::string(model_id)});
  std::vector<Preset> kept = saved(model_id);
  std::vector<Preset> from_runs = runs(model_id, kept);
  for (const PresetOrigin source : {PresetOrigin::user, PresetOrigin::bench, PresetOrigin::import}) {
    for (Preset &p : kept)
      if (p.source == source) out.push_back(std::move(p));
    if (source == PresetOrigin::bench) std::ranges::move(from_runs, std::back_inserter(out));
  }
  for (Preset &p : out) mark_hidden(p);
  return out;
}

std::optional<Preset> PresetShelf::find(std::string_view id) {
  const std::optional<std::string> model_id = model_of_id(id);
  if (!model_id) return std::nullopt;
  try {
    for (Preset &p : list(*model_id))
      if (p.id == id) return std::move(p);
  } catch (const ApiError &) {  // its model left the models folder
  }
  return std::nullopt;
}

Preset PresetShelf::require(std::string_view id) {
  std::optional<Preset> p = find(id);
  if (!p) throw ApiError(status::kNotFound, "not_found", "This preset no longer exists. Reload the list.");
  return std::move(*p);
}

void PresetShelf::write(const Preset &p) const {
  json::Value v = export_json(p);
  v.set("source", jstr(name_of(p.source)));
  v.set("saved_at_ms", jint_or_null(p.saved_at_ms));
  std::error_code ec;
  std::filesystem::create_directories(std::filesystem::path(p.file).parent_path(), ec);
  std::string err;
  if (!write_text_atomic(p.file, json::dump(v, json::Style::python) + "\n", &err))
    throw ApiError(status::kInternal, "write_failed", "Could not save the preset: " + err + ". Check that " + tilde(user_presets_dir_) + " is writable.");
}

Preset PresetShelf::create(NewPreset n) {
  const ModelInfo m = files_.model(n.model_id);
  std::lock_guard<std::mutex> g(write_mu_);
  const std::vector<Preset> kept = saved(n.model_id);
  // A run's settings are filed under "From benchmarks" until a preset carries the run; a copy of one is the user's own.
  if (n.source == PresetOrigin::user && n.run_id && std::ranges::none_of(kept, [&](const Preset &p) { return p.run_id == n.run_id; })) n.source = PresetOrigin::bench;
  else if (n.source == PresetOrigin::user) n.run_id.reset();
  if (n.source == PresetOrigin::user && std::ranges::any_of(kept, [&](const Preset &p) { return p.source == PresetOrigin::user && p.name == n.file.name; }))
    throw ApiError(status::kConflict, "exists", "A preset named \"" + n.file.name + "\" exists. Choose another name.");
  Values settings;
  for (const auto &[k, v] : n.file.settings) {
    const Spec *s = cat_.find(k);
    if (!s || !kept_out_of_presets(*s)) settings[k] = v;
  }
  const std::string slug = slug_of(n.file.name);
  std::string path = join_path(folder_of(n.model_id), slug + std::string(kJsonSuffix));
  for (int i = 2; is_file(path); ++i) path = join_path(folder_of(n.model_id), slug + "-" + std::to_string(i) + std::string(kJsonSuffix));
  Preset p{.id = std::string(name_of(n.source)) + ":" + n.model_id + ":" + stem_of(path),
           .source = n.source,
           .name = n.file.name,
           .file_name = n.file_name,
           .saved_at_ms = unix_now_ms(),
           .run_id = n.run_id,
           .foreign_model = n.foreign_model,
           .model = n.file.model.is_null() ? jobj({{"id", jstr(n.model_id)}, {"arch", m.arch.empty() ? jnull() : jstr(m.arch)}, {"weights_id", jnull()}}) : n.file.model,
           .machine = n.file.machine,
           .engine = n.file.engine,
           .settings = settings,
           .results = n.file.results,
           .model_id = n.model_id,
           .file = path};
  write(p);
  return p;
}

Preset PresetShelf::rename(std::string_view id, std::string_view name) {
  Preset p = require(id);
  std::lock_guard<std::mutex> g(write_mu_);
  if (p.file.empty()) refuse_read_only(p);
  const std::string wanted(name);
  if (p.source == PresetOrigin::user &&
      std::ranges::any_of(saved(p.model_id), [&](const Preset &o) { return o.source == PresetOrigin::user && o.name == wanted && o.id != p.id; }))
    throw ApiError(status::kConflict, "exists", "A preset named \"" + wanted + "\" exists. Choose another name.");
  p.name = wanted;
  write(p);
  return p;
}

Preset PresetShelf::set_hidden(std::string_view id, bool hidden) {
  Preset p = require(id);
  std::lock_guard<std::mutex> g(write_mu_);
  HiddenPresets h = store_.get<HiddenPresets>();
  std::erase(h.hidden, p.id);
  if (hidden) h.hidden.push_back(p.id);
  store_.put(h);
  p.hidden = hidden;
  return p;
}

void PresetShelf::remove(std::string_view id) {
  const Preset p = require(id);
  if (p.file.empty()) refuse_read_only(p);
  std::lock_guard<std::mutex> g(write_mu_);
  std::error_code ec;
  if (!std::filesystem::remove(p.file, ec) || ec)
    throw ApiError(status::kInternal, "write_failed", "Could not delete " + tilde(p.file) + (ec ? ": " + ec.message() : std::string()) + ".");
  HiddenPresets h = store_.get<HiddenPresets>();
  if (std::erase(h.hidden, p.id) > 0) store_.put(h);
}

}  // namespace xenithium::launch::web
