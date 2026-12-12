// Xenithium · the catalog: the group files in display order, lookups by key and flag, defaults, and filling
// serve::Options from setting values.
#include "xenithium/settings/catalog.hpp"

#include <array>
#include <map>

#include "catalog/entries.hpp"

namespace xenithium::settings {

namespace {

struct GroupInfo {
  Group group;
  std::string_view id, name, brief;
  std::span<const Setting> (*entries)();
};

// Display order, from what is chosen first to what rarely changes: what and where, how much, how it decodes, how prompts
// are scheduled, the numerics, who may connect, the process, diagnostics; adapters last.
constexpr std::array<GroupInfo, kGroupCount> kGroups = {{
    {Group::model_network, "model_network", "Model & network",
     "What is served and where clients reach it: the checkpoint, its name in the API, the chat template, the address and port.", entries::model_network},
    {Group::capacity, "capacity", "Capacity & memory",
     "How much the server holds at once: parallel requests (slots), the longest conversation, the KV cache, and for MoE models how many "
     "experts live in GPU memory and which ones.",
     entries::capacity},
    {Group::speculative, "speculative", "Speculative decoding",
     "A small drafter guesses the next tokens and the model checks several at once: the same output, up to ~2x faster for one or two "
     "streams.",
     entries::speculative},
    {Group::prompt, "prompt", "Prompt processing & cache",
     "How prompts are read (prefill) while others are generating, and the prefix cache that lets a conversation's next turn skip what was "
     "already read.",
     entries::prompt},
    {Group::numerics, "numerics", "Numerics & kernels",
     "Precision and kernel choices. The defaults are measured and safe; change them for A/B tests. Settings marked as changing numerics "
     "alter the output slightly.",
     entries::numerics},
    {Group::trained_select, "trained_select", "Trained page selection", "", entries::trained_select},
    {Group::sampling, "sampling", "Sampling defaults",
     "How requests that do not choose their own sampling get sampled: temperature, top-p / top-k / min-p and the penalties. A request's own "
     "values always win; empty = the model's recommended values (generation_config.json).",
     entries::sampling},
    {Group::queue, "queue", "Queue & connections",
     "What happens when every slot is busy: how many requests may wait, in which order, and for how long.", entries::queue},
    {Group::runtime, "runtime", "Runtime",
     "The server process itself: sampler threads, warm-up, status log, and a GPU-less stub engine for API tests.", entries::runtime},
    {Group::diagnostics, "diagnostics", "Diagnostics",
     "Extra logging, profiling and reporting for debugging and benchmarks; the logging and profiling slow the server down. Off for normal "
     "use.",
     entries::diagnostics},
    {Group::adapters, "adapters", "Adapters", "", entries::adapters},
}};

const GroupInfo &info(Group g) {
  for (const GroupInfo &i : kGroups)
    if (i.group == g) return i;
  return kGroups.front();
}

}  // namespace

Catalog::Catalog() {
  for (const GroupInfo &g : kGroups)
    for (const Setting &s : g.entries()) entries_.push_back(s);
}

const Setting *Catalog::find(std::string_view id) const {
  for (const Setting &s : entries_) {
    if (s.id() == id || s.has_alias_key(id) || s.has_former_key(id)) return &s;
  }
  return nullptr;
}

const Setting *Catalog::find_flag(std::string_view flag) const {
  for (const Setting &s : entries_)
    if (s.has_flag(flag)) return &s;
  return nullptr;
}

std::optional<std::string> Catalog::spelling_conflict(std::span<const std::string> args) const {
  std::map<const Setting *, std::string_view> seen;  // the setting -> the spelling the line used first
  for (size_t i = 0; i < args.size(); ++i) {
    const Setting *s = find_flag(args[i]);
    if (!s) continue;  // unknown: the flag parser names it
    const auto [at, fresh] = seen.try_emplace(s, args[i]);
    if (!fresh && at->second != args[i])
      return std::string(at->second) + " and " + std::string(args[i]) + " are two spellings of one setting (" + std::string(s->label) +
             "): give one";
    if (!s->presence_flag) ++i;  // its value
  }
  return std::nullopt;
}

std::string Catalog::default_of(const Setting &s) const {
  if (s.default_text) return std::string(*s.default_text);
  return s.bound() ? s.bind.get(initial_) : std::string();
}

Values Catalog::defaults() const {
  Values v;
  for (const Setting &s : entries_) v.emplace(std::string(s.id()), default_of(s));
  return v;
}

const Catalog &catalog() {
  static const Catalog c;
  return c;
}

std::string_view group_name(Group g) { return info(g).name; }
std::string_view group_brief(Group g) { return info(g).brief; }
std::string_view group_id(Group g) { return info(g).id; }

std::vector<std::string> apply(const Values &values, serve::Options &o) {
  std::vector<std::string> bad;
  for (const auto &[id, text] : values) {
    const Setting *s = catalog().find(id);
    if (!s || !s->bound()) continue;
    if (!s->bind.set(o, text)) bad.push_back(id);
  }
  return bad;
}

}  // namespace xenithium::settings
