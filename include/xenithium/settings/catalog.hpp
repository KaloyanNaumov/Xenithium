// Xenithium · the catalog: every setting of the server and its front ends, in group order. One entry per setting
// (src/settings/catalog/<group>.cpp); the default of a bound entry is the initialiser of its serve::Options field.
#pragma once

#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/settings/setting.hpp"

namespace xenithium::settings {

// Setting id (Setting::id()) -> its value as text. Files, the environment and front ends speak text; serve::Options
// is filled from it once (apply()).
using Values = std::map<std::string, std::string, std::less<>>;

class Catalog {
 public:
  Catalog();
  [[nodiscard]] std::span<const Setting> all() const { return entries_; }  // group order, then declaration order
  [[nodiscard]] const Setting *find(std::string_view id) const;  // a key (or an alias or a former key) or a flag-only entry's flag
  [[nodiscard]] const Setting *find_flag(std::string_view flag) const;  // the first entry with this flag or one of its aliases
  // Two spellings of one setting among the command line's words (a flag and its alias, `--slots 4 --max-num-seqs 8`), the values
  // skipped: the refusal text naming both, else nothing. The same spelling twice is not one (the last wins).
  [[nodiscard]] std::optional<std::string> spelling_conflict(std::span<const std::string> args) const;
  [[nodiscard]] std::string default_of(const Setting &s) const;
  [[nodiscard]] Values defaults() const;  // every entry's id -> its default

 private:
  std::vector<Setting> entries_;
  serve::Options initial_;
};

[[nodiscard]] const Catalog &catalog();

[[nodiscard]] std::string_view group_name(Group g);  // "Capacity & memory"
[[nodiscard]] std::string_view group_brief(Group g);  // one plain sentence on what the group is about
[[nodiscard]] std::string_view group_id(Group g);  // "capacity"

// Fills the bound fields of `o` from `values` (ids the catalog does not know and unbound entries are skipped). Returns
// the ids whose text is not a value of the field's type (empty = all applied).
[[nodiscard]] std::vector<std::string> apply(const Values &values, serve::Options &o);

}  // namespace xenithium::settings
