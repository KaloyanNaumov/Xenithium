// Xenithium · the memory plan in words (memory/plan.hpp): one text for every front end.
#include <cmath>
#include <cstdio>
#include <string>

#include "xenithium/memory/plan.hpp"
#include "xenithium/settings/rule.hpp"

namespace xenithium::memory {

namespace {

constexpr int64_t kPageTokens = 64;  // the KV pages' tokens: a slot's share is named in whole pages

}  // namespace

std::string kv_capacity_text(int64_t kv_tokens, int64_t context, int slots) {
  using settings::with_commas;
  if (kv_tokens <= 0 || context <= 0 || slots <= 0) return "";
  const int64_t full = kv_tokens / context;
  if (full >= slots) return "every one of the " + std::to_string(slots) + " slots can reach the full " + with_commas(context) + "-token max context at once";
  const int64_t each = kv_tokens / slots / kPageTokens * kPageTokens;
  std::string t = full <= 0 ? "less than one request at the full " + with_commas(context) + "-token max context"
                            : std::to_string(full) + (full == 1 ? " request" : " requests") + " at the full " + with_commas(context) + "-token max context";
  if (slots > 1) t += ", or all " + std::to_string(slots) + " slots at " + with_commas(each) + " tokens each";
  return t;
}

std::string kv_delta_text(int64_t tokens, int64_t now) {
  if (tokens <= 0 || now <= 0) return "";
  const double pct = 100.0 * (static_cast<double>(tokens) - static_cast<double>(now)) / static_cast<double>(now);
  constexpr double kSamePct = 0.05, kWholePct = 9.95;  // below: "same"; from: no decimal (what %.1f would round to 10.0)
  if (std::fabs(pct) < kSamePct) return "same";
  char b[32];
  std::snprintf(b, sizeof b, std::fabs(pct) < kWholePct ? "%+.1f %%" : "%+.0f %%", pct);
  return b;
}

std::string gib_text(double gib) {
  constexpr double kWholeGib = 100;  // from here no decimal
  char b[32];
  std::snprintf(b, sizeof b, gib >= kWholeGib ? "%.0f" : "%.1f", gib);
  return b;
}

}  // namespace xenithium::memory
