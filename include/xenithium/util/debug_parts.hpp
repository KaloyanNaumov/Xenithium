// Xenithium · bounded debug lines per part (the runtime control's debug.set; vLLM's names: part, on, duration_s, count).
// The diagnostics that were environment flags read once at start (XEN_PF_LOG, XEN_REQ_LOG, XEN_SPILL_LOG) and the expert planner's
// round log are parts here: a site asks `take(part)` before it prints and prints only when it is true. A part is on from the
// environment (unbounded, as before), or armed for a duration and a number of lines: it switches itself off at whichever comes
// first and says so in one line. A line is one `take` that answered true (a site that prints several rows for one event takes once).
// The prefill profile (XEN_PF_PROFILE 1 / 2 / 3) is a mode, not lines: armed for a duration and a number of prefill calls, it is
// latched at the start of each call (`pf_profile_acquire`), so it only ever changes between calls.
// Header only, lock free: the sites run on the engine thread and on workers, the control verb on a connection thread.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "xenithium/util/env.hpp"

namespace xenithium::util::dbg {

enum Part : int { pf_log = 0, req_log, spill_log, eplb, pf_profile, kPartCount };

struct PartInfo {
  const char *name;
  const char *env;   // the environment flag that turns it on for the whole run (nullptr: none)
  const char *help;
};

inline constexpr PartInfo kParts[kPartCount] = {
    {"pf_log", "XEN_PF_LOG", "prefill calls: each call's plan, the decode gap, the parts of a split call, the prefix cache's holds"},
    {"req_log", "XEN_REQ_LOG", "one line per finished request"},
    {"spill_log", "XEN_SPILL_LOG", "every KV spill save and reload (otherwise only those that held the engine thread over 1 s)"},
    {"eplb", nullptr, "the expert planner: one line per round that moves experts (hit ratio, swaps, bytes)"},
    {"pf_profile", "XEN_PF_PROFILE", "prefill profile mode 1 / 2 / 3 (calls); 2 and 3 need an engine started with XEN_PF_PROFILE set"},
};

inline constexpr double kDefaultDurationS = 120;
inline constexpr double kMaxDurationS = 3600;
inline constexpr int64_t kDefaultCount = 200;
inline constexpr int64_t kMaxCount = 100000;

struct Slot {
  std::atomic<int64_t> until_ms{0};  // armed until (steady clock ms since the process epoch); 0 = not armed
  std::atomic<int64_t> left{0};      // lines (calls for pf_profile) left
  std::atomic<int64_t> emitted{0};   // since armed
  std::atomic<int> mode{0};          // pf_profile: the mode armed
};

inline Slot &slot(Part p) {
  static Slot s[kPartCount];
  return s[p];
}

inline int64_t now_ms() {
  static const auto t0 = std::chrono::steady_clock::now();
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() + 1;
}

// The environment's setting of a part, read once: lines unbounded (pf_profile: its mode).
inline int env_mode(Part p) {
  static const int modes[kPartCount] = {
      util::env_flag("XEN_PF_LOG") ? 1 : 0,
      util::env_flag("XEN_REQ_LOG") ? 1 : 0,
      util::env_flag("XEN_SPILL_LOG") ? 1 : 0,
      0,
      [] {
        const char *v = util::env_value("XEN_PF_PROFILE");
        return v == nullptr ? 0 : std::strcmp(v, "2") == 0 ? 2 : std::strcmp(v, "3") == 0 ? 3 : 1;
      }(),
  };
  return modes[p];
}

inline void note_off(Part p, const char *why) {
  std::fprintf(stderr, "[debug %s] off (%s) after %lld %s\n", kParts[p].name, why, static_cast<long long>(slot(p).emitted.load()), p == pf_profile ? "calls" : "lines");
}

// Disarm: the part is off (the environment's setting stays).
inline void disarm(Part p, const char *why) {
  Slot &s = slot(p);
  if (s.until_ms.exchange(0) != 0) note_off(p, why);
  s.left.store(0);
  s.mode.store(0);
}

// Arm for `duration_s` and `count` lines (pf_profile: calls, at `mode`); re-arming restarts the window.
inline void arm(Part p, double duration_s, int64_t count, int mode = 1) {
  Slot &s = slot(p);
  s.emitted.store(0);
  s.left.store(count);
  s.mode.store(mode);
  s.until_ms.store(now_ms() + static_cast<int64_t>(duration_s * 1000.0));
  std::fprintf(stderr, "[debug %s] on for at most %.0f s or %lld %s\n", kParts[p].name, duration_s, static_cast<long long>(count), p == pf_profile ? "prefill calls" : "lines");
}

// True while the part is armed (not the environment's): the window has time and lines left. Expires it when not.
inline bool armed(Part p) {
  Slot &s = slot(p);
  const int64_t until = s.until_ms.load(std::memory_order_relaxed);
  if (until == 0) return false;
  if (now_ms() >= until) return disarm(p, "duration"), false;
  return s.left.load(std::memory_order_relaxed) > 0;
}

// One line of `p` may be printed: true from the environment, or while the part is armed (the line is counted; the last one switches
// the part off).
inline bool take(Part p) {
  if (p != pf_profile && env_mode(p) != 0) return true;
  if (!armed(p)) return false;
  Slot &s = slot(p);
  s.emitted.fetch_add(1, std::memory_order_relaxed);
  if (s.left.fetch_sub(1, std::memory_order_relaxed) <= 1) disarm(p, "count");
  return true;
}

// The prefill profile mode for the call that starts now: the armed window's (one call counted), else the environment's.
inline int pf_profile_acquire() {
  if (armed(pf_profile)) {
    Slot &s = slot(pf_profile);
    const int mode = s.mode.load(std::memory_order_relaxed);
    s.emitted.fetch_add(1, std::memory_order_relaxed);
    if (s.left.fetch_sub(1, std::memory_order_relaxed) <= 1) disarm(pf_profile, "count");
    return mode;
  }
  return env_mode(pf_profile);
}

struct PartState {
  const char *name;
  const char *help;
  bool env = false;       // on from the environment for the whole run
  bool on = false;        // armed now (or env)
  double seconds_left = 0;
  int64_t lines_left = 0;
  int64_t emitted = 0;
  int mode = 0;           // pf_profile
};

inline std::vector<PartState> state() {
  std::vector<PartState> out;
  for (int i = 0; i < kPartCount; ++i) {
    const Part p = static_cast<Part>(i);
    PartState st{kParts[i].name, kParts[i].help};
    st.env = env_mode(p) != 0;
    const bool a = armed(p);
    st.on = st.env || a;
    if (a) {
      Slot &s = slot(p);
      st.seconds_left = std::max(0.0, static_cast<double>(s.until_ms.load() - now_ms()) / 1000.0);
      st.lines_left = s.left.load();
      st.emitted = s.emitted.load();
      st.mode = s.mode.load();
    } else if (p == pf_profile) {
      st.mode = env_mode(p);
    }
    out.push_back(st);
  }
  return out;
}

inline int find_part(const std::string &name) {
  for (int i = 0; i < kPartCount; ++i)
    if (name == kParts[i].name) return i;
  return -1;
}

}  // namespace xenithium::util::dbg
