// qwen38 · the model's part of the runtime control (core/runtime_control.hpp). The engine thread calls these between two steps, when no
// stage of the exchange and no kernel reads what a verb moves:
//   eplb.set     step_interval, window_size, max_moves_per_rank, move_min_gain, tier_hysteresis, round_mib, log_balancedness
//   eplb.pause / eplb.resume / eplb.rearrange / eplb.save / eplb.load
//   kv.set       grow_floor_mib (what a KV grow keeps free per card)
//   debug.set    pf_profile mode (modes 2 and 3 read events of profiling queues, made at start)
// The names are vLLM's (EPLBConfig and the eplb verbs); window_size is the load window in decode steps (the half-life is half of it).
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>

#include "model_internal.hpp"
#include "xenithium/model/route_counts.hpp"

namespace xenithium::arch::qwen38 {

namespace {
using core::CtlArgs;
using core::CtlParam;
using core::CtlResult;
using core::CtlValue;
CtlValue ci(int64_t v) { return CtlValue::integer(v); }
CtlValue cr(double v) { return CtlValue::real(v); }
void note(CtlResult &r, const char *name, CtlValue before, CtlValue after) {
  if (before != after) r.changes.push_back({name, std::move(before), std::move(after)});
}
}  // namespace

std::vector<CtlParam> Model::runtime_params() const {
  using core::ctl_param;
  std::vector<CtlParam> out;
  const bool on = xpn_ != nullptr && x_st_.on;
  const std::string off = "the expert exchange is " + ls_.exchange;
  auto eplb = [&](CtlParam p) {
    if (!on) p.live = false, p.unavailable = off;
    out.push_back(std::move(p));
  };
  const char *ev = "eplb.set";
  const int spares = static_cast<int>(x_spare_mem_[0].size());
  eplb(ctl_param("eplb.step_interval", "int", ev, "Decode steps between planner rounds.", ci(std::max(1, opt_.exchange_period)), "steps", 1, 1 << 20));
  eplb(ctl_param("eplb.window_size", "int", ev, "The measured load's window in decode steps: its weight halves every window_size / 2 steps.", ci(std::llround(2 * opt_.exchange_half_life)), "steps", 2, 1 << 20));
  eplb(ctl_param("eplb.max_moves_per_rank", "int", ev, "Experts swapped per round on each card; at most the spare blobs the VRAM plan set aside at load.", ci(xpn_ ? xpn_->options().max_moves : 0), "swaps", 1,
                 std::max(1, spares)));
  eplb(ctl_param("eplb.move_min_gain", "float", ev, "A swap must raise the hit ratio by this fraction of the window's reads.", cr(opt_.exchange_min_gain), "", 0, 1));
  eplb(ctl_param("eplb.tier_hysteresis", "float", ev, "A cold expert replaces a hot one when its load exceeds the hot one's times this.", cr(opt_.exchange_hysteresis), "x", 1, 100));
  eplb(ctl_param("eplb.round_mib", "int", ev, "Bytes one card copies per round in one direction. 0 = no cap.", ci(opt_.exchange_round_mib), "MiB", 0, 1 << 20));
  eplb(ctl_param("eplb.decode_token_weight", "float", ev, "What the planning load multiplies the decode steps' reads by (vLLM's decode_token_weight).", cr(opt_.exchange_decode_weight), "", 0, 1e9));
  eplb(ctl_param("eplb.prefill_token_weight", "float", ev,
                 "What the planning load multiplies the prompt calls' routed picks by (vLLM's prefill_token_weight). 0 = decode only; about 0.01 weighs one 4096-row chunk like one decode step per expert.",
                 cr(opt_.exchange_prefill_weight), "", 0, 1e9));
  eplb(ctl_param("eplb.log_balancedness", "bool", ev, "One log line per round that moves experts (also debug.set part eplb, bounded).", CtlValue::boolean(opt_.exchange_log)));
  {
    CtlParam p = ctl_param("eplb.scope", "str", ev, "layer: a layer keeps its hot count; global: one budget over all layers.", CtlValue::text(opt_.exchange_global ? "global" : "layer"));
    p.live = false;
    p.restart_reason = "the planner's tables are built for the scope at load; restart with --eplb-config xen_scope";
    out.push_back(std::move(p));
  }
  {
    CtlParam p = ctl_param("eplb.paused", "bool", "eplb.pause", "Rounds held (eplb.pause) or running (eplb.resume).", CtlValue::boolean(x_paused_));
    if (!on) p.live = false, p.unavailable = off;
    out.push_back(std::move(p));
  }
  {
    CtlParam p = ctl_param("kv.grow_floor_mib", "float", "kv.set", "What a KV grow (kv.resize, kv.fit) keeps free on every card, never less than the step graphs' room.",
                           cr(static_cast<double>(kv_graph_keep_bytes(0)) / 1048576.0), "MiB", 0, 1 << 20);
    p.start = cr(std::max(opt_.reserve_gib * 1024.0, kGraphRoomMiB + 32));
    if (!kv_extensible()) p.live = false, p.unavailable = "the KV pool is not extensible in this engine";
    out.push_back(std::move(p));
  }
  return out;
}

CtlResult Model::runtime_set(const std::string &verb, const CtlArgs &args) {
  if (verb.rfind("eplb.", 0) == 0) return eplb_verb(verb, args);
  if (verb == "kv.set") {
    if (const std::string u = core::ctl_unknown(args, {"grow_floor_mib"}); !u.empty()) return CtlResult::bad(u);
    std::string why;
    std::optional<double> mib;
    if (!core::ctl_num(args, "grow_floor_mib", 0, 1 << 20, mib, why)) return CtlResult::bad(why);
    if (!kv_extensible()) return CtlResult::refuse("the KV pool is not extensible in this engine (no kv.resize either): there is no grow to keep a floor for");
    CtlResult r;
    r.ok = true;
    if (mib) {
      const double before = static_cast<double>(kv_graph_keep_bytes(0)) / 1048576.0;
      kv_grow_floor_mib_ = *mib;
      note(r, "grow_floor_mib", cr(before), cr(static_cast<double>(kv_graph_keep_bytes(0)) / 1048576.0));
    }
    return r;
  }
  if (verb == "debug.set") {
    std::optional<int64_t> mode;
    std::string why;
    if (!core::ctl_int(args, "mode", 1, 3, mode, why)) return CtlResult::bad(why);
    if (mode && *mode >= 2 && !fab_.profiling())
      return CtlResult::refuse("pf_profile mode " + std::to_string(*mode) + " reads the events of profiling queues, which are made at start: restart with XEN_PF_PROFILE set", true);
    CtlResult r;
    r.ok = true;
    return r;
  }
  return CtlResult::refuse("this model has no runtime `" + verb + "`");
}

CtlResult Model::eplb_verb(const std::string &verb, const CtlArgs &args) {
  if (!xpn_ || !load_ || !x_st_.on) return CtlResult::refuse("the expert exchange is " + ls_.exchange + ": there is no planner to steer");
  CtlResult r;
  if (verb == "eplb.set") {
    if (const std::string u = core::ctl_unknown(args, {"step_interval", "window_size", "max_moves_per_rank", "move_min_gain", "tier_hysteresis", "round_mib", "log_balancedness", "decode_token_weight", "prefill_token_weight"}); !u.empty())
      return CtlResult::bad(u);
    const int spares = static_cast<int>(x_spare_mem_[0].size());
    std::string why;
    std::optional<int64_t> interval, window, moves, round_mib;
    std::optional<double> gain, hyst, dw, pw;
    std::optional<bool> log;
    if (!core::ctl_int(args, "step_interval", 1, 1 << 20, interval, why) || !core::ctl_int(args, "window_size", 2, 1 << 20, window, why) ||
        !core::ctl_int(args, "max_moves_per_rank", 1, 1 << 20, moves, why) || !core::ctl_num(args, "move_min_gain", 0, 1, gain, why) ||
        !core::ctl_num(args, "tier_hysteresis", 1, 100, hyst, why) || !core::ctl_int(args, "round_mib", 0, 1 << 20, round_mib, why) || !core::ctl_bool(args, "log_balancedness", log, why) ||
        !core::ctl_num(args, "decode_token_weight", 0, 1e9, dw, why) || !core::ctl_num(args, "prefill_token_weight", 0, 1e9, pw, why))
      return CtlResult::bad(why);
    if (moves && *moves > spares)
      return CtlResult::refuse("max_moves_per_rank " + std::to_string(*moves) + " is above the " + std::to_string(spares) +
                                   " spare VRAM blobs per card set aside at load (the swaps' landing places); restart with more cold room (--hot fewer)",
                               true);
    r.ok = true;
    if (interval) {
      note(r, "step_interval", ci(std::max(1, opt_.exchange_period)), ci(*interval));
      opt_.exchange_period = static_cast<int>(*interval);
    }
    if (window) {
      note(r, "window_size", ci(std::llround(2 * opt_.exchange_half_life)), ci(*window));
      opt_.exchange_half_life = static_cast<double>(*window) / 2.0;
      load_->set_half_life(opt_.exchange_half_life);
    }
    if (moves) {
      note(r, "max_moves_per_rank", ci(xpn_->options().max_moves), ci(*moves));
      opt_.exchange_max_moves = static_cast<int>(*moves);
    }
    if (gain) {
      note(r, "move_min_gain", cr(opt_.exchange_min_gain), cr(*gain));
      opt_.exchange_min_gain = *gain;
    }
    if (hyst) {
      note(r, "tier_hysteresis", cr(opt_.exchange_hysteresis), cr(*hyst));
      opt_.exchange_hysteresis = *hyst;
    }
    if (round_mib) {
      note(r, "round_mib", ci(opt_.exchange_round_mib), ci(*round_mib));
      opt_.exchange_round_mib = *round_mib;
    }
    if (dw) {
      note(r, "decode_token_weight", cr(opt_.exchange_decode_weight), cr(*dw));
      opt_.exchange_decode_weight = *dw;
    }
    if (pw) {
      note(r, "prefill_token_weight", cr(opt_.exchange_prefill_weight), cr(*pw));
      opt_.exchange_prefill_weight = *pw;
    }
    if (log) {
      note(r, "log_balancedness", CtlValue::boolean(opt_.exchange_log), CtlValue::boolean(*log));
      opt_.exchange_log = *log;
    }
    // the planner's bounds for the next rounds (a round in flight keeps the ones it planned with)
    const int max_moves = std::min(spares, opt_.exchange_max_moves > 0 ? opt_.exchange_max_moves : spares);
    xpn_->set_bounds(max_moves, opt_.exchange_round_mib * 1048576, opt_.exchange_hysteresis, opt_.exchange_min_gain);
    return r;
  }
  if (const std::string u = core::ctl_unknown(args, verb == "eplb.load" ? std::initializer_list<const char *>{"path", "rearrange"} : std::initializer_list<const char *>{}); !u.empty())
    return CtlResult::bad(u);
  if (verb == "eplb.pause" || verb == "eplb.resume") {
    const bool want = verb == "eplb.pause";
    r.ok = true;
    note(r, "paused", CtlValue::boolean(x_paused_), CtlValue::boolean(want));
    x_paused_ = want;
    if (want) x_rearrange_ = false;
    return r;
  }
  if (verb == "eplb.rearrange") {
    if (x_paused_) return CtlResult::refuse("rounds are paused: resume them first");
    if (xr_stage_ != 0) return CtlResult::refuse("a round is in flight (stage " + std::to_string(xr_stage_) + "): ask after it completes");
    x_rearrange_ = true;
    r.ok = true;
    r.extra.emplace_back("round", CtlValue::text("at the next step boundary with no split prompt call in flight; bounded by the move cap, the byte cap and the hysteresis"));
    return r;
  }
  if (verb == "eplb.save") {
    if (!rec_) return CtlResult::refuse("no ranking file is recorded (--hot-rank empty): there is nothing to save");
    const uint64_t before = static_cast<uint64_t>(rec_->saves());
    save_ranking(true);
    if (static_cast<uint64_t>(rec_->saves()) == before) return CtlResult::refuse("the ranking file was not written: " + rec_->status());
    r.ok = true;
    r.extra.emplace_back("path", CtlValue::text(rec_->path()));
    r.extra.emplace_back("saves", ci(rec_->saves()));
    return r;
  }
  if (verb == "eplb.load") {
    namespace fs = std::filesystem;
    if (!rec_) return CtlResult::refuse("no ranking file is recorded (--hot-rank empty): there is nothing to load");
    std::string path = rec_->path();
    if (const core::CtlValue *v = core::ctl_find(args, "path")) {
      if (v->kind != CtlValue::Kind::text || v->s.empty()) return CtlResult::bad("path must be a non-empty string");
      path = v->s;
    }
    std::optional<bool> rearrange;
    std::string why;
    if (!core::ctl_bool(args, "rearrange", rearrange, why)) return CtlResult::bad(why);
    // a file of the ranking's own folder only: the route is an admin's, but it reads what the server's user can
    const fs::path dir = fs::path(rec_->path()).parent_path();
    if (fs::path(path).is_relative()) path = (dir / path).string();
    std::error_code ec;
    if (fs::weakly_canonical(fs::path(path).parent_path(), ec) != fs::weakly_canonical(dir, ec))
      return CtlResult::refuse("path must be a file of the ranking file's folder (" + dir.string() + ")");
    std::vector<double> scores;
    try {
      scores = model::read_route_counts(path, cfg_.layers, cfg_.experts);
    } catch (const std::exception &e) {
      return CtlResult::refuse(std::string("the ranking ") + path + " does not read: " + e.what());
    }
    const double reads = std::max(16.0, load_->total() / std::max(1, cfg_.layers));
    load_->seed(scores, reads);  // the measured load restarts from the file; the traffic decides again within the window
    plan_info_ = plan_info();
    r.ok = true;
    r.extra.emplace_back("path", CtlValue::text(path));
    if (rearrange.value_or(false) && !x_paused_ && xr_stage_ == 0) x_rearrange_ = true;
    r.extra.emplace_back("rearrange", CtlValue::boolean(x_rearrange_));
    return r;
  }
  return CtlResult::bad("unknown eplb verb `" + verb + "`");
}

}  // namespace xenithium::arch::qwen38
