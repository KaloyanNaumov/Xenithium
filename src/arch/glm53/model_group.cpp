// Xenithium · glm53 Model: the prompt group pass (XEN_PROMPT_GROUP, model.hpp prefill_group).
//
// Why: at 32 rows per step the CPU pool reads each cold expert for about 1.2 rows, so a long prompt reads about 1.9 TB
// of cold weights (P1: 50.8 % of the prompt time waits for the pool). Layer-major over a group of chunks, the pool gets
// one request per layer with every chunk's rows (MoeCpuGroup): each cold expert is read once per group.
// Per layer: pass A (each chunk in order: mHC, attention, mHC, then the dense FFN or moe_route_group, which writes the
// chunk's cold list into its own mailbox and its x rows into the group's host x); one wait for both cards; both pools'
// group requests at the same time; pass B (each chunk's moe_decode, unchanged: its pool request is answered from the
// group's store). The MLA caches and KDA states advance chunk by chunk, as in the step path, and every kernel gets the
// step path's inputs, so the bits are the step path's.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>

#include "head.hpp"
#include "model_internal.hpp"
#include "xenithium/arch/glm53/model.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/kernels/rows.hpp"

namespace xenithium::arch::glm53 {

namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {
double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
int env_int(const char *name, int def) {
  const char *v = std::getenv(name);
  return v && v[0] ? std::atoi(v) : def;
}
constexpr int kGroupWaitMs = 60000;  // the host's bound on one pool group request (a P1 layer takes about 0.5 s)
}  // namespace

void Model::setup_group() {
  const int want = env_int("XEN_PROMPT_GROUP", 0);
  if (want <= 0) {
    ls_.prompt_group = "off";
    return;
  }
  if (!cpu_on_) {
    ls_.prompt_group = "off (no CPU pool: every expert is in VRAM)";
    return;
  }
  const int H = cfg_.hidden, cap = step_cap_;
  const size_t W = sets_->mhc.shape.width();
  const size_t per_row = W * 2 + static_cast<size_t>(H) * 2 * 2 + sizeof(k::MhcMix), per_chunk = k::kSegRec * 4 + sizeof(k::MoeRoute);
  const size_t budget = static_cast<size_t>(std::max(1, env_int("XEN_PROMPT_GROUP_MIB", 400))) << 20;
  const int fit = static_cast<int>((budget - 4096) / (per_row * cap + per_chunk)) * cap;
  const int G = std::min(want / cap * cap < cap ? cap : want / cap * cap, fit);
  if (G < cap) {
    ls_.prompt_group = "off (XEN_PROMPT_GROUP_MIB too small for one step)";
    return;
  }
  auto grp = std::make_unique<Group>();
  grp->rows = G, grp->chunks = G / cap;
  const size_t R = static_cast<size_t>(G), NC = static_cast<size_t>(grp->chunks);
  size_t dev_bytes = 0, pin_bytes = 0;
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    Group::PerCard &P = grp->card[c];
    auto dev = [&](size_t bytes) {
      bytes = std::max<size_t>(bytes, 64);
      void *p = fab_.alloc(static_cast<size_t>(c), bytes);
      q.memset(p, 0, bytes);  // rows past a chunk's live rows stay finite (the GEMMs' row shapes read them)
      P.mem.push_back(p);
      dev_bytes += c == 0 ? bytes : 0;
      return p;
    };
    auto pin = [&](size_t bytes) {
      void *p = fab_.alloc_host(bytes);
      std::memset(p, 0, bytes);
      P.mem.push_back(p);
      pin_bytes += c == 0 ? bytes : 0;
      return p;
    };
    P.res = static_cast<bf16 *>(dev(R * W * 2));
    P.x = static_cast<bf16 *>(dev(R * H * 2));
    P.y = static_cast<bf16 *>(dev(R * H * 2));
    P.mix = static_cast<k::MhcMix *>(dev(R * sizeof(k::MhcMix)));
    P.seg = static_cast<int32_t *>(dev(NC * k::kSegRec * 4));
    P.route = static_cast<k::MoeRoute *>(dev(NC * sizeof(k::MoeRoute)));
    P.state = static_cast<uint32_t *>(dev(4096));
    k::moe_cpu_state_init(q, P.state);
    P.mail = static_cast<k::MoeCpuMail *>(pin(NC * sizeof(k::MoeCpuMail)));
    P.xh = static_cast<bf16 *>(pin(NC * k::kMoeCpuRows * H * 2));  // chunk c at rows [c x kMoeCpuRows, ...) (MoeCpuGroup::x)
    q.wait();
  }
  grp->seg_host = static_cast<int32_t *>(fab_.alloc_host(std::max<size_t>(4096, NC * k::kSegRec * 4)));
  std::memset(grp->seg_host, 0, std::max<size_t>(4096, NC * k::kSegRec * 4));
  gst_.dev_bytes = dev_bytes, gst_.pinned_bytes = pin_bytes;
  group_rows_ = G;
  group_ = std::move(grp);
  char b[256];
  std::snprintf(b, sizeof b, "on: %d rows (%d steps of %d; asked %d), VRAM %.1f MiB per card (budget %.0f MiB), pinned host %.1f MiB per card", G, G / cap,
                cap, want, static_cast<double>(dev_bytes) / 1048576.0, static_cast<double>(budget) / 1048576.0, static_cast<double>(pin_bytes) / 1048576.0);
  ls_.prompt_group = b;
  std::fprintf(stderr, "glm53: prompt group %s\n", b);
}

void Model::release_group() {
  if (!group_) return;
  for (auto &P : group_->card)
    for (void *p : P.mem) fab_.release(p);
  if (group_->seg_host) fab_.release(group_->seg_host);
  group_.reset();
}

void Model::prefill_group(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each) {
  if (!group_) throw std::logic_error("glm53 model: prefill_group without XEN_PROMPT_GROUP");
  Group &G = *group_;
  if (n < 1 || n > G.rows) throw std::invalid_argument("glm53 model: prefill_group takes 1.." + std::to_string(G.rows) + " tokens");
  if (pos_ + n > cap_) throw std::runtime_error("glm53 model: the prompt passes the context (" + std::to_string(cap_) + " tokens)");
  for (int r = 0; r < n; ++r)
    if (tokens[r] < 0 || tokens[r] >= cfg_.vocab) throw std::invalid_argument("glm53 model: token id outside the vocabulary");
  const auto t_all = std::chrono::steady_clock::now();
  Sets &S = *sets_;
  const auto &hs = S.mhc.shape;
  const int L = cfg_.layers, H = cfg_.hidden, cap = step_cap_, NC = (n + cap - 1) / cap;
  const size_t W = hs.width();
  auto rows_of = [&](int ch) { return std::min(cap, n - ch * cap); };
  auto res_of = [&](int c, int ch) { return G.card[c].res + static_cast<size_t>(ch) * cap * W; };
  auto x_of = [&](int c, int ch) { return G.card[c].x + static_cast<size_t>(ch) * cap * H; };
  auto y_of = [&](int c, int ch) { return G.card[c].y + static_cast<size_t>(ch) * cap * H; };
  auto mix_of = [&](int c, int ch) { return G.card[c].mix + static_cast<size_t>(ch) * cap; };
  t_ = StepTimes{};
  prun_.reset();
  if (part_prof_) {
    prun_ = std::make_unique<PartRun>();
    part_mark(-1);
  }
  // The chunks' position records and embeddings (set_ids waits for the queues: the ids' pinned buffer is read at run time)
  for (int ch = 0; ch < NC; ++ch) G.seg_host[static_cast<size_t>(ch) * k::kSegRec + k::kSegPos] = static_cast<int32_t>(pos_ + ch * cap);
  for (int c = 0; c < nc_; ++c)
    fab_.compute(static_cast<size_t>(c)).memcpy(G.card[c].seg, G.seg_host, static_cast<size_t>(NC) * k::kSegRec * 4);
  for (int ch = 0; ch < NC; ++ch) {
    const int rows = rows_of(ch);
    head_->set_ids(tokens + static_cast<size_t>(ch) * cap, rows);
    head_->embed(rows);
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).memcpy(res_of(c, ch), head_->res(c), static_cast<size_t>(rows) * W * 2);
  }
  if (prun_) part_mark(kPartRest);
  for (int c = 0; c < nc_; ++c) {
    G.pool[c].chunks = NC, G.pool[c].mail = G.card[c].mail, G.pool[c].x = reinterpret_cast<const uint16_t *>(G.card[c].xh);
  }
  uint64_t cold_pairs = 0;
  double ta = 0, tp = 0, tb = 0;
  for (int l = 0; l < L; ++l) {
    const int m = cfg_.moe_slot(l);
    const size_t ls = static_cast<size_t>(l);
    // pass A
    auto t0 = std::chrono::steady_clock::now();
    for (int ch = 0; ch < NC; ++ch) {
      const int rows = rows_of(ch);
      const int64_t bound = bound_bucket(pos_ + static_cast<int64_t>(ch) * cap + rows);
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        Card &K = *cards_[static_cast<size_t>(c)];
        const size_t cs = static_cast<size_t>(c);
        if (l == 0)
          k::mhc_pre(q, hs, rows, res_of(c, ch), S.mhc.attn[cs][ls], K.hsc, S.mhc.attn_norm[cs][ls], x_of(c, ch), mix_of(c, ch));
        else
          k::mhc_post_pre(q, hs, rows, res_of(c, ch), y_of(c, ch), S.mhc.attn[cs][ls], K.hsc, S.mhc.attn_norm[cs][ls], x_of(c, ch), mix_of(c, ch));
        if (prun_ && c == 0) part_mark(kPartMhc);
        if (cfg_.is_mla(l)) {
          k::MlaStep st;
          st.pos = G.card[c].seg + static_cast<size_t>(ch) * k::kSegRec;
          st.pos_bound = static_cast<int>(bound);
          st.stride = k::kSegRec;
          st.seg_rows = 0;
          k::mla_decode(q, S.mla.shape_of(c), rows, x_of(c, ch), S.mla.w[cs][ls], K.lc[ls], st, K.lsc, &K.pw, pair_parity_, y_of(c, ch));
        } else {
          k::kda_decode(q, S.kda.shape_of(c), rows, x_of(c, ch), S.kda.w[cs][ls], K.kst[ls], K.ksc, &K.pw, pair_parity_, y_of(c, ch));
        }
        if (prun_ && c == 0) part_mark(cfg_.is_mla(l) ? kPartMla : kPartKda);
      }
      pair_parity_ ^= 1;
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        Card &K = *cards_[static_cast<size_t>(c)];
        const size_t cs = static_cast<size_t>(c);
        k::mhc_post_pre(q, hs, rows, res_of(c, ch), y_of(c, ch), S.mhc.ffn[cs][ls], K.hsc, S.mhc.ffn_norm[cs][ls], x_of(c, ch), mix_of(c, ch));
        if (prun_ && c == 0) part_mark(kPartMhc);
        if (m < 0) {
          ffn_decode(q, rows, x_of(c, ch), S.ffn.w[cs][ls], S.ffn.inter_c, S.ffn.act_clamp, K.fsc, &K.pw, pair_parity_, y_of(c, ch));
          if (prun_ && c == 0) part_mark(kPartDenseFfn);
        } else {
          k::MoeScratch sc = K.msc;
          sc.route = G.card[c].route + ch;
          sc.hits = nullptr;
          k::MoeCpuLink lk = cpu_link_[c];
          lk.mail = G.card[c].mail + ch;
          lk.x = G.card[c].xh + static_cast<size_t>(ch) * k::kMoeCpuRows * H;
          lk.state = G.card[c].state;
          const auto ev = k::moe_route_group(q, S.moe.shape_of(c), rows, x_of(c, ch), S.moe.w[cs][static_cast<size_t>(m)], sc, lk);
          if (prun_ && c == 0) {
            prun_->moe.push_back(ev);
            part_mark(kPartMoe);
          }
        }
      }
      if (m < 0) pair_parity_ ^= 1;
    }
    if (m < 0) {
      ta += ms_since(t0);
      continue;
    }
    // one wait for both cards (their waits are bounded on the card), then both pools' group requests
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait_and_throw();
    ta += ms_since(t0);
    t0 = std::chrono::steady_clock::now();
    std::exception_ptr err;
    std::thread t1([&] {
      try {
        cpu_pool_[1]->run_group(G.pool[1], kGroupWaitMs);
      } catch (...) {
        err = std::current_exception();
      }
    });
    try {
      cpu_pool_[0]->run_group(G.pool[0], kGroupWaitMs);
    } catch (...) {
      t1.join();
      throw;
    }
    t1.join();
    if (err) std::rethrow_exception(err);
    cold_pairs += static_cast<uint64_t>(G.pool[0].pairs());
    for (int c = 0; c < nc_; ++c) cpu_pool_[c]->serve_group(&G.pool[c]);  // pass A is done: no request is in flight
    tp += ms_since(t0);
    // pass B
    t0 = std::chrono::steady_clock::now();
    for (int ch = 0; ch < NC; ++ch) {
      const int rows = rows_of(ch);
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        Card &K = *cards_[static_cast<size_t>(c)];
        k::MoeScratch sc = K.msc;
        sc.route = K.msc.route + m;
        const auto ev = k::moe_decode(q, S.moe.shape_of(c), rows, x_of(c, ch), S.moe.w[static_cast<size_t>(c)][static_cast<size_t>(m)], sc, &K.mw,
                                      moe_parity_, y_of(c, ch), 0, 0, &cpu_link_[c]);
        if (prun_ && c == 0) {
          prun_->moe.push_back(ev);
          part_mark(kPartMoe);
        }
      }
      moe_parity_ ^= 1;
    }
    tb += ms_since(t0);
  }
  // the head: the last chunk (all_heads: every chunk), after the last layer's FFN post
  const auto th = std::chrono::steady_clock::now();
  for (int ch = all_heads ? 0 : NC - 1; ch < NC; ++ch) {
    const int rows = rows_of(ch);
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      q.memcpy(head_->res(c), res_of(c, ch), static_cast<size_t>(rows) * W * 2);
      k::mhc_post(q, hs, rows, head_->res(c), y_of(c, ch), mix_of(c, ch));
    }
    if (prun_) part_mark(kPartMhc);
    head_->final_norm(rows);
    head_->lm_pick(rows);
    if (prun_) part_mark(kPartRest);
    head_->wait();
    if (ch == NC - 1) {  // the checks of a step, once per call
      for (int c = 0; c < nc_; ++c) cpu_pool_[c]->serve_group(nullptr);
      cpu_timeout_check();
      if (const uint32_t e = wire_errors()) throw std::runtime_error("glm53 model: a mailbox wait timed out (wire error bits " + std::to_string(e) + ")");
    }
    if (each) each(ch * cap, rows);
  }
  pos_ += n;
  if (prun_) {
    part_collect(n);
    prun_.reset();
  }
  // hit counts: the group's own (every pick of a pass A list is cold)
  const uint64_t picks = static_cast<uint64_t>(n) * cfg_.topk * cfg_.moe_layers();
  hit_.prompt_steps += static_cast<uint64_t>(NC);
  hit_.prompt_picks += picks;
  hit_.prompt_hot += picks - std::min(picks, cold_pairs);
  gst_.calls += 1, gst_.chunks += NC;
  gst_.pass_a_ms += ta, gst_.pool_ms += tp, gst_.pass_b_ms += tb, gst_.head_ms += ms_since(th), gst_.total_ms += ms_since(t_all);
  gst_.cold_pairs += cold_pairs;
  gst_.served = cpu_pool_[0]->group_served(), gst_.missed = cpu_pool_[0]->group_missed();
  gst_.store_bytes = G.pool[0].bytes();
}

}  // namespace xenithium::arch::glm53
