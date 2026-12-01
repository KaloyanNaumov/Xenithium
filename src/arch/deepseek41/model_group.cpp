// Xenithium · deepseek41 Model: the prompt group pass (on by default; XEN_DS_PROMPT_GROUP=0 turns it off; model.hpp
// prefill_group). A port of glm53's
// pool path (src/arch/glm53/model_group.cpp, glm53-prompt-group 6a39207 + the layer guard of 3088d68); not its stream path.
//
// Why: at up to 32 rows per step the CPU pool reads each cold expert for about 1 row, so a long prompt reads the cold
// weights again at each step and the cards wait for the pool. Layer-major over a group of chunks, the pool gets one
// request per layer with every chunk's rows (MoeCpuGroup): each cold expert is read once per group.
// Per layer: pass A (each chunk in order: mHC (with the n-gram add at the table layers), attention, mHC, then
// moe_route_group, which writes the chunk's cold list into its own mailbox and its x rows into the group's host x); one
// wait for both cards; both pools' group requests at the same time; pass B (each chunk's moe_decode, unchanged: its pool
// request is answered from the group's store). The CSA states advance chunk by chunk, as in the step path; each chunk
// keeps its own CSA selections (read by later layers); every kernel gets the step path's inputs, so the bits are the
// step path's.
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
#include "xenithium/arch/deepseek41/engram_table.hpp"
#include "xenithium/arch/deepseek41/model.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/rt/l0.hpp"

namespace xenithium::arch::deepseek41 {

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
constexpr int kGroupWaitMs = 60000;  // the host's bound on one pool group request
}  // namespace

void Model::setup_group(const l0::Loader &loader) {
  if (env_int("XEN_DS_PROMPT_GROUP", 1) <= 0) {  // the default is on (the DeepSeek prompt path); 0 = the step path
    ls_.prompt_group = "off (XEN_DS_PROMPT_GROUP=0)";
    return;
  }
  if (!cpu_on_) {
    ls_.prompt_group = "off (no CPU pool: every expert is in VRAM)";
    return;
  }
  if (hattn_) {
    ls_.prompt_group = "off (host attention)";
    return;
  }
  if (!opt_.dump_dir.empty()) {
    ls_.prompt_group = "off (dumps run the step path)";
    return;
  }
#if !XEN_DS_DEVICE_CSA
  (void)loader;
  ls_.prompt_group = "off (no device attention in this build)";
  return;
#else
  const int H = cfg_.hidden, L = cfg_.layers, cap = step_cap_;
  const auto &cs = sets_->csa.shape;
  const size_t W = sets_->mhc.shape.width(), R32 = static_cast<size_t>(k::kStepRows32);
  size_t sel_bytes = 0;  // one chunk's selections
  for (int l : cfg_.index_sources) sel_bytes += R32 * (cs.top_k + 1) * 4 + (l == cs.cand_src ? R32 * (cs.cand_blocks + 1) * 4 : 0);
  const size_t per_row = W * 2 + static_cast<size_t>(H) * 2 * 2 + sizeof(k::MhcMix);
  const size_t per_chunk = k::kSegRec * 4 + sizeof(k::MoeRoute) + sel_bytes + 64 * 8;  // + the allocations' rounding
  size_t budget = static_cast<size_t>(std::max(1, env_int("XEN_DS_PROMPT_GROUP_MIB", 512))) << 20;
  const char *fv = std::getenv("XEN_DS_PROMPT_GROUP_FLOOR_GIB");
  const double floor_gib = fv && fv[0] ? std::atof(fv) : 3.0;
  auto free_gib = [&](int c) {
    const auto v = l0::vram_state(loader.info(fab_.rank_index(static_cast<size_t>(c))));
    return v.ok ? static_cast<double>(v.free) / 1073741824.0 : -1.0;
  };
  double free_min = -1;
  for (int c = 0; c < nc_; ++c) {
    const double f = free_gib(c);
    if (f < 0) {
      free_min = -1;
      break;
    }
    free_min = c == 0 ? f : std::min(free_min, f);
  }
  std::string floor_note = "; free VRAM unknown (no sysman): no floor check";
  if (free_min >= 0) {
    const double room = (free_min - floor_gib) * 1073741824.0 - 64.0 * 1048576.0;
    char b[160];
    std::snprintf(b, sizeof b, "; free VRAM before it %.2f GiB (lowest card), floor %.2f GiB", free_min, floor_gib);
    floor_note = b;
    if (room < static_cast<double>(budget)) {
      budget = room > 0 ? static_cast<size_t>(room) : 0;
      floor_note += ": budget cut";
    }
  }
  const size_t one = per_row * cap + per_chunk;
  if (budget < 4096 + one) {
    ls_.prompt_group = "off (no VRAM room for one step above the floor" + floor_note + ")";
    std::fprintf(stderr, "deepseek41: prompt group %s\n", ls_.prompt_group.c_str());
    return;
  }
  const int want = std::max(cap, env_int("XEN_DS_PROMPT_GROUP_ROWS", 4096)) / cap * cap;
  const int fit = static_cast<int>((budget - 4096) / one) * cap;
  const int G = std::min(want, fit);
  auto grp = std::make_unique<Group>();
  grp->rows = G, grp->chunks = G / cap;
  const size_t Rg = static_cast<size_t>(G), NC = static_cast<size_t>(grp->chunks);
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
    // a chunk's buffers hold step_cap rows; the kernels' row shapes read up to 32 rows: 32 rows of slack at the end
    const size_t Rd = Rg + R32;
    P.res = static_cast<bf16 *>(dev(Rd * W * 2));
    P.x = static_cast<bf16 *>(dev(Rd * H * 2));
    P.y = static_cast<bf16 *>(dev(Rd * H * 2));
    P.mix = static_cast<k::MhcMix *>(dev(Rd * sizeof(k::MhcMix)));
    P.seg = static_cast<int32_t *>(dev(NC * k::kSegRec * 4));
    P.route = static_cast<k::MoeRoute *>(dev(NC * sizeof(k::MoeRoute)));
    P.state = static_cast<uint32_t *>(dev(4096));
    k::moe_cpu_state_init(q, P.state);
    P.sel.assign(NC, std::vector<k::CsaSel>(static_cast<size_t>(L)));
    for (size_t ch = 0; ch < NC; ++ch)
      for (int l : cfg_.index_sources) {
        k::CsaSel &sl = P.sel[ch][static_cast<size_t>(l)];
        sl.ids = static_cast<int32_t *>(dev(R32 * cs.top_k * 4));
        sl.n = static_cast<int32_t *>(dev(R32 * 4));
        if (l == cs.cand_src) {
          sl.blocks = static_cast<int32_t *>(dev(R32 * cs.cand_blocks * 4));
          sl.nblocks = static_cast<int32_t *>(dev(R32 * 4));
        }
      }
    P.mail = static_cast<k::MoeCpuMail *>(pin(NC * sizeof(k::MoeCpuMail)));
    P.xh = static_cast<bf16 *>(pin(NC * k::kMoeCpuRows * H * 2));  // chunk c at rows [c x kMoeCpuRows, ...) (MoeCpuGroup::x)
    q.wait();
  }
  const size_t eng_bytes = NC * kEngramLayers * static_cast<size_t>(cap) * kEngramDim * 2;
  grp->eng = static_cast<uint16_t *>(fab_.alloc_host(eng_bytes));
  std::memset(grp->eng, 0, eng_bytes);
  grp->seg_host = static_cast<int32_t *>(fab_.alloc_host(std::max<size_t>(4096, NC * k::kSegRec * 4)));
  std::memset(grp->seg_host, 0, std::max<size_t>(4096, NC * k::kSegRec * 4));
  pin_bytes += eng_bytes;
  gst_.dev_bytes = dev_bytes, gst_.pinned_bytes = pin_bytes;
  group_rows_ = G;
  group_ = std::move(grp);
  char b[256];
  std::snprintf(b, sizeof b, "on (default): %d rows (%d steps of %d), VRAM %.1f MiB per card (budget %.0f MiB), pinned host %.1f MiB per card", G, G / cap, cap,
                static_cast<double>(dev_bytes) / 1048576.0, static_cast<double>(budget) / 1048576.0, static_cast<double>(pin_bytes) / 1048576.0);
  ls_.prompt_group = b + floor_note;
  std::fprintf(stderr, "deepseek41: prompt group %s\n", ls_.prompt_group.c_str());
#endif
}

void Model::release_group() {
  if (!group_) return;
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  for (auto &P : group_->card)
    for (void *p : P.mem) fab_.release(p);
  if (group_->seg_host) fab_.release(group_->seg_host);
  if (group_->eng) fab_.release(group_->eng);
  group_.reset();
  group_rows_ = 0;
}

void Model::prompt(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each) {
  if (n < 1) throw std::invalid_argument("deepseek41 model: prompt of 0 tokens");
  if (group_) {
    for (int i = 0; i < n; i += group_rows_) {
      const int g = std::min(group_rows_, n - i);
      const bool last = i + g >= n;
      prefill_group(tokens + i, g, all_heads, [&](int r, int rows) {
        if (each && (all_heads || last)) each(i + r, rows);
      });
    }
    return;
  }
  for (int i = 0; i < n; i += step_cap_) {
    const int rows = std::min(step_cap_, n - i);
    step(tokens + i, rows);
    if (each && (all_heads || i + rows >= n)) each(i, rows);
  }
}

void Model::prefill_group(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each) {
  if (!group_) throw std::logic_error("deepseek41 model: prefill_group without XEN_DS_PROMPT_GROUP");
  Group &G = *group_;
  if (n < 1 || n > G.rows) throw std::invalid_argument("deepseek41 model: prefill_group takes 1.." + std::to_string(G.rows) + " tokens");
  if (pos_ + n > cap_) throw std::runtime_error("deepseek41 model: the prompt passes the context (" + std::to_string(cap_) + " tokens)");
  for (int r = 0; r < n; ++r)
    if (tokens[r] < 0 || tokens[r] >= cfg_.vocab) throw std::invalid_argument("deepseek41 model: token id outside the vocabulary");
  const auto t_all = std::chrono::steady_clock::now();
  Sets &S = *sets_;
  const auto &hs = S.mhc.shape;
  const int L = cfg_.layers, H = cfg_.hidden, cap = step_cap_, NC = (n + cap - 1) / cap;
  const size_t W = hs.width();
  const size_t eng_chunk = static_cast<size_t>(kEngramLayers) * cap * kEngramDim;  // G.eng: [chunk][table layer][cap][E]
  auto rows_of = [&](int ch) { return std::min(cap, n - ch * cap); };
  auto res_of = [&](int c, int ch) { return G.card[c].res + static_cast<size_t>(ch) * cap * W; };
  auto x_of = [&](int c, int ch) { return G.card[c].x + static_cast<size_t>(ch) * cap * H; };
  auto y_of = [&](int c, int ch) { return G.card[c].y + static_cast<size_t>(ch) * cap * H; };
  auto mix_of = [&](int c, int ch) { return G.card[c].mix + static_cast<size_t>(ch) * cap; };
  t_ = StepTimes{};
  prun_.reset();
  // The chunks' position records, n-gram rows and embeddings (set_ids waits for the queues: the ids' pinned buffer is read
  // at run time)
  for (int ch = 0; ch < NC; ++ch) {
    G.seg_host[static_cast<size_t>(ch) * k::kSegRec + k::kSegPos] = static_cast<int32_t>(pos_ + ch * cap);
    table_rows(tokens + static_cast<size_t>(ch) * cap, rows_of(ch), pos_ + static_cast<int64_t>(ch) * cap, G.eng + static_cast<size_t>(ch) * eng_chunk, cap);
  }
  for (int c = 0; c < nc_; ++c)
    fab_.compute(static_cast<size_t>(c)).memcpy(G.card[c].seg, G.seg_host, static_cast<size_t>(NC) * k::kSegRec * 4);
  for (int ch = 0; ch < NC; ++ch) {
    const int rows = rows_of(ch);
    head_->set_ids(tokens + static_cast<size_t>(ch) * cap, rows);
    head_->embed(rows);
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).memcpy(res_of(c, ch), head_->res(c), static_cast<size_t>(rows) * W * 2);
  }
  for (int c = 0; c < nc_; ++c) G.pool[c].chunks = NC, G.pool[c].mail = G.card[c].mail, G.pool[c].x = reinterpret_cast<const uint16_t *>(G.card[c].xh);
  uint64_t cold_pairs = 0;
  double ta = 0, tp = 0, tb = 0;
  for (int l = 0; l < L; ++l) {
    const int m = cfg_.moe_slot(l);
    const int ei = S.eng.index_of(l);
    const size_t ls = static_cast<size_t>(l);
    if (m < 0) throw std::logic_error("deepseek41 model: every layer is MoE (Config::moe_slot)");
    // pass A
    auto t0 = std::chrono::steady_clock::now();
    for (int ch = 0; ch < NC; ++ch) {
      const int rows = rows_of(ch);
      const int64_t bound = pos_ + static_cast<int64_t>(ch) * cap + rows;
      for (int c = 0; c < nc_; ++c) {  // as submit_step: the previous layer's FFN post (and the n-gram add), this layer's attention pre
        auto &q = fab_.compute(static_cast<size_t>(c));
        Card &K = *cards_[static_cast<size_t>(c)];
        const size_t cs = static_cast<size_t>(c);
        bf16 *res = res_of(c, ch);
        k::MhcMix *mix = mix_of(c, ch);
        const k::MhcMix *prev = l == 0 ? nullptr : mix;
        if (ei >= 0) {
          if (l > 0) k::mhc_post(q, hs, rows, res, y_of(c, ch), mix);
          const auto *e = reinterpret_cast<const k::engram_bf16 *>(G.eng + static_cast<size_t>(ch) * eng_chunk + static_cast<size_t>(ei) * cap * kEngramDim);
          k::engram_add(q, S.eng.shape, rows, e, S.eng.w[cs][static_cast<size_t>(ei)], K.esc, res);
          k::mhc_pre(q, hs, rows, res, S.mhc.attn[cs][ls], K.hsc, S.mhc.attn_norm[cs][ls], x_of(c, ch), mix, prev);
        } else if (l == 0) {
          k::mhc_pre(q, hs, rows, res, S.mhc.attn[cs][ls], K.hsc, S.mhc.attn_norm[cs][ls], x_of(c, ch), mix, prev);
        } else {
          k::mhc_post_pre(q, hs, rows, res, y_of(c, ch), S.mhc.attn[cs][ls], K.hsc, S.mhc.attn_norm[cs][ls], x_of(c, ch), mix, prev);
        }
      }
      {
        bf16 *xs[2] = {}, *ys[2] = {};
        int32_t *segs[2] = {};
        k::CsaSel *sels[2] = {};
        for (int c = 0; c < nc_; ++c)
          xs[c] = x_of(c, ch), ys[c] = y_of(c, ch), segs[c] = G.card[c].seg + static_cast<size_t>(ch) * k::kSegRec,
          sels[c] = G.card[c].sel[static_cast<size_t>(ch)].data();
        submit_attention(l, rows, bound, xs, ys, segs, sels);
      }
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        Card &K = *cards_[static_cast<size_t>(c)];
        const size_t cs = static_cast<size_t>(c);
        k::mhc_post_pre(q, hs, rows, res_of(c, ch), y_of(c, ch), S.mhc.ffn[cs][ls], K.hsc, S.mhc.ffn_norm[cs][ls], x_of(c, ch), mix_of(c, ch),
                        mix_of(c, ch));
        k::MoeScratch sc = K.msc;
        sc.route = G.card[c].route + ch;
        sc.hits = nullptr;
        k::MoeCpuLink lk = cpu_link_[c];
        lk.mail = G.card[c].mail + ch;
        lk.x = G.card[c].xh + static_cast<size_t>(ch) * k::kMoeCpuRows * H;
        lk.state = G.card[c].state;
        k::moe_route_group(q, S.moe.shape_of(c), rows, x_of(c, ch), S.moe.w[cs][static_cast<size_t>(m)], sc, lk);
      }
    }
    // one wait for both cards (their waits are bounded on the card), then both pools' group requests
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait_and_throw();
    ta += ms_since(t0);
    t0 = std::chrono::steady_clock::now();
    // card 0's cold pairs of this layer. A mailbox entry counts only when its layer bits are m (glm53 3088d68): a chunk
    // with no cold picks may keep an older list where the route launch does not clear it.
    {
      const k::MoeCpuMail *mails = G.card[0].mail;
      for (int ch = 0; ch < NC; ++ch) {
        const k::MoeCpuMail &ml = mails[ch];
        const int nm = std::min<int>(std::max(ml.n, 0), k::kMoeCpuMax);
        for (int i = 0; i < nm; ++i)
          if (static_cast<int>((ml.blob[i] >> 32) & 0x7fffffffu) == m) cold_pairs += static_cast<uint64_t>(__builtin_popcount(ml.mask[i]));
      }
    }
    std::exception_ptr err;
    std::thread t1([&] {
      try {
        if (nc_ > 1) cpu_pool_[1]->run_group(G.pool[1], kGroupWaitMs);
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
        sc.hits = nullptr;
        k::moe_decode(q, S.moe.shape_of(c), rows, x_of(c, ch), S.moe.w[static_cast<size_t>(c)][static_cast<size_t>(m)], sc, &K.mw, moe_parity_,
                      y_of(c, ch), 0, 0, &cpu_link_[c]);
      }
      moe_parity_ ^= 1;
    }
    tb += ms_since(t0);
  }
  // the head: the last chunk (all_heads: every chunk), after the last layer's FFN post (as submit_step)
  const auto th = std::chrono::steady_clock::now();
  for (int ch = all_heads ? 0 : NC - 1; ch < NC; ++ch) {
    const int rows = rows_of(ch);
    std::vector<const k::MhcMix *> prev(static_cast<size_t>(nc_));
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      q.memcpy(head_->res(c), res_of(c, ch), static_cast<size_t>(rows) * W * 2);
      k::mhc_post(q, hs, rows, head_->res(c), y_of(c, ch), mix_of(c, ch));
      prev[static_cast<size_t>(c)] = mix_of(c, ch);  // F_39
    }
    head_->final_norm(rows, hs, prev.data());
    head_->lm_pick(rows);
    head_->wait();
    if (ch == NC - 1) {  // the checks of a step, once per call
      for (int c = 0; c < nc_; ++c) cpu_pool_[c]->serve_group(nullptr);
      cpu_timeout_check();
      if (const uint32_t e = wire_errors()) throw std::runtime_error("deepseek41 model: a mailbox wait timed out (wire error bits " + std::to_string(e) + ")");
    }
    if (each) each(ch * cap, rows);
  }
  pos_ += n;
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

}  // namespace xenithium::arch::deepseek41
