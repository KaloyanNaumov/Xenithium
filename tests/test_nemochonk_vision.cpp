// Gate for NemoChonk's Pixtral vision tower and image-row store on the cards.
//
// A tiny synthetic checkpoint (2 layers, hidden 256, 4x4 patches, merged 2x2) checks the complete tower against an
// independent host reference (original released q/k channel order with adjacent-pair rotation, bf16 rounding after
// every op), bit identity between one, two and four card layer-sharded encodings, determinism, encode in parts, a
// dropped encode, and the store's cache hits, virtual ids, marker ids, chunked encode-ahead, leases, LRU eviction and
// embedding gather over markers + projected rows. When a real NemoChonk checkpoint directory is given (argv[1],
// XEN_NEMO_VISION_MODEL, or the default ~/models/NemoChonk-Nano-95B-A7B-Preview), the real Pixtral sensor is also
// encoded deterministically on the available cards.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <unistd.h>

#include <sycl/sycl.hpp>

#include "xenithium/arch/nemochonk/vision.hpp"
#include "xenithium/arch/nemochonk/vision_device.hpp"
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/image.hpp"
#include "xenithium/util/json.hpp"

namespace fs = std::filesystem;
namespace nv = xenithium::arch::nemochonk;
namespace k = xenithium::kernels;
namespace j = xenithium::json;

namespace {
int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                 \
  do {                                                   \
    ++g_checks;                                          \
    if (!(cond)) {                                       \
      ++g_failures;                                      \
      std::printf("[FAIL] %s:%d ", __FILE__, __LINE__);  \
      std::printf(__VA_ARGS__);                          \
      std::printf("\n");                                 \
    }                                                    \
  } while (0)

float bf(uint16_t b) { return k::bf16_value(b); }
uint16_t to_bf(float x) { return k::bf16_bits(x); }

// ---- a small synthetic NemoChonk vision checkpoint ---------------------------------------------------------------

struct Tensor {
  std::vector<int64_t> shape;
  std::vector<uint16_t> bits;
  size_t numel() const { return bits.size(); }
};

struct Synth {
  static constexpr int H = 256, heads = 8, hd = H / heads, I = 512, O = H, P = 4, depth = 2, merge = 2;
  static constexpr int max_patches = 64;
  static constexpr int patch_dim = 3 * P * P;
  std::map<std::string, Tensor> ts;

  const Tensor &at(const std::string &name) const {
    const auto it = ts.find(name);
    if (it == ts.end()) throw std::runtime_error("synthetic missing " + name);
    return it->second;
  }

  void build(uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto weight = [&](const std::string &name, std::initializer_list<int64_t> shape, double scale) {
      size_t n = 1;
      for (int64_t x : shape) n *= static_cast<size_t>(x);
      Tensor t;
      t.shape.assign(shape.begin(), shape.end());
      t.bits.resize(n);
      for (auto &v : t.bits) v = to_bf(static_cast<float>(nd(rng) * scale));
      ts.emplace(name, std::move(t));
    };
    auto norm = [&](const std::string &name) {
      Tensor t;
      t.shape = {H};
      t.bits.resize(H);
      for (auto &v : t.bits) v = to_bf(1.0f + 0.1f * static_cast<float>(nd(rng)));
      ts.emplace(name, std::move(t));
    };
    const auto inv = [](double k) { return 1.0 / std::sqrt(k); };
    weight("vision_encoder.patch_conv.weight", {H, 3, P, P}, inv(patch_dim));
    norm("vision_encoder.ln_pre.weight");
    norm("pre_mm_projector_norm.weight");
    weight("patch_merger.merging_layer.weight", {H, H * merge * merge}, inv(H * merge * merge));
    weight("vision_language_adapter.w_in.weight", {O, H}, inv(H));
    weight("vision_language_adapter.w_out.weight", {O, O}, inv(O));
    for (int l = 0; l < depth; ++l) {
      const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
      norm(p + "attention_norm.weight");
      norm(p + "ffn_norm.weight");
      weight(p + "attention.wq.weight", {H, H}, inv(H));
      weight(p + "attention.wk.weight", {H, H}, inv(H));
      weight(p + "attention.wv.weight", {H, H}, inv(H));
      weight(p + "attention.wo.weight", {H, H}, inv(H));
      weight(p + "feed_forward.w1.weight", {I, H}, inv(H));
      weight(p + "feed_forward.w2.weight", {H, I}, inv(I));
      weight(p + "feed_forward.w3.weight", {I, H}, inv(H));
    }
  }

  void write(const fs::path &dir) const {
    fs::create_directories(dir);
    std::ofstream pj(dir / "params.json");
    pj << "{\"dim\":" << O << ",\"vision_encoder\":{"
       << "\"image_token_id\":10,\"image_break_token_id\":12,\"image_end_token_id\":13,"
       << "\"intermediate_size\":" << I << ",\"num_hidden_layers\":" << depth << ",\"num_attention_heads\":" << heads
       << ",\"mm_projector_id\":\"patch_merge\",\"spatial_merge_size\":" << merge << ",\"hidden_size\":" << H
       << ",\"num_channels\":3,\"image_size\":16,\"max_image_size\":16,\"patch_size\":" << P
       << ",\"rope_theta\":10000.0,\"add_pre_mm_projector_layer_norm\":true,\"adapter_bias\":false,"
       << "\"projector_gelu_tanh_approximate\":true}}";
    pj.close();
    j::Value root = j::Value::object();
    std::vector<uint8_t> data;
    for (const auto &[name, t] : ts) {
      const size_t begin = data.size();
      const auto *raw = reinterpret_cast<const uint8_t *>(t.bits.data());
      data.insert(data.end(), raw, raw + t.bits.size() * 2);
      j::Value info = j::Value::object();
      info.set("dtype", j::Value::string("BF16"));
      j::Value shape = j::Value::array();
      for (int64_t d : t.shape) shape.push(j::Value::integer(d));
      info.set("shape", std::move(shape));
      j::Value offsets = j::Value::array();
      offsets.push(j::Value::integer(static_cast<int64_t>(begin)));
      offsets.push(j::Value::integer(static_cast<int64_t>(data.size())));
      info.set("data_offsets", std::move(offsets));
      root.set(name, std::move(info));
    }
    std::string header = j::dump(root);
    while ((8 + header.size()) % 8) header += ' ';
    std::ofstream out(dir / "synthetic.safetensors", std::ios::binary);
    const uint64_t n = header.size();
    for (int i = 0; i < 8; ++i) out.put(static_cast<char>((n >> (8 * i)) & 0xff));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
  }
};

// ---- independent host reference of the synthetic tower -----------------------------------------------------------

std::vector<uint16_t> ref_linear(const Synth &sy, const std::string &wname, const std::vector<uint16_t> &a, int rows, int n, int k,
                                 const std::vector<uint16_t> *res = nullptr, int act = 0) {
  const auto &w = sy.at(wname).bits;
  std::vector<uint16_t> out(static_cast<size_t>(rows) * n);
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < n; ++j) {
      double acc = 0;
      for (int t = 0; t < k; ++t) acc += static_cast<double>(bf(a[static_cast<size_t>(r) * k + t])) * bf(w[static_cast<size_t>(j) * k + t]);
      float v = static_cast<float>(acc);
      if (act == 1) v = 0.5f * v * (1.0f + std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
      if (res) v += bf((*res)[static_cast<size_t>(r) * n + j]);
      out[static_cast<size_t>(r) * n + j] = to_bf(v);
    }
  return out;
}

std::vector<uint16_t> ref_rms(const Synth &sy, const std::string &wname, const std::vector<uint16_t> &x, int rows) {
  const int H = Synth::H;
  const auto &w = sy.at(wname).bits;
  std::vector<uint16_t> out(x.size());
  for (int r = 0; r < rows; ++r) {
    double ss = 0;
    for (int j = 0; j < H; ++j) {
      const float v = bf(x[static_cast<size_t>(r) * H + j]);
      ss += static_cast<double>(v) * v;
    }
    const float rr = static_cast<float>(1.0 / std::sqrt(ss / H + 1e-5));
    for (int j = 0; j < H; ++j) {
      const float y = bf(x[static_cast<size_t>(r) * H + j]) * rr;
      out[static_cast<size_t>(r) * H + j] = to_bf(y * bf(w[static_cast<size_t>(j)]));
    }
  }
  return out;
}

std::vector<uint16_t> ref_tower(const Synth &sy, const nv::VisionConfig &vc, const nv::VisionInput &in) {
  const int H = Synth::H, hd = Synth::hd, heads = Synth::heads, I = Synth::I, O = Synth::O, M = vc.merge;
  const int N = in.patches_n(), gh = in.gh, gw = in.gw, T = in.tokens(M);
  std::vector<uint16_t> x = ref_linear(sy, "vision_encoder.patch_conv.weight", in.patches, N, H, vc.patch_dim());
  x = ref_rms(sy, "vision_encoder.ln_pre.weight", x, N);
  const int half = hd / 2;
  for (int l = 0; l < vc.depth; ++l) {
    const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
    auto xn = ref_rms(sy, p + "attention_norm.weight", x, N);
    auto q = ref_linear(sy, p + "attention.wq.weight", xn, N, H, H);
    auto kk = ref_linear(sy, p + "attention.wk.weight", xn, N, H, H);
    auto v = ref_linear(sy, p + "attention.wv.weight", xn, N, H, H);
    // Released checkpoint layout: adjacent channels (2p, 2p+1) are the rotary pair, turned by the angle at rc[p].
    for (int t = 0; t < N; ++t) {
      const float *rc = in.rope_cos.data() + static_cast<size_t>(t) * half;
      const float *rs = in.rope_sin.data() + static_cast<size_t>(t) * half;
      for (int h = 0; h < heads; ++h)
        for (int pair = 0; pair < half; ++pair) {
          const size_t e = static_cast<size_t>(t) * H + h * hd + 2 * pair, od = e + 1;
          for (auto *vec : {&q, &kk}) {
            const float re = bf((*vec)[e]), im = bf((*vec)[od]), c = rc[pair], s = rs[pair];
            (*vec)[e] = to_bf(re * c - im * s);
            (*vec)[od] = to_bf(re * s + im * c);
          }
        }
    }
    std::vector<uint16_t> att(static_cast<size_t>(N) * H);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (int t = 0; t < N; ++t)
      for (int h = 0; h < heads; ++h) {
        std::vector<double> sc(static_cast<size_t>(N));
        double mx = -1e300;
        for (int s = 0; s < N; ++s) {
          double dot = 0;
          for (int d = 0; d < hd; ++d)
            dot += static_cast<double>(bf(q[static_cast<size_t>(t) * H + h * hd + d])) *
                   bf(kk[static_cast<size_t>(s) * H + h * hd + d]);
          sc[static_cast<size_t>(s)] = dot * scale;
          mx = std::max(mx, sc[static_cast<size_t>(s)]);
        }
        double sum = 0;
        for (int s = 0; s < N; ++s) sum += (sc[static_cast<size_t>(s)] = std::exp(sc[static_cast<size_t>(s)] - mx));
        for (double &z : sc) z = bf(to_bf(static_cast<float>(z / sum)));
        for (int d = 0; d < hd; ++d) {
          double acc = 0;
          for (int s = 0; s < N; ++s) acc += sc[static_cast<size_t>(s)] * bf(v[static_cast<size_t>(s) * H + h * hd + d]);
          att[static_cast<size_t>(t) * H + h * hd + d] = to_bf(static_cast<float>(acc));
        }
      }
    x = ref_linear(sy, p + "attention.wo.weight", att, N, H, H, &x);
    auto xn2 = ref_rms(sy, p + "ffn_norm.weight", x, N);
    auto gate = ref_linear(sy, p + "feed_forward.w1.weight", xn2, N, I, H);
    auto up = ref_linear(sy, p + "feed_forward.w3.weight", xn2, N, I, H);
    std::vector<uint16_t> hidden(static_cast<size_t>(N) * I);
    for (size_t i = 0; i < hidden.size(); ++i) {
      const float g = bf(gate[i]);
      const float act = bf(to_bf(g / (1.0f + std::exp(-g))));
      hidden[i] = to_bf(act * bf(up[i]));
    }
    x = ref_linear(sy, p + "feed_forward.w2.weight", hidden, N, H, I, &x);
  }
  x = ref_rms(sy, "pre_mm_projector_norm.weight", x, N);
  const int T2 = (gh / M) * (gw / M);
  std::vector<uint16_t> merged(static_cast<size_t>(T2) * H * M * M);
  for (int t = 0; t < T2; ++t) {
    const int bh = t / (gw / M), bw = t % (gw / M);
    for (int h = 0; h < H; ++h)
      for (int i = 0; i < M; ++i)
        for (int j = 0; j < M; ++j) {
          const int src = ((bh * M + i) * gw + (bw * M + j)) * H + h;
          merged[static_cast<size_t>(t) * H * M * M + h * M * M + i * M + j] = x[static_cast<size_t>(src)];
        }
  }
  CHECK(T2 == T, "reference merge token count");
  auto y = ref_linear(sy, "patch_merger.merging_layer.weight", merged, T, H, H * M * M);
  y = ref_linear(sy, "vision_language_adapter.w_in.weight", y, T, O, H, nullptr, 1);
  y = ref_linear(sy, "vision_language_adapter.w_out.weight", y, T, O, O);
  return y;
}

xenithium::util::Image gradient_image(int w, int h, uint32_t seed = 1) {
  xenithium::util::Image im;
  im.w = w, im.h = h;
  im.rgb.resize(static_cast<size_t>(w) * h * 3);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      for (int c = 0; c < 3; ++c)
        im.rgb[(static_cast<size_t>(y) * w + x) * 3 + c] = static_cast<uint8_t>((x * 17 + y * 29 + c * 53 + static_cast<int>(seed) * 7) % 251);
  return im;
}

std::vector<uint16_t> read_rows(xenithium::Fabric &fab, const std::vector<void *> &dst, size_t words, int card) {
  std::vector<uint16_t> bits(words);
  fab.compute(static_cast<size_t>(card)).memcpy(bits.data(), dst[static_cast<size_t>(card)], words * 2).wait();
  return bits;
}

void poison_rows(xenithium::Fabric &fab, const std::vector<void *> &dst, size_t words) {
  for (size_t c = 0; c < fab.size(); ++c) fab.compute(c).memset(dst[c], 0xA5, words * 2).wait();
}

void tower_cases(const std::string &dir) {
  const Synth sy = [] {
    Synth s;
    s.build(20261228u);
    return s;
  }();
  const fs::path model = fs::path(dir) / "synthetic";
  sy.write(model);
  const auto cfg = xenithium::model::ModelConfig::load(model.string());
  const nv::VisionConfig vc = nv::VisionConfig::parse(cfg);
  CHECK(vc.present && vc.depth == Synth::depth && vc.hidden == Synth::H && vc.heads == Synth::heads, "synthetic vision config");
  const auto ck = xenithium::model::Checkpoint::open(model.string());
  const xenithium::l0::Loader loader = xenithium::l0::Loader::open();
  std::vector<std::vector<size_t>> card_sets = {{0}};
  if (loader.size() >= 2) card_sets.push_back({0, 1});
  if (loader.size() >= 4) card_sets.push_back({0, 1, 2, 3});

  struct Input {
    std::string name;
    nv::VisionInput in;
    std::vector<uint16_t> ref;
  };
  std::vector<Input> inputs;
  for (auto [name, w, h] : std::vector<std::tuple<const char *, int, int>>{{"square16", 16, 16}, {"rect16x8", 16, 8}}) {
    nv::VisionInput vi;
    std::string err;
    CHECK(nv::preprocess(vc, gradient_image(w, h, name[0] == 's' ? 1u : 2u), 1 << 24, vi, err), "%s preprocess: %s", name, err.c_str());
    inputs.push_back({name, std::move(vi), {}});
    inputs.back().ref = ref_tower(sy, vc, inputs.back().in);
  }

  std::vector<uint16_t> one_card_ref;  // rows of the square input on one card
  for (const auto &ranks : card_sets) {
    xenithium::Fabric fab(loader, ranks, false);
    const auto t0 = std::chrono::steady_clock::now();
    nv::NemoVisionTower tower(fab, ck, vc, Synth::max_patches);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  synthetic tower on %zu card(s): loaded in %.2f s; %.2f MiB per card\n", ranks.size(), load_s,
                static_cast<double>(tower.bytes(0)) / (1024.0 * 1024.0));
    CHECK(tower.config().out_hidden == Synth::O && tower.max_patches() == Synth::max_patches, "tower config accessors");
    for (const auto &input : inputs) {
      const int toks = input.in.tokens(vc.merge);
      const size_t words = static_cast<size_t>(toks) * Synth::O;
      std::vector<void *> dst;
      for (size_t c = 0; c < fab.size(); ++c) {
        dst.push_back(fab.alloc(c, words * 2 + 4096));
        if (fab.size() > 1) fab.ready_for_peer_copies(c, dst.back());
      }
      poison_rows(fab, dst, words);
      tower.encode_begin(input.in, dst, 1);
      while (!tower.encode_advance(0)) {
      }
      auto fin = tower.take_finished();
      CHECK(fin.size() == 1 && fin[0].tag == 1 && fin[0].times.cards == static_cast<int>(ranks.size()) && fin[0].times.parts == 1,
            "%s: whole encode finished on %zu cards (parts %d)", input.name.c_str(), ranks.size(), fin.empty() ? -1 : fin[0].times.parts);
      std::vector<std::vector<uint16_t>> got;
      for (size_t c = 0; c < fab.size(); ++c) got.push_back(read_rows(fab, dst, words, static_cast<int>(c)));
      bool same = true;
      for (size_t c = 1; c < fab.size(); ++c) same &= got[c] == got[0];

      // Independent host reference: original weights, adjacent pair rotation, bf16 rounding at each op.
      double num = 0, den = 0;
      size_t nonzero = 0;
      for (size_t i = 0; i < words; ++i) {
        const uint16_t gb = got[0][i];
        const float g = bf(gb), r = bf(input.ref[i]);
        num += static_cast<double>(g - r) * (g - r);
        den += static_cast<double>(r) * r;
        nonzero += gb != 0;
      }
      const double rel = std::sqrt(num / std::max(den, 1e-30));
      CHECK(same, "%s: every card holds the same projected rows", input.name.c_str());
      CHECK(nonzero > words / 2, "%s: projected rows are non-zero (%zu of %zu)", input.name.c_str(), nonzero, words);
      CHECK(rel < 0.03, "%s: against the host reference rel rms %.5f (limit 0.03)", input.name.c_str(), rel);

      // Run twice: determinism.
      poison_rows(fab, dst, words);
      tower.encode_begin(input.in, dst, 2);
      while (!tower.encode_advance(0)) {
      }
      (void)tower.take_finished();
      CHECK(read_rows(fab, dst, words, 0) == got[0], "%s: second encode is bit-identical", input.name.c_str());

      // One unit per call (budget 1e-9 ms), then a dropped partial encode.
      constexpr double kTiny = 1e-9;
      poison_rows(fab, dst, words);
      tower.encode_begin(input.in, dst, 3);
      int parts = 0;
      while (!tower.encode_advance(kTiny)) ++parts;
      ++parts;
      fin = tower.take_finished();
      bool all_cards = true;
      for (size_t c = 0; c < fab.size(); ++c) all_cards &= read_rows(fab, dst, words, static_cast<int>(c)) == got[0];
      CHECK(all_cards && fin.size() == 1 && fin[0].times.parts == parts && parts >= 2 + 2 * vc.depth,
            "%s: in %d parts gives the whole encode's rows on every card (%d counted)", input.name.c_str(), parts,
            fin.empty() ? -1 : fin[0].times.parts);

      poison_rows(fab, dst, words);
      tower.encode_begin(input.in, dst, 4);
      CHECK(!tower.encode_advance(kTiny) && tower.encoding(), "%s: a tiny-budget part leaves the encode under way", input.name.c_str());
      tower.encode_drop();
      CHECK(!tower.encoding() && tower.take_finished().empty(), "%s: dropped encode releases the tower", input.name.c_str());
      poison_rows(fab, dst, words);
      tower.encode_begin(input.in, dst, 5);
      while (!tower.encode_advance(0)) {
      }
      fin = tower.take_finished();
      bool after_drop = true;
      for (size_t c = 0; c < fab.size(); ++c) after_drop &= read_rows(fab, dst, words, static_cast<int>(c)) == got[0];
      CHECK(after_drop && fin.size() == 1, "%s: encode after a dropped one gives the whole rows", input.name.c_str());

      if (ranks.size() == 1 && input.name == "square16") {
        one_card_ref = got[0];
      } else if (ranks.size() > 1 && input.name == "square16") {
        CHECK(one_card_ref == got[0], "%s: layer split over %zu cards == one card, bit for bit", input.name.c_str(), ranks.size());
      }
      for (void *p : dst) fab.release(p);
    }
  }
}

// ---- store: cache, mapping, markers, encode-ahead, leases, LRU, gather --------------------------------

void store_cases(const std::string &dir) {
  const Synth sy = [] {
    Synth s;
    s.build(20261228u);
    return s;
  }();
  const fs::path model = fs::path(dir) / "synthetic";
  sy.write(model);
  const auto cfg = xenithium::model::ModelConfig::load(model.string());
  const nv::VisionConfig vc = nv::VisionConfig::parse(cfg);
  const auto ck = xenithium::model::Checkpoint::open(model.string());
  const xenithium::l0::Loader loader = xenithium::l0::Loader::open();
  std::vector<size_t> ranks = {0};
  if (loader.size() >= 2) ranks.push_back(1);
  if (loader.size() >= 4) ranks.push_back(2), ranks.push_back(3);
  xenithium::Fabric fab(loader, ranks, false);
  constexpr int32_t kVocab = 500;
  constexpr int64_t kRows = 8;  // two 4-token images
  std::string err;
  xenithium::arch::ImageAddError refused;
  nv::VisionInput inA, inB;
  CHECK(nv::preprocess(vc, gradient_image(16, 16, 1), 1 << 24, inA, err), "image A preprocess: %s", err.c_str());
  CHECK(inA.tokens(vc.merge) == 4 && inA.gh == 4 && inA.gw == 4, "image A is 4 tokens");
  CHECK(nv::preprocess(vc, gradient_image(16, 16, 2), 1 << 24, inB, err), "image B preprocess: %s", err.c_str());
  // Direct tower rows for A, to compare against the store's pool.
  std::vector<std::vector<uint16_t>> directA;
  {
    nv::NemoVisionTower direct(fab, ck, vc, Synth::max_patches);
    const int toks = inA.tokens(vc.merge);
    const size_t words = static_cast<size_t>(toks) * Synth::O;
    std::vector<void *> dst;
    for (size_t c = 0; c < fab.size(); ++c) {
      dst.push_back(fab.alloc(c, words * 2 + 4096));
      if (fab.size() > 1) fab.ready_for_peer_copies(c, dst.back());
    }
    direct.encode_begin(inA, dst, 1);
    while (!direct.encode_advance(0)) {
    }
    (void)direct.take_finished();
    directA.resize(fab.size());
    for (size_t c = 0; c < fab.size(); ++c) {
      directA[c].resize(words);
      fab.compute(c).memcpy(directA[c].data(), dst[c], words * 2).wait();
      fab.release(dst[c]);
    }
  }
  nv::NemoVisionStore store(fab, std::make_unique<nv::NemoVisionTower>(fab, ck, vc, Synth::max_patches), vc, kVocab, kRows);
  CHECK(store.cards() == static_cast<int>(fab.size()) && store.rows() == kRows && store.vocab() == kVocab && store.image_token() == 10,
        "store cards/vocab/image token");

  // The same content is a cache hit with the same ids; stats count both adds.
  auto leaseA = store.add(nv::VisionInput(inA), refused);
  CHECK(leaseA && leaseA->base == kVocab && leaseA->tokens == 4, "store add A: base %lld tokens %d", static_cast<long long>(leaseA ? leaseA->base : -1),
        leaseA ? leaseA->tokens : -1);
  auto leaseA2 = store.add(nv::VisionInput(inA), refused, {.decode_ms = 2.5});
  CHECK(leaseA2 && leaseA2->base == leaseA->base && leaseA2->tokens == 4, "same content is a cache hit with the same base");
  {
    const auto s = store.stats();
    CHECK(s.images == 2 && s.hits == 1 && s.host.decode_ms == 2.5 && s.host.hash_ms > 0, "store stats images %llu hits %llu decode %.1f hash %.3f",
          static_cast<unsigned long long>(s.images), static_cast<unsigned long long>(s.hits), s.host.decode_ms, s.host.hash_ms);
  }
  auto leaseB = store.add(nv::VisionInput(inB), refused);
  CHECK(leaseB && leaseB->base == kVocab + 4 && leaseB->tokens == 4, "store add B: base %lld", static_cast<long long>(leaseB ? leaseB->base : -1));

  // Invalid inputs refused with a 400-worthy message, and a full pool with held leases with 503-worthy.
  {
    nv::VisionInput bad;
    bad.gh = 3, bad.gw = 2;  // not divisible by merge
    bad.patches.resize(6 * vc.patch_dim());
    auto r = store.add(std::move(bad), refused);
    CHECK(!r && refused.why == xenithium::arch::ImageRefusal::never_fits && refused.message.find("invalid image grid") != std::string::npos,
          "store refuses a grid not divisible by merge, for good");
    nv::VisionInput too_big;
    too_big.gh = 12, too_big.gw = 8;
    too_big.patches.resize(static_cast<size_t>(too_big.gh) * too_big.gw * vc.patch_dim());
    auto r2 = store.add(std::move(too_big), refused);
    CHECK(!r2 && refused.why == xenithium::arch::ImageRefusal::never_fits && refused.message.rfind("the image needs", 0) == 0,
          "store refuses an image past the tower's patches, for good: %s", refused.message.c_str());
  }
  // Prompt with A and B interleaved with text and real marker ids, split across chunked prefill calls.
  auto a_ids = nv::image_tokens(leaseA->base, 2, 2, vc.image_break, vc.image_end);
  auto b_ids = nv::image_tokens(leaseB->base, 2, 2, vc.image_break, vc.image_end);
  CHECK(a_ids.size() == 6 && a_ids[2] == 12 && a_ids[5] == 13, "image_tokens includes real [IMG_BREAK] / [IMG_END] ids");
  std::vector<int32_t> prompt = {100};
  prompt.insert(prompt.end(), a_ids.begin(), a_ids.end());
  prompt.push_back(101);
  prompt.insert(prompt.end(), b_ids.begin(), b_ids.end());
  prompt.push_back(102);
  const int split = 4;      // inside A's feature block, after its first two features
  const int b_start = 8;    // B's feature ids start after A's markers and the text token
  CHECK(store.encode_ahead(prompt.data(), split), "encode_ahead sees A in the first chunk");
  constexpr double kPartMs = 1e-3;  // shorter than any unit: every part runs one
  int parts = 0;
  while (!store.encode_advance(kPartMs)) ++parts;
  parts += 1;
  CHECK(parts >= 2 + 2 * vc.depth, "encode ahead ran A in %d parts", parts);
  CHECK(!store.encode_ahead(prompt.data() + split, b_start - split), "encode_ahead sees A already encoded and no B yet");
  // B is in the rest of the prompt: ask for it explicitly, encode it, then map the whole prompt.
  CHECK(store.encode_ahead(prompt.data() + b_start, static_cast<int>(prompt.size()) - b_start), "encode_ahead sees B in the next chunk");
  while (!store.encode_advance(kPartMs)) {
  }
  std::vector<int32_t> mapped(prompt.size());
  const uint64_t encoded_before = store.stats().encoded;
  store.prepare(prompt.data(), static_cast<int>(prompt.size()), mapped.data());
  CHECK(store.stats().encoded == encoded_before && store.stats().encoded == 2, "prepare after encodes adds none (%llu total)",
        static_cast<unsigned long long>(store.stats().encoded));
  const int64_t rowA = mapped[1] - kVocab, rowB = mapped[8] - kVocab;  // prompt[1] = A feature 0; prompt[8] = B feature 0
  bool map_ok = mapped[0] == 100 && mapped[7] == 101 && mapped.back() == 102;
  map_ok &= mapped[1] == kVocab + rowA && mapped[2] == kVocab + rowA + 1 && mapped[3] == 12;
  map_ok &= mapped[4] == kVocab + rowA + 2 && mapped[5] == kVocab + rowA + 3 && mapped[6] == 13;
  map_ok &= mapped[8] == kVocab + rowB && mapped[9] == kVocab + rowB + 1 && mapped[10] == 12;
  map_ok &= mapped[11] == kVocab + rowB + 2 && mapped[12] == kVocab + rowB + 3 && mapped[13] == 13;
  CHECK(map_ok && rowA >= 0 && rowB >= 0 && rowA + 4 <= kRows && rowB + 4 <= kRows && rowA != rowB,
        "prepare maps features to rows and keeps markers/text (rows %lld / %lld)", static_cast<long long>(rowA), static_cast<long long>(rowB));
  CHECK(store.pad_token(leaseA->base) == 10 && store.pad_token(leaseA->base + 3) == 10 && store.pad_token(12) == 12 &&
            store.pad_token(13) == 13 && store.pad_token(100) == 100,
        "pad_token: virtual feature ids -> image token; markers and text unchanged");
  // Pool rows equal the direct tower encode on every card.
  for (size_t c = 0; c < fab.size(); ++c) {
    std::vector<uint16_t> got(static_cast<size_t>(4) * Synth::O);
    fab.compute(c).memcpy(got.data(), static_cast<const char *>(store.pool(static_cast<int>(c))) + static_cast<size_t>(rowA) * Synth::O * 2, got.size() * 2).wait();
    CHECK(got == directA[c], "store pool row A on card %zu equals the direct tower rows", c);
  }
  // Embedding gather over the mapped prompt: features from the pool, marker/text rows from the table.
  {
    const int64_t V = kVocab;
    const int H = Synth::O;
    std::vector<uint16_t> table(static_cast<size_t>(V) * H);
    for (int64_t id = 0; id < V; ++id)
      for (int j = 0; j < H; ++j) table[static_cast<size_t>(id) * H + j] = to_bf(static_cast<float>((id % 97) + j % 13));
    for (size_t c = 0; c < fab.size(); ++c) {
      sycl::queue &q = fab.compute(c);
      void *d_tab = fab.alloc(c, table.size() * 2), *d_ids = fab.alloc(c, mapped.size() * 4), *d_out = fab.alloc(c, mapped.size() * H * 2);
      q.memcpy(d_tab, table.data(), table.size() * 2);
      q.memcpy(d_ids, mapped.data(), mapped.size() * 4).wait();
      k::embed_gather_ext(q, static_cast<const k::head_bf16 *>(d_tab), static_cast<const int32_t *>(d_ids), static_cast<int>(mapped.size()), H, 1,
                          static_cast<k::head_bf16 *>(d_out), static_cast<const k::head_bf16 *>(store.pool(static_cast<int>(c))), kVocab)
          .wait();
      std::vector<uint16_t> got(mapped.size() * H);
      std::vector<uint16_t> pool_host(static_cast<size_t>(kRows) * H);
      q.memcpy(got.data(), d_out, got.size() * 2);
      q.memcpy(pool_host.data(), store.pool(static_cast<int>(c)), pool_host.size() * 2).wait();
      bool ok = true;
      for (size_t i = 0; i < mapped.size(); ++i) {
        for (int j = 0; j < H; ++j) {
          uint16_t want;
          if (mapped[i] >= kVocab) {
            const size_t row = static_cast<size_t>(mapped[i] - kVocab);
            want = pool_host[row * H + j];
          } else {
            want = table[static_cast<size_t>(mapped[i]) * H + j];
          }
          if (got[i * H + j] != want) ok = false;
        }
      }
      CHECK(ok, "card %zu embed_gather_ext reads feature rows from the pool and markers/text from the table", c);
      fab.release(d_tab), fab.release(d_ids), fab.release(d_out);
    }
  }

  // Full pool with held leases -> retryable refusal; releasing A lets C evict it, B stays.
  const int64_t baseA = leaseA->base;
  auto leaseC0 = store.add(nv::VisionInput(inA), refused);  // duplicate A (same entry, refs +1)
  CHECK(leaseC0 && leaseC0->base == leaseA->base, "duplicate A before eviction");
  nv::VisionInput inC;
  CHECK(nv::preprocess(vc, gradient_image(16, 16, 3), 1 << 24, inC, err), "image C preprocess: %s", err.c_str());
  leaseA2.reset();
  auto held = store.add(nv::VisionInput(inC), refused);
  CHECK(!held && refused.why == xenithium::arch::ImageRefusal::not_now && refused.message.find("all held") != std::string::npos,
        "full pool with both images held refuses C for retry: %s", refused.message.c_str());
  leaseA.reset();
  leaseC0.reset();  // A has no holders now
  auto leaseC = store.add(nv::VisionInput(inC), refused);
  CHECK(leaseC && leaseC->tokens == 4 && store.stats().evicted >= 1, "releasing A lets C evict it (evicted %llu)",
        static_cast<unsigned long long>(store.stats().evicted));
  if (leaseC && leaseB) {
    std::vector<int32_t> idsB = b_ids, outB(idsB.size());
    store.prepare(idsB.data(), static_cast<int>(idsB.size()), outB.data());
    CHECK(outB[0] == mapped[8] && outB[3] == mapped[11], "B still maps to its row after A is evicted");
    CHECK(leaseC->base == kVocab + 8, "C gets a fresh base after A (%lld)", static_cast<long long>(leaseC->base));
  }
  // A is gone from the cache: adding it again needs an encode and evicts B once B is released.
  leaseB.reset();
  auto leaseA3 = store.add(nv::VisionInput(inA), refused);
  CHECK(leaseA3 && leaseA3->base != baseA, "A re-added after eviction gets a fresh base");
  if (leaseA3) {
    std::vector<int32_t> idsA(static_cast<size_t>(leaseA3->tokens));
    for (int i = 0; i < leaseA3->tokens; ++i) idsA[static_cast<size_t>(i)] = static_cast<int32_t>(leaseA3->base + i);
    std::vector<int32_t> outA(idsA.size());
    store.prepare(idsA.data(), static_cast<int>(idsA.size()), outA.data());
    CHECK(outA[0] >= kVocab && outA[0] < kVocab + kRows, "A re-added after eviction maps to a pool row");
  }
}

void real_model_case(const std::string &dir) {
  if (dir.empty() || (!fs::exists(dir + "/params.json") && !fs::exists(dir + "/config.json"))) {
    std::printf("[SKIP] real NemoChonk vision checkpoint: %s not present\n", dir.empty() ? "(no path)" : dir.c_str());
    return;
  }
  const auto cfg = xenithium::model::ModelConfig::load(dir);
  const nv::VisionConfig vc = nv::VisionConfig::parse(cfg);
  if (!vc.present) {
    std::printf("[SKIP] real NemoChonk vision checkpoint: no vision_encoder\n");
    return;
  }
  const auto ck = xenithium::model::Checkpoint::open(dir);
  if (!ck.find("vision_encoder.patch_conv.weight")) {
    std::printf("[SKIP] real NemoChonk vision checkpoint: vision tensors absent\n");
    return;
  }
  nv::VisionInput in;
  std::string err;
  CHECK(nv::preprocess(vc, gradient_image(224, 224, 4), 1 << 24, in, err), "real preprocess 224x224: %s", err.c_str());
  const int toks = in.tokens(vc.merge);
  const xenithium::l0::Loader loader = xenithium::l0::Loader::open();
  std::vector<size_t> ranks = {0};
  if (loader.size() >= 2) ranks.push_back(1);
  xenithium::Fabric fab(loader, ranks, false);
  nv::NemoVisionTower tower(fab, ck, vc, in.patches_n());
  const size_t words = static_cast<size_t>(toks) * vc.out_hidden;
  std::vector<void *> dst;
  for (size_t c = 0; c < fab.size(); ++c) {
    dst.push_back(fab.alloc(c, words * 2 + 4096));
    if (fab.size() > 1) fab.ready_for_peer_copies(c, dst.back());
  }
  auto encode = [&](uint64_t tag) {
    tower.encode_begin(in, dst, tag);
    while (!tower.encode_advance(0)) {
    }
    auto fin = tower.take_finished();
    CHECK(fin.size() == 1 && fin[0].tag == tag, "real encode tag");
    size_t nonzero = 0;
    for (size_t c = 0; c < fab.size(); ++c) {
      std::vector<uint16_t> got(words);
      fab.compute(c).memcpy(got.data(), dst[c], words * 2).wait();
      if (c == 0) nonzero = std::count_if(got.begin(), got.end(), [](uint16_t x) { return x != 0; });
      if (c > 0) {
        std::vector<uint16_t> first(words);
        fab.compute(0).memcpy(first.data(), dst[0], words * 2).wait();
        CHECK(got == first, "real encode card %zu == card 0", c);
      }
    }
    CHECK(nonzero > words / 2, "real encode rows non-zero (%zu of %zu)", nonzero, words);
    return fin[0].times.total_ms;
  };
  const double ms1 = encode(1);
  const double ms2 = encode(2);
  std::printf("  real NemoChonk Pixtral tower on %zu card(s): %dx%d image -> %d patches, %d tokens; %.1f / %.1f ms\n", fab.size(), in.width, in.height,
              in.patches_n(), toks, ms1, ms2);
  for (void *p : dst) fab.release(p);
}

}  // namespace

int main(int argc, char **argv) {
  try {
    const char *home = std::getenv("HOME");
    const fs::path dir = fs::path(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") / ("xenithium-test-nemochonk-vision-" + std::to_string(::getpid()));
    fs::remove_all(dir);
    tower_cases(dir.string());
    store_cases(dir.string());
    fs::remove_all(dir);
    const char *env = std::getenv("XEN_NEMO_VISION_MODEL");
    const std::string real = argc > 1 ? argv[1] : env && *env ? env : std::string(home ? home : "") + "/models/NemoChonk-Nano-95B-A7B-Preview";
    real_model_case(real);
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    ++g_failures;
  }
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures != 0;
}