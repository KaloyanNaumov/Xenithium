// Host-only gate for the serving layer: the host sampler, the batch engine's step
// loop over a CPU fake model (slot isolation, chunked prefill, stops, cancels, queueing), and the
// HTTP server end to end over a real socket with the stub engine and with the batch engine.
// A small byte-level tokenizer.json is written to a temp dir, so the gate needs no checkpoint.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <array>
#include <cmath>
#include <functional>
#include <future>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <map>
#include <mutex>
#include <random>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "socket_probe.hpp"
#include "xenithium/util/image.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/core/constraint_budget.hpp"
#include "xenithium/core/sampler.hpp"
#include "xenithium/core/stub_engine.hpp"
#include "xenithium/memory/kv_sizing.hpp"
#include "xenithium/serve/stop.hpp"
#include "xenithium/server/responses.hpp"
#include "xenithium/server/messages.hpp"
#include "xenithium/server/responses.hpp"
#include "xenithium/server/request_timings.hpp"
#include "xenithium/server/grammar_checker.hpp"
#include "xenithium/server/lane_workers.hpp"
#include "xenithium/server/server.hpp"
#include "xenithium/server/spec_cache.hpp"
#include "xenithium/serve/backend.hpp"
#include "xenithium/util/random_hex.hpp"
#include "xenithium/text/chat.hpp"
#include "xenithium/text/han_mask.hpp"
#include "xenithium/text/framed_constraint.hpp"
#include "xenithium/text/json_constraint.hpp"
#include "xenithium/text/xgrammar_constraint.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/http.hpp"
#include "xenithium/util/json.hpp"
#include "xenithium/util/debug_parts.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/failure_backoff.hpp"
#include "xenithium/util/sha256.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

namespace {
namespace core = xenithium::core;
using xenithium::test::outside_ipv4;
using xenithium::test::read_within;
namespace text = xenithium::text;
namespace json = xenithium::json;

int g_checks = 0, g_failures = 0;
void expect(bool ok, const std::string &what) {
  ++g_checks;
  if (!ok) ++g_failures;
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
}

// A diagnostic switch is on only when set to a non-empty value other than "0".
void test_env_flags() {
  namespace util = xenithium::util;
  const char *n = "XEN_TEST_ENV_FLAG";
  unsetenv(n);
  expect(!util::env_flag(n), "env flag: unset = off");
  setenv(n, "", 1);
  expect(!util::env_flag(n), "env flag: empty = off (round 46's XEN_PF_PROFILE=${PROF:-})");
  setenv(n, "0", 1);
  expect(!util::env_flag(n), "env flag: \"0\" = off");
  setenv(n, "2", 1);
  expect(util::env_flag(n) && std::strcmp(util::env_value(n), "2") == 0, "env flag: \"2\" = on, value kept");
  unsetenv(n);
}

// ---------------------------------------------------------------- a tiny tokenizer.json

std::string byte_char(int b) {  // the GPT-2 byte-level mapping, as UTF-8
  static std::vector<int> map;
  if (map.empty()) {
    map.assign(256, 0);
    int n = 0;
    for (int c = 0; c < 256; ++c) {
      const bool direct = (c >= 33 && c <= 126) || (c >= 161 && c <= 172) || (c >= 174 && c <= 255);
      map[c] = direct ? c : 256 + n++;
    }
  }
  const int cp = map[b];
  std::string s;
  if (cp < 0x80) s += static_cast<char>(cp);
  else {
    s += static_cast<char>(0xC0 | (cp >> 6));
    s += static_cast<char>(0x80 | (cp & 0x3F));
  }
  return s;
}

const char *kAdded[] = {"<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>",
                        "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|video_pad|>"};  // the image and video placeholders
constexpr int kVocab = 256 + 11;

// think_special: <think>, </think>, <tool_call> and </tool_call> are special tokens, as in a qwen4 checkpoint.
std::string write_tokenizer_dir(bool think_special = false) {
  const auto dir = std::filesystem::temp_directory_path() / ("xen-test-server-" + std::to_string(::getpid()) + (think_special ? "-special" : ""));
  std::filesystem::create_directories(dir);
  std::string v = "{";
  for (int b = 0; b < 256; ++b) {
    if (b) v += ",";
    json::write_string(byte_char(b), v);
    v += ":" + std::to_string(b);
  }
  v += "}";
  std::string added = "[";
  for (int i = 0; i < static_cast<int>(std::size(kAdded)); ++i) {
    if (i) added += ",";
    added += "{\"id\":" + std::to_string(256 + i) + ",\"content\":";
    json::write_string(kAdded[i], added);
    added += std::string(",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":") +
             (i < 2 || i >= 6 || think_special ? "true" : "false") + "}";
  }
  added += "]";
  const std::string re =
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+";
  std::string j = "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":" + added +
                  ",\"normalizer\":{\"type\":\"NFC\"},\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":\"" + re +
                  "\"},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]}"
                  ",\"post_processor\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false}"
                  ",\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":true,\"use_regex\":true}"
                  ",\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":\"\",\"end_of_word_suffix\":\"\","
                  "\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":false,\"vocab\":" + v + ",\"merges\":[]}}";
  std::ofstream(dir / "tokenizer.json") << j;
  return dir.string();
}

// ---------------------------------------------------------------- sampler

void test_sampler() {
  const int V = 50;
  std::vector<float> lg(V);
  for (int i = 0; i < V; ++i) lg[i] = static_cast<float>(std::sin(i * 1.7) * 3);
  const int32_t argmax = static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
  {
    core::SamplingParams p;
    p.temperature = 0;
    p.logit_bias[7] = 100;
    core::Sampler s(p, {});
    expect(s.sample(lg.data(), V, nullptr, 0) == 7, "sampler: greedy over logit_bias picks the biased token");
  }
  {
    core::SamplingParams p;
    p.temperature = 1;
    p.top_k = 1;
    core::Sampler s(p, {});
    bool all = true;
    for (int i = 0; i < 50; ++i) all &= s.sample(lg.data(), V, nullptr, 0) == argmax;
    expect(all, "sampler: top_k 1 == argmax");
  }
  {
    core::SamplingParams p;
    p.temperature = 1;
    p.top_p = 1e-6f;
    core::Sampler s(p, {});
    bool all = true;
    for (int i = 0; i < 50; ++i) all &= s.sample(lg.data(), V, nullptr, 0) == argmax;
    expect(all, "sampler: tiny top_p keeps only the top token");
  }
  {
    core::SamplingParams p;
    p.temperature = 1;
    p.min_p = 0.999f;
    core::Sampler s(p, {});
    expect(s.sample(lg.data(), V, nullptr, 0) == argmax, "sampler: min_p near 1 keeps only the top token");
  }
  {
    core::SamplingParams p;
    p.temperature = 0.8f;
    p.has_seed = true;
    p.seed = 1234;
    core::Sampler a(p, {}), b(p, {});
    bool same = true;
    std::set<int32_t> seen;
    for (int i = 0; i < 200; ++i) {
      const int32_t x = a.sample(lg.data(), V, nullptr, 0), y = b.sample(lg.data(), V, nullptr, 0);
      a.accept(x), b.accept(y);  // the next output position
      same &= x == y;
      seen.insert(x);
    }
    expect(same && seen.size() > 3, "sampler: a seed reproduces the draws, and T 0.8 draws several tokens");
    core::Sampler c(p, {});
    const int32_t x0 = c.sample(lg.data(), V, nullptr, 0);
    bool fixed = true;
    for (int i = 0; i < 20; ++i) fixed &= c.sample(lg.data(), V, nullptr, 0) == x0;
    expect(fixed, "sampler: a draw is a function of the output position (no accept: the same token)");
  }
  {  // draft-depth invariance: a seeded request's tokens do not depend on the drafts its steps carried (alone or under
     // load), and a draft is accepted with probability p(draft) with the output following p
    core::SamplingParams p;
    p.temperature = 0.7f;
    p.top_k = 20;
    p.top_p = 0.95f;
    p.has_seed = true;
    p.seed = 77;
    const int P = 20000;
    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.f, 2.f);
    std::vector<float> rows(static_cast<size_t>(8) * V);
    for (float &v : rows) v = nd(g);
    core::Sampler plain(p, {}), spec(p, {}), argd(p, {});
    bool same = true;
    int acc = 0;
    double pd = 0;  // sum of p(draft) over positions
    std::map<int32_t, int> cnt;
    std::uniform_int_distribution<int> pick_row(0, 7), pick_tok(0, V - 1);
    for (int i = 0; i < P; ++i) {
      const float *row = rows.data() + static_cast<size_t>(i % 8) * V;
      const int32_t a = plain.sample(row, V, nullptr, 0);
      const int32_t draft = i % 3 == 0 ? -1 : pick_tok(g);  // no draft, or any token
      const int32_t b = spec.speculate(row, V, draft);
      same &= a == b;
      plain.accept(a), spec.accept(b);
      std::vector<int32_t> ids;
      std::vector<double> w;
      argd.distribution(row, V, ids, w);
      double z = 0;
      for (double v : w) z += v;
      const int32_t d = ids.front();  // an argmax drafter's token
      const int32_t t = argd.speculate(row, V, d);
      argd.accept(t);
      acc += t == d;
      pd += w.front() / z;
      if (i % 8 == 0) ++cnt[t];
    }
    expect(same, "sampler: speculate() == sample() at every position whatever the draft (seeded text independent of depth)");
    expect(std::fabs(acc / double(P) - pd / P) < 0.01, "sampler: argmax drafts accepted at p(draft) (" + std::to_string(acc / double(P)) + " vs " + std::to_string(pd / P) + ")");
    std::vector<int32_t> ids;
    std::vector<double> w;
    argd.distribution(rows.data(), V, ids, w);
    double z = 0, maxdev = 0;
    for (double v : w) z += v;
    for (size_t k = 0; k < ids.size(); ++k) maxdev = std::max(maxdev, std::fabs(cnt[ids[k]] / double(P / 8) - w[k] / z));
    expect(maxdev < 0.03, "sampler: speculative output follows p (row 0, max dev " + std::to_string(maxdev) + ")");
  }
  {  // the empirical distribution follows softmax(x / T) restricted to top_k
    core::SamplingParams p;
    p.temperature = 1.5f;
    p.top_k = 5;
    p.has_seed = true;
    p.seed = 9;
    core::Sampler s(p, {});
    std::vector<int32_t> idx(V);
    for (int i = 0; i < V; ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    double z = 0;
    for (int k = 0; k < 5; ++k) z += std::exp(lg[idx[k]] / 1.5);
    std::map<int32_t, int> cnt;
    const int N = 40000;
    for (int i = 0; i < N; ++i) {
      const int32_t t = s.sample(lg.data(), V, nullptr, 0);
      ++cnt[t];
      s.accept(t);
    }
    double maxdev = 0;
    bool outside = false;
    for (auto &[t, c] : cnt) {
      const auto it = std::find(idx.begin(), idx.begin() + 5, t);
      if (it == idx.begin() + 5) outside = true;
      else maxdev = std::max(maxdev, std::fabs(c / double(N) - std::exp(lg[t] / 1.5) / z));
    }
    expect(!outside && maxdev < 0.01, "sampler: top_k 5 at T 1.5 follows the renormalised softmax (max dev " + std::to_string(maxdev) + ")");
  }
  {  // penalties
    core::SamplingParams p;
    p.temperature = 0;
    p.frequency_penalty = 100;
    core::Sampler s(p, {});
    s.accept(argmax);
    expect(s.sample(lg.data(), V, nullptr, 0) != argmax, "sampler: frequency penalty moves the pick off a seen token");
    core::SamplingParams q;
    q.temperature = 0;
    q.repetition_penalty = 1000;
    core::Sampler r(q, {argmax});
    expect(r.sample(lg.data(), V, nullptr, 0) != argmax, "sampler: repetition penalty counts prompt tokens");
  }
  {  // raw logprobs: normalised, sorted, unaffected by processing
    core::TokenLogprob lp;
    core::Sampler::raw_logprobs(lg.data(), V, 3, 5, lp);
    double z = 0;
    for (float x : lg) z += std::exp(x);
    expect(std::fabs(lp.logprob - (lg[3] - std::log(z))) < 1e-5, "sampler: raw logprob == log-softmax");
    bool sorted = lp.top.size() == 5 && lp.top[0].first == argmax;
    for (size_t i = 1; i < lp.top.size(); ++i) sorted &= lp.top[i - 1].second >= lp.top[i].second;
    expect(sorted, "sampler: top logprobs sorted, best first");
  }
}

// The sampling processing over the whole row, written plainly: the kept tokens (best first) and
// their unnormalised weights. The fast sampler must keep exactly these with the same weights.
void reference_distribution(const std::vector<float> &raw, const core::SamplingParams &p, const std::vector<int32_t> &prompt,
                            const std::vector<int32_t> &out, const std::vector<uint64_t> *allowed, std::vector<int32_t> &ids,
                            std::vector<double> &w) {
  const int64_t V = static_cast<int64_t>(raw.size());
  std::vector<float> x = raw;
  for (const auto &[t, b] : p.logit_bias) x[t] += b;
  if (p.repetition_penalty != 1.0f) {
    std::set<int32_t> seen(prompt.begin(), prompt.end());
    seen.insert(out.begin(), out.end());
    for (int32_t t : seen) x[t] = x[t] > 0 ? x[t] / p.repetition_penalty : x[t] * p.repetition_penalty;
  }
  std::map<int32_t, int> cnt;
  for (int32_t t : out) ++cnt[t];
  if (p.frequency_penalty != 0 || p.presence_penalty != 0)
    for (const auto &[t, c] : cnt) x[t] -= p.frequency_penalty * static_cast<float>(c) + p.presence_penalty;
  if (allowed)
    for (int64_t i = 0; i < V; ++i)
      if (!(((*allowed)[i >> 6] >> (i & 63)) & 1)) x[i] = -INFINITY;
  const float inv_t = 1.0f / p.temperature;
  for (auto &v : x) v *= inv_t;
  std::vector<int32_t> idx(V);
  for (int64_t i = 0; i < V; ++i) idx[i] = static_cast<int32_t>(i);
  std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return x[a] > x[b] || (x[a] == x[b] && a < b); });
  const float m = x[idx[0]];
  const float floor_x = p.min_p > 0 ? m + std::log(p.min_p) : -INFINITY;
  ids.clear();
  for (int32_t i : idx)
    if (x[i] >= floor_x && x[i] > -INFINITY) ids.push_back(i);
  if (p.top_k > 0 && ids.size() > static_cast<size_t>(p.top_k)) ids.resize(static_cast<size_t>(p.top_k));
  w.clear();
  for (int32_t i : ids) w.push_back(std::exp(static_cast<double>(x[i]) - m));
  if (p.top_p < 1.0f) {
    double z = 0;
    for (double v : w) z += v;
    double before = 0;
    size_t keep = 0;
    while (keep < ids.size() && (keep == 0 || before < p.top_p * z)) before += w[keep++];
    ids.resize(keep);
    w.resize(keep);
  }
}

void test_sampler_fast() {
  // Full-vocabulary web-chat sampling, including a peak in a partial final block.
  for (int v : {255, 256, 257, 262144}) {
    core::SamplingParams p;
    p.temperature = 0.7f;
    p.top_k = 0;
    p.top_p = 0.95f;
    p.min_p = 0.005f;
    p.presence_penalty = 0.6f;
    std::vector<float> logits(v, -30.0f);
    for (int i = 0; i < v; i += 521) logits[i] = 4.0f;
    logits[1] = 4.5f;
    logits[v - 1] = 6.0f;
    core::Sampler sampler(p, {});
    sampler.accept(1);
    std::vector<int32_t> ids, ref;
    std::vector<double> weights, expected;
    sampler.distribution(logits.data(), v, ids, weights);
    reference_distribution(logits, p, {}, {1}, nullptr, ref, expected);
    expect(ids == ref && weights == expected, "sampler: min_p block filtering matches reference V=" + std::to_string(v));
  }
  std::mt19937_64 rng(5);
  std::normal_distribution<float> nd(0.0f, 3.0f);
  int cases = 0, bad = 0;
  for (int c = 0; c < 400; ++c) {
    const int V = 2000 + static_cast<int>(rng() % 3000);
    std::vector<float> lg(static_cast<size_t>(V));
    for (auto &v : lg) v = std::round(nd(rng) * 4) / 4;  // quarter steps: many ties
    core::SamplingParams p;
    p.temperature = 0.3f + static_cast<float>(rng() % 100) / 50.0f;
    const int ks[] = {1, 2, 5, 20, 64, 256};
    p.top_k = ks[rng() % 6];
    if (rng() % 3 == 0) p.top_p = 0.5f + static_cast<float>(rng() % 50) / 100.0f;
    if (rng() % 3 == 0) p.min_p = static_cast<float>(rng() % 30) / 100.0f;
    std::vector<int32_t> prompt, out;
    if (rng() % 2) {
      p.repetition_penalty = rng() % 2 ? 1.3f : 0.7f;  // also < 1: raises seen tokens
      for (int i = 0; i < 40; ++i) prompt.push_back(static_cast<int32_t>(rng() % V));
    }
    if (rng() % 2) {
      p.frequency_penalty = rng() % 2 ? 0.8f : -1.5f;
      p.presence_penalty = rng() % 2 ? 0.5f : -2.0f;
    }
    if (rng() % 2)
      for (int i = 0; i < 6; ++i) p.logit_bias[static_cast<int32_t>(rng() % V)] = static_cast<float>(static_cast<int>(rng() % 41) - 20);
    std::vector<uint64_t> mask;
    if (rng() % 3 == 0) {
      mask.assign(static_cast<size_t>((V + 63) / 64), 0);
      for (int i = 0; i < V; ++i)
        if (rng() % 4 == 0) mask[static_cast<size_t>(i >> 6)] |= 1ull << (i & 63);
    }
    core::Sampler s(p, prompt);
    for (int i = 0; i < 30; ++i) out.push_back(static_cast<int32_t>(rng() % V));
    for (int32_t t : out) s.accept(t);
    std::vector<int32_t> a, b;
    std::vector<double> wa, wb;
    s.distribution(lg.data(), V, a, wa, mask.empty() ? nullptr : mask.data());
    reference_distribution(lg, p, prompt, out, mask.empty() ? nullptr : &mask, b, wb);
    bool ok = a == b && wa.size() == wb.size();
    for (size_t i = 0; ok && i < wa.size(); ++i) ok = std::fabs(wa[i] - wb[i]) <= 1e-12 * std::max(1.0, wb[i]);
    ++cases;
    bad += !ok;
  }
  expect(bad == 0, "sampler: candidate path == the full-row reference (" + std::to_string(cases) + " random cases with ties, penalties both ways, "
                   "bias, min_p, top_p, masks; " + std::to_string(bad) + " differ)");
  // (qwen38-27b): top_ids skips blocks of 64 below the threshold: == a sort on sizes around the block, ties, -inf runs
  {
    int bad3 = 0, n3 = 0;
    for (int c = 0; c < 300; ++c) {
      const int V = 1 + static_cast<int>(rng() % 700);
      std::vector<float> lg(static_cast<size_t>(V));
      for (auto &v : lg) v = rng() % 5 == 0 ? -INFINITY : std::round(nd(rng) * 2) / 2;
      if (rng() % 4 == 0)  // ascending values: every block holds a new best
        for (int i = 0; i < V; ++i) lg[static_cast<size_t>(i)] = static_cast<float>(i % 97);
      const size_t n = 1 + rng() % 40;
      std::vector<uint8_t> skip(static_cast<size_t>(V));
      for (auto &s : skip) s = rng() % 6 == 0;
      const bool use_skip = rng() % 2;
      std::vector<int32_t> got, ref;
      core::Sampler::top_ids(lg.data(), V, n, use_skip ? skip.data() : nullptr, got);
      for (int i = 0; i < V; ++i)
        if (!use_skip || !skip[static_cast<size_t>(i)]) ref.push_back(i);
      std::stable_sort(ref.begin(), ref.end(), [&](int32_t a, int32_t b) { return lg[a] > lg[b]; });
      if (ref.size() > n) ref.resize(n);
      bad3 += got != ref;
      ++n3;
    }
    expect(bad3 == 0, "sampler: top_ids == a sorted reference (" + std::to_string(n3) + " cases, sizes 1-700, ties, -inf, skips; " + std::to_string(bad3) + " differ)");
  }
  // (qwen38-27b): verify rows prepared at once (prepare_row with the drafts before each row taken as accepted) then
  // drawn in order == speculate row by row with accept between, on the same seed: every setting path (candidates, full
  // row, greedy with penalties), penalties both ways, repeated drafts
  {
    int bad4 = 0, n4 = 0, deep = 0;
    for (int c = 0; c < 1000; ++c) {
      const int V = 500 + static_cast<int>(rng() % 1500);
      const int sr = 2 + static_cast<int>(rng() % 7);
      std::vector<float> lg(static_cast<size_t>(V) * sr);
      for (auto &v : lg) v = nd(rng);
      std::vector<int32_t> t(static_cast<size_t>(sr));  // t[0] the fed token, t[1..] drafts
      for (int j = 0; j < sr; ++j) {
        t[static_cast<size_t>(j)] = static_cast<int32_t>(rng() % (j > 0 && rng() % 3 == 0 ? 8 : V));  // small ids repeat
        if (j > 0) lg[static_cast<size_t>(j - 1) * V + t[static_cast<size_t>(j)]] += 12.0f;  // row j - 1 favours draft j
      }
      core::SamplingParams p;
      p.has_seed = true;
      p.seed = rng();
      const int mode = static_cast<int>(rng() % 3);
      p.temperature = mode == 2 ? 0.0f : 0.4f + static_cast<float>(rng() % 100) / 100.0f;
      p.top_k = mode == 0 ? static_cast<int32_t>(1 + rng() % 64) : 0;
      if (rng() % 2) p.top_p = 0.6f + static_cast<float>(rng() % 40) / 100.0f;
      if (rng() % 2) p.repetition_penalty = rng() % 2 ? 1.3f : 0.8f;
      if (rng() % 2) p.presence_penalty = rng() % 2 ? 1.5f : -1.0f;
      if (rng() % 2) p.frequency_penalty = rng() % 2 ? 0.7f : -0.4f;
      if (mode == 2 && p.repetition_penalty == 1.0f && p.presence_penalty == 0.0f) p.frequency_penalty = 0.5f;  // not plain greedy
      std::vector<int32_t> prompt;
      for (int i = 0; i < 30; ++i) prompt.push_back(static_cast<int32_t>(rng() % 16));
      core::Sampler a(p, prompt), b(p, prompt);
      for (int i = 0; i < 10; ++i) {
        const auto tk = static_cast<int32_t>(rng() % 16);
        a.accept(tk), b.accept(tk);
      }
      std::vector<int32_t> ta, tb;
      for (int j = 0; j < sr; ++j) {
        const int32_t draft = j + 1 < sr ? t[static_cast<size_t>(j + 1)] : -1;
        const int32_t tok = a.speculate(lg.data() + static_cast<size_t>(j) * V, V, draft);
        a.accept(tok);
        ta.push_back(tok);
        if (tok != draft) break;
      }
      std::vector<core::Sampler::Row> rows(static_cast<size_t>(sr));
      for (int j = sr - 1; j >= 0; --j) b.prepare_row(lg.data() + static_cast<size_t>(j) * V, V, t.data() + 1, j, rows[static_cast<size_t>(j)]);
      for (int j = 0; j < sr; ++j) {
        const int32_t draft = j + 1 < sr ? t[static_cast<size_t>(j + 1)] : -1;
        const int32_t tok = b.speculate_row(rows[static_cast<size_t>(j)], lg.data() + static_cast<size_t>(j) * V, V, draft);
        b.accept(tok);
        tb.push_back(tok);
        if (tok != draft) break;
      }
      bad4 += ta != tb;
      deep += ta.size() >= 3;
      ++n4;
    }
    expect(bad4 == 0 && deep > 200, "sampler: verify rows prepared at once == row by row (" + std::to_string(n4) + " chains, " + std::to_string(deep) +
                                       " of 3+ rows; " + std::to_string(bad4) + " differ)");
  }
  // the full path (top_k off) keeps the same set as the reference
  {
    int bad2 = 0;
    for (int c = 0; c < 50; ++c) {
      const int V = 3000;
      std::vector<float> lg(V);
      for (auto &v : lg) v = nd(rng);
      core::SamplingParams p;
      p.temperature = 0.8f;
      p.top_k = 0;
      p.top_p = 0.9f;
      core::Sampler s(p, {});
      std::vector<int32_t> a, b;
      std::vector<double> wa, wb;
      s.distribution(lg.data(), V, a, wa);
      reference_distribution(lg, p, {}, {}, nullptr, b, wb);
      bad2 += a != b;
    }
    expect(bad2 == 0, "sampler: full path (top_k off, top_p 0.9) == the reference");
  }
  // speed on a real vocabulary: the checkpoint defaults (T 1, top_k 20, top_p 0.95)
  {
    const int V = 248320;
    std::vector<float> lg(V);
    for (auto &v : lg) v = nd(rng);
    core::SamplingParams p;
    p.temperature = 1.0f;
    p.top_k = 20;
    p.top_p = 0.95f;
    p.presence_penalty = 0.5f;
    core::Sampler s(p, {});
    for (int i = 0; i < 200; ++i) s.accept(static_cast<int32_t>(rng() % V));
    const auto t0 = std::chrono::steady_clock::now();
    const int N = 200;
    for (int i = 0; i < N; ++i) s.sample(lg.data(), V, nullptr, 0);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;
    core::TokenLogprob lp;
    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; ++i) core::Sampler::raw_logprobs(lg.data(), V, 5, 5, lp);
    const double us2 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / N;
    std::printf("sampler speed, vocab 248,320: sample %.0f us per row (T 1, top_k 20, top_p 0.95, 200 penalised tokens); raw_logprobs top 5 %.0f us\n", us, us2);
    expect(us < 1000, "sampler: one 248K row samples in under 1 ms (" + std::to_string(static_cast<int>(us)) + " us)");
  }
}

// ---------------------------------------------------------------- a fake model for BatchEngine

// A one-shot rendezvous with the engine's loop thread. The model call that meets an armed hold blocks until the
// test releases it; the loop takes its queued submits and cancels in one swap per iteration, so everything the
// test queues while the loop is held arrives in the same iteration. A test orders "these prompts arrive together"
// or "this cancel lands mid-call" by construction instead of by sleeps.
class LoopHold {
 public:
  void arm() {
    std::lock_guard<std::mutex> lk(mu_);
    armed_ = true;
    held_ = released_ = false;
  }
  // the loop thread, from inside a model call: blocks once while armed
  void pass() {
    std::unique_lock<std::mutex> lk(mu_);
    if (!armed_) return;
    armed_ = false;
    held_ = true;
    cv_.notify_all();
    cv_.wait(lk, [&] { return released_; });
  }
  // the test thread: true once the loop is held; false after the timeout, with the hold disarmed so no later call
  // blocks on a release that never comes
  [[nodiscard]] bool wait_held(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lk(mu_);
    if (!cv_.wait_for(lk, timeout, [&] { return held_; })) armed_ = false;
    return held_;
  }
  void release() {
    std::lock_guard<std::mutex> lk(mu_);
    released_ = true;
    cv_.notify_all();
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool armed_ = false, held_ = false, released_ = false;
};

// Every slot holds the tokens it was fed; the pick of a row is a hash of the slot's whole history,
// so any mix-up of slots, positions or fed tokens changes the output. Logits put 8 on the pick.
// The fake models serve masked candidate selection (StepModel::logits_cands_masked): the engine tests run both ways.
static bool g_mask_sel = false;

class FakeModel final : public core::StepModel {
 public:
  FakeModel(int slots, int64_t cap, int chunk, int vocab) : hist_(static_cast<size_t>(slots)), begun_(static_cast<size_t>(slots)), cap_(cap), chunk_(chunk), vocab_(vocab) {}
  int slots() const override { return static_cast<int>(hist_.size()); }
  int64_t capacity() const override { return cap_; }
  int64_t vocab() const override { return vocab_; }
  int max_rows() const override { return rows_max; }
  int rows_max = 4;  // 8 for a DFlash-like block (depth 7)
  // StepModel:step_rows_at: steps of fewer than rows_small_below sequences carry at most rows_small
  // rows (0 = rows_max for every count); a verify over its budget is an error
  int rows_small = 0, rows_small_below = 0;
  int step_rows_at(int n) const override { return rows_small > 0 && n < rows_small_below ? rows_small : rows_max; }
  int max_rows_small_steps = 0, max_rows_large_steps = 0;  // the most rows of a verify below / from rows_small_below sequences
  // StepModel:seg_rows_max: a sequence's segment carries at most seg_rows rows (0 = rows_max); a longer one is an error
  int seg_rows = 0;
  int seg_rows_max() const override { return seg_rows > 0 ? seg_rows : rows_max; }
  int max_seg_rows = 0;  // the most rows of one verify segment
  int prefill_chunk() const override { return chunk_; }
  void begin(int s) override {
    hist_.at(static_cast<size_t>(s)).clear();
    begun_[static_cast<size_t>(s)] = true;
    tier_.resize(hist_.size(), -1);
    tier_[static_cast<size_t>(s)] = -1;  // the last tier until set_rope_tier
    kv_release(s);
    rows_of(s).clear();
    drows_of(s).clear();
    chk_.resize(hist_.size(), -1);
    chk_[static_cast<size_t>(s)] = -1;
    clean(s);
  }
  // The prefix cache. snap_cap > 0: snapshots = (slot, the slot's history); the slot's "KV" = rows_[s][p], the
  // token position p's KV row was written from, and drows_[s][p], the token after it a drafter wrote its row p from (-1:
  // not yet). A restore checks the slot's rows below the snapshot are the snapshot's tokens (no overwrite since); a fork
  // copies the rows; the first prefill call after either (or a live resume) checks, with a drafter, that the row before it
  // was written from the token the call starts with.
  int snap_cap = 0;
  bool live_ok = true;
  int restores = 0, forks = 0, resumes = 0, saves = 0;
  struct FSnap {
    int slot = -1;
    std::vector<int32_t> hist;
    bool used = false;
    int tier = -1;  // the slot's YaRN tier when saved
  };
  // YaRN tiers. tier_limits non-empty = rope_tiers of them (ascending, the last = capacity);
  // a write at or past a slot's tier limit, a tier set on a used sequence or a snapshot of another tier = an error.
  std::vector<int64_t> tier_limits;
  std::vector<int> tier_;
  int tier_misses = 0, tier_sets = 0;
  int rope_tiers() const override { return tier_limits.empty() ? 1 : static_cast<int>(tier_limits.size()); }
  int64_t rope_tier_limit(int t) const override { return tier_limits.empty() ? cap_ : tier_limits.at(static_cast<size_t>(t)); }
  int &tier_of(int s) {
    tier_.resize(hist_.size(), -1);
    int &t = tier_[static_cast<size_t>(s)];
    if (t < 0) t = rope_tiers() - 1;
    return t;
  }
  void set_rope_tier(int s, int t) override {
    if (tier_limits.empty() || t < 0 || t >= rope_tiers() || !begun_.at(static_cast<size_t>(s)) || !hist_.at(static_cast<size_t>(s)).empty()) ++errors, ++tier_misses;
    tier_of(s) = t;
    ++tier_sets;
  }
  void tier_check(int s, size_t positions) {
    if (!tier_limits.empty() && static_cast<int64_t>(positions) > tier_limits.at(static_cast<size_t>(tier_of(s)))) ++errors, ++tier_misses;
  }
  std::vector<FSnap> fsnaps;
  int align = 1;  // snap_align: a snapshot elsewhere is a model misuse
  int snap_capacity() const override { return snap_cap; }
  // One snapshot's host bytes as a real store reports them (the engine's stats multiply them by the snapshots held)
  static constexpr uint64_t kSnapHostBytes = 3 << 20;
  std::optional<uint64_t> snap_host_bytes() const override { return kSnapHostBytes; }
  int budget_align = 0;
  int prefill_budget_align() const override { return budget_align ? budget_align : core::StepModel::prefill_budget_align(); }
  int snap_align() const override { return align; }
  // StepModel::prefill_min_rows: a later call of fewer rows, or one off its multiples, is an error
  int min_rows = 0;
  int prefill_min_rows() const override { return min_rows; }
  // Snapshots from inside a call (inside = true): snap_arm's position must lie strictly inside the slot's next call, at
  // a multiple of align
  bool inside = false;
  int arm_slot_ = -1, taken_inside = 0;
  int64_t arm_pos_ = -1;
  FSnap capt_;
  bool snap_inside() const override { return inside; }
  void snap_arm(int s, int64_t pos) override { arm_slot_ = s, arm_pos_ = pos; }
  void capture_inside(int s, size_t p0) {  // from prefill(), its rows appended
    capt_ = {};
    if (arm_slot_ != s) return;
    const auto &h = hist_.at(static_cast<size_t>(s));
    if (arm_pos_ % align != 0 || arm_pos_ <= static_cast<int64_t>(p0) || arm_pos_ >= static_cast<int64_t>(h.size())) ++snap_errors, ++errors;
    else capt_ = {s, {h.begin(), h.begin() + static_cast<std::ptrdiff_t>(arm_pos_)}, true, tier_of(s)};
    arm_slot_ = -1;
  }
  int snap_take() override {
    if (!capt_.used) return -2;
    int used = 0, id = -1;
    for (size_t i = 0; i < fsnaps.size(); ++i) {
      used += fsnaps[i].used;
      if (!fsnaps[i].used && id < 0) id = static_cast<int>(i);
    }
    if (used >= snap_cap) return -1;
    if (id < 0) fsnaps.emplace_back(), id = static_cast<int>(fsnaps.size()) - 1;
    fsnaps[static_cast<size_t>(id)] = capt_;
    capt_ = {};
    ++saves, ++taken_inside;
    return id;
  }
  int snap_save(int s) override {
    if (!snap_savable(s)) ++snap_errors, ++errors;
    if (hist_.at(static_cast<size_t>(s)).size() % static_cast<size_t>(align) != 0) ++snap_errors, ++errors;
    int used = 0, id = -1;
    for (size_t i = 0; i < fsnaps.size(); ++i) {
      used += fsnaps[i].used;
      if (!fsnaps[i].used && id < 0) id = static_cast<int>(i);
    }
    if (used >= snap_cap) return -1;
    if (id < 0) fsnaps.emplace_back(), id = static_cast<int>(fsnaps.size()) - 1;
    fsnaps[static_cast<size_t>(id)] = {s, hist_.at(static_cast<size_t>(s)), true, tier_of(s)};
    ++saves;
    return id;
  }
  // prefill_saves_only: a state decode steps wrote cannot be saved (StepModel::snap_savable)
  bool prefill_saves_only = false;
  std::map<int, size_t> prefill_end_;  // the slot's positions behind its last prefill call, restore or import
  bool snap_savable(int s) const override {
    const auto end = prefill_end_.find(s);
    return !prefill_saves_only || (end != prefill_end_.end() && end->second == hist_.at(static_cast<size_t>(s)).size());
  }
  // Disk checkpoints (StepModel::snap_disk_*): the snapshot's tokens, then the drafter's rows behind them.
  bool disk_snaps = false, disk_import_fails = false;
  std::string snap_disk_key() const override { return disk_snaps ? "fake" : ""; }
  size_t snap_disk_bytes(int, int64_t pos) const override { return static_cast<size_t>(pos) * 2 * sizeof(int32_t); }
  bool snap_disk_export(int s, int id, int64_t pos, uint8_t *dst, size_t bytes) override {
    const FSnap &f = fsnaps.at(static_cast<size_t>(id));
    if (!f.used || f.slot != s || static_cast<int64_t>(f.hist.size()) != pos || bytes != snap_disk_bytes(s, pos) || !rows_match(s, f.hist)) ++errors, ++snap_errors;
    std::vector<int32_t> drows = in_host(s) ? host_[static_cast<size_t>(s)].drows : drows_of(s);
    drows.resize(f.hist.size(), -1);
    std::memcpy(dst, f.hist.data(), bytes / 2);
    std::memcpy(dst + bytes / 2, drows.data(), bytes / 2);
    return true;
  }
  bool snap_disk_import(int s, int64_t pos, const uint8_t *src, size_t bytes) override {
    if (disk_import_fails) return false;
    if (bytes != snap_disk_bytes(s, pos) || (pool_pages > 0 && kv_held_tokens(s) < pos)) ++errors, ++snap_errors;
    std::vector<int32_t> &h = hist_.at(static_cast<size_t>(s)), &d = drows_of(s);
    h.resize(static_cast<size_t>(pos));
    d.resize(static_cast<size_t>(pos));
    std::memcpy(h.data(), src, bytes / 2);
    std::memcpy(d.data(), src + bytes / 2, bytes / 2);
    rows_of(s) = h;
    begun_[static_cast<size_t>(s)] = true;
    clean(s);
    chk_.resize(hist_.size(), -1);
    chk_[static_cast<size_t>(s)] = pos;
    prefill_end_[s] = h.size();
    return true;
  }
  void snap_free(int id) override {
    if (id < 0 || id >= static_cast<int>(fsnaps.size()) || !fsnaps[static_cast<size_t>(id)].used) ++errors;
    else fsnaps[static_cast<size_t>(id)].used = false;
  }
  bool rows_match(int s, const std::vector<int32_t> &h) {
    const HostSeq *moved = in_host(s) ? &host_[static_cast<size_t>(s)] : nullptr;
    const auto &r = moved ? moved->rows : rows_of(s);
    if (r.size() < h.size()) return false;
    for (size_t p = 0; p < h.size(); ++p)
      if (r[p] != h[p]) return false;
    held_pages_.resize(hist_.size(), 0);
    const int held = moved ? moved->pages : held_pages_[static_cast<size_t>(s)];
    return pool_pages <= 0 || static_cast<size_t>(held) * kPage >= h.size();
  }
  // Parked sequences in host memory (StepModel::kv_host_tokens): host_pages > 0 = pages of kPage tokens there. A move
  // out takes the slot's rows with it, so a continuation without the move in finds none (an error).
  struct HostSeq {
    std::vector<int32_t> rows, drows;
    int pages = 0;  // 0: not in host memory
  };
  int host_pages = 0, moves_out = 0, moves_in = 0;
  std::vector<HostSeq> host_;
  bool in_host(int s) const { return static_cast<size_t>(s) < host_.size() && host_[static_cast<size_t>(s)].pages > 0; }
  int64_t kv_host_tokens() const override { return static_cast<int64_t>(host_pages) * kPage; }
  int64_t kv_host_free_tokens() const override {
    int held = 0;
    for (const HostSeq &h : host_) held += h.pages;
    return static_cast<int64_t>(host_pages - held) * kPage;
  }
  int64_t kv_host_held_tokens(int s) const override { return in_host(s) ? static_cast<int64_t>(host_[static_cast<size_t>(s)].pages) * kPage : 0; }
  bool kv_move_out(int s, int64_t tokens) override {
    host_.resize(hist_.size());
    const int n = static_cast<int>((tokens + kPage - 1) / kPage);
    if (in_host(s) || kv_held_tokens(s) < tokens || static_cast<int64_t>(rows_of(s).size()) < tokens) ++errors;
    if (static_cast<int64_t>(n) * kPage > kv_host_free_tokens()) return false;
    HostSeq moved{.rows = rows_of(s), .drows = drows_of(s), .pages = n};
    moved.rows.resize(static_cast<size_t>(tokens));
    moved.drows.resize(static_cast<size_t>(tokens), -1);
    kv_release(s);
    rows_of(s).clear();
    drows_of(s).clear();
    host_[static_cast<size_t>(s)] = std::move(moved);
    ++moves_out;
    return true;
  }
  void kv_move_in(int s, int64_t tokens) override {
    if (!in_host(s) || kv_held_tokens(s) < tokens || static_cast<int64_t>(host_[static_cast<size_t>(s)].rows.size()) < tokens) {
      ++errors;
      return;
    }
    const HostSeq moved = std::exchange(host_[static_cast<size_t>(s)], {});
    rows_of(s).assign(moved.rows.begin(), moved.rows.begin() + static_cast<std::ptrdiff_t>(tokens));
    drows_of(s).assign(moved.drows.begin(), moved.drows.begin() + static_cast<std::ptrdiff_t>(tokens));
    ++moves_in;
  }
  void snap_restore(int s, int id) override {
    const FSnap &f = fsnaps.at(static_cast<size_t>(id));
    if (!f.used || f.slot != s || !rows_match(s, f.hist) || (pend_ && pend_slot_ == s)) ++errors, ++snap_errors;
    if (!tier_limits.empty() && tier_of(s) != f.tier) ++errors, ++tier_misses;
    hist_.at(static_cast<size_t>(s)) = f.hist;
    begun_[static_cast<size_t>(s)] = true;
    chk_.resize(hist_.size(), -1);
    chk_[static_cast<size_t>(s)] = static_cast<int64_t>(f.hist.size());
    prefill_end_[s] = f.hist.size();
    clean(s);
    ++restores;
  }
  void snap_fork(int dst, int src, int id) override {
    const FSnap &f = fsnaps.at(static_cast<size_t>(id));
    held_pages_.resize(hist_.size(), 0);
    shared_pages_.resize(hist_.size(), 0);
    if (fork_shares && pool_pages > 0) {  // the pages below the snapshot become the source's (counted once)
      const int n = static_cast<int>(f.hist.size() / kPage);
      int &h = held_pages_[static_cast<size_t>(dst)];
      if (n > h) shared_pages_[static_cast<size_t>(dst)] = n - h, h = n;
      ++shared_forks;
    }
    const bool dst_pages = pool_pages <= 0 || static_cast<size_t>(held_pages_[static_cast<size_t>(dst)]) * kPage >= f.hist.size();
    if (!f.used || f.slot != src || dst == src || !rows_match(src, f.hist) || !dst_pages) ++errors, ++snap_errors;
    if (!tier_limits.empty() && tier_of(dst) != f.tier) ++errors, ++tier_misses;  // the engine set dst's tier at begin
    const auto &src_rows = in_host(src) ? host_[static_cast<size_t>(src)].rows : rows_of(src);
    const auto &src_drows = in_host(src) ? host_[static_cast<size_t>(src)].drows : drows_of(src);
    rows_of(dst).assign(src_rows.begin(), src_rows.begin() + static_cast<std::ptrdiff_t>(std::min(src_rows.size(), f.hist.size())));
    drows_of(dst).assign(src_drows.begin(), src_drows.begin() + static_cast<std::ptrdiff_t>(std::min(src_drows.size(), f.hist.size())));
    hist_.at(static_cast<size_t>(dst)) = f.hist;
    begun_[static_cast<size_t>(dst)] = true;
    clean(dst);
    chk_.resize(hist_.size(), -1);
    chk_[static_cast<size_t>(dst)] = static_cast<int64_t>(f.hist.size());
    prefill_end_[dst] = f.hist.size();
    ++forks;
  }
  bool snap_live(int s) const override { return live_ok && !dirty(s); }
  void resume(int s) override {
    if (!live_ok || dirty(s)) ++errors, ++snap_errors;
    if (in_host(s) || (pool_pages > 0 && rows_of(s).size() < hist_.at(static_cast<size_t>(s)).size())) ++errors, ++snap_errors;  // its KV is elsewhere
    begun_[static_cast<size_t>(s)] = true;
    chk_.resize(hist_.size(), -1);
    chk_[static_cast<size_t>(s)] = static_cast<int64_t>(hist_.at(static_cast<size_t>(s)).size());
    ++resumes;
  }
  void kv_trim(int s, int64_t tokens) override {
    if (pool_pages <= 0) return;
    held_pages_.resize(hist_.size(), 0);
    int &h = held_pages_.at(static_cast<size_t>(s));
    h = std::min(h, static_cast<int>((tokens + kPage - 1) / kPage));
    shared_pages_.resize(hist_.size(), 0);
    shared_pages_[static_cast<size_t>(s)] = std::min(shared_pages_[static_cast<size_t>(s)], h);
  }
  int64_t kv_held_tokens(int s) const override {
    return pool_pages <= 0 || static_cast<size_t>(s) >= held_pages_.size() ? 0 : static_cast<int64_t>(held_pages_[static_cast<size_t>(s)]) * kPage;
  }
  int kv_page_tokens() const override { return kPage; }
  int snap_errors = 0, strict_errors = 0;
  std::vector<std::vector<int32_t>> rows_, drows_;
  std::vector<int64_t> chk_;
  std::vector<int32_t> &rows_of(int s) {
    rows_.resize(hist_.size());
    return rows_[static_cast<size_t>(s)];
  }
  std::vector<int32_t> &drows_of(int s) {
    drows_.resize(hist_.size());
    return drows_[static_cast<size_t>(s)];
  }
  void write_row(int s, size_t p, int32_t tok) {
    auto &r = rows_of(s);
    if (r.size() <= p) r.resize(p + 1, -1);
    r[p] = tok;
  }
  void write_drow(int s, size_t p, int32_t next) {
    auto &r = drows_of(s);
    if (r.size() <= p) r.resize(p + 1, -1);
    r[p] = next;
  }
  // the first call after a resume: with a drafter, its row before the call's position came from the call's first token
  void check_resume(int s, int32_t first) {
    chk_.resize(hist_.size(), -1);
    int64_t &c = chk_[static_cast<size_t>(s)];
    if (c < 0) return;
    if (depth > 0 && c > 0) {
      const auto &d = drows_of(s);
      if (static_cast<size_t>(c - 1) >= d.size() || d[static_cast<size_t>(c - 1)] != first) ++errors, ++strict_errors;
    }
    c = -1;
  }
  // A shared KV pool: pool_pages > 0 = pages of kPage tokens shared by the slots; every write past a slot's
  // reserved pages counts as an error (prefill, step, verify; the drafts write up to `depth` more positions).
  static constexpr int kPage = 8;
  int pool_pages = 0;
  int64_t kv_pool_tokens() const override { return static_cast<int64_t>(pool_pages) * kPage; }
  // StepModel:kv_fork_shares: a fork maps dst's pages below the snapshot onto the source's (shared_pages_: those
  // dst holds without taking them from the pool)
  bool fork_shares = false;
  int shared_forks = 0;
  std::vector<int> shared_pages_;
  bool kv_fork_shares() const override { return fork_shares; }
  int64_t kv_free_tokens() const override {
    int held = 0;
    for (int h : held_pages_) held += h;
    for (int h : shared_pages_) held -= h;
    return static_cast<int64_t>(pool_pages - held) * kPage;
  }
  bool kv_reserve(int s, int64_t tokens) override {
    if (pool_pages <= 0) return true;
    held_pages_.resize(hist_.size(), 0);
    const int want = static_cast<int>((tokens + kPage - 1) / kPage);
    int &h = held_pages_.at(static_cast<size_t>(s));
    if (tokens > cap_) return false;
    if (want <= h) return true;
    if ((want - h) * kPage > kv_free_tokens()) return false;
    h = want;
    max_held = std::max(max_held, pool_pages * kPage - static_cast<int>(kv_free_tokens()));
    return true;
  }
  void kv_release(int s) override {
    if (static_cast<size_t>(s) < host_.size()) host_[static_cast<size_t>(s)] = {};
    if (pool_pages <= 0) return;
    held_pages_.resize(hist_.size(), 0);
    held_pages_.at(static_cast<size_t>(s)) = 0;
    shared_pages_.resize(hist_.size(), 0);
    shared_pages_[static_cast<size_t>(s)] = 0;
  }
  int max_held = 0, kv_misses = 0, short_calls = 0;
  // KV lending (qwen38-like): lend_keep > 0 = a slot holding more than lend_keep tokens keeps lent experts
  // out; a reservation lends experts back when the pool's held tokens would pass lend_limit; idle_work counts calls.
  int64_t lend_keep = 0, lend_limit = 0;
  int idle_calls = 0;
  bool kv_blocks_lend(int s) const override { return lend_keep > 0 && kv_held_tokens(s) > lend_keep; }
  bool kv_reserve_lends(int s, int64_t tokens) const override {
    if (lend_keep <= 0 || pool_pages <= 0) return false;
    const int want = static_cast<int>((tokens + kPage - 1) / kPage), h = static_cast<size_t>(s) < held_pages_.size() ? held_pages_[static_cast<size_t>(s)] : 0;
    return want > h && pool_pages * kPage - kv_free_tokens() + (want - h) * kPage > lend_limit;
  }
  int idle_work(int budget) override {
    (void)budget;
    ++idle_calls;
    return 0;
  }
  // Prefix-cache startup pinning hook (prepin_total == 0 disables it for existing tests).
  int prepin_total = 0;
  std::atomic<int> prepin_done{0};
  std::atomic<int> prepin_gate{1};
  std::atomic<int> prefills_before_pin{0};
  int snap_prepin(int n) override {
    if (prepin_total <= 0) return 0;
    int done = 0;
    while (done < n && prepin_done.load() < prepin_total) {
      while (!prepin_gate.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      prepin_done.fetch_add(1);
      ++done;
    }
    return done;
  }
  bool snap_prepin_done() const override { return prepin_done.load() >= prepin_total; }
  void kv_check(int s, size_t positions) {
    if (in_host(s)) ++errors, ++kv_misses;  // a call or step on a sequence whose KV is in host memory
    if (pool_pages <= 0) return;
    held_pages_.resize(hist_.size(), 0);
    if (positions > static_cast<size_t>(held_pages_.at(static_cast<size_t>(s))) * kPage) ++errors, ++kv_misses;
  }
  std::vector<int> held_pages_;
  // An expired wait between the cards (util::WireTimeoutError), as the real model reports it: the call is over, its slots
  // hold nothing that counts until begin(), the other slots keep theirs. faults: the model calls it hits (from 1; a split
  // call's parts, steps and verifies each count); fault_all: every one.
  std::set<int> faults;
  std::atomic<bool> fault_all{false};
  bool fault_rushed = false;  // the next shared call run to its end mid-call (a member left it) is hit
  int calls = 0;
  std::array<core::WireTimeouts, 1> wire_counts{{{"fake", 0}}};
  std::span<const core::WireTimeouts> wire_timeouts() const override { return wire_counts; }
  void fault(std::vector<int> slots, bool prompt) {
    if (++calls; !fault_all && !faults.contains(calls)) return;
    ++wire_counts[0].n;
    for (const int s : slots) {
      hist_[static_cast<size_t>(s)] = {1, 1, 1};
      begun_[static_cast<size_t>(s)] = false;
      dirty_.resize(hist_.size(), false);
      dirty_[static_cast<size_t>(s)] = true;
    }
    if (prompt) pend_ = false, many_.clear();
    else pending_.clear(), pending_par_.clear();
    throw xenithium::util::WireTimeoutError("fake: a wait expired", std::move(slots), prompt);
  }
  void prefill(int s, const int32_t *t, int n, int32_t next) override {
    if (prepin_total > 0 && prepin_done.load() < prepin_total) prefills_before_pin.fetch_add(1);
    if (!begun_.at(static_cast<size_t>(s)) || n < 1 || n > chunk_ || (pend_ && pend_slot_ != s) || in_pend_) ++errors;
    encode_inside(t, n, next);
    auto &h = hist_[static_cast<size_t>(s)];
    const size_t p0 = h.size();
    if (min_rows > 0 && p0 > 0 && (n < min_rows || p0 % static_cast<size_t>(std::min(align, min_rows)) != 0)) ++errors, ++short_calls;
    check_resume(s, t[0]);
    for (int j = 0; j < n; ++j) {
      write_row(s, h.size() + static_cast<size_t>(j), t[j]);
      write_drow(s, h.size() + static_cast<size_t>(j), j + 1 < n ? t[j + 1] : next);
    }
    h.insert(h.end(), t, t + n);
    prefill_end_[s] = h.size();
    if (inside) capture_inside(s, p0);
    if (static_cast<int64_t>(h.size()) > cap_) ++errors;
    kv_check(s, h.size());
    tier_check(s, h.size());
    pf_pick_ = pick_at(s, h);
    ++prefills;
    if (!many_quiet_ && (pf_us_fixed > 0 || pf_us_row > 0)) std::this_thread::sleep_for(std::chrono::microseconds(pf_us_fixed + pf_us_row * n));
    if (const int once = pf_us_once.exchange(0); once > 0) std::this_thread::sleep_for(std::chrono::microseconds(once));
    pf_log.push_back({s, n, steps});
    if (!many_quiet_) fault({s}, true);
  }
  bool prompt_logprobs() const override { return true; }
  void prefill_rows(int s, const int32_t *t, int n, int32_t next, const RowsFn &on_rows) override {
    // the logits of every row: row j = the pick after the history through t[j]
    auto &h = hist_.at(static_cast<size_t>(s));
    std::vector<float> lg;
    for (int r0 = 0; r0 < n; r0 += 4) {
      const int rows = std::min(4, n - r0);
      lg.assign(static_cast<size_t>(rows) * static_cast<size_t>(vocab_), 0.0f);
      for (int j = 0; j < rows; ++j) {
        h.push_back(t[r0 + j]);
        lg[static_cast<size_t>(j) * static_cast<size_t>(vocab_) + static_cast<size_t>(pick_of(h))] = 8.0f;
      }
      h.resize(h.size() - static_cast<size_t>(rows));
      h.insert(h.end(), t + r0, t + r0 + rows);
      on_rows(r0, rows, lg.data());
    }
    h.resize(h.size() - static_cast<size_t>(n));
    prefill(s, t, n, next);
  }
  // Split prefill calls: split_layers > 0 enables them; the call commits (as prefill) when
  // its last layer ran. A step on the pending slot or another prefill while one is pending is an error.
  int split_layers = 0, split_begins = 0, split_parts = 0, split_aborts = 0, steps_between_parts = 0;
  LoopHold part_hold;  // passed at the start of a part that does not end its call
  int prefill_layers() const override { return split_layers; }
  bool long_parts = false;  // StepModel::prefill_long_parts: a long prompt's calls run in parts too
  bool prefill_long_parts() const override { return long_parts; }
  void prefill_begin(int s, const int32_t *t, int n, int32_t next) override {
    if (pend_ || split_layers <= 0 || in_pend_) ++errors;
    pend_ = true;
    pend_slot_ = s;
    pend_tok_.assign(t, t + n);
    pend_next_ = next;
    pend_done_ = 0;
    pend_steps_ = steps;
    ++split_begins;
  }
  bool prefill_advance(int layers) override {
    if (pend_done_ + layers < split_layers) part_hold.pass();
    if (!pend_ || layers < 1) ++errors;
    ++split_parts;
    if (split_parts > 1) steps_between_parts += steps - pend_steps_;
    if (!many_.empty() && pend_done_ > 0 && layers >= split_layers) {  // run to its end mid-call
      ++merge_rushed;
      if (std::exchange(fault_rushed, false)) faults.insert(calls + 1);
    }
    pend_steps_ = steps;
    pend_done_ += layers;
    if (part_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(part_us));
    std::vector<int> call{pend_slot_};
    for (const auto &mb : many_)
      if (mb.slot != pend_slot_) call.push_back(mb.slot);
    if (pend_done_ < split_layers) {
      fault(call, true);
      return false;
    }
    pend_ = false;
    if (!many_.empty()) {  // every member commits as its own call; one head holds all their rows
      int total = 0;
      many_quiet_ = true;
      many_pick_.clear();
      for (const auto &mb : many_) {
        prefill(mb.slot, mb.tok.data(), static_cast<int>(mb.tok.size()), mb.next);
        many_pick_[mb.slot] = pf_pick_;
        total = (total + merge_pad - 1) / merge_pad * merge_pad + static_cast<int>(mb.tok.size());
      }
      many_quiet_ = false;
      many_.clear();
      if (pf_us_fixed > 0 || pf_us_row > 0) std::this_thread::sleep_for(std::chrono::microseconds(pf_us_fixed + pf_us_row * total));
      fault(call, true);
      return true;
    }
    prefill(pend_slot_, pend_tok_.data(), static_cast<int>(pend_tok_.size()), pend_next_);
    return true;
  }
  void prefill_abort() override {
    if (!pend_) ++errors;
    pend_ = false;
    ++split_aborts;
    dirty_.resize(hist_.size(), false);
    dirty_[static_cast<size_t>(pend_slot_)] = true;  // like the real model, the slot's live state is undefined now
    for (const auto &mb : many_) dirty_[static_cast<size_t>(mb.slot)] = true;
    many_.clear();
  }
  // A call for several slots (merge_max > 1, with split_layers > 0). As the real model: the call
  // has one head - prefill_result(slot) selects a member's row, and the first first_drafts or step after the call
  // reuses the head, so a member read after that counts as an error (merge_stale).
  int merge_max = 1, merge_rows = 1023, merge_pad = 16, merge_min = 33, merge_seg_max = 511;
  int merge_calls = 0, merge_members = 0, merge_stale = 0, merge_rushed = 0, part_us = 0;
  struct Many {
    int slot = 0;
    std::vector<int32_t> tok;
    int32_t next = -1;
  };
  std::vector<Many> many_;
  std::map<int, int32_t> many_pick_;
  bool many_quiet_ = false;
  std::vector<std::vector<int>> merge_log;  // the slots of each merged call
  // the runtime control's model part: every verb the engine hands over is logged and answered with ctl_reply; ctl_model_params are the
  // settings it reports; xchg_on = the model reports a live expert exchange (and its planner's view) from the start
  std::vector<std::pair<std::string, core::CtlArgs>> ctl_log;
  core::CtlResult ctl_reply = [] {
    core::CtlResult r;
    r.ok = true;
    return r;
  }();
  std::vector<core::CtlParam> ctl_model_params;
  bool xchg_on = false;
  core::CtlResult runtime_set(const std::string &verb, const core::CtlArgs &a) override {
    ctl_log.emplace_back(verb, a);
    return ctl_reply;
  }
  std::vector<core::CtlParam> runtime_params() const override { return ctl_model_params; }
  core::ExpertExchangeInfo expert_exchange() const override {
    core::ExpertExchangeInfo i;
    if (xchg_on) {
      i.on = true, i.hot_experts = 10, i.experts = 16;
      auto p = std::make_shared<core::ExpertPlanInfo>();
      p->layers = 2, p->experts = 8, p->hot_now = 10, p->hot_total = 16;
      i.plan = p;
    }
    return i;
  }
  int prefill_merge_max() const override { return merge_max; }
  int prefill_merge_rows() const override { return merge_max > 1 ? merge_rows : 0; }
  int prefill_merge_pad() const override { return merge_pad; }
  bool prefill_mergeable(int s, const int32_t *t, int n) const override {
    return merge_max > 1 && t && s >= 0 && s < static_cast<int>(hist_.size()) && n >= merge_min && n <= merge_seg_max;
  }
  void prefill_begin_many(const std::vector<PrefillSeg> &segs) override {
    if (pend_ || split_layers <= 0 || segs.size() < 2 || static_cast<int>(segs.size()) > merge_max || in_pend_) ++errors;
    int total = 0;
    std::set<int> u;
    merge_log.emplace_back();
    for (const auto &g : segs) {
      if (!prefill_mergeable(g.slot, g.tokens, g.n) || !u.insert(g.slot).second) ++errors;
      total = (total + merge_pad - 1) / merge_pad * merge_pad + g.n;
      many_.push_back(Many{g.slot, std::vector<int32_t>(g.tokens, g.tokens + g.n), g.next});
      merge_log.back().push_back(g.slot);
    }
    if (total > merge_rows) ++errors;
    pend_ = true;
    pend_slot_ = segs.empty() ? -1 : segs[0].slot;
    pend_done_ = 0;
    pend_steps_ = steps;
    ++merge_calls;
    merge_members += static_cast<int>(segs.size());
  }
  void prefill_result(int s) override {
    const auto it = many_pick_.find(s);
    if (it == many_pick_.end()) ++errors, ++merge_stale;
    else pf_pick_ = it->second;
  }
  std::vector<bool> dirty_;
  bool dirty(int s) const { return static_cast<size_t>(s) < dirty_.size() && dirty_[static_cast<size_t>(s)]; }
  void clean(int s) {
    dirty_.resize(hist_.size(), false);
    dirty_[static_cast<size_t>(s)] = false;
  }
  bool pend_ = false;
  int pend_slot_ = -1, pend_done_ = 0, pend_steps_ = 0;
  int32_t pend_next_ = -1;
  std::vector<int32_t> pend_tok_;
  // Prompt input work (StepModel::prefill_inputs_*): with img_units > 0 an id >= the vocabulary names a fake image of
  // img_units units, img_unit_us each. An image is encoded ahead (begin, then advance until done), or else inside the
  // first prefill call that names it (inline_encodes). A prefill call or a second begin while work is pending is an
  // error; steps_between_inputs counts the decode steps between one job's parts.
  int img_units = 0, img_unit_us = 0;
  int inputs_begins = 0, inputs_parts = 0, inputs_aborts = 0, inline_encodes = 0, steps_between_inputs = 0;
  std::set<int32_t> encoded_;
  std::vector<int32_t> in_todo_;
  bool in_pend_ = false;
  int in_left_ = 0, in_job_parts_ = 0, in_steps_ = 0;
  // inputs_hook false: the model has no work ahead (the default virtuals: what an engine without the hook sees), so the
  // first call naming an image encodes it inside itself. gap_track: the longest time between two decode steps from
  // the arming on, the stall a decoding stream sees.
  bool inputs_hook = true, gap_track = false;
  double max_gap_ms = 0;
  std::chrono::steady_clock::time_point last_step_t_{};
  bool prefill_inputs_begin(int s, const int32_t *t, int n) override {
    if (img_units <= 0 || !inputs_hook) return false;
    if (in_pend_ || pend_ || s < 0 || s >= slots()) ++errors;
    in_todo_.clear();
    for (int j = 0; j < n; ++j)
      if (t[j] >= vocab_ && !encoded_.count(t[j]) && std::find(in_todo_.begin(), in_todo_.end(), t[j]) == in_todo_.end()) in_todo_.push_back(t[j]);
    if (in_todo_.empty()) return false;
    in_pend_ = true;
    in_left_ = img_units * static_cast<int>(in_todo_.size());
    in_job_parts_ = 0;
    ++inputs_begins;
    return true;
  }
  bool prefill_inputs_advance(double budget_ms) override {
    if (!in_pend_) {
      ++errors;
      return true;
    }
    if (in_job_parts_++ > 0) steps_between_inputs += steps - in_steps_;
    in_steps_ = steps;
    ++inputs_parts;
    const int fit = img_unit_us > 0 ? static_cast<int>(budget_ms * 1000 / img_unit_us) : in_left_;
    const int units = budget_ms <= 0 ? in_left_ : std::clamp(fit, 1, in_left_);
    if (img_unit_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(img_unit_us * units));
    in_left_ -= units;
    if (in_left_ > 0) return false;
    encoded_.insert(in_todo_.begin(), in_todo_.end());
    in_todo_.clear();
    in_pend_ = false;
    return true;
  }
  void prefill_inputs_abort() override {
    if (!in_pend_) ++errors;
    in_pend_ = false;
    in_todo_.clear();
    ++inputs_aborts;
  }
  // a prefill call naming an image not encoded yet encodes it itself (what a model without the work ahead does)
  void encode_inside(const int32_t *t, int n, int32_t next) {
    if (img_units <= 0) return;
    for (int j = 0; j <= n; ++j) {
      const int32_t id = j < n ? t[j] : next;
      if (id >= vocab_ && encoded_.insert(id).second) {
        ++inline_encodes;
        if (img_unit_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(img_unit_us * img_units));
      }
    }
  }
  int32_t prefill_pick() override { return pf_pick_ & ~kHeld; }
  void prefill_logits(std::vector<float> &row) override {
    ++logits_calls;
    row_of(pf_pick_, row);
  }
  // Logprobs on the model's side, from the same logits rows as the host path: the rows
  // the "head" holds (the last step / verify, or the prefill_each group in its callback).
  bool dev_lp = false;
  int logits_calls = 0, lp_calls = 0, each_calls = 0;
  bool device_logprobs() const override { return dev_lp; }
  void row_logprobs(int rows, const int32_t *t, int top, core::TokenLogprob *out) override {
    ++lp_calls;
    if (rows < 1 || rows > 4 || rows > static_cast<int>(held_.size())) ++errors;
    std::vector<float> row;
    for (int r = 0; r < rows && r < static_cast<int>(held_.size()); ++r) {
      if (t[r] < 0) continue;
      row_of(held_[static_cast<size_t>(r)], row);
      core::Sampler::raw_logprobs(row.data(), vocab_, t[r], top, out[r]);
    }
  }
  void prefill_logprobs(int32_t token, int top, core::TokenLogprob &out) override {
    std::vector<float> row;
    row_of(pf_pick_, row);
    core::Sampler::raw_logprobs(row.data(), vocab_, token, top, out);
  }
  void prefill_each(int s, const int32_t *t, int n, int32_t next, const EachFn &on_rows) override {
    ++each_calls;
    auto &h = hist_.at(static_cast<size_t>(s));
    for (int r0 = 0; r0 < n; r0 += 4) {
      const int rows = std::min(4, n - r0);
      held_.clear();
      for (int j = 0; j < rows; ++j) {
        h.push_back(t[r0 + j]);
        held_.push_back(pick_of(h));
      }
      on_rows(r0, rows);
    }
    h.resize(h.size() - static_cast<size_t>(n));
    prefill(s, t, n, next);
  }
  // every prompt row's logprobs in one call (the many-row head), from the same rows
  bool rows_lp = false;
  int rows_lp_calls = 0;
  bool prefill_row_logprobs(int s, const int32_t *t, int n, int32_t next, const int32_t *tg, int top, core::TokenLogprob *out) override {
    if (!rows_lp) return false;
    ++rows_lp_calls;
    auto &h = hist_.at(static_cast<size_t>(s));
    std::vector<float> row;
    for (int j = 0; j < n; ++j) {
      h.push_back(t[j]);
      if (tg[j] < 0) continue;
      row_of(pick_of(h), row);
      core::Sampler::raw_logprobs(row.data(), vocab_, tg[j], top, out[j]);
    }
    h.resize(h.size() - static_cast<size_t>(n));
    prefill(s, t, n, next);
    return true;
  }
  void step(const std::vector<int> &slots, const int32_t *t) override {
    step_hold.pass();
    std::set<int> u(slots.begin(), slots.end());
    if (slots.empty() || slots.size() > 4 || u.size() != slots.size() || (pend_ && u.count(pend_slot_))) ++errors;
    for (const auto &mb : many_) errors += u.count(mb.slot) > 0;  // a step on a member of the pending call
    many_pick_.clear();  // the head is the step's now
    picks_.clear();
    for (size_t i = 0; i < slots.size(); ++i) {
      auto &h = hist_.at(static_cast<size_t>(slots[i]));
      write_row(slots[i], h.size(), t[i]);
      h.push_back(t[i]);
      if (static_cast<int64_t>(h.size()) > cap_) ++errors;
      kv_check(slots[i], h.size());
      tier_check(slots[i], h.size());
      picks_.push_back(pick_at(slots[i], h));
    }
    held_ = picks_;
    max_batch = std::max(max_batch, static_cast<int>(slots.size()));
    ++steps;
    if (gap_track) {
      const auto now = std::chrono::steady_clock::now();
      max_gap_ms = std::max(max_gap_ms, std::chrono::duration<double, std::milli>(now - last_step_t_).count());
      last_step_t_ = now;
    }
    if (step_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(step_us));
    fault(slots, false);
  }
  void picks(int rows, int32_t *out) override {
    for (int i = 0; i < rows; ++i) out[i] = picks_.at(static_cast<size_t>(i)) & ~kHeld;
  }
  void logits(int rows, std::vector<float> &out) override {
    ++logits_calls;
    out.assign(static_cast<size_t>(rows) * static_cast<size_t>(vocab_), 0.0f);
    if (rich) {
      std::vector<float> row;
      for (int i = 0; i < rows; ++i) {
        row_of(picks_[static_cast<size_t>(i)], row);
        std::copy(row.begin(), row.end(), out.begin() + static_cast<std::ptrdiff_t>(i) * vocab_);
      }
      return;
    }
    for (int i = 0; i < rows; ++i) out[static_cast<size_t>(i) * static_cast<size_t>(vocab_) + static_cast<size_t>(picks_[static_cast<size_t>(i)] & ~kHeld)] = 8.0f;
  }
  // candidate rows. cand_T > 0 serves StepModel:logits_cands like the cards do: the vocabulary as
  // two "cards" (halves), each row's top T 16-column tiles per half by the tile maximum (ties: the lower tile), ascending,
  // all 16 values of each (an independent host version of kernels:head_cand_tiles on rows whose values are bf16-exact).
  // rich: values in steps of 0.25 by a hash of (pick, id) - many ties, every value bf16-exact - the pick at 3.0;
  // rows of picks divisible by 13 all -inf (the kept set is empty: the sampler's fallback)
  bool rich = false;
  int cand_T = 0, cand_calls = 0;
  int cand_tiles() const override { return cand_T; }
  int cand_cards() const override { return cand_T > 0 ? 2 : 0; }  // the two halves
  // mask_sel: serves logits_cands_masked like the cards: tiles by their best allowed value, none allowed = last
  bool mask_sel = g_mask_sel;
  int masked_calls = 0;
  bool cand_masks() const override { return mask_sel && cand_T > 0; }
  int logits_cands_masked(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals, const uint64_t *const *masks) override {
    ++masked_calls;
    return cands_impl(rows, T, ids, vals, masks);
  }
  int logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals) override { return cands_impl(rows, T, ids, vals, nullptr); }
  int cands_impl(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals, const uint64_t *const *masks) {
    ++cand_calls;
    if (T < 1 || T > cand_T || vocab_ % 32) ++errors;
    const int half = vocab_ / 2, nt = half / 16, n = 2 * T * 16;
    ids.assign(static_cast<size_t>(rows) * n, 0);
    vals.assign(ids.size(), 0.0f);
    std::vector<float> row;
    for (int r = 0; r < rows; ++r) {
      row_of(picks_.at(static_cast<size_t>(r)), row);
      size_t o = static_cast<size_t>(r) * n;
      for (int c = 0; c < 2; ++c) {
        std::vector<std::pair<float, int>> tm;
        std::vector<uint8_t> none;  // a tile without an allowed token (masked rows): after every other
        const uint64_t *mk = masks ? masks[r] : nullptr;
        for (int t = 0; t < nt; ++t) {
          float m = -std::numeric_limits<float>::infinity();
          bool any = !mk;
          for (int j = 0; j < 16; ++j) {
            const int id = c * half + t * 16 + j;
            if (mk && !((mk[id >> 6] >> (id & 63)) & 1)) continue;
            any = true;
            m = std::max(m, row[static_cast<size_t>(id)]);
          }
          tm.push_back({m, t});
          none.push_back(!any);
        }
        std::stable_sort(tm.begin(), tm.end(), [&](const auto &a, const auto &b) {
          const bool na = none[static_cast<size_t>(a.second)], nb = none[static_cast<size_t>(b.second)];
          if (na != nb) return nb;
          return a.first > b.first;
        });
        std::vector<int> sel;
        for (int i = 0; i < T; ++i) sel.push_back(tm[static_cast<size_t>(i)].second);
        std::sort(sel.begin(), sel.end());
        for (int t : sel)
          for (int j = 0; j < 16; ++j, ++o) {
            ids[o] = c * half + t * 16 + j;
            vals[o] = row[static_cast<size_t>(ids[o])];
          }
      }
    }
    return n;
  }
  // A drafter (several sequences): up to `depth` drafts per sequence (4 rows in
  // all, like the qwen38 adapter), the model's own picks except where a hash of the position says
  // wrong (so steps accept 0..depth drafts).
  int depth = 0;
  int draft_depth(int n) const override {
    if (plain_from > 0 && n >= plain_from) return 0;  // plain from n sequences (the 27B's depth table)
    return depth <= 0 ? 0 : n <= 1 ? depth : std::min(depth, step_rows_at(n) / n - 1);
  }
  int plain_from = 0, lay_depth = -1, max_het_b = 0;  // StepModel:layout_depth (-1 = the default)
  int layout_depth(int n) const override { return lay_depth >= 0 ? lay_depth : core::StepModel::layout_depth(n); }
  std::vector<int32_t> first_drafts(int s, int32_t first, int d, int n) override {
    (void)n;
    if (on_first_drafts) on_first_drafts();
    many_pick_.clear();  // the drafter reuses the head
    const auto &h = hist_.at(static_cast<size_t>(s));
    if (!h.empty()) write_drow(s, h.size() - 1, first);
    return drafts_of(s, h, first, d);
  }
  // tree = the drafts are a tree (draft_parents): along the chain drafts_for gives, each node first
  // gets a leaf sibling (the right token where the chain's draft is wrong, else a wrong one), then the chain node
  bool tree = false;
  // cands = draft_cands: the target's 16 best tokens at each draft position (the DFlash drafter's top-16)
  bool cands = false;
  bool foreign_cands = false;  // every other candidate, the best one first, is an id outside the vocabulary
  std::vector<std::vector<int32_t>> cands_;
  int want_on = 0, want_off = 0;  // want_draft_cands calls
  void want_draft_cands(int, bool on) override { ++(on ? want_on : want_off); }
  core::DraftCands draft_cands(int s) const override {
    if (!cands || static_cast<size_t>(s) >= cands_.size()) return {};
    return {cands_[static_cast<size_t>(s)], 16};
  }
  int tree_verifies = 0, tree_side_accepts = 0, multi_tree_verifies = 0;  // tree verifies of several segments
  // StepModel:wide_depth / wide_from (a lone sequence's wider block after a good verify)
  int wide_d = 0, wide_f = 0, wide_verifies = 0;
  int wide_depth() const override { return wide_d; }
  int wide_from() const override { return wide_f; }
  std::vector<std::vector<int>> tree_par_;
  std::vector<int> draft_parents(int s) const override {
    return static_cast<size_t>(s) < tree_par_.size() ? tree_par_[static_cast<size_t>(s)] : std::vector<int>{};
  }
  // StepModel:verifies_trees: no_tree_every > 0 = every that-many-th step that holds a tree cannot
  // verify trees; the engine then sends the trees' first paths as chains (tree_refusals asks answered no,
  // trees_as_chains segments whose drafts were a tree and came as a chain, a tree after a refusal = an error)
  int no_tree_every = 0;
  mutable int tree_asks = 0, tree_refusals = 0;
  mutable bool refused_ = false;
  int trees_as_chains = 0;
  bool verifies_trees(std::span<const int> slots, std::span<const int> rows) const override {
    if (slots.size() != rows.size() || slots.empty()) return true;
    refused_ = no_tree_every > 0 && ++tree_asks % no_tree_every == 0;
    tree_refusals += refused_;
    return !refused_;
  }
  // unequal segments (the qwen38 layouts: the first segments sr rows each, then one-row segments)
  bool uneq = false;
  int het_verifies = 0;
  bool unequal_segments() const override { return uneq; }
  // two classes (the first segments sr rows each, then b2 < sr rows each); deep: some requests
  // draft `deep` more than the one depth where the step's rows are free
  bool classes = false;
  int deep = 0, het2_verifies = 0;
  bool unequal_classes() const override { return classes; }
  // rows by the drafts' confidence (BatchConfig::conf_rows): where every request drafts conf_d, the layouts n x
  // (conf_d + 1) and k x (conf_d + 1) + rest x 2 for every k; only an even k has a "recorded graph" (conf_replays),
  // so a verify of an odd k counts an error (a recording while serving); draft_probs per slot (drafts_of)
  int conf_d = 0, conf_verifies = 0;
  std::vector<std::vector<float>> probs_;
  std::vector<RowClasses> conf_layouts(int n) const override {
    if (conf_d <= 0 || n < 3 || draft_depth(n) != conf_d) return {};
    std::vector<RowClasses> set{{.b = conf_d + 1, .k = n, .b2 = conf_d + 1}};
    for (int k = 1; k < n; ++k) set.push_back({.b = conf_d + 1, .k = k, .b2 = 2});
    return set;
  }
  static int wide_count(std::span<const int> rows) {
    int k = 0;
    while (k < static_cast<int>(rows.size()) && rows[static_cast<size_t>(k)] == rows[0]) ++k;
    return k;
  }
  bool conf_replays(std::span<const int> slots, std::span<const int> rows) const override {
    const int k = wide_count(rows);
    return k == static_cast<int>(slots.size()) || k % 2 == 0;
  }
  double conf_update_ms(int n, int rows) const override { return conf_d > 0 ? 1.0 + 0.1 * rows + 0 * n : 0; }
  std::vector<float> draft_probs(int s) const override {
    return conf_d > 0 && static_cast<size_t>(s) < probs_.size() ? probs_[static_cast<size_t>(s)] : std::vector<float>{};
  }
  int deep_depth(int n) const override { return deep > 0 && draft_depth(n) > 0 ? draft_depth(n) + deep : 0; }
  double draft_pass_ms(int n, int d) const override { return deep > 0 && d > 0 ? 0.02 + 0.01 * d + 0 * n : 0; }
  double spec_cost_rows(int n, int rows, bool drafting) const override {
    return uneq && verify_us > 0 ? verify_us + static_cast<double>(verify_us_row) * rows + (drafting ? 0 : -1) + 0 * n : 0;
  }
  void verify(const std::vector<SpecSeg> &segs) override {
    step_hold.pass();
    many_pick_.clear();  // the head is the step's now
    const int sr = segs.empty() ? 0 : segs[0].rows;
    int rows = 0, one = 0;
    for (const auto &g : segs) rows += g.rows, one += g.rows == 1;
    if (segs.empty() || sr < 1 || rows > step_rows_at(static_cast<int>(segs.size()))) ++errors;
    int &most = static_cast<int>(segs.size()) < rows_small_below ? max_rows_small_steps : max_rows_large_steps;
    most = std::max(most, rows);
    het_verifies += rows != sr * static_cast<int>(segs.size());
    if (rows != sr * static_cast<int>(segs.size())) max_het_b = std::max(max_het_b, sr);
    picks_.clear();
    pending_.clear();
    pending_par_.clear();
    int b2 = 0;  // the rows of the segments after the sr-row ones (0: none yet)
    bool any_tree = false;
    for (const auto &g : segs) {
      for (int r = 0; r < g.rows; ++r) oov_rows += g.tokens[r] < 0 || g.tokens[r] >= vocab_;
      if (g.rows > seg_rows_max()) ++errors;
      if (holds(g.slot))
        for (int r = 1; r < g.rows; ++r) denied_drafts += g.tokens[r] >= 0 && g.tokens[r] < vocab_ && is_denied(g.tokens[r]);
      max_seg_rows = std::max(max_seg_rows, g.rows);
      if (uneq && g.rows < sr && (g.rows == 1 || classes || conf_d > 0) && (b2 == 0 || g.rows == b2)) b2 = g.rows;
      else if (g.rows != sr || b2 > 0) ++errors;
      if (g.parent) {  // row r's pick follows its ancestors' tokens only (any segment of a step)
        any_tree = true;
        if (refused_) ++errors;  // a tree in a step the model said it cannot verify trees in
        const auto &h = hist_.at(static_cast<size_t>(g.slot));
        kv_check(g.slot, h.size() + static_cast<size_t>(g.rows));
        std::vector<int> par(g.parent, g.parent + g.rows);
        if (par[0] != -1) ++errors;
        for (int r = 0; r < g.rows; ++r) {
          if (r > 0 && (par[static_cast<size_t>(r)] < 0 || par[static_cast<size_t>(r)] >= r)) ++errors;
          std::vector<int> anc;
          for (int x = r; x >= 0 && anc.size() <= static_cast<size_t>(g.rows); x = x == 0 ? -1 : par[static_cast<size_t>(x)]) anc.insert(anc.begin(), x);
          auto hh = h;
          for (int x : anc) hh.push_back(g.tokens[x]);
          picks_.push_back(pick_at(g.slot, hh));
        }
        pending_.push_back({g.slot, std::vector<int32_t>(g.tokens, g.tokens + g.rows)});
        pending_par_.push_back(par);
        continue;
      }
      auto h = hist_.at(static_cast<size_t>(g.slot));
      trees_as_chains += refused_ && g.rows > 1 && static_cast<size_t>(g.slot) < tree_par_.size() && !tree_par_[static_cast<size_t>(g.slot)].empty();
      kv_check(g.slot, h.size() + static_cast<size_t>(g.rows));
      tier_check(g.slot, h.size() + static_cast<size_t>(g.rows));
      for (int k = 0; k < g.rows; ++k) {
        write_row(g.slot, h.size(), g.tokens[k]);
        h.push_back(g.tokens[k]);
        picks_.push_back(pick_at(g.slot, h));
      }
      pending_.push_back({g.slot, std::vector<int32_t>(g.tokens, g.tokens + g.rows)});
      pending_par_.push_back({});
    }
    het2_verifies += b2 > 1;
    if (conf_d > 0 && b2 > 1) {  // a two-class verify of the confidence mode: only a "recorded" layout (conf_replays)
      std::vector<int> rr;
      for (const auto &g : segs) rr.push_back(g.rows);
      ++conf_verifies;
      if (wide_count(rr) % 2 != 0) ++errors;
    }
    refused_ = false;
    if (any_tree) ++tree_verifies, multi_tree_verifies += segs.size() > 1;
    max_batch = std::max(max_batch, static_cast<int>(segs.size()));
    held_ = picks_;
    max_spec_rows = std::max(max_spec_rows, rows);
    (void)one;
    two_by_two += segs.size() == 2 && sr == 2;
    full_verifies += rows == rows_max;
    wide_verifies += wide_d > 0 && segs.size() == 1 && rows > 8;
    ++verifies;
    one_row_verifies += sr == 1;
    if (verify_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(verify_us + verify_us_row * rows));
    ++steps;
    std::vector<int> call;
    for (const auto &g : segs) call.push_back(g.slot);
    fault(call, false);
  }
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override {
    if (on_accept) on_accept();
    std::vector<std::vector<int32_t>> out;
    if (a.size() != pending_.size()) ++errors;
    for (size_t k = 0; k < a.size() && k < pending_.size(); ++k) {
      const auto &[slot, toks] = pending_[k];
      const int n = a[k].n;
      if (n < 1 || n > static_cast<int>(toks.size())) ++errors;
      auto &h = hist_.at(static_cast<size_t>(slot));
      for (int r = 0; r < static_cast<int>(toks.size()); ++r) write_drow(slot, h.size() + static_cast<size_t>(r), a[k].next[std::min(r, n - 1)]);
      if (a[k].path) {  // the walked rows of a tree
        const auto &par = pending_par_.at(k);
        if (par.empty() || a[k].path[0] != 0) ++errors;
        for (int i = 0; i < n && !par.empty(); ++i) {
          const int r = a[k].path[i];
          if (r < 0 || r >= static_cast<int>(toks.size()) || (i > 0 && par[static_cast<size_t>(r)] != a[k].path[i - 1])) {
            ++errors;
            break;
          }
          tree_side_accepts += i > 0 && r != i;
          write_row(slot, h.size(), toks[static_cast<size_t>(r)]);
          h.push_back(toks[static_cast<size_t>(r)]);
        }
      } else {
        if (!pending_par_.empty() && !pending_par_.at(k).empty()) ++errors;  // a tree accepted as a chain
        h.insert(h.end(), toks.begin(), toks.begin() + n);
      }
      if (static_cast<int64_t>(h.size()) > cap_) ++errors;
      if (a[k].depth > 0) kv_check(slot, std::min<size_t>(static_cast<size_t>(cap_), h.size() + static_cast<size_t>(a[k].depth)));
      out.push_back(a[k].depth > 0 ? drafts_of(slot, h, a[k].next[n - 1], a[k].depth) : std::vector<int32_t>{});
      if (a[k].depth <= 0 && static_cast<size_t>(slot) < tree_par_.size()) tree_par_[static_cast<size_t>(slot)].clear();
    }
    pending_.clear();
    pending_par_.clear();
    ++accepts;
    return out;
  }
  int max_spec_rows = 0, two_by_two = 0, full_verifies = 0;
  // drafts never right; a verify sleeps verify_us + verify_us_row per row; spec_cost the same shape
  bool all_wrong = false;
  bool clean_drafts = false;  // the drafter proposes no denied id
  bool foreign_drafts = false;  // every other draft is an id outside the vocabulary (a broken drafter)
  int oov_rows = 0;  // verify rows outside the vocabulary (an image id drafted: the real embedding reads past its table)
  int copy_period = 0;  // > 0: the pick repeats the token copy_period back (output that copies its prompt: lookup drafting)
  int verify_us = 0, verify_us_row = 0, one_row_verifies = 0, verifies = 0;
  double spec_cost(int n, int rows) const override { return verify_us > 0 ? verify_us + static_cast<double>(verify_us_row) * n * rows : 0; }
  int accepts = 0;
  // The expert exchange as the engine sees it: why it has none (empty: it has), and the last pause asked for.
  std::string exchange_missing = "off in the test";
  std::atomic<int> exchange_paused{-1};
  std::string expert_exchange_missing() const override { return exchange_missing; }
  void pause_expert_exchange(bool paused) override { exchange_paused = paused; }
  // called at the start of accept (the drafter pass after a verify) / first_drafts (after a prompt's call)
  std::function<void()> on_accept, on_first_drafts;
  int errors = 0, steps = 0, prefills = 0, max_batch = 0;
  int pf_us_fixed = 0, pf_us_row = 0, step_us = 0;  // simulated time per prefill call / row / step
  LoopHold step_hold;  // passed at the start of a decode step or verify
  std::atomic<int> pf_us_once{0};  // added to the next prefill call only (a first use)
  struct PfCall {
    int slot, n, steps_before;
  };
  std::vector<PfCall> pf_log;
  int32_t pick_after(const std::vector<int32_t> &h) const { return pick_of(h); }
  int32_t eos_every = 0;  // > 0: a history whose length is a multiple of this picks token 0 (the EOS in the tests)

 private:
  int32_t pick_of(const std::vector<int32_t> &h) const {
    if (eos_every > 0 && h.size() % static_cast<size_t>(eos_every) == 0) return 0;
    if (copy_period > 0 && h.size() >= static_cast<size_t>(copy_period)) return h[h.size() - static_cast<size_t>(copy_period)];
    uint64_t x = 1469598103934665603ull;
    for (int32_t v : h) x = (x ^ static_cast<uint64_t>(v)) * 1099511628211ull;
    return static_cast<int32_t>(1 + x % static_cast<uint64_t>(vocab_ - 1));
  }
  // StepModel::deny_tokens: a held slot's row keeps -inf at the denied ids and its pick is the next id allowed. Its picks
  // carry kHeld until they leave the model. The drafts stay pick_of's: a drafter does not know the set.
  static constexpr int32_t kHeld = 1 << 30;
  std::vector<uint64_t> denied;
  std::vector<bool> slot_held;
  bool holds(int s) const { return static_cast<size_t>(s) < slot_held.size() && slot_held[static_cast<size_t>(s)]; }
 public:
  int denied_drafts = 0;  // denied ids proposed to a held slot's step
  bool deny_tokens(std::span<const uint64_t> bits) override { return denied.assign(bits.begin(), bits.end()), true; }
  void deny_slot(int s, bool on) override { slot_held.resize(hist_.size()), slot_held[static_cast<size_t>(s)] = on; }
  bool is_denied(int32_t t) const { return (denied[static_cast<size_t>(t) >> 6] >> (t & 63)) & 1; }

 private:
  int32_t pick_at(int s, const std::vector<int32_t> &h) const {
    int32_t t = pick_of(h);
    if (denied.empty() || !holds(s)) return t;
    while (is_denied(t)) t = (t + 1) % vocab_;
    return t | kHeld;
  }
  std::vector<int32_t> held_;  // the picks of the rows the "head" holds (row_logprobs)
  void row_of(int32_t p, std::vector<float> &row) const {
    if (p & kHeld) {
      row_of(p & ~kHeld, row);
      for (int32_t t = 0; t < vocab_; ++t)
        if (is_denied(t)) row[static_cast<size_t>(t)] = -std::numeric_limits<float>::infinity();
      return;
    }
    row.assign(static_cast<size_t>(vocab_), 0.0f);
    if (rich) {
      for (int i = 0; i < vocab_; ++i) {
        uint64_t x = (static_cast<uint64_t>(p) * 0x9E3779B97F4A7C15ull) ^ (static_cast<uint64_t>(i) * 0xC2B2AE3D27D4EB4Full);
        x ^= x >> 29;
        row[static_cast<size_t>(i)] = p % 13 == 0 ? -std::numeric_limits<float>::infinity() : static_cast<float>(static_cast<int>(x % 21) - 14) * 0.25f;
      }
      if (p % 13 != 0) row[static_cast<size_t>(p)] = 3.0f;
      return;
    }
    row[static_cast<size_t>(p)] = 8.0f;
  }
  std::vector<std::vector<int32_t>> hist_;
  std::vector<bool> begun_;
  int64_t cap_;
  int chunk_, vocab_;
  int32_t pf_pick_ = 0;
  std::vector<int32_t> picks_;
  std::vector<std::pair<int, std::vector<int32_t>>> pending_;  // the last verify's segments (slot, tokens)
  std::vector<std::vector<int>> pending_par_;  // their tree parents (empty: a chain)
  std::vector<int32_t> drafts_of(int s, const std::vector<int32_t> &h, int32_t next, int n) {
    auto d = drafts_for(h, next, n);
    if (cands) {  // draft_cands: along the drafter's first path, the target's 16 best tokens per position (value, then id)
      if (cands_.size() <= static_cast<size_t>(s)) cands_.resize(static_cast<size_t>(s) + 1);
      auto &cv = cands_[static_cast<size_t>(s)];
      cv.clear();
      auto hh = h;
      hh.push_back(next);
      std::vector<float> row;
      std::vector<int32_t> ids(static_cast<size_t>(vocab_));
      for (const int32_t x : d) {
        row_of(pick_of(hh), row);
        for (int i = 0; i < vocab_; ++i) ids[static_cast<size_t>(i)] = i;
        std::partial_sort(ids.begin(), ids.begin() + 16, ids.end(), [&](int32_t a, int32_t b) {
          const float va = row[static_cast<size_t>(a)], vb = row[static_cast<size_t>(b)];
          return va != vb ? va > vb : a < b;
        });
        cv.insert(cv.end(), ids.begin(), ids.begin() + 16);
        for (size_t q = cv.size() - 16; foreign_cands && q < cv.size(); q += 2) cv[q] = vocab_ + static_cast<int32_t>(q);
        hh.push_back(x);
      }
    }
    if (conf_d > 0) {  // the drafter's probabilities (draft_probs): high for a right draft, low for a wrong one
      if (probs_.size() <= static_cast<size_t>(s)) probs_.resize(static_cast<size_t>(s) + 1);
      auto &pr = probs_[static_cast<size_t>(s)];
      pr.clear();
      auto hh = h;
      hh.push_back(next);
      for (const int32_t x : d) pr.push_back(x == pick_of(hh) ? 0.9f : 0.15f), hh.push_back(x);
    }
    if (tree_par_.size() <= static_cast<size_t>(s)) tree_par_.resize(static_cast<size_t>(s) + 1);
    auto &par = tree_par_[static_cast<size_t>(s)];
    par.clear();
    if (!tree || d.empty()) return d;
    std::vector<int32_t> t;
    par.push_back(-1);
    auto hh = h;
    hh.push_back(next);
    int cur = 0;
    for (size_t k = 0; k < d.size() && static_cast<int>(t.size()) < n; ++k) {
      const int32_t right = pick_of(hh);
      if (static_cast<int>(t.size()) + 2 <= n) {  // the leaf sibling
        int32_t alt = d[k] != right ? right : 1 + (right % (vocab_ - 1));
        if (alt == d[k]) alt = 1 + (alt % (vocab_ - 1));
        t.push_back(alt);
        par.push_back(cur);
      }
      t.push_back(d[k]);
      par.push_back(cur);
      cur = static_cast<int>(t.size());
      hh.push_back(d[k]);
    }
    return t;
  }
  std::vector<int32_t> drafts_for(std::vector<int32_t> h, int32_t next, int n) const {
    std::vector<int32_t> d;
    h.push_back(next);
    for (int k = 0; k < n; ++k) {
      int32_t x = pick_of(h);
      if (all_wrong || (h.size() * 7 + static_cast<size_t>(k)) % 5 == 0) x = 1 + (x % (vocab_ - 1));  // a wrong draft
      while (clean_drafts && !denied.empty() && is_denied(x)) x = 1 + (x % (vocab_ - 1));
      if (foreign_drafts && k % 2 == 1) x = vocab_ + k;
      d.push_back(x);
      h.push_back(x);
    }
    return d;
  }
};

struct Collect final : core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::map<uint64_t, std::vector<int32_t>> toks;
  std::map<uint64_t, core::Finish> fin;
  std::map<uint64_t, bool> stop_tok;
  std::map<uint64_t, int> lps;
  std::map<uint64_t, std::vector<core::TokenLogprob>> lp;
  std::map<uint64_t, std::vector<int32_t>> cached;  // each event's cached_tokens report (>= 0)
  void on_events(const core::Event *e, size_t n) override {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      if (e[i].cached_tokens >= 0) cached[e[i].id].push_back(e[i].cached_tokens);
      auto &t = toks[e[i].id];
      t.insert(t.end(), e[i].tokens, e[i].tokens + e[i].n);
      lps[e[i].id] += static_cast<int>(e[i].logprobs.size());
      lp[e[i].id].insert(lp[e[i].id].end(), e[i].logprobs.begin(), e[i].logprobs.end());
      if (e[i].finish != core::Finish::none) {
        fin[e[i].id] = e[i].finish;
        stop_tok[e[i].id] = e[i].stop_token;
      }
    }
    cv.notify_all();
  }
  bool wait(size_t n, double s = 20) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::duration<double>(s), [&] { return fin.size() >= n; });
  }
};

std::vector<int32_t> prompt_of(int i, int len) {
  std::vector<int32_t> p(static_cast<size_t>(len));
  for (int k = 0; k < len; ++k) p[static_cast<size_t>(k)] = 1 + (i * 131 + k * 7) % 200;
  return p;
}

// Candidate rows instead of full logits rows. The same seeded sampled requests on a
// model that serves logits_cands and on one that does not give the same tokens (the kept sets and draws are the same),
// in plain steps and in speculative steps (drafter depth 3), with top_k 1..32, top_p, min_p; a request that reads more
// (top_k off, logprobs, a penalty) makes its steps fetch full rows; rows with nothing finite fall back to the full row.
void test_cands() {
  const int V = 4096;
  struct Cfg {
    float t, top_p, min_p;
    int top_k, logprobs = -1;
    float presence = 0;
  };
  const std::vector<Cfg> cfgs = {{0.7f, 1.0f, 0.0f, 20}, {1.0f, 0.95f, 0.0f, 32}, {1.3f, 0.9f, 0.05f, 5}, {0.5f, 1.0f, 0.0f, 1},
                                 {1.0f, 0.8f, 0.0f, 0},  {0.8f, 1.0f, 0.0f, 20, 3}, {0.9f, 1.0f, 0.0f, 20, -1, 0.5f},
                                 {1.0f, 1.0f, 0.0f, 33}, {1.0f, 0.95f, 0.0f, 64}};
  for (int depth : {0, 3}) {
    std::vector<std::map<uint64_t, std::vector<int32_t>>> out(2);
    std::vector<int> calls(2), full(2);
    for (int v = 0; v < 2; ++v) {
      FakeModel fm(1, 4096, 16, V);
      fm.rich = true;
      fm.depth = depth;
      fm.cand_T = v ? 64 : 0;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.adaptive_depth = false;
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      for (size_t i = 0; i < cfgs.size(); ++i)
        for (int s = 0; s < 3; ++s) {
          core::SamplingParams p;
          p.temperature = cfgs[i].t;
          p.top_p = cfgs[i].top_p;
          p.min_p = cfgs[i].min_p;
          p.top_k = cfgs[i].top_k;
          p.logprobs = cfgs[i].logprobs;
          p.presence_penalty = cfgs[i].presence;
          p.has_seed = true;
          p.seed = 77 + 1000 * i + s;
          p.max_tokens = 60;
          const uint64_t id = 1 + i * 10 + static_cast<uint64_t>(s);
          e.submit(id, prompt_of(static_cast<int>(i * 3 + s), 9 + s), p);
          c.wait(static_cast<size_t>(i * 3 + s + 1), 30);
        }
      e.stop();
      out[static_cast<size_t>(v)] = c.toks;
      calls[static_cast<size_t>(v)] = fm.cand_calls;
      full[static_cast<size_t>(v)] = fm.logits_calls;
      expect(fm.errors == 0, "cands: no model misuse (depth " + std::to_string(depth) + (v ? ", candidates)" : ", full rows)"));
    }
    expect(out[0].size() == 27 && out[0] == out[1],
           "cands: 27 seeded sampled requests (top_k 1-64, top_p, min_p, nothing-finite rows) == the full-row path, depth " + std::to_string(depth));
    expect(calls[0] == 0 && calls[1] > 0 && full[1] < full[0],
           "cands: the candidate path served the eligible steps (" + std::to_string(calls[1]) + " calls; full-row fetches " + std::to_string(full[0]) + " -> " +
               std::to_string(full[1]) + "), depth " + std::to_string(depth));
  }
}


// A test constraint: the tokens allowed after a state are a hash-chosen share of the vocabulary (density per mille,
// 0 = one token), the state being the tokens accepted so far; optionally it waits for one token first (a </think>).
class HashMask final : public core::TokenConstraint {
 public:
  HashMask(int64_t vocab, int per_mille, int32_t wait, int32_t with = -1) : V_(vocab), pm_(per_mille), wait_(wait), with_(with), m_(static_cast<size_t>((vocab + 63) / 64)) {}
  const uint64_t *allowed() override {
    if (wait_ >= 0) return nullptr;
    std::fill(m_.begin(), m_.end(), 0);
    const uint64_t st = util_mix(h_);
    if (pm_ == 0) {
      const int64_t t = static_cast<int64_t>(st % static_cast<uint64_t>(V_));
      m_[static_cast<size_t>(t >> 6)] |= uint64_t{1} << (t & 63);
    } else {
      for (int64_t t = 0; t < V_; ++t)
        if (util_mix(st ^ static_cast<uint64_t>(t) * 0x9E3779B97F4A7C15ull) % 1000 < static_cast<uint64_t>(pm_)) m_[static_cast<size_t>(t >> 6)] |= uint64_t{1} << (t & 63);
    }
    return m_.data();
  }
  void accept(int32_t t) override {
    if (wait_ >= 0) {
      if (!starts_at(t)) return;
      const bool inside = t != wait_;
      wait_ = -1;
      if (!inside) return;
    }
    h_ = util_mix(h_ ^ static_cast<uint64_t>(t + 1));
  }
  int32_t waiting_for() const override { return wait_; }
  bool starts_at(int32_t t) const override { return wait_ >= 0 && (t == wait_ || t == with_); }
  bool try_accept(int32_t t) override {
    if (t < 0 || t >= V_) {  // a mask has no bit for it: the engine must not ask
      ++foreign_asks;
      return false;
    }
    return core::TokenConstraint::try_accept(t);
  }
  std::unique_ptr<core::TokenConstraint> clone() const override {
    ++clones;
    return std::make_unique<HashMask>(*this);
  }
  inline static std::atomic<int> foreign_asks{0}, clones{0};
  static uint64_t util_mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
  }

 private:
  int64_t V_;
  int pm_;
  int32_t wait_, with_;
  uint64_t h_ = 1;
  std::vector<uint64_t> m_;
};
struct HashMaskSpec final : core::ConstraintSpec {
  int64_t V;
  int pm;
  int32_t wait, with;
  HashMaskSpec(int64_t v, int p, int32_t w, int32_t also = -1) : V(v), pm(p), wait(w), with(also) {}
  std::unique_ptr<core::TokenConstraint> start() const override { return std::make_unique<HashMask>(V, pm, wait, with); }
};

// The candidate rows of a full row as the fake model's halves (FakeModel::logits_cands), for the sampler-level check.
int cands_of(const std::vector<float> &row, int V, int T, std::vector<int32_t> &ids, std::vector<float> &vals, const uint64_t *mk = nullptr) {
  const int half = V / 2, nt = half / 16, n = 2 * T * 16;
  ids.assign(static_cast<size_t>(n), 0);
  vals.assign(ids.size(), 0.0f);
  size_t o = 0;
  for (int c = 0; c < 2; ++c) {
    std::vector<std::pair<float, int>> tm;
    std::vector<uint8_t> none;
    for (int t = 0; t < nt; ++t) {
      float m = -std::numeric_limits<float>::infinity();
      bool any = !mk;
      for (int j = 0; j < 16; ++j) {
        const int id = c * half + t * 16 + j;
        if (mk && !((mk[id >> 6] >> (id & 63)) & 1)) continue;
        any = true;
        m = std::max(m, row[static_cast<size_t>(id)]);
      }
      tm.push_back({m, t});
      none.push_back(!any);
    }
    std::stable_sort(tm.begin(), tm.end(), [&](const auto &a, const auto &b) {
      const bool na = none[static_cast<size_t>(a.second)], nb = none[static_cast<size_t>(b.second)];
      if (na != nb) return nb;
      return a.first > b.first;
    });
    std::vector<int> sel;
    for (int i = 0; i < T; ++i) sel.push_back(tm[static_cast<size_t>(i)].second);
    std::sort(sel.begin(), sel.end());
    for (int t : sel)
      for (int j = 0; j < 16; ++j, ++o) {
        ids[o] = c * half + t * 16 + j;
        vals[o] = row[static_cast<size_t>(ids[o])];
      }
  }
  return n;
}

// Masked candidates (BatchEngine::masked_cands): a draw over the allowed candidates it calls exact == the draw over the
// masked full row, on random rows (ties, -inf runs) x masks (dense, sparse, one token, none) x sampling settings; the
// engine with a constraint on candidate rows == on full rows (greedy and sampled, plain and speculative steps, a
// constraint that waits for a token first), and serves those steps from the candidates.
void test_masked_cands() {
  const int V = 4096;
  for (const int T : {32, 64}) {
    std::mt19937_64 rng(42);
    int exact = 0, total = 0, wrong = 0, exact_sel = 0, undecided = 0;
    std::string first;
    std::vector<float> row(static_cast<size_t>(V));
    std::vector<int32_t> ids, fid;
    std::vector<float> vals, fval;
    std::vector<uint64_t> mask(static_cast<size_t>(V / 64));
    for (int it = 0; it < 6000; ++it) {
      const int kind = it % 6;
      for (int i = 0; i < V; ++i) {
        const uint64_t h = rng();
        row[static_cast<size_t>(i)] = kind == 5 && (h & 7) == 0 ? -std::numeric_limits<float>::infinity() : 0.25f * static_cast<float>(h % 24) - 2.0f;
      }
      if (kind == 4) row[static_cast<size_t>(rng() % V)] = 6.0f;  // a peaked row
      std::fill(mask.begin(), mask.end(), 0);
      const int mk = (it / 6) % 4;  // dense, sparse, one, none
      for (int t = 0; t < V; ++t) {
        const uint64_t h = rng() % 1000;
        if ((mk == 0 && h < 500) || (mk == 1 && h < 8)) mask[static_cast<size_t>(t >> 6)] |= uint64_t{1} << (t & 63);
      }
      if (mk == 2) {
        const int t = static_cast<int>(rng() % V);
        mask[static_cast<size_t>(t >> 6)] |= uint64_t{1} << (t & 63);
      }
      core::SamplingParams p;
      const int sk = (it / 24) % 5;
      p.temperature = sk == 0 ? 0.0f : sk == 1 ? 0.7f : 1.1f;
      p.top_k = sk == 0 ? 0 : sk == 2 ? 1 : sk == 3 ? T : 20;
      p.top_p = sk == 4 ? 0.8f : 1.0f;
      p.min_p = sk == 1 ? 0.05f : 0.0f;
      p.has_seed = true;
      p.seed = static_cast<uint64_t>(it);
      core::Sampler full(p, {1, 2, 3}), cand(p, {1, 2, 3});
      if (!cand.cands_ok_masked(T)) continue;
      const int need = cand.greedy_pick() ? 1 : p.top_k;
      ++total;
      {  // the tiles selected under the mask (the cards' logits_cands_masked)
        core::Sampler full2(p, {1, 2, 3}), cand2(p, {1, 2, 3});
        // as the engine (step_masks): an all-zero mask is no mask, selected without it
        const bool zero = std::all_of(mask.begin(), mask.end(), [](uint64_t w) { return w == 0; });
        const int n2 = cands_of(row, V, T, ids, vals, zero ? nullptr : mask.data());
        if (core::BatchEngine::masked_cands(mask.data(), V, ids.data(), vals.data(), n2, T, 2, need, fid, fval, !zero)) {
          const int32_t a = full2.sample(row.data(), V, nullptr, 0, mask.data());
          const int32_t b = cand2.sample_cands(fid.data(), fval.data(), static_cast<int>(fid.size()));
          if (b >= 0) {
            ++exact_sel;
            if (a != b) {
              ++wrong;
              if (first.empty()) first = "selected: row " + std::to_string(it) + " mask " + std::to_string(mk) + " settings " + std::to_string(sk) + ": full " + std::to_string(a) + " cands " + std::to_string(b);
            }
          }
        } else {
          ++undecided;
        }
      }
      const int n = cands_of(row, V, T, ids, vals);
      if (!core::BatchEngine::masked_cands(mask.data(), V, ids.data(), vals.data(), n, T, 2, need, fid, fval)) continue;
      const int32_t a = full.sample(row.data(), V, nullptr, 0, mask.data());
      const int32_t b = cand.sample_cands(fid.data(), fval.data(), static_cast<int>(fid.size()));
      if (b < 0) continue;  // nothing finite kept: the full row decides (as without a mask)
      ++exact;
      if (a != b) {
        ++wrong;
        if (first.empty()) first = "row " + std::to_string(it) + " mask " + std::to_string(mk) + " settings " + std::to_string(sk) + ": full " + std::to_string(a) + " cands " + std::to_string(b);
      }
    }
    expect(wrong == 0 && exact > total / 5 && exact_sel > exact && undecided == 0,
           "masked cands (T " + std::to_string(T) + "): every draw called exact == the masked full row's (" + std::to_string(exact) + " exact of " + std::to_string(total) +
               " rows; tiles selected under the mask: " + std::to_string(exact_sel) + " exact, " + std::to_string(undecided) + " undecided; " + std::to_string(wrong) + " differ)" + (first.empty() ? "" : ": " + first));
  }
  struct Cfg {
    float t, top_p, min_p;
    int top_k;
  };
  const std::vector<Cfg> cfgs = {{0.0f, 1.0f, 0.0f, 0}, {0.7f, 1.0f, 0.0f, 20}, {1.0f, 0.9f, 0.0f, 32}, {0.6f, 1.0f, 0.05f, 1}, {1.0f, 0.95f, 0.0f, 64}};
  const std::vector<int> densities = {500, 30, 0};
  for (int depth : {0, 3}) {
    // the token the waiting constraints wait for: the 8th of an unconstrained run of the first request
    int32_t wait_tok = -1;
    {
      FakeModel fm(1, 4096, 16, V);
      fm.rich = true;
      fm.depth = depth;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.adaptive_depth = false;
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      core::SamplingParams p;
      p.temperature = 0.0f;
      p.max_tokens = 20;
      e.submit(1, prompt_of(0, 9), p);
      c.wait(1, 30);
      e.stop();
      if (c.toks[1].size() > 8) wait_tok = c.toks[1][7];
    }
    std::vector<std::map<uint64_t, std::vector<int32_t>>> out(2);
    std::vector<int> calls(2), full(2);
    for (int v = 0; v < 2; ++v) {
      FakeModel fm(1, 4096, 16, V);
      fm.rich = true;
      fm.depth = depth;
      fm.cand_T = v ? 64 : 0;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.adaptive_depth = false;
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      size_t sent = 0;
      for (size_t i = 0; i < cfgs.size(); ++i)
        for (size_t d = 0; d < densities.size(); ++d)
          for (int w = 0; w < 3; ++w) {  // 2: waits for a token that never comes, started by the other one
            core::SamplingParams p;
            p.temperature = cfgs[i].t;
            p.top_p = cfgs[i].top_p;
            p.min_p = cfgs[i].min_p;
            p.top_k = cfgs[i].top_k;
            p.has_seed = true;
            p.seed = 300 + 100 * i + 10 * d + w;
            p.max_tokens = 40;
            p.ignore_eos = densities[d] == 0;  // one allowed token: never the EOS by chance
            p.constraint = std::make_shared<HashMaskSpec>(V, densities[d], w == 2 ? V : w ? wait_tok : -1, w == 2 ? wait_tok : -1);
            const uint64_t id = 1 + i * 100 + d * 10 + static_cast<uint64_t>(w);
            e.submit(id, w ? prompt_of(0, 9) : prompt_of(static_cast<int>(i * 7 + d), 9), p);
            c.wait(++sent, 60);
          }
      e.stop();
      out[static_cast<size_t>(v)] = c.toks;
      calls[static_cast<size_t>(v)] = fm.cand_calls;
      full[static_cast<size_t>(v)] = fm.logits_calls;
      expect(fm.errors == 0, "masked cands: no model misuse (depth " + std::to_string(depth) + (v ? ", candidates)" : ", full rows)"));
    }
    // every token after the wait obeys the mask (replayed)
    int bad = 0, bad0 = 0;
    std::string where;
    for (const auto &[id, toks] : out[0]) {
      const size_t d = ((id - 1) / 10) % 10;
      const auto w = (id - 1) % 10;
      HashMask m(V, densities[d], w == 2 ? V : w ? wait_tok : -1, w == 2 ? wait_tok : -1);
      for (size_t q = 0; q < toks.size(); ++q) {
        const uint64_t *a = m.allowed();
        if (a && !((a[toks[q] >> 6] >> (toks[q] & 63)) & 1)) {
          ++bad0;
          if (where.size() < 300) where += " [id " + std::to_string(id) + " pos " + std::to_string(q) + " tok " + std::to_string(toks[q]) + " of " + std::to_string(toks.size()) + "]";
        }
        m.accept(toks[q]);
      }
    }
    std::printf("masked cands depth %d: full-row path disallowed %d:%s\n", depth, bad0, where.c_str());
    for (const auto &[id, toks] : out[1]) {
      const size_t i = (id - 1) / 100, d = ((id - 1) / 10) % 10;
      const auto w = (id - 1) % 10;
      HashMask m(V, densities[d], w == 2 ? V : w ? wait_tok : -1, w == 2 ? wait_tok : -1);
      for (int32_t t : toks) {
        const uint64_t *a = m.allowed();
        if (a && !((a[t >> 6] >> (t & 63)) & 1)) ++bad;
        m.accept(t);
      }
      (void)i;
    }
    const size_t want = cfgs.size() * densities.size() * 3;
    expect(out[0].size() == want && out[0] == out[1] && bad == 0 && bad0 == 0,
           "masked cands: " + std::to_string(want) + " constrained requests (greedy + sampled, dense / sparse / one-token masks, waiting for a token, started early by another) on candidate rows == on full rows, every token allowed, depth " +
               std::to_string(depth) + " (" + std::to_string(bad) + " disallowed)");
    expect(wait_tok >= 0 && calls[0] == 0 && calls[1] > 0 && full[1] < full[0],
           "masked cands: constrained steps served from the candidates (" + std::to_string(calls[1]) + " calls; full-row fetches " + std::to_string(full[0]) + " -> " +
               std::to_string(full[1]) + "), depth " + std::to_string(depth));
  }
}

// Two reports of one token's logprob agree: the same rank and top list, values within 1e-4 (with candidates they come
// from the model's candidate records, without from the full row: two computations of one number).
bool same_logprob(const core::TokenLogprob &a, const core::TokenLogprob &b) {
  const auto near = [](float x, float y) { return x == y || (std::isnan(x) && std::isnan(y)) || std::fabs(x - y) < 1e-4f; };  // nan: a row of -inf
  bool ok = a.rank == b.rank && near(a.logprob, b.logprob) && a.top.size() == b.top.size();
  for (size_t i = 0; ok && i < a.top.size(); ++i) ok = a.top[i].first == b.top[i].first && near(a.top[i].second, b.top[i].second);
  return ok;
}

// The logprobs of a constrained request whose candidates cannot decide a row are those of the full row then read.
void test_cand_fallback_logprobs() {
  const int V = 4096;
  for (const int depth : {3, 0}) {
    std::vector<int32_t> toks[2];
    std::vector<core::TokenLogprob> lp[2];
    int calls = 0, full = 0;
    for (int v = 0; v < 2; ++v) {
      FakeModel fm(1, 4096, 16, V);
      fm.rich = true;
      fm.depth = depth;
      fm.cand_T = v ? 32 : 0;
      fm.dev_lp = true;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.adaptive_depth = false;
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      core::SamplingParams p;
      p.temperature = 0.8f;
      p.top_k = 20;
      p.has_seed = true;
      p.seed = 9;
      p.max_tokens = 300;
      p.ignore_eos = true;
      p.logprobs = 5;
      p.constraint = std::make_shared<HashMaskSpec>(V, 10, -1);
      e.submit(1, prompt_of(3, 9), p);
      c.wait(1, 60);
      e.stop();
      toks[v] = c.toks[1];
      lp[v] = c.lp[1];
      if (v) calls = fm.cand_calls, full = fm.logits_calls;
    }
    size_t wrong = 0;
    const size_t n = std::min(lp[0].size(), lp[1].size());
    for (size_t i = 0; i < n; ++i) wrong += !same_logprob(lp[0][i], lp[1][i]);
    expect(toks[0].size() == 300 && toks[0] == toks[1] && lp[0].size() == 300 && lp[1].size() == 300 && calls > 0 && wrong == 0,
           "masked cands: the logprobs are those of the full rows (" + std::to_string(wrong) + " of " + std::to_string(n) + " differ; " + std::to_string(calls) +
               " candidate fetches, " + std::to_string(full) + " full-row fetches), depth " + std::to_string(depth) + (g_mask_sel ? ", selected under the mask" : ""));
  }
}

// A request whose allowed candidates cannot decide its rows (sampled, top_k 20, a mask with ~10 allowed candidates)
// goes back to full rows after a few misses, probing candidates now and then: output == full rows, few candidate fetches.
void test_cand_fallback() {
  const int V = 4096;
  for (const int depth : {3, 0}) {  // speculative steps, and plain decode steps
  std::map<uint64_t, std::vector<int32_t>> out[2];
  int calls[2] = {}, full[2] = {};
  for (int v = 0; v < 2; ++v) {
    FakeModel fm(1, 4096, 16, V);
    fm.rich = true;
    fm.depth = depth;
    fm.cand_T = v ? 32 : 0;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.adaptive_depth = false;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0.8f;
    p.top_k = 20;
    p.has_seed = true;
    p.seed = 9;
    p.max_tokens = 300;
    p.ignore_eos = true;
    p.constraint = std::make_shared<HashMaskSpec>(V, 10, -1);
    e.submit(1, prompt_of(3, 9), p);
    c.wait(1, 60);
    e.stop();
    out[v] = c.toks;
    calls[v] = fm.cand_calls, full[v] = fm.logits_calls;
  }
  if (!g_mask_sel)
    expect(out[0].size() == 1 && out[0] == out[1] && calls[1] > 0 && calls[1] * 5 < full[1],
           "masked cands: a request its candidates cannot decide reads full rows (== full rows; " + std::to_string(calls[1]) + " candidate fetches, " +
               std::to_string(full[1]) + " full-row fetches, " + std::to_string(full[0]) + " without candidates), depth " + std::to_string(depth));
  else  // selected under its mask its candidates decide its rows: candidate rows throughout
    expect(out[0].size() == 1 && out[0] == out[1] && full[1] * 5 < calls[1],
           "masked selection: the same request on candidates selected under its mask (== full rows; " + std::to_string(calls[1]) + " candidate fetches, " +
               std::to_string(full[1]) + " full-row fetches), depth " + std::to_string(depth));
  }
}

// A constraint that forces runs of tokens: of every 6 positions, 2-4 allow one token each (a hash of the history),
// the rest are free. forced() lists the forced run ahead (or one token less with `short_by`, as xgrammar withholds one).
class ForcingMask final : public core::TokenConstraint {
 public:
  explicit ForcingMask(int64_t vocab) : V_(vocab), m_(static_cast<size_t>((vocab + 63) / 64)) {}
  const uint64_t *allowed() override {
    const int32_t f = forced_at(n_, h_);
    if (f < 0) return nullptr;
    std::fill(m_.begin(), m_.end(), 0);
    m_[static_cast<size_t>(f >> 6)] |= uint64_t{1} << (f & 63);
    return m_.data();
  }
  void accept(int32_t t) override {
    h_ = HashMask::util_mix(h_ ^ static_cast<uint64_t>(t + 1));
    ++n_;
  }
  std::unique_ptr<core::TokenConstraint> clone() const override { return std::make_unique<ForcingMask>(*this); }
  void forced(std::vector<int32_t> &out, int max) override {
    out.clear();
    uint64_t h = h_;
    for (int n = n_; static_cast<int>(out.size()) < max; ++n) {
      const int32_t f = forced_at(n, h);
      if (f < 0) break;
      out.push_back(f);
      h = HashMask::util_mix(h ^ static_cast<uint64_t>(f + 1));
    }
  }

 private:
  int32_t forced_at(int n, uint64_t h) const {
    const int p = n % 6;
    if (p < 2 || p > 4) return -1;
    return static_cast<int32_t>(1 + HashMask::util_mix(h * 31 + 7) % static_cast<uint64_t>(V_ - 1));  // never 0 (EOS)
  }
  int64_t V_;
  int n_ = 0;
  uint64_t h_ = 1;
  std::vector<uint64_t> m_;
};
struct ForcingSpec final : core::ConstraintSpec {
  int64_t V;
  explicit ForcingSpec(int64_t v) : V(v) {}
  std::unique_ptr<core::TokenConstraint> start() const override { return std::make_unique<ForcingMask>(V); }
};

// A format that frames its reasoning and its answer as messages (Muse): the headers, free reasoning, then the inner constraint.
void test_framed_constraint() {
  class Only final : public core::TokenConstraint {  // allows token 40, then 41, ...
   public:
    const uint64_t *allowed() override { return mask_ = {uint64_t{1} << next_, 0}, mask_.data(); }
    void accept(int32_t t) override { bad_ |= t != next_++; }
    bool failed() const override { return bad_; }
    std::unique_ptr<core::TokenConstraint> clone() const override { return std::make_unique<Only>(*this); }

   private:
    std::vector<uint64_t> mask_;
    int next_ = 40;
    bool bad_ = false;
  };
  class OnlySpec final : public core::ConstraintSpec {
   public:
    std::unique_ptr<core::TokenConstraint> start() const override { return std::make_unique<Only>(); }
  };
  // 1 to, 2 =self, 3 =user, 4 <|message|>, 5 <|eom|>, 6 <|start|>, 7 assistant
  const auto frame = std::make_shared<const text::MessageFrame>(
      text::MessageFrame{.think = {1, 2, 4}, .answer = {1, 3, 4}, .end = 5, .next = {6, 7, 1, 3, 4}, .vocab = 100});
  const auto spec = text::frame_constraint(std::make_shared<OnlySpec>(), frame);
  const auto only = [](core::TokenConstraint &c, std::vector<int32_t> want) {
    const uint64_t *m = c.allowed();
    for (int32_t t = 0; m && t < 100; ++t)
      if (core::mask_allows(m, t) != (std::find(want.begin(), want.end(), t) != want.end())) return false;
    return m != nullptr;
  };
  auto c = spec->start();
  bool ok = only(*c, {1}) && c->waiting_for() == -1 && c->try_accept(1) && only(*c, {2, 3}) && !c->try_accept(9) && c->try_accept(2) && only(*c, {4}) && c->try_accept(4);
  expect(ok, "framed constraint: the reply opens with a message header");
  ok = !c->allowed() && c->waiting_for() == 5 && c->starts_at(5) && !c->starts_at(4);
  for (const int32_t t : {50, 1, 3, 4, 41}) c->accept(t);  // a header's words inside the reasoning are text
  expect(ok && !c->allowed() && !c->failed(), "framed constraint: the reasoning is free");
  c->accept(5);
  std::vector<int32_t> f, f2;
  c->forced(f, 16);
  c->forced(f2, 2);
  auto copy = c->clone();
  ok = f == frame->next && f2 == std::vector<int32_t>({6, 7}) && copy;
  for (const int32_t t : frame->next) ok = ok && only(*copy, {t}) && copy->try_accept(t);
  expect(ok && only(*copy, {40}) && copy->try_accept(40) && only(*copy, {41}) && only(*c, {6}), "framed constraint: after it the answer's header, then the inner constraint; a copy walks alone");
  auto direct = spec->start();
  for (const int32_t t : {1, 3, 4}) direct->accept(t);
  expect(only(*direct, {40}) && !direct->failed(), "framed constraint: an answer without reasoning is constrained from its first token");
  auto off = spec->start();
  off->accept(9);
  expect(off->failed() && !off->failure().empty() && !off->allowed(), "framed constraint: a reply that leaves the headers fails with a reason");
}

// Jump-forward: forced tokens verified as drafts. Output == plain decoding and == jump-forward off (greedy and
// sampled, chains and trees, full and candidate rows), and the forced drafts are accepted.
// constraint_in_prompt: the system line naming the constraint (constraint_note / with_constraint_note)
void test_constraint_note() {
  using xenithium::server::detail::constraint_note;
  using xenithium::server::detail::with_constraint_note;
  json::Value schema, msgs;
  json::parse(R"({"type":"object","properties":{"year":{"type":"integer"}},"required":["year"]})", schema);
  const std::string n1 = constraint_note(schema, true, false, false, 0, "");
  expect(n1.find("JSON schema") != std::string::npos && n1.find("\"year\"") != std::string::npos, "constraint note: a schema is named with its text");
  json::Value obj;
  json::parse(R"({"type":"object"})", obj);
  expect(constraint_note(obj, true, false, false, 0, "") == "Answer with a JSON object.", "constraint note: json_object");
  json::Value ch;
  json::parse(R"({"enum":["yes","no"]})", ch);
  const std::string n3 = constraint_note(ch, true, true, false, 0, "");
  expect(n3.find("\nyes\nno") != std::string::npos, "constraint note: choices listed");
  expect(constraint_note(schema, false, false, true, static_cast<int>(text::XgrammarKind::regex), "[a-z]+").find("regular expression exactly, and nothing else:\n[a-z]+") != std::string::npos,
         "constraint note: a regex");
  expect(constraint_note(schema, false, false, true, static_cast<int>(text::XgrammarKind::structural_tag), "{}").empty() &&
             constraint_note(schema, false, false, false, 0, "").empty(),
         "constraint note: nothing for a structural tag or no constraint");
  json::parse(R"([{"role":"user","content":"hi"}])", msgs);
  json::Value a = with_constraint_note(msgs, "NOTE");
  expect(a.arr.size() == 1 && *a.arr[0].get_string("content") == "hi\n\nNOTE", "constraint note: appended to the user message");
  json::parse(R"([{"role":"system","content":"Be brief."},{"role":"user","content":"a"},{"role":"assistant","content":"b"},{"role":"user","content":"c"}])", msgs);
  json::Value b = with_constraint_note(msgs, "NOTE");
  expect(b.arr.size() == 4 && *b.arr[0].get_string("content") == "Be brief." && *b.arr[1].get_string("content") == "a" &&
             *b.arr[3].get_string("content") == "c\n\nNOTE",
         "constraint note: only the last user message changes (the system block and earlier turns render as before)");
  json::parse(R"([{"role":"user","content":[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":"x"}}]}])", msgs);
  json::Value c = with_constraint_note(msgs, "NOTE");
  expect(c.arr[0].get("content")->arr.size() == 3, "constraint note: a text part added to a user message of parts");
  json::parse(R"([{"role":"system","content":"Be brief."}])", msgs);
  json::Value d = with_constraint_note(msgs, "NOTE");
  expect(d.arr.size() == 1 && *d.arr[0].get_string("content") == "Be brief.\n\nNOTE", "constraint note: no user message: the system message");
}

// One engine run of 6 constrained requests (odd ones sampled, seeds from seed0) on a FakeModel with a 16-row drafter:
// fm_setup / bc_setup set the drafter and the engine options, spec makes each request's constraint.
struct ConstrainedRun {
  std::map<uint64_t, std::vector<int32_t>> toks;
  core::Stats st;
  int errors = 0;
  int oov_rows = 0;               // verify rows outside the vocabulary
  int want_on = 0, want_off = 0;  // the engine's want_draft_cands calls
};
ConstrainedRun run_constrained(uint64_t seed0, int prompt0, const std::function<std::shared_ptr<core::ConstraintSpec>()> &spec,
                               const std::function<void(FakeModel &)> &fm_setup, const std::function<void(core::BatchConfig &)> &bc_setup) {
  FakeModel fm(4, 4096, 16, 4096);
  fm.rows_max = 16;
  fm.rich = true;
  fm_setup(fm);
  core::BatchConfig bc;
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  bc.adaptive_depth = false;
  bc_setup(bc);
  core::BatchEngine e(fm, bc);
  Collect c;
  e.start(&c);
  for (int i = 0; i < 6; ++i) {
    core::SamplingParams p;
    p.temperature = i % 2 ? 0.8f : 0.0f;
    p.has_seed = true;
    p.seed = seed0 + static_cast<uint64_t>(i);
    p.max_tokens = 90;
    p.ignore_eos = true;
    p.constraint = spec();
    e.submit(static_cast<uint64_t>(1 + i), prompt_of(prompt0 + i, 10 + i), p);
  }
  c.wait(6, 60);
  ConstrainedRun out;
  out.st = e.stats();
  e.stop();
  out.toks = c.toks;
  out.errors = fm.errors;
  out.oov_rows = fm.oov_rows;
  out.want_on = fm.want_on, out.want_off = fm.want_off;
  return out;
}

// A constraint that fails after 5 tokens: the request ends with an error, or goes on when its constraint is optional
// (the server's own tool-call grammar).
struct FailingSpec final : core::ConstraintSpec {
  struct C final : core::TokenConstraint {
    int n = 0;
    const uint64_t *allowed() override { return nullptr; }
    void accept(int32_t) override { ++n; }
    bool failed() const override { return n >= 5; }
    std::unique_ptr<core::TokenConstraint> clone() const override { return std::make_unique<C>(*this); }
  };
  std::unique_ptr<core::TokenConstraint> start() const override { return std::make_unique<C>(); }
};
void test_constraint_failure() {
  struct Sink final : core::EventSink {
    std::mutex mu;
    std::condition_variable cv;
    std::map<uint64_t, int> n;
    std::map<uint64_t, core::Finish> fin;
    std::map<uint64_t, std::string> err;
    void on_events(const core::Event *evs, size_t count) override {
      std::lock_guard<std::mutex> lk(mu);
      for (size_t i = 0; i < count; ++i) {
        n[evs[i].id] += evs[i].n;
        if (evs[i].finish != core::Finish::none) fin[evs[i].id] = evs[i].finish, err[evs[i].id] = evs[i].error;
      }
      cv.notify_all();
    }
  };
  for (const int depth : {0, 3}) {
    FakeModel fm(4, 4096, 16, 4096);
    fm.rows_max = 16;
    fm.rich = true;
    fm.depth = depth;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Sink c;
    e.start(&c);
    for (uint64_t id = 1; id <= 4; ++id) {  // 1, 2: the client's; 3, 4: optional; even ones sampled
      core::SamplingParams p;
      p.temperature = id % 2 ? 0.0f : 0.8f;
      p.has_seed = true;
      p.seed = id;
      p.max_tokens = 40;
      p.ignore_eos = true;
      p.constraint = std::make_shared<FailingSpec>();
      p.constraint_optional = id > 2;
      e.submit(id, prompt_of(30, 12), p);
    }
    {
      std::unique_lock<std::mutex> lk(c.mu);
      c.cv.wait_for(lk, std::chrono::seconds(30), [&] { return c.fin.size() == 4; });
    }
    e.stop();
    bool ok = c.fin.size() == 4;
    for (uint64_t id = 1; id <= 2; ++id) ok = ok && c.fin[id] == core::Finish::error && c.n[id] == 5 && c.err[id].find("structured output") == 0;
    for (uint64_t id = 3; id <= 4; ++id) ok = ok && c.fin[id] == core::Finish::length && c.n[id] == 40 && c.err[id].empty();
    expect(ok, "a constraint that fails mid-request: the client's ends with an error after that token, an optional one runs on (depth " + std::to_string(depth) + ")");
  }
}

// A constraint whose calls take a set time: allowed() sleeps mask_ms and allows tokens 10, 20 and 30 (vocab 64), accept()
// sleeps accept_ms. With wait_left it first waits (as for a thinking chat's </think>) through that many tokens, at once.
// Calls and accepted tokens are counted in a shared record, copies included.
struct SlowConstraint final : core::TokenConstraint {
  struct Record {
    std::atomic<int> calls{0};
    std::vector<int32_t> accepted;
  };
  SlowConstraint(std::chrono::milliseconds mask, std::chrono::milliseconds acc, std::shared_ptr<Record> rec) : mask_ms(mask), accept_ms(acc), rec(std::move(rec)) {
    bits[0] = (uint64_t{1} << 10) | (uint64_t{1} << 20) | (uint64_t{1} << 30);
  }
  const uint64_t *allowed() override {
    ++rec->calls;
    if (slow_masks != 0) std::this_thread::sleep_for(mask_ms);
    if (slow_masks > 0) --slow_masks;
    return bits.data();
  }
  void accept(int32_t t) override {
    ++rec->calls;
    rec->accepted.push_back(t);
    if (wait_left > 0) {
      --wait_left;
      return;
    }
    std::this_thread::sleep_for(accept_ms);
  }
  int32_t waiting_for() const override { return wait_left > 0 ? kAwaited : -1; }
  std::unique_ptr<core::TokenConstraint> clone() const override { return std::make_unique<SlowConstraint>(*this); }
  static constexpr int32_t kAwaited = 63;  // any token id: the engine is not involved where it waits
  std::chrono::milliseconds mask_ms, accept_ms;
  std::shared_ptr<Record> rec;
  std::array<uint64_t, 1> bits{};
  int wait_left = 0;
  int slow_masks = -1;  // how many masks take mask_ms, from the first one; -1 = all
};
struct SlowSpec final : core::ConstraintSpec {
  std::chrono::milliseconds mask_ms{0}, accept_ms{0};
  int wait_tokens = 0;
  int slow_masks = -1;
  std::shared_ptr<SlowConstraint::Record> rec = std::make_shared<SlowConstraint::Record>();
  std::unique_ptr<core::TokenConstraint> start() const override {
    auto c = std::make_unique<SlowConstraint>(mask_ms, accept_ms, rec);
    c->wait_left = wait_tokens;
    c->slow_masks = slow_masks;
    return c;
  }
};

// core::budget_constraint on its own: under the bound it passes every call through; past it it fails with the time,
// the tokens and the bound, and calls the inner constraint no more; copies charge the request's account; off = inner.
void test_match_budget() {
  using namespace std::chrono_literals;
  const core::MatchBudget budget{.per_token = 2ms, .allowance = 20ms};
  {
    SlowSpec fast;
    auto c = core::budget_constraint(fast.start(), budget);
    for (int i = 0; i < 50; ++i) c->accept(10);
    const uint64_t *m = c->allowed();
    expect(!c->failed() && m && (m[0] >> 20 & 1) && fast.rec->accepted.size() == 50, "match budget: a fast constraint passes every call through");
  }
  {
    SlowSpec slow;
    slow.accept_ms = 8ms;
    auto c = core::budget_constraint(slow.start(), budget);
    int accepted = 0;
    for (; accepted < 50 && !c->failed(); ++accepted) c->accept(10);
    const int calls = slow.rec->calls.load();
    const uint64_t *m = c->allowed();
    c->accept(20);
    std::vector<int32_t> forced{1};
    c->forced(forced, 4);
    const std::string why = c->failure();
    expect(c->failed() && accepted >= 1 && accepted <= 6 && slow.rec->calls.load() == calls && !m && !c->clone() && forced.empty() &&
               c->waiting_for() == -1 && c->try_accept(3) && why.find("tokens, more than this server allows (20 ms + 2 ms per token") != std::string::npos,
           "match budget: past allowance + per token it fails after " + std::to_string(accepted) + " tokens and calls the grammar no more (" + why + ")");
  }
  {
    SlowSpec thinking;  // 100 tokens of reasoning first, then a slow grammar: the reasoning earns it no time
    thinking.wait_tokens = 100;
    thinking.accept_ms = 8ms;
    auto c = core::budget_constraint(thinking.start(), budget);
    int accepted = 0;
    for (; accepted < 200 && !c->failed(); ++accepted) c->accept(10);
    expect(c->failed() && accepted > 100 && accepted <= 106,
           "match budget: tokens before the constraint starts earn no time (failed at token " + std::to_string(accepted) + " of which 100 waited)");
  }
  {
    SlowSpec slow;
    slow.mask_ms = 8ms;
    auto c = core::budget_constraint(slow.start(), budget);
    for (int i = 0; i < 6 && !c->failed(); ++i) {
      auto copy = c->clone();  // the drafts' rows: masks on copies
      if (copy) (void)copy->allowed();
    }
    expect(c->failed(), "match budget: the time its copies take counts against the request");
  }
  {
    SlowSpec any;
    auto inner = any.start();
    const core::TokenConstraint *raw = inner.get();
    expect(core::budget_constraint(std::move(inner), core::MatchBudget{}).get() == raw, "match budget: off, the constraint is returned as it was");
  }
}

// core::probe_match walks the middle allowed token, times each mask, stops at its step count, its time or a walk's end.
void test_probe_match() {
  using namespace std::chrono_literals;
  SlowSpec spec;
  spec.mask_ms = 3ms;
  const core::MatchProbe p = core::probe_match(spec, 64, 5, 2000ms);
  const bool middle = spec.rec->accepted.size() == 5 && std::all_of(spec.rec->accepted.begin(), spec.rec->accepted.end(), [](int32_t t) { return t == 20; });
  expect(p.masks == 5 && p.sustained_mask >= 3ms && p.sustained_mask < 100ms && middle,
         "match probe: 5 masks of 3 ms, the middle allowed token each step (sustained " + std::to_string(p.sustained_mask.count()) + " us)");
  SlowSpec slow;
  slow.mask_ms = 50ms;
  const core::MatchProbe q = core::probe_match(slow, 64, 100, 120ms);
  expect(q.masks >= 2 && q.masks <= 4 && q.sustained_mask >= 50ms, "match probe: the walk stops at its time (" + std::to_string(q.masks) + " masks)");
  const core::MatchProbe none = core::probe_match(FailingSpec{}, 64, 5, 2000ms);  // no mask: one call, the walk ends
  expect(none.masks == 1, "match probe: a constraint with no mask ends the walk after one call");
  // a large alternation: only the masks before the text settles on a few branches are slow
  SlowSpec start_heavy;
  start_heavy.mask_ms = 30ms;
  start_heavy.slow_masks = 2;
  const core::MatchProbe heavy = core::probe_match(start_heavy, 64, 8, 2000ms);
  expect(heavy.sustained_mask >= 30ms, "match probe: two slow masks before fast ones count (" + std::to_string(heavy.sustained_mask.count()) + " us)");
  SlowSpec one_off;
  one_off.mask_ms = 30ms;
  one_off.slow_masks = 1;
  const core::MatchProbe outlier = core::probe_match(one_off, 64, 8, 2000ms);
  expect(outlier.sustained_mask < 30ms, "match probe: one slow mask alone does not count (" + std::to_string(outlier.sustained_mask.count()) + " us)");
}

// A request whose grammar takes long to match ends with the bound's error after a few tokens; one beside it with a fast
// grammar, and one whose slow grammar is optional (the server's tool-call grammar), run to max_tokens.
void test_match_budget_engine() {
  using namespace std::chrono_literals;
  struct Sink final : core::EventSink {
    std::mutex mu;
    std::condition_variable cv;
    std::map<uint64_t, int> n;
    std::map<uint64_t, core::Finish> fin;
    std::map<uint64_t, std::string> err;
    void on_events(const core::Event *evs, size_t count) override {
      std::lock_guard<std::mutex> lk(mu);
      for (size_t i = 0; i < count; ++i) {
        n[evs[i].id] += evs[i].n;
        if (evs[i].finish != core::Finish::none) fin[evs[i].id] = evs[i].finish, err[evs[i].id] = evs[i].error;
      }
      cv.notify_all();
    }
  };
  for (const int depth : {0, 3}) {
    FakeModel fm(4, 4096, 16, 4096);
    fm.rows_max = 16;
    fm.rich = true;
    fm.depth = depth;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.grammar_match = {.per_token = 2ms, .allowance = 30ms};
    core::BatchEngine e(fm, bc);
    Sink c;
    e.start(&c);
    // 1: a client's slow grammar; 2: the same, optional; 3: a client's fast one (a spec each: their records are their own)
    std::array<std::shared_ptr<SlowSpec>, 3> specs{std::make_shared<SlowSpec>(), std::make_shared<SlowSpec>(), std::make_shared<SlowSpec>()};
    specs[0]->accept_ms = specs[1]->accept_ms = 10ms;
    for (uint64_t id = 1; id <= 3; ++id) {
      core::SamplingParams p;
      p.temperature = 0.0f;
      p.max_tokens = 30;
      p.ignore_eos = true;
      p.constraint = specs[id - 1];
      p.constraint_optional = id == 2;
      e.submit(id, prompt_of(40 + static_cast<int>(id), 12), p);
    }
    {
      std::unique_lock<std::mutex> lk(c.mu);
      c.cv.wait_for(lk, std::chrono::seconds(30), [&] { return c.fin.size() == 3; });
    }
    e.stop();
    const bool cut = c.fin[1] == core::Finish::error && c.n[1] >= 2 && c.n[1] < 30 && c.err[1].find("structured output: matching the requested format took") == 0;
    const bool rest = c.fin[2] == core::Finish::length && c.n[2] == 30 && c.fin[3] == core::Finish::length && c.n[3] == 30 && c.err[3].empty();
    expect(c.fin.size() == 3 && cut && rest, "match budget in the engine: a slow grammar ends after " + std::to_string(c.n[1]) +
                                                 " tokens with the bound's error, an optional one and a fast one run on (depth " + std::to_string(depth) + "; " + c.err[1] + ")");
  }
}

void test_jump_forward() {
  const int V = 4096;
  auto run = [&](int depth, bool tree, int cand_T, bool jf) {
    return run_constrained(
        71, 80, [&] { return std::make_shared<ForcingSpec>(V); },
        [&](FakeModel &fm) {
          fm.depth = depth;
          fm.tree = tree;
          fm.cand_T = cand_T;
        },
        [&](core::BatchConfig &bc) { bc.jump_forward = jf; });
  };
  const auto plain = run(0, false, 0, true), off = run(3, false, 0, false), chain = run(3, false, 0, true), tree = run(7, true, 0, true),
             cand = run(3, false, 32, true);
  const auto &s1 = off.st, &s2 = chain.st, &s3 = tree.st, &s4 = cand.st;
  expect(plain.toks.size() == 6 && plain.toks == off.toks && plain.toks == chain.toks && plain.toks == tree.toks && plain.toks == cand.toks &&
             plain.errors + off.errors + chain.errors + tree.errors + cand.errors == 0,
         "jump-forward: 6 requests (greedy + sampled) with forced runs == plain decoding, == jump-forward off; chains, trees, candidate rows");
  expect(s1.jf_steps == 0 && s2.jf_steps > 0 && s2.jf_accepted_tokens > 0 && s3.jf_accepted_tokens > 0 && s4.jf_accepted_tokens > 0,
         "jump-forward: forced drafts verified and accepted (chain " + std::to_string(s2.jf_accepted_tokens) + " tokens in " + std::to_string(s2.jf_steps) +
             " steps, tree " + std::to_string(s3.jf_accepted_tokens) + ", candidates " + std::to_string(s4.jf_accepted_tokens) + "; off: " + std::to_string(s1.jf_steps) + ")");
  expect(s1.grammar_rejected_steps > 0 && s1.grammar_rejected_drafts >= s1.grammar_rejected_steps && s2.grammar_rejected_steps > 0,
         "jump-forward: drafts the grammar rules out are counted, with it off too (off: " + std::to_string(s1.grammar_rejected_steps) + " steps, " +
             std::to_string(s1.grammar_rejected_drafts) + " drafts; on: " + std::to_string(s2.grammar_rejected_steps) + " steps)");
  {  // XEN_GRAMMAR_DRAFT_LOG: one line per step with a ruled-out draft; the target's token there differs from it
    const std::string path = "/tmp/xen-test-draft-log." + std::to_string(::getpid());
    std::remove(path.c_str());
    ::setenv("XEN_GRAMMAR_DRAFT_LOG", path.c_str(), 1);
    const auto logged = run(3, false, 0, false);
    ::unsetenv("XEN_GRAMMAR_DRAFT_LOG");
    std::ifstream in(path);
    int lines = 0, reached = 0, bad = 0;
    for (std::string l; std::getline(in, l); ++lines) {
      json::Value j;
      if (!json::parse(l, j) || !j.get("target") || !j.get("draft")) {
        ++bad;
        continue;
      }
      const auto tgt = static_cast<int64_t>(j.get("target")->num);
      if (tgt >= 0) ++reached;
      if (tgt >= 0 && tgt == static_cast<int64_t>(j.get("draft")->num)) ++bad;
    }
    std::remove(path.c_str());
    expect(logged.toks == plain.toks && logged.errors == 0 && lines == static_cast<int>(logged.st.grammar_rejected_steps) && reached > 0 && bad == 0,
           "jump-forward: the draft log has a line per counted step (" + std::to_string(lines) + ", " + std::to_string(reached) +
               " reached by the verify), output unchanged");
  }
  expect(s2.spec_accepted_tokens > s1.spec_accepted_tokens,
         "jump-forward: more accepted drafts than the drafter alone (" + std::to_string(s2.spec_accepted_tokens) + " vs " + std::to_string(s1.spec_accepted_tokens) + ")");
}

// Grammar draft pick (BatchConfig::grammar_draft_pick) and trimming: a mask that allows 30% of the vocabulary, a
// drafter with the target's top-16 per position. Output == plain decoding (greedy and sampled; chains, trees; picks on,
// off, no candidates); picks are made and accepted (more accepted draft tokens than without); ruled-out rows trimmed.
void test_grammar_draft_pick() {
  const int V = 4096;
  auto run = [&](int depth, bool tree, bool cands, bool pick) {
    return run_constrained(
        91, 60, [&] { return std::make_shared<HashMaskSpec>(V, 300, -1); },
        [&](FakeModel &fm) {
          fm.depth = depth;
          fm.tree = tree;
          fm.cands = cands;
        },
        [&](core::BatchConfig &bc) { bc.grammar_draft_pick = pick; });
  };
  const auto plain = run(0, false, false, true), off = run(3, false, true, false), chain = run(3, false, true, true), tree = run(7, true, true, true),
             nocand = run(3, false, false, true);
  const auto &s1 = off.st, &s2 = chain.st, &s3 = tree.st, &s4 = nocand.st;
  expect(plain.toks.size() == 6 && plain.toks == off.toks && plain.toks == chain.toks && plain.toks == tree.toks && plain.toks == nocand.toks &&
             plain.errors + off.errors + chain.errors + tree.errors + nocand.errors == 0,
         "grammar draft pick: 6 requests (greedy + sampled) under a 30% mask == plain decoding, picks off, chains, trees, no candidates");
  expect(s1.grammar_picked_drafts == 0 && s4.grammar_picked_drafts == 0 && s2.grammar_picked_drafts > 0 &&
             s2.spec_accepted_tokens > s1.spec_accepted_tokens,
         "grammar draft pick: ruled-out drafts replaced by the best allowed candidate (" + std::to_string(s2.grammar_picked_drafts) +
             " picks), accepted draft tokens " + std::to_string(s1.spec_accepted_tokens) + " -> " + std::to_string(s2.spec_accepted_tokens));
  expect(chain.want_on > 0 && chain.want_off == 0 && off.want_on == 0 && off.want_off > 0,
         "grammar draft pick: the drafter keeps candidates for constrained requests only when picks read them (on " +
             std::to_string(chain.want_on) + " / " + std::to_string(chain.want_off) + ", picks off " + std::to_string(off.want_on) + " / " +
             std::to_string(off.want_off) + ")");
  expect(s1.grammar_trimmed_drafts > 0 && s3.grammar_trimmed_drafts > 0 && s3.grammar_rejected_drafts >= s3.grammar_trimmed_drafts,
         "grammar draft pick: ruled-out rows not verified (chain " + std::to_string(s1.grammar_trimmed_drafts) + ", tree " +
             std::to_string(s3.grammar_trimmed_drafts) + " of " + std::to_string(s3.grammar_rejected_drafts) + " dropped nodes)");
}

// Requests held to the model's denied ids (SamplingParams::deny_tokens) beside free ones, on slots both use in turn and a
// pool that preempts: no denied id comes out of a held request, and every output is the one without drafts, whoever
// proposes them (chains, trees, the lookup), greedy, sampled, with log-probs and under a grammar.
void test_denied_tokens() {
  const int V = 4096, N = 12;
  std::vector<uint64_t> bits(V / 64, 0);
  for (int t = 3; t < V; t += 3) bits[static_cast<size_t>(t) >> 6] |= uint64_t{1} << (t & 63);
  const auto held = [](uint64_t id) { return id % 3 != 0; };
  struct Out {
    std::map<uint64_t, std::vector<int32_t>> toks;
    core::Stats st;
    int errors = 0, leaks = 0, free_hits = 0, lp_leaks = 0, denied_drafts = 0;
  };
  auto run = [&](int depth, bool tree, int lookup, bool cands, int pool, bool deny) {
    FakeModel fm(4, 4096, 16, V);
    fm.rows_max = 16;
    fm.rich = true;
    fm.depth = depth;
    fm.tree = tree;
    fm.cand_T = cands ? 32 : 0;
    fm.pool_pages = pool;
    fm.copy_period = lookup ? 64 : 0;  // the whole prompt below: the output copies it from its first token
    fm.all_wrong = fm.clean_drafts = lookup > 0;  // the lookup leads, and a denied draft is then its own
    fm.deny_tokens(bits);
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.adaptive_depth = false;
    bc.lookup = lookup;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    // the lookup drafts a step only when every request in it has a proposal: one request alone
    const int n = lookup ? 1 : N;
    for (uint64_t id = 1; id <= static_cast<uint64_t>(n); ++id) {
      core::SamplingParams p;
      p.temperature = id % 2 ? 0.0f : 0.8f;
      if (id % 4 == 0) p.top_k = 20;
      p.has_seed = true;
      p.seed = 300 + id;
      p.max_tokens = 60;
      p.ignore_eos = true;
      if (id == 5 || id == 8) p.logprobs = 3;
      if (id == 7 || id == 10) p.constraint = std::make_shared<HashMaskSpec>(V, 300, -1);
      p.deny_tokens = deny && held(id);
      std::vector<int32_t> prompt = prompt_of(static_cast<int>(id), 20 + static_cast<int>(id));
      if (lookup) {  // a text of ids that occur once, every 13th a denied one (no step width is a divisor): the lookup drafts those from the prompt
        prompt.resize(64);
        for (size_t k = 0; k < prompt.size(); ++k) prompt[k] = static_cast<int32_t>(300 * id + 3 * k + (k % 13 == 12 ? 0 : 1));
      }
      e.submit(id, prompt, p);
    }
    c.wait(n, 60);
    Out o;
    o.st = e.stats();
    e.stop();
    o.toks = c.toks;
    o.errors = fm.errors;
    o.denied_drafts = fm.denied_drafts;
    for (const auto &[id, toks] : o.toks)
      for (const int32_t t : toks) (held(id) ? o.leaks : o.free_hits) += fm.is_denied(t);
    for (const auto &[id, lps] : c.lp)
      for (const auto &lp : lps)
        for (const auto &[t, v] : lp.top) o.lp_leaks += held(id) && fm.is_denied(t) && std::isfinite(v);
    return o;
  };
  const auto plain = run(0, false, 0, false, 0, true), open = run(0, false, 0, false, 0, false);
  expect(plain.toks.size() == N && plain.leaks == 0 && plain.lp_leaks == 0 && plain.free_hits > 0 && open.leaks > 0,
         "denied tokens: none from a held request (" + std::to_string(open.leaks) + " without the set), the free ones beside it still pick them (" + std::to_string(plain.free_hits) + ")");
  bool free_equal = true;
  for (uint64_t id = 3; id <= N; id += 3) free_equal &= plain.toks.at(id) == open.toks.at(id);
  expect(free_equal, "denied tokens: a free request's output is the one without the set");
  struct Case {
    const char *name;
    Out out;
  };
  const Case cases[] = {{"chains", run(3, false, 0, false, 0, true)}, {"trees", run(7, true, 0, false, 0, true)},
                        {"candidate rows", run(3, false, 0, true, 0, true)}, {"preemption", run(3, false, 0, false, 30, true)}};
  for (const auto &[name, o] : cases)
    expect(o.toks == plain.toks && o.errors == 0 && o.leaks == 0 && o.lp_leaks == 0 && o.st.spec_accepted_tokens > 0 && o.denied_drafts > 0, std::string("denied tokens: ") + name + " == without drafts, none emitted");
  expect(cases[3].out.st.preemptions > 0, "denied tokens: the small pool preempted");
  const auto lookup = run(3, false, 4, false, 0, true);
  std::vector<int32_t> copy;  // its prompt again, the next id where the text holds a denied one
  for (int k = 0; k < 60; ++k) copy.push_back(300 + 3 * k + 1);
  expect(lookup.errors == 0 && lookup.toks.at(1) == copy && lookup.st.lookup_steps > 0 && lookup.denied_drafts > 0,
         "denied tokens: the lookup drafts them from the prompt (" + std::to_string(lookup.denied_drafts) + " times), no held request emits one");
}

// A drafter's candidates outside the vocabulary: the picks skip them (a mask has no bit there), no verify row gets one,
// and the output stays plain decoding's.
void test_foreign_draft_cands() {
  const int V = 4096;
  auto run = [&](int depth, bool tree) {
    return run_constrained(
        91, 60, [&] { return std::make_shared<HashMaskSpec>(V, 300, -1); },
        [&](FakeModel &fm) {
          fm.depth = depth;
          fm.tree = tree;
          fm.cands = fm.foreign_cands = depth > 0;
        },
        [](core::BatchConfig &) {});
  };
  HashMask::foreign_asks = 0;
  const auto plain = run(0, false), chain = run(3, false), tree = run(7, true);
  expect(plain.toks.size() == 6 && plain.toks == chain.toks && plain.toks == tree.toks && chain.errors + tree.errors == 0,
         "grammar draft pick: candidates outside the vocabulary, output == plain decoding");
  expect(HashMask::foreign_asks == 0 && chain.oov_rows + tree.oov_rows == 0 && chain.st.grammar_picked_drafts > 0,
         "grammar draft pick: candidates outside the vocabulary are skipped (" + std::to_string(HashMask::foreign_asks) + " asked of the grammar, " +
             std::to_string(chain.oov_rows + tree.oov_rows) + " verify rows, " + std::to_string(chain.st.grammar_picked_drafts) + " picks)");
}

// A constraint that waits (a thinking chat's </think>) with no draft that starts it: its state is not copied.
void test_waiting_constraint_not_copied() {
  const int V = 4096;
  auto run = [&](int depth, bool tree) {
    return run_constrained(
        17, 40, [&] { return std::make_shared<HashMaskSpec>(V, 300, V); },  // waits for an id no model writes
        [&](FakeModel &fm) {
          fm.depth = depth;
          fm.tree = tree;
        },
        [](core::BatchConfig &) {});
  };
  HashMask::clones = 0;
  const auto plain = run(0, false), chain = run(3, false), tree = run(7, true);
  expect(plain.toks.size() == 6 && plain.toks == chain.toks && plain.toks == tree.toks && HashMask::clones == 0,
         "constraint: one that still waits is not copied while drafting (" + std::to_string(HashMask::clones) + " copies)");
}

// The compiled constraints' cache: one compile per key, failures kept, and one client grammar at a time with a bounded wait.
void test_spec_cache() {
  using xenithium::server::SpecCache;
  using Lane = SpecCache::Lane;
  using namespace std::chrono_literals;
  const auto spec = std::make_shared<HashMaskSpec>(64, 300, -1);
  SpecCache cache(50ms);
  std::atomic<int> compiles{0};
  const auto good = [&](std::string &) -> SpecCache::Spec { ++compiles; return spec; };
  const auto bad = [&](std::string &err) -> SpecCache::Spec { ++compiles; err = "no"; return nullptr; };
  const auto oom = [&](std::string &) -> SpecCache::Spec { ++compiles; throw std::bad_alloc(); };
  const bool hit = cache.get("a", Lane::open, good).spec == spec && cache.get("a", Lane::single, good).spec == spec && compiles == 1;
  const bool failed = cache.get("b", Lane::open, bad).err == "no" && cache.get("b", Lane::open, bad).err == "no" && compiles == 2;
  cache.get("c", Lane::open, oom);
  const bool again = cache.get("c", Lane::open, good).spec == spec && compiles == 4;
  expect(hit && failed && again, "spec cache: a key compiles once, a failure is kept, one of memory is not");
  const auto retry = cache.get("d", Lane::single, [](std::string &) -> SpecCache::Spec { throw SpecCache::Retry("later"); });
  expect(retry.busy && retry.err == "later" && cache.get("d", Lane::single, good).spec == spec, "spec cache: a source that could not be judged is tried again");

  std::promise<void> started, release;
  std::thread slow([&] {
    cache.get("slow", Lane::single, [&](std::string &) -> SpecCache::Spec {
      started.set_value();
      release.get_future().wait();
      return spec;
    });
  });
  started.get_future().wait();
  const auto other = cache.get("other", Lane::single, good), same = cache.get("slow", Lane::single, good);
  expect(cache.get("numbers", Lane::limits, good).spec == spec, "spec cache: a schema with number limits compiles beside a slow grammar");
  const bool open = cache.get("schema", Lane::open, good).spec == spec, cached = cache.get("a", Lane::single, good).spec == spec;
  release.set_value();
  slow.join();
  expect(other.busy && !other.spec && same.busy && open && cached,
         "spec cache: while a client's grammar compiles, another is told to retry; schemas and cached grammars are served");
  expect(cache.get("other", Lane::single, good).spec == spec && cache.get("slow", Lane::single, good).spec == spec,
         "spec cache: once it is done the others compile, and it is cached");

  // Wait::defer (a prepare thread): a client grammar not cached comes back for its lane's worker, nothing compiled; a
  // cached one, a kept failure and Lane::open are answered as before. Wait::expired (a worker's queue ran out): busy.
  const int before = compiles;
  const auto deferred = cache.get("new", Lane::single, good, SpecCache::Wait::defer);
  const auto deferred_limits = cache.get("new limits", Lane::limits, good, SpecCache::Wait::defer);
  const bool defer_served = cache.get("a", Lane::single, good, SpecCache::Wait::defer).spec == spec &&
                            cache.get("b", Lane::single, bad, SpecCache::Wait::defer).err == "no" &&
                            cache.get("open new", Lane::open, good, SpecCache::Wait::defer).spec == spec;
  expect(deferred.deferred == Lane::single && !deferred.spec && !deferred.busy && deferred_limits.deferred == Lane::limits && defer_served &&
             compiles == before + 1,
         "spec cache: Wait::defer leaves a client grammar not cached to its lane, serves the cache and compiles Lane::open");
  const auto expired = cache.get("new", Lane::single, good, SpecCache::Wait::expired);
  expect(expired.busy && !expired.spec && !expired.deferred && expired.err.find("retry later") != std::string::npos &&
             cache.get("a", Lane::single, good, SpecCache::Wait::expired).spec == spec && compiles == before + 1,
         "spec cache: Wait::expired answers a client grammar not cached as busy and serves the cache");
}

// One worker per lane, first in first out; a job queued past the wait is run as expired at its deadline, not after the
// job in front of it; stop() returns the jobs no thread took.
void test_lane_workers() {
  using namespace std::chrono_literals;
  using xenithium::server::LaneWorkers;
  constexpr auto kWait = 300ms;
  std::mutex mu;
  std::condition_variable cv;
  std::vector<std::string> ran;  // "<job>" or "<job>!" (expired), in the order they ran
  std::promise<void> held_started, release_held;
  std::shared_future<void> release = release_held.get_future().share();
  LaneWorkers<std::string> w(2, kWait, [&](std::string job, bool expired) {
    if (job == "held") {
      held_started.set_value();
      release.wait();
    }
    std::lock_guard<std::mutex> lk(mu);
    ran.push_back(job + (expired ? "!" : ""));
    cv.notify_all();
  });
  const auto ran_has = [&](size_t n, std::chrono::milliseconds within) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, within, [&] { return ran.size() >= n; });
  };
  w.post(0, "held");
  held_started.get_future().wait();
  w.post(0, "behind");
  w.post(1, "beside");
  const bool beside_first = ran_has(1, 2000ms);
  const auto t0 = std::chrono::steady_clock::now();
  const bool behind_expired = ran_has(2, 2000ms);
  const double behind_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  release_held.set_value();
  ran_has(3, 2000ms);
  w.post(1, "after");
  ran_has(4, 2000ms);
  std::vector<std::string> seen;
  {
    std::lock_guard<std::mutex> lk(mu);
    seen = ran;
  }
  std::string order;
  for (const std::string &s : seen) order += s + " ";
  expect(beside_first && behind_expired && order == "beside behind! held after ",
         "lane workers: a lane runs beside a held one; a job behind it expires at its deadline, before the held job ends (" + order +
             std::to_string(static_cast<int>(behind_ms)) + " ms)");

  std::promise<void> started2, release2;
  std::shared_future<void> rel2 = release2.get_future().share();
  LaneWorkers<std::string> s(1, 10s, [&](std::string job, bool) {
    if (job == "held") {
      started2.set_value();
      rel2.wait();
    }
  });
  s.post(0, "held");
  started2.get_future().wait();
  s.post(0, "queued");
  std::thread releaser([&] {
    std::this_thread::sleep_for(50ms);
    release2.set_value();
  });
  const std::vector<std::string> left = s.stop();
  releaser.join();
  expect(left.size() == 1 && left[0] == "queued", "lane workers: stop() lets the running job end and returns the queued one");
}

// The grammar checker's child, played by a shell: answers, the time limit, the memory limit, the mask time limit, a child that
// dies or cannot start.
void test_grammar_checker() {
  using xenithium::server::GrammarChecker;
  using Outcome = GrammarChecker::Outcome;
  using namespace std::chrono_literals;
  // one source per loop: its text picks what the child does; $$ tells one child from the next
  const std::string child =
      "echo ready; while read kind n; do s=$(head -c $n); case $s in "
      "good) echo '{\"ok\":true}';; pid) echo \"{\\\"ok\\\":false,\\\"err\\\":\\\"$$\\\"}\";; slow) exec sleep 60;; "
      "slowmatch) echo '{\"ok\":true,\"mask_us\":50000}';; fastmatch) echo '{\"ok\":true,\"mask_us\":1000}';; "
      "big) head -c 300000000 /dev/zero | tail -c 300000000 >/dev/null && echo '{\"ok\":true}' || exit 1;; die) exit 1;; "
      "*) echo \"{\\\"ok\\\":false,\\\"err\\\":\\\"$kind $n\\\"}\";; esac; done";
  GrammarChecker c({"/bin/sh", "-c", child}, {.compile = 2s, .start = 5s, .memory_bytes = uint64_t{100} << 20});
  const auto good = c.check("regex", "good"), bad = c.check("grammar", std::string(200000, 'x'));
  const std::string first = c.check("regex", "pid").err, again = c.check("regex", "pid").err;
  expect(good.outcome == Outcome::ok && bad.outcome == Outcome::refused && bad.err == "grammar 200000" && !first.empty() && first == again,
         "grammar checker: one child answers source after source (\"" + bad.err + "\")");
  const auto t0 = std::chrono::steady_clock::now();
  const auto slow = c.check("regex", "slow");
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const std::string after = c.check("regex", "pid").err;
  expect(slow.outcome == Outcome::refused && slow.err.find("longer than 2000 ms") != std::string::npos && s < 4 && !after.empty() && after != first,
         "grammar checker: a compile past the time limit is killed and refused (" + std::to_string(s) + " s), a new child serves the next");
  const auto big = c.check("regex", "big"), die = c.check("regex", "die"), then = c.check("regex", "good");
  expect(big.outcome == Outcome::refused && die.outcome == Outcome::refused && then.outcome == Outcome::ok,
         "grammar checker: one past the memory limit or that ends the child is refused, the next is served (" + big.err + ")");
  // the child's mask time against Limits::mask (0: not checked)
  GrammarChecker timed({"/bin/sh", "-c", child}, {.compile = 2s, .start = 5s, .mask = 20ms});
  const auto slow_match = timed.check("regex", "slowmatch"), fast_match = timed.check("regex", "fastmatch"), unchecked = c.check("regex", "slowmatch");
  expect(slow_match.outcome == Outcome::refused && slow_match.err.find("takes 50 ms per token") != std::string::npos &&
             slow_match.err.find("(20 ms, XEN_GRAMMAR_MATCH_MS)") != std::string::npos && fast_match.outcome == Outcome::ok &&
             unchecked.outcome == Outcome::ok,
         "grammar checker: a source whose masks take longer than the limit is refused (" + slow_match.err + "), a faster one and an unchecked limit pass");
  GrammarChecker none({"/nonexistent/checker"}, {}), mute({"/bin/sh", "-c", "echo no tokenizer; exit 1"}, {.compile = 1s, .start = 5s});
  const auto n = none.check("regex", "a"), m = mute.check("regex", "a");
  expect(n.outcome == Outcome::unavailable && m.outcome == Outcome::unavailable && m.err.find("no tokenizer") != std::string::npos,
         "grammar checker: one that cannot start says so (" + n.err + "; " + m.err + ")");
}

// An object's rules together: an additional property never takes a declared name, and anyOf / oneOf beside properties is
// joined with them.
void test_schema_objects(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto cv = text::ConstraintVocab::build(tok, kVocab, {tok.token_id("<|im_end|>")});
  struct Case {
    const char *schema;
    std::vector<const char *> good, bad;
  };
  const std::vector<Case> cases = {
      {R"({"type":"object","properties":{"id":{"type":"integer"},"b":{"type":"string"}},"required":["id","b"],"additionalProperties":true})",
       {R"({"id":1,"b":"x"})", R"({"id":1,"b":"x","c":[1]})", R"({"i":0,"id":1,"b":"x"})", R"({"idx":0,"id":1,"b":"x"})"},
       {R"({"id":"wrong","id":1,"b":"x"})", R"({"id":1,"b":2})", R"({"b":"x","id":1,"b":"x"})"}},
      {R"({"type":"object","properties":{"kind":{"type":"string"}},"required":["kind"],"anyOf":[{"properties":{"a":{"type":"integer"}},"required":["a"]},{"properties":{"b":{"type":"integer"}},"required":["b"]}]})",
       {R"({"kind":"k","a":1})", R"({"kind":"k","b":1})"},
       {R"({"a":1})", R"({"kind":"k"})"}},
      {R"({"type":"object","properties":{"kind":{"type":"string"}},"required":["kind"],"oneOf":[{"$ref":"#/$defs/A"},{"properties":{"kind":{"const":"b"}}}],"$defs":{"A":{"type":"object","properties":{"kind":{"const":"a"},"n":{"type":"integer"}},"required":["n"]}}})",
       {R"({"kind":"a","n":1})", R"({"kind":"b"})"},
       {R"({"kind":"a"})", R"({"kind":"c"})"}},
      {R"({"type":"object","anyOf":[{"properties":{"a":{"type":"integer"}},"required":["a"]},{"properties":{"b":{"type":"integer"}},"required":["b"]}]})", {R"({"a":1})", R"({"b":1})"}, {"{}"}}};
  for (const Case &c : cases) {
    json::Value s;
    json::parse(c.schema, s);
    const auto spec = text::compile_json_constraint(s, false, cv, -1, err);
    std::string wrong = spec ? "" : "compile: " + err;
    const auto takes = [&](const char *doc) {
      const auto w = text::walk_constraint(*spec, tok.encode(doc));
      return w.first_rejected < 0 && w.complete;
    };
    for (const char *doc : c.good)
      if (spec && !takes(doc)) wrong += std::string(" refused ") + doc;
    for (const char *doc : c.bad)
      if (spec && takes(doc)) wrong += std::string(" took ") + doc;
    expect(wrong.empty(), std::string("structured output: ") + c.schema + (wrong.empty() ? "" : ":" + wrong));
  }
}

// tool_grammar, constraint_in_prompt and cjk_mask reach the chat request from /v1/responses and /v1/messages.
void test_structured_fields_pass() {
  std::string err, param;
  json::Value req, chat;
  std::vector<std::string> left_out;
  const std::string fields = "\"tool_grammar\":\"strict\",\"constraint_in_prompt\":false,\"cjk_mask\":false";
  const auto passed = [&] {
    const std::string *g = chat.get_string("tool_grammar");
    const json::Value *n = chat.get("constraint_in_prompt");
    const json::Value *m = chat.get("cjk_mask");
    return g && *g == "strict" && n && n->is_bool() && !n->b && m && m->is_bool() && !m->b;
  };
  json::parse("{\"input\":\"x\"," + fields + "}", req, &err);
  const bool responses = xenithium::server::responses::to_chat(req, chat, err, param, &left_out) && passed();
  chat = {};
  json::parse("{\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]," + fields + "}", req, &err);
  const bool messages = xenithium::server::messages::to_chat(req, chat, err, param, true) && passed();
  expect(responses && messages, "server: tool_grammar, constraint_in_prompt and cjk_mask pass through /v1/responses and /v1/messages");
}

// Constrained requests verify draft trees (each walked row under the mask its path left): == plain decoding, with and
// without candidate rows, and the trees are verified (not cut to chains).
void test_masked_trees() {
  const int V = 4096;
  auto run = [&](int depth, bool tree, int cand_T, std::map<uint64_t, std::vector<int32_t>> &out, int &tv, int &errors) {
    FakeModel fm(4, 4096, 16, V);
    fm.depth = depth;
    fm.rows_max = 16;
    fm.tree = tree;
    fm.rich = true;
    fm.cand_T = cand_T;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.adaptive_depth = false;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    for (int i = 0; i < 8; ++i) {
      core::SamplingParams p;
      p.temperature = i % 2 ? 0.8f : 0.0f;
      p.top_k = i % 2 ? 20 : 0;
      p.has_seed = true;
      p.seed = 51 + i;
      p.max_tokens = 80;
      p.ignore_eos = true;
      // dense masks: the drafter's picks are often allowed, so drafts are accepted and trees walked past the root
      p.constraint = std::make_shared<HashMaskSpec>(V, i < 4 ? 900 : 600, -1);
      e.submit(static_cast<uint64_t>(1 + i), prompt_of(60 + i, 12 + i), p);
    }
    c.wait(8, 60);
    e.stop();
    out = c.toks;
    tv = fm.tree_verifies, errors = fm.errors;
  };
  std::map<uint64_t, std::vector<int32_t>> plain, tree_full, tree_cand, chain_cand;
  int tv0 = 0, tv1 = 0, tv2 = 0, tv3 = 0, e0 = 0, e1 = 0, e2 = 0, e3 = 0;
  run(0, false, 0, plain, tv0, e0);
  run(7, true, 0, tree_full, tv1, e1);
  run(7, true, 32, tree_cand, tv2, e2);
  run(7, false, 32, chain_cand, tv3, e3);
  expect(plain.size() == 8 && plain == tree_full && plain == tree_cand && plain == chain_cand && e0 + e1 + e2 + e3 == 0,
         "masked trees: 8 constrained requests (greedy + sampled) with draft trees == plain decoding, full rows and candidate rows");
  expect(tv1 > 0 && tv2 > 0, "masked trees: constrained requests verified trees (" + std::to_string(tv1) + " full rows, " + std::to_string(tv2) + " candidates)");
}

// A drafter whose drafts are trees (StepModel:draft_parents). One greedy
// request verifies its tree (SpecSeg:parent) and accepts the walked rows (SpecAccept:path), side leaves included; the
// output == plain decoding and == the same drafts as chains; sampled requests and the lookup's drafts verify chains
// (greedy requests verify trees in steps of several too). The engine's walk never misuses the
// model (parents, paths).
void test_tree_spec() {
  const int V = kVocab;
  // sampled: 0 = greedy requests, 1 = the odd ones sampled, 2 = all sampled
  int wide = 0, wide_v = 0, wide_max_rows = 0;  // > 0 = the model's wide_depth 15 from `wide` accepted drafts
  int no_tree_every = 0, refusals = 0, as_chains = 0;  // FakeModel:no_tree_every and what it counted
  auto run = [&](int depth, bool tree, int reqs, int sampled, std::map<uint64_t, std::vector<int32_t>> &out, int &tv, int &side, int &errors,
                 uint64_t &acc_tok, int &verifies, int *multi = nullptr) {
    FakeModel fm(4, 4096, 16, V);
    fm.depth = depth;
    fm.rows_max = 16;
    fm.tree = tree;
    fm.wide_d = wide > 0 ? 15 : 0, fm.wide_f = wide;
    fm.no_tree_every = no_tree_every;
    fm.eos_every = 97;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.adaptive_depth = false;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    for (int i = 0; i < reqs; ++i) {
      core::SamplingParams p;
      p.temperature = sampled == 2 || (sampled == 1 && i % 2) ? 0.8f : 0.0f;
      if (sampled == 2 && i % 2) p.presence_penalty = 1.5f;  // a tree row's kept set follows its path's tokens
      p.has_seed = true;
      p.seed = 11 + i;
      p.max_tokens = 150;
      p.logprobs = i == 0 ? 2 : -1;
      e.submit(static_cast<uint64_t>(1 + i), prompt_of(30 + i, 12 + 5 * i), p);
    }
    c.wait(static_cast<size_t>(reqs), 60);
    const core::Stats st = e.stats();
    e.stop();
    out = c.toks;
    tv = fm.tree_verifies, side = fm.tree_side_accepts, errors = fm.errors, acc_tok = st.spec_accepted_tokens, verifies = fm.verifies;
    if (multi) *multi = fm.multi_tree_verifies;
    wide_v = fm.wide_verifies, wide_max_rows = fm.max_spec_rows;
    refusals = fm.tree_refusals, as_chains = fm.trees_as_chains;
  };
  std::map<uint64_t, std::vector<int32_t>> plain, chain, tree;
  int tv = 0, side = 0, err = 0, vc = 0, vt = 0, vp = 0;
  uint64_t ac = 0, at = 0, ap = 0;
  run(0, false, 1, false, plain, tv, side, err, ap, vp);
  run(7, false, 1, false, chain, tv, side, err, ac, vc);
  const int err_c = err;
  run(7, true, 1, false, tree, tv, side, err, at, vt);
  expect(err == 0 && err_c == 0 && plain.size() == 1 && tree == plain && chain == plain && tv > 0 && side > 0 && vt < vc,
         "batch engine, draft trees, one greedy request: " + std::to_string(tv) + " tree verifies (" + std::to_string(side) + " side rows kept), " +
             std::to_string(vt) + " verifies vs " + std::to_string(vc) + " as chains, output == plain and == chains");
  {  // a lone request drafts 15 (a 16-row tree) after a verify that kept 3+ drafts; greedy, then
     // sampled with a seed; output == plain, the wide steps happen, no model misuse (16 rows at most)
    std::map<uint64_t, std::vector<int32_t>> wt, ws, ps;
    int ew = 0, es = 0, ep = 0, wv = 0, wr = 0, tvw = 0;
    wide = 3;
    run(7, true, 1, 0, wt, tvw, side, ew, at, vt);
    wv = wide_v, wr = wide_max_rows;
    run(7, true, 1, 2, ws, tv, side, es, at, vt);
    const int wvs = wide_v;
    wide = 0;
    run(0, false, 1, 2, ps, tv, side, ep, at, vp);
    expect(ew == 0 && es == 0 && ep == 0 && wt == plain && ws == ps && wv > 0 && wvs > 0 && wr == 16,
           "batch engine, 16-row trees after 3+ accepted drafts (StepModel::wide_depth 15), one request: " + std::to_string(wv) + " greedy / " +
               std::to_string(wvs) + " sampled 16-row verifies (" + std::to_string(tvw) + " tree verifies), output == plain (greedy) and == the same seeded request without drafts");
  }
  {  // a depth table of 15 for one sequence (XEN_DRAFT_DEPTHS 15.. with XEN_SEG_ROWS 16): every step up to 16
     // rows (an event of up to 16 tokens), trees and chains, greedy and seeded sampled: output == plain
    std::map<uint64_t, std::vector<int32_t>> dt, dc, ds, ps;
    int e1 = 0, e2 = 0, e3 = 0, e4 = 0, r1 = 0, r2 = 0, tvd = 0;
    run(15, true, 1, 0, dt, tvd, side, e1, at, vt);
    r1 = wide_max_rows;
    run(15, false, 1, 0, dc, tv, side, e2, at, vt);
    r2 = wide_max_rows;
    run(15, true, 1, 2, ds, tv, side, e3, at, vt);
    run(0, false, 1, 2, ps, tv, side, e4, at, vp);
    expect(e1 == 0 && e2 == 0 && e3 == 0 && e4 == 0 && dt == plain && dc == plain && ds == ps && r1 == 16 && r2 == 16,
           "batch engine, depth 15 for one sequence (16-row segments): trees (" + std::to_string(tvd) + " tree verifies) and chains reach 16 rows, output == plain (greedy) and == the seeded request without drafts");
  }
  {  // a model that cannot verify trees in every third step holding one (StepModel:verifies_trees):
     // the engine sends the trees' first paths as chains there. One greedy request, then 3 (the odd one sampled).
    for (const int reqs : {1, 3}) {
      std::map<uint64_t, std::vector<int32_t>> all_trees, some_chains;
      int tva = 0, tvs = 0, errs = 0, va = 0, vs = 0;
      uint64_t acc = 0;
      run(7, true, reqs, 1, all_trees, tva, side, err, acc, va);
      const int err_all = err;
      no_tree_every = 3;
      run(7, true, reqs, 1, some_chains, tvs, side, errs, acc, vs);
      no_tree_every = 0;
      expect(err_all == 0 && errs == 0 && static_cast<int>(some_chains.size()) == reqs && some_chains == all_trees && refusals > 0 && as_chains > 0 && tva > 0 && tvs > 0,
             "batch engine, draft trees with steps that cannot verify them, " + std::to_string(reqs) + " request(s): " + std::to_string(refusals) +
                 " steps refused (" + std::to_string(as_chains) + " trees sent as their first path), " + std::to_string(tvs) +
                 " tree verifies in the others, output == every step verifying trees, no tree in a refused step");
    }
  }
  // several requests verify their trees in one step (the greedy ones; sampled requests and the
  // lookup's drafts verify chains), output == the same drafts as chains, no model misuse
  int tv4 = 0, mt = 0;
  run(7, true, 3, true, tree, tv4, side, err, at, vt, &mt);
  std::map<uint64_t, std::vector<int32_t>> tree3 = tree;
  int err3 = err;
  run(7, false, 3, true, chain, tv, side, err, ac, vc);
  expect(err3 == 0 && err == 0 && tree3.size() == 3 && tree3 == chain && mt > 0,
         "batch engine, draft trees, 3 requests (sampled ones among them): " + std::to_string(tv4) + " tree verifies, " + std::to_string(mt) +
             " of them with several segments, output == chain drafts, no model misuse");
  // sampled requests verify their trees too (the walk takes the sampler's draws), output == the
  // same requests without drafts; one sampled request alone, then 3 all sampled (several-segment tree verifies)
  for (int reqs : {1, 3}) {
    std::map<uint64_t, std::vector<int32_t>> ps, ts;
    int tvs = 0, sides = 0, ms = 0, errp = 0;
    run(0, false, reqs, 2, ps, tv, side, errp, ap, vp);
    run(7, true, reqs, 2, ts, tvs, sides, err, at, vt, &ms);
    expect(errp == 0 && err == 0 && static_cast<int>(ts.size()) == reqs && ts == ps && tvs > 0 && sides > 0 && (reqs == 1 || ms > 0),
           "batch engine, draft trees, " + std::to_string(reqs) + " sampled request(s): " + std::to_string(tvs) + " tree verifies (" + std::to_string(sides) +
               " side rows kept, " + std::to_string(ms) + " with several segments), output == plain sampling");
  }
  run(7, true, 3, false, tree, tv4, side, err, at, vt, &mt);
  tree3 = tree, err3 = err;
  const int side3 = side;
  run(0, false, 3, false, plain, tv, side, err, ap, vp);
  expect(err3 == 0 && err == 0 && tree3.size() == 3 && tree3 == plain && mt > 0 && side3 > 0,
         "batch engine, draft trees, 3 greedy requests: " + std::to_string(mt) + " several-segment tree verifies (" + std::to_string(side3) +
             " side rows kept), output == plain");
}

// Events published before the drafter work they do not need. A speculative
// step's going tokens reach the sink after its verify and before its accept (the drafter pass), a prompt's first token
// before its first drafts (and the other requests' step); a finishing event arrives after the engine counted the finish.
// The tokens equal each request run alone, with drafts (equal and unequal segments) and without (plain steps).
void test_early_events() {
  const int N = 6;
  const int lens[N] = {3, 17, 40, 95, 9, 300};
  for (int cfg = 0; cfg < 3; ++cfg) {  // 0 plain steps, 1 drafter depth 3, 2 the same on unequal segments
    const std::string tag = cfg == 0 ? "plain" : cfg == 1 ? "drafts" : "drafts, unequal segments";
    auto run = [&](std::map<uint64_t, std::vector<int32_t>> &out, int &early_steps, int &late_steps, int &fd_bad, int &fin_bad, int &errors) {
      FakeModel fm(4, 4096, 16, kVocab);
      fm.eos_every = 23;
      fm.depth = cfg == 0 ? 0 : 3;
      fm.uneq = cfg == 2;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      core::BatchEngine e(fm, bc);
      struct Sink final : core::EventSink {
        std::mutex mu;
        std::condition_variable cv;
        std::map<uint64_t, std::vector<int32_t>> toks;
        std::set<uint64_t> seen;
        size_t finished = 0;
        int early = 0, late = 0, fin_bad = 0;
        FakeModel *fm = nullptr;
        core::BatchEngine *eng = nullptr;
        void on_events(const core::Event *ev, size_t n) override {
          std::lock_guard<std::mutex> lk(mu);
          for (size_t i = 0; i < n; ++i) {
            const bool first = seen.insert(ev[i].id).second;
            auto &t = toks[ev[i].id];
            t.insert(t.end(), ev[i].tokens, ev[i].tokens + ev[i].n);
            if (ev[i].finish != core::Finish::none) {
              ++finished;
              fin_bad += eng->stats().requests_finished < finished;  // counted before its finish is handed over
            } else if (!first && fm->depth > 0) {
              (fm->verifies == fm->accepts + 1 ? early : late)++;  // a step's tokens: between its verify and its accept
            }
          }
          cv.notify_all();
        }
      } sink;
      sink.fm = &fm;
      sink.eng = &e;
      int fds = 0;
      fm.on_first_drafts = [&] {  // every first-drafts call follows its request's first token at the sink
        std::lock_guard<std::mutex> lk(sink.mu);
        fd_bad += sink.seen.size() < static_cast<size_t>(++fds);
      };
      e.start(&sink);
      for (int i = 0; i < N; ++i) {
        core::SamplingParams p;
        p.temperature = 0;
        p.max_tokens = 30 + 7 * i;
        e.submit(static_cast<uint64_t>(i + 1), prompt_of(i, lens[i]), p);
      }
      {
        std::unique_lock<std::mutex> lk(sink.mu);
        sink.cv.wait_for(lk, std::chrono::seconds(30), [&] { return sink.finished >= static_cast<size_t>(N); });
      }
      e.stop();
      out = sink.toks;
      early_steps = sink.early, late_steps = sink.late, fin_bad = sink.fin_bad, errors = fm.errors;
    };
    std::map<uint64_t, std::vector<int32_t>> together;
    int early = 0, late = 0, fd_bad = 0, fin_bad = 0, errors = 0;
    run(together, early, late, fd_bad, fin_bad, errors);
    // the solo reference: request k alone gives the same tokens (the engine's outputs do not depend on the batch)
    bool same = together.size() == static_cast<size_t>(N);
    for (int i = 0; i < N && same; ++i) {
      FakeModel fm(1, 4096, 16, kVocab);
      fm.eos_every = 23;
      fm.depth = cfg == 0 ? 0 : 3;
      fm.uneq = cfg == 2;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 30 + 7 * i;
      e.submit(1, prompt_of(i, lens[i]), p);
      c.wait(1);
      e.stop();
      same &= c.toks[1] == together[static_cast<uint64_t>(i + 1)];
    }
    expect(errors == 0 && same, "early events (" + tag + "): 6 requests on 4 slots == each alone, no model misuse");
    expect(fin_bad == 0, "early events (" + tag + "): every finish arrives after the engine counted it");
    if (cfg > 0) {
      expect(early > 0 && late == 0, "early events (" + tag + "): every going step's tokens before its drafter pass (" + std::to_string(early) + " early, " +
                                         std::to_string(late) + " late)");
      expect(fd_bad == 0, "early events (" + tag + "): every first token before its first drafts");
    }
  }
}

// A request whose prompt completes while another decodes joins the step of the same iteration:
// between its first token and the event of its first step the model ran exactly one step.
void test_join_step() {
  for (int cfg = 0; cfg < 2; ++cfg) {  // 0 plain steps, 1 drafter depth 3
    const std::string tag = cfg == 0 ? "plain" : "drafts";
    FakeModel fm(2, 4096, 16, kVocab);
    fm.depth = cfg == 0 ? 0 : 3;
    fm.step_us = 300, fm.verify_us = 300;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    struct Sink final : core::EventSink {
      std::mutex mu;
      std::condition_variable cv;
      FakeModel *fm = nullptr;
      std::map<uint64_t, std::vector<int>> at;  // per request: the model's step count at each of its events
      std::map<uint64_t, std::vector<int32_t>> toks;
      size_t finished = 0;
      void on_events(const core::Event *ev, size_t n) override {
        std::lock_guard<std::mutex> lk(mu);
        for (size_t i = 0; i < n; ++i) {
          at[ev[i].id].push_back(fm->steps);
          auto &t = toks[ev[i].id];
          t.insert(t.end(), ev[i].tokens, ev[i].tokens + ev[i].n);
          finished += ev[i].finish != core::Finish::none;
        }
        cv.notify_all();
      }
    } sink;
    sink.fm = &fm;
    e.start(&sink);
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 2000;
    e.submit(1, prompt_of(0, 5), p);
    {
      std::unique_lock<std::mutex> lk(sink.mu);
      sink.cv.wait_for(lk, std::chrono::seconds(10), [&] { return sink.at[1].size() >= 3; });  // request 1 is decoding
    }
    p.max_tokens = 40;
    e.submit(2, prompt_of(1, 9), p);
    {
      std::unique_lock<std::mutex> lk(sink.mu);
      sink.cv.wait_for(lk, std::chrono::seconds(30), [&] { return sink.finished >= 2; });
    }
    e.stop();
    const auto &b = sink.at[2];
    const bool beside = b.size() >= 2 && sink.at[1].size() >= 3 && sink.at[1].back() > b[1];  // request 1 still decoding then
    expect(fm.errors == 0 && sink.finished == 2 && beside && b[1] == b[0] + 1,
           "join (" + tag + "): a prompt completing beside a decoding request joins the same iteration's step (" +
               (b.size() >= 2 ? std::to_string(b[1] - b[0]) : std::string("?")) + " step(s) between its first token and its first step's event)");
    FakeModel solo(1, 4096, 16, kVocab);
    solo.depth = fm.depth;
    core::BatchEngine e1(solo, bc);
    Collect c;
    e1.start(&c);
    e1.submit(1, prompt_of(1, 9), p);
    c.wait(1);
    e1.stop();
    expect(c.toks[1] == sink.toks[2], "join (" + tag + "): its tokens == the request alone");
  }
}

// Prefill beside a decoding stream under vLLM's chunked-prefill knobs (BatchConfig: max_num_batched_tokens,
// max_num_partial_prefills, long_prefill_token_threshold) against the time budget (prefill_stall_ms).
void test_prefill_interleave() {
  const int V = kVocab;
  struct Out {
    std::vector<FakeModel::PfCall> log;
    std::vector<int32_t> t2, t3;
    int errors = 0, parts = 0, begins = 0, steps_between = 0;
    double max_gap_ms = 0;
  };
  // a stream decodes all along; two 500-token prompts arrive together; each call costs 15 ms + 0.02 ms per row, so a
  // stall budget of 10 ms is under the fixed cost (the engine falls to its 64-row floor). gap > 0: --max-decode-gap-ms, on a
  // model whose calls split into 8 layers and cost 40 ms + 0.1 ms per row (a whole 256-row chunk 66 ms)
  auto run = [&](int tokens, int partial, int longth, double gap = 0) {
    FakeModel fm(3, 8192, 256, V);
    fm.pf_us_fixed = gap > 0 ? 40000 : 15000;
    fm.pf_us_row = gap > 0 ? 100 : 20;
    fm.split_layers = 8;
    fm.step_us = 2000;
    core::BatchConfig bc;
    bc.max_decode_gap_ms = gap;
    bc.log_interval_s = 0;
    bc.prefill_stall_ms = 10;
    bc.max_num_batched_tokens = tokens;
    bc.max_num_partial_prefills = partial;
    bc.long_prefill_token_threshold = longth;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams dp;
    dp.temperature = 0;
    dp.max_tokens = 1 << 20;
    e.submit(1, prompt_of(8, 5), dp);
    while (true) {
      {
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.toks[1].empty()) break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 10;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    fm.last_step_t_ = std::chrono::steady_clock::now();
    fm.gap_track = true;
    e.submit(2, prompt_of(9, 500), p);
    e.submit(3, prompt_of(10, 500), p);
    c.wait(2);
    c.wait(3);
    fm.gap_track = false;
    e.cancel(1);
    e.stop();
    Out o;
    o.parts = fm.split_parts;
    o.begins = fm.split_begins;
    o.steps_between = fm.steps_between_parts;
    o.max_gap_ms = fm.max_gap_ms;
    o.log = fm.pf_log;
    o.t2 = c.toks[2];
    o.t3 = c.toks[3];
    o.errors = fm.errors;
    return o;
  };
  auto calls_of = [](const Out &o, int slot) {
    std::vector<int> n;
    for (const auto &pc : o.log)
      if (pc.slot == slot) n.push_back(pc.n);
    return n;
  };
  auto changes = [](const Out &o) {  // how often consecutive calls (the stream's own slot 0 left out) change slot
    int ch = 0, last = -1;
    for (const auto &pc : o.log) {
      if (pc.slot == 0) continue;
      if (last >= 0 && pc.slot != last) ++ch;
      last = pc.slot;
    }
    return ch;
  };
  auto max_n = [](const Out &o) {
    int m = 0;
    for (const auto &pc : o.log)
      if (pc.slot != 0) m = std::max(m, pc.n);
    return m;
  };
  auto count = [](const Out &o) {
    int n = 0;
    for (const auto &pc : o.log) n += pc.slot != 0;
    return n;
  };
  const Out old = run(0, 1, 0);
  const Out tok = run(192, 1, 0);
  const Out turn = run(192, 2, 0);
  const Out lng = run(192, 1, 64);
  expect(max_n(old) <= 64, "interleave: the time budget under a call's fixed cost reads 64 rows per call (the defect), " + std::to_string(count(old)) + " calls");
  expect(max_n(tok) == 128 && count(tok) * 3 <= count(old) * 2, "interleave: max_num_batched_tokens 192 reads 128 rows per call (192 less the stream's row, whole 64s): " +
                                                                        std::to_string(count(tok)) + " calls against " + std::to_string(count(old)));
  int rows_tok = 0;
  for (int n : calls_of(tok, 1)) rows_tok += n;
  for (int n : calls_of(tok, 2)) rows_tok += n;
  expect(rows_tok == 1000, "interleave: every prompt row is read once (1,000 rows)");
  // the decode step runs between prefill calls: the model's step counter rises from one prefill call to the next
  bool stepped = true;
  int prev_steps = -1;
  for (const auto &pc : tok.log) {
    if (pc.slot == 0) continue;
    if (prev_steps >= 0) stepped &= pc.steps_before > prev_steps;
    prev_steps = pc.steps_before;
  }
  expect(stepped, "interleave: a decode step between every two prefill calls (the stream is not held)");
  expect(changes(tok) <= 2, "interleave: one prompt in flight (K=1): the prompts are read one after the other, " + std::to_string(changes(tok)) + " slot changes");
  expect(changes(turn) >= 5, "interleave: max_num_partial_prefills 2: the two prompts take the calls in turn, " + std::to_string(changes(turn)) + " slot changes");
  expect(max_n(lng) == 64 && count(lng) > count(tok), "interleave: long_prefill_token_threshold 64: a 500-token prompt reads 64 rows per call");
  expect(tok.t2 == old.t2 && tok.t3 == old.t3 && turn.t2 == old.t2 && turn.t3 == old.t3 && lng.t2 == old.t2 && lng.t3 == old.t3,
         "interleave: the tokens of each prompt are the same under every policy");
  expect(old.errors == 0 && tok.errors == 0 && turn.errors == 0 && lng.errors == 0, "interleave: no slot misuse");
  expect(old.t2.size() == 10 && old.t3.size() == 10, "interleave: both prompts finished");
  // --max-decode-gap-ms: whole-chunk calls in parts of whole layers, a decode step between the parts
  const Out nogap = run(192, 1, 0, 0);
  const Out gap = run(192, 1, 0, 20);
  const Out gap_turn = run(192, 2, 0, 20);
  const Out gap_lng = run(192, 1, 64, 20);
  std::printf("  decode gap: token budget 192: %d parts in %d split calls, longest gap between the stream's steps %.0f ms | max_decode_gap_ms 20: %d parts in %d calls, %d steps between parts, longest gap %.0f ms\n",
              nogap.parts, nogap.begins, nogap.max_gap_ms, gap.parts, gap.begins, gap.steps_between, gap.max_gap_ms);
  expect(max_n(gap) == 256 && max_n(nogap) == 128, "decode gap: the calls are whole 256-row chunks (the token budget's were 128)");
  int rows_gap = 0;
  for (int n : calls_of(gap, 1)) rows_gap += n;
  for (int n : calls_of(gap, 2)) rows_gap += n;
  expect(rows_gap == 1000, "decode gap: every prompt row is read once (1,000 rows)");
  expect(nogap.begins == 0 && gap.begins >= 3, "decode gap: off, no call splits; on, the chunk calls split (" + std::to_string(gap.begins) + " split calls)");
  expect(gap.parts >= 3 * gap.begins, "decode gap: a 66 ms call under a 20 ms gap runs in 3+ parts (" + std::to_string(gap.parts) + " parts in " + std::to_string(gap.begins) + " calls)");
  expect(gap.steps_between >= gap.parts - gap.begins, "decode gap: a decode step between the parts of every call");
  expect(gap.t2 == old.t2 && gap.t3 == old.t3 && gap_turn.t2 == old.t2 && gap_turn.t3 == old.t3 && gap_lng.t2 == old.t2 && gap_lng.t3 == old.t3 &&
             nogap.t2 == old.t2,
         "decode gap: the tokens of each prompt are the same as under the old time budget (parts, partial prefills 2, a call cap of 64)");
  expect(changes(gap_turn) >= 3, "decode gap: max_num_partial_prefills 2 still takes the calls in turn (" + std::to_string(changes(gap_turn)) + " slot changes)");
  expect(max_n(gap_lng) == 64, "decode gap: long_prefill_token_threshold 64 still caps a long prompt's call");
  expect(gap.errors == 0 && gap_turn.errors == 0 && gap_lng.errors == 0 && nogap.errors == 0, "decode gap: no slot misuse");
}

// One prefill call for several waiting prompts (BatchConfig:prefill_merge).
void test_prefill_merge() {
  const int V = kVocab;
  auto solo_of = [&](int seed, int len, int max_tokens, int depth) {
    FakeModel fm(1, 8192, 1024, V);
    fm.depth = depth;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = max_tokens;
    e.submit(1, prompt_of(seed, len), p);
    c.wait(1);
    e.stop();
    return c.toks[1];
  };
  for (int depth : {0, 3}) {
    const std::string tag = depth ? "merge (drafts)" : "merge (plain)";
    // 1. an idle engine: six prompts arrive together (four run at a time); 20 rows is under the model's merge class,
    // 700 over it
    {
      const int lens[6] = {40, 100, 64, 200, 20, 700};
      FakeModel fm(8, 8192, 1024, V);
      fm.depth = depth;
      fm.split_layers = 8;
      fm.merge_max = 8;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.prefill_merge = 8;
      core::BatchEngine e(fm, bc);
      Collect c;
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 12;
      for (int i = 0; i < 6; ++i) e.submit(static_cast<uint64_t>(i + 1), prompt_of(i, lens[i]), p);
      e.start(&c);
      c.wait(6);
      e.stop();
      bool same = true;
      for (int i = 0; i < 6; ++i) same = same && c.toks[static_cast<uint64_t>(i + 1)] == solo_of(i, lens[i], 12, depth);
      expect(fm.errors == 0 && fm.merge_stale == 0 && fm.merge_calls == 1 && fm.merge_members == 4 && fm.split_aborts == 0,
             tag + ": six prompts at once: the four of 40 / 100 / 64 / 200 rows share one call, 20 and 700 rows run alone after them (" + std::to_string(fm.merge_calls) + " call(s), " +
                 std::to_string(fm.merge_members) + " members, " + std::to_string(fm.errors) + " errors)");
      expect(same, tag + ": every request's tokens == the request alone");
    }
    // 2. the rows cap: four 300-row prompts do not fit 1,023 rows: three share a call, the fourth runs alone
    {
      FakeModel fm(4, 8192, 1024, V);
      fm.depth = depth;
      fm.split_layers = 8;
      fm.merge_max = 8;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.prefill_merge = 8;
      core::BatchEngine e(fm, bc);
      Collect c;
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 8;
      for (int i = 0; i < 4; ++i) e.submit(static_cast<uint64_t>(i + 1), prompt_of(10 + i, 300), p);
      e.start(&c);
      c.wait(4);
      e.stop();
      bool same = true;
      for (int i = 0; i < 4; ++i) same = same && c.toks[static_cast<uint64_t>(i + 1)] == solo_of(10 + i, 300, 8, depth);
      expect(fm.errors == 0 && fm.merge_calls == 1 && fm.merge_members == 3 && same, tag + ": four 300-row prompts: three in one call (304 + 304 + 300 rows), one alone, tokens == alone");
    }
    // 3. the setting: 2 members per call; off (the default) = no merged call
    for (int setting : {2, 0}) {
      FakeModel fm(4, 8192, 1024, V);
      fm.depth = depth;
      fm.split_layers = 8;
      fm.merge_max = 8;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.prefill_merge = setting;
      core::BatchEngine e(fm, bc);
      Collect c;
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 8;
      for (int i = 0; i < 4; ++i) e.submit(static_cast<uint64_t>(i + 1), prompt_of(20 + i, 50 + 10 * i), p);
      e.start(&c);
      c.wait(4);
      e.stop();
      expect(fm.errors == 0 && fm.merge_calls == (setting ? 2 : 0) && fm.merge_members == (setting ? 4 : 0),
             tag + ": prefill_merge " + std::to_string(setting) + ": " + (setting ? "two calls of two prompts" : "every prompt its own call"));
    }
    // 5. sampled members (the host samples from the member's logits row) and a greedy one with logprobs
    {
      FakeModel fm(4, 8192, 1024, V);
      fm.depth = depth;
      fm.split_layers = 8;
      fm.merge_max = 8;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.prefill_merge = 8;
      auto params_of = [](int i) {
        core::SamplingParams p;
        p.max_tokens = 10;
        if (i < 3) p.temperature = 0.9f, p.has_seed = true, p.seed = 100 + static_cast<uint64_t>(i);
        else p.temperature = 0, p.logprobs = 2;
        return p;
      };
      // the reference: the same four requests (seeded) on an
      // engine that gives every prompt its own call
      std::map<uint64_t, std::vector<int32_t>> alone;
      std::map<uint64_t, int> alone_lps;
      {
        FakeModel f1(4, 8192, 1024, V);
        f1.depth = depth;
        f1.split_layers = 8;
        core::BatchConfig b1 = bc;
        b1.prefill_merge = 0;
        core::BatchEngine e1(f1, b1);
        Collect c1;
        for (int i = 0; i < 4; ++i) e1.submit(static_cast<uint64_t>(i + 1), prompt_of(40 + i, 70 + 11 * i), params_of(i));
        e1.start(&c1);
        c1.wait(4);
        e1.stop();
        alone = c1.toks, alone_lps = c1.lps;
      }
      core::BatchEngine e(fm, bc);
      Collect c;
      for (int i = 0; i < 4; ++i) e.submit(static_cast<uint64_t>(i + 1), prompt_of(40 + i, 70 + 11 * i), params_of(i));
      e.start(&c);
      c.wait(4);
      e.stop();
      expect(fm.errors == 0 && fm.merge_stale == 0 && fm.merge_calls == 1 && fm.merge_members == 4 && c.toks == alone && c.lps == alone_lps && c.lps[4] > 0,
             tag + ": three sampled members and a greedy one with logprobs in one call: tokens and logprob counts == the same requests in their own calls (" + std::to_string(fm.errors) + " errors, " +
                 std::to_string(fm.merge_stale) + " stale, " + std::to_string(fm.merge_calls) + " call(s) of " + std::to_string(fm.merge_members) + ", tokens " +
                 (c.toks == alone ? "equal" : "differ") + ", logprobs " + std::to_string(c.lps[4]) + " vs " + std::to_string(alone_lps[4]) + ")");
    }
    // 4. beside a decoding request the merged call runs in parts with decode steps between them; a member cancelled
    // mid-call: the call runs to its end, the other members complete
    {
      FakeModel fm(5, 8192, 1024, V);
      fm.depth = depth;
      fm.split_layers = 64;
      fm.merge_max = 8;
      fm.step_us = 200, fm.verify_us = 200;
      fm.part_us = 1500;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.prefill_merge = 8;
      bc.prefill_part_ms = 1e-6;  // every call beside decoding in parts of one layer
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 4000;
      e.submit(1, prompt_of(0, 6), p);
      for (int i = 0; i < 2000 && fm.steps < 3; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      p.max_tokens = 10;
      // the three prompts are queued while a decode step is held, so the loop takes all three in one iteration
      fm.step_hold.arm();
      const bool held = fm.step_hold.wait_held(std::chrono::seconds(10));
      for (int i = 0; i < 3; ++i) e.submit(static_cast<uint64_t>(i + 2), prompt_of(30 + i, 60 + 20 * i), p);
      fm.step_hold.release();
      for (int i = 0; i < 5000 && fm.merge_calls < 1; ++i) std::this_thread::sleep_for(std::chrono::microseconds(200));
      std::this_thread::sleep_for(std::chrono::milliseconds(6));  // a few parts in
      e.cancel(3);
      {
        std::unique_lock<std::mutex> lk(c.mu);
        c.cv.wait_for(lk, std::chrono::seconds(20), [&] { return c.fin.count(2) && c.fin.count(4); });
      }
      e.cancel(1);
      e.stop();
      const bool same = c.toks[2] == solo_of(30, 60, 10, depth) && c.toks[4] == solo_of(32, 100, 10, depth);
      expect(held && fm.errors == 0 && fm.merge_stale == 0 && fm.merge_calls == 1 && fm.merge_members == 3 && fm.steps_between_parts > 0,
             tag + ": three prompts beside a decoding request share one call in parts (" + std::to_string(fm.steps_between_parts) + " decode steps between its parts, " +
                 std::to_string(fm.errors) + " errors)");
      expect(fm.merge_rushed == 1 && fm.split_aborts == 0 && same,
             tag + ": a member cancelled mid-call: the call runs to its end (no abort), the two others' tokens == alone (" + std::to_string(fm.merge_rushed) + " run(s) to the end)");
    }
  }
}

void test_batch_engine() {
  const int V = kVocab;
  const int N = 7;
  const int lens[N] = {1, 3, 16, 17, 40, 95, 300};
  // solo: each request alone on a 1-slot engine
  std::vector<std::vector<int32_t>> solo(N);
  for (int i = 0; i < N; ++i) {
    FakeModel fm(1, 4096, 16, V);
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 20 + i;
    e.submit(1, prompt_of(i, lens[i]), p);
    c.wait(1);
    e.stop();
    solo[static_cast<size_t>(i)] = c.toks[1];
    expect(fm.errors == 0 && c.fin[1] == core::Finish::length && c.toks[1].size() == static_cast<size_t>(20 + i),
           "batch engine: solo request " + std::to_string(i) + " runs to max_tokens");
  }
  // batched: all at once on 4 slots (3 wait, slots are reused)
  {
    FakeModel fm(4, 4096, 16, V);
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    for (int i = 0; i < N; ++i) {
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 20 + i;
      e.submit(static_cast<uint64_t>(100 + i), prompt_of(i, lens[i]), p);
    }
    expect(c.wait(N), "batch engine: 7 requests on 4 slots all finish");
    e.stop();
    bool eq = true;
    for (int i = 0; i < N; ++i) eq &= c.toks[static_cast<uint64_t>(100 + i)] == solo[static_cast<size_t>(i)];
    expect(eq, "batch engine: every request batched (4 slots, chunked prefill between decode steps) == alone");
    expect(fm.errors == 0, "batch engine: no slot misuse (rows <= 4, each slot once per step, prefill on begun slots, chunk <= 16)");
    expect(fm.max_batch == 4, "batch engine: decode steps batch 4 sequences");
    const auto st = e.stats();
    expect(st.requests_finished == N && st.running == 0 && st.waiting == 0, "batch engine: stats settle (finished 7, nothing running)");
  }
  // stops: EOS (stop token flagged), ignore_eos, stop_token_ids, cancels, capacity
  {
    FakeModel fm(2, 64, 16, V);
    fm.eos_every = 12;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 30;
    e.submit(1, prompt_of(1, 5), p);  // history hits 12 after 7 generated tokens -> EOS
    c.wait(1);
    expect(c.fin[1] == core::Finish::stop && c.stop_tok[1] && c.toks[1].back() == 0 && c.toks[1].size() == 8,
           "batch engine: EOS stops with the stop token flagged (8 tokens incl. EOS)");
    core::SamplingParams q = p;
    q.ignore_eos = true;
    q.max_tokens = 20;
    e.submit(2, prompt_of(1, 5), q);
    c.wait(2);
    expect(c.fin[2] == core::Finish::length && c.toks[2].size() == 20, "batch engine: ignore_eos runs past the EOS to max_tokens");
    core::SamplingParams r = q;
    r.stop_token_ids = {c.toks[2][3]};
    e.submit(3, prompt_of(1, 5), r);
    c.wait(3);
    expect(c.fin[3] == core::Finish::stop && c.toks[3].size() == 4, "batch engine: stop_token_ids stop at that token");
    core::SamplingParams big = q;
    big.max_tokens = 1000;
    e.submit(4, prompt_of(2, 50), big);  // capacity 64: 50 prompt -> at most 15 generated
    c.wait(4);
    expect(c.fin[4] == core::Finish::length && c.toks[4].size() == 15, "batch engine: the slot's capacity ends the request (length)");
    // a long request holds both slots... cancel it running, and one waiting
    FakeModel fm2(1, 100000, 16, V);
    core::BatchEngine e2(fm2, bc);
    Collect c2;
    e2.start(&c2);
    core::SamplingParams lng = q;
    lng.max_tokens = 1 << 20;
    e2.submit(10, prompt_of(3, 8), lng);
    e2.submit(11, prompt_of(4, 8), lng);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    e2.cancel(11);
    e2.cancel(10);
    expect(c2.wait(2), "batch engine: cancels end a running and a waiting request");
    expect(c2.fin[10] == core::Finish::cancelled && c2.fin[11] == core::Finish::cancelled && c2.toks[11].empty(),
           "batch engine: both cancelled; the waiting one produced nothing");
    core::SamplingParams s2 = p;
    s2.max_tokens = 5;
    e2.submit(12, prompt_of(5, 8), s2);
    expect(c2.wait(3) && c2.toks[12].size() == 5, "batch engine: the slot is free again after the cancel");
    e2.stop();
    e.stop();
    expect(fm.errors == 0 && fm2.errors == 0, "batch engine: no slot misuse in the stop / cancel runs");
  }
  // host path: sampling with a seed is reproducible; logprobs come with every token
  {
    FakeModel fm(2, 4096, 16, V);
    core::BatchConfig bc;
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 1.0f;
    p.has_seed = true;
    p.seed = 77;
    p.max_tokens = 24;
    p.logprobs = 2;
    e.submit(1, prompt_of(6, 9), p);
    e.submit(2, prompt_of(6, 9), p);
    c.wait(2);
    e.stop();
    expect(c.toks[1] == c.toks[2] && c.toks[1].size() == 24, "batch engine: seeded sampling gives the same tokens on two slots");
    expect(c.lps[1] == 24, "batch engine: logprobs for every generated token");
  }
  // speculative steps with a drafter == plain decoding, token for token
  {
    int bad = 0, steps_spec = 0, tokens_spec = 0;
    for (int i = 0; i < N; ++i) {
      FakeModel fm(1, 4096, 16, V);
      fm.depth = 3;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 20 + i;
      e.submit(1, prompt_of(i, lens[i]), p);
      c.wait(1);
      e.stop();
      bad += c.toks[1] != solo[static_cast<size_t>(i)] || fm.errors != 0;
      steps_spec += fm.accepts;
      tokens_spec += static_cast<int>(c.toks[1].size()) - 1;
    }
    expect(bad == 0, "batch engine: MTP-3 speculative steps (a drafter with wrong drafts) == plain greedy, token for token (" + std::to_string(N - bad) + " / " + std::to_string(N) + ")");
    const double tps = steps_spec ? static_cast<double>(tokens_spec) / steps_spec : 0;
    expect(tps > 1.3 && tps < 4.0, "batch engine: speculative steps emit " + std::to_string(tps) + " tokens per step (1 < x <= 4)");
    // EOS inside an accepted run ends the request there; the stats count the drafts
    FakeModel fm(1, 4096, 16, V);
    fm.depth = 3;
    fm.eos_every = 12;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 30;
    e.submit(1, prompt_of(1, 5), p);
    c.wait(1);
    e.stop();
    const auto st = e.stats();
    expect(c.fin[1] == core::Finish::stop && c.stop_tok[1] && c.toks[1].size() == 8 && st.spec_drafts > 0 && st.spec_draft_tokens >= st.spec_accepted_tokens,
           "batch engine: EOS inside a speculative run stops there (8 tokens incl. EOS), spec counters set");
    // sampled requests verify drafts by p(draft): seeded runs reproduce, and the max_tokens cap holds
    FakeModel fs(1, 4096, 16, V);
    fs.depth = 3;
    core::BatchEngine es(fs, bc);
    Collect cs;
    es.start(&cs);
    core::SamplingParams q;
    q.temperature = 1.0f;
    q.has_seed = true;
    q.seed = 5;
    q.max_tokens = 40;
    q.ignore_eos = true;
    es.submit(1, prompt_of(2, 9), q);
    es.submit(2, prompt_of(2, 9), q);
    cs.wait(2);
    es.stop();
    expect(cs.toks[1] == cs.toks[2] && cs.toks[1].size() == 40 && fs.errors == 0, "batch engine: sampled speculative decoding, same seed -> same 40 tokens");
    // the seeded text does not depend on the draft depth its steps got (depth 3 alone, 0 at 5-8 streams, the
    // adaptive pick): the same request with no drafter writes the same tokens
    for (int d : {0, 1}) {
      FakeModel fp(1, 4096, 16, V);
      fp.depth = d;
      core::BatchEngine ep(fp, bc);
      Collect cp;
      ep.start(&cp);
      ep.submit(1, prompt_of(2, 9), q);
      cp.wait(1);
      ep.stop();
      expect(cp.toks[1] == cs.toks[1] && fp.errors == 0,
             "batch engine: a seeded sampled request at draft depth " + std::to_string(d) + " == at depth 3, token for token");
    }
  }
  {
    // adaptive draft depth. Drafts that are never right and a verify whose time grows with its rows: the
    // engine drafts nothing on most steps (1-row verifies; every 16th step still drafts the full depth), output unchanged;
    // with adaptive_depth off every step verifies 4 rows.
    int one[2] = {0, 0}, all[2] = {0, 0};
    bool same = true;
    std::vector<int32_t> out[2];
    for (int ad = 0; ad < 2; ++ad) {
      FakeModel fm(1, 4096, 16, V);
      fm.depth = 3;
      fm.all_wrong = true;
      fm.verify_us = 1500;
      fm.verify_us_row = 600;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.adaptive_depth = ad == 1;
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 160;
      p.ignore_eos = true;
      e.submit(1, prompt_of(3, 7), p);
      c.wait(1);
      e.stop();
      same &= c.toks[1].size() == 160 && fm.errors == 0;
      out[ad] = c.toks[1];
      one[ad] = fm.one_row_verifies;
      all[ad] = fm.verifies;
    }
    expect(same && out[0] == out[1] && one[0] == 0 && one[1] * 2 > all[1], "batch engine: adaptive depth with drafts never right: " + std::to_string(one[1]) + " / " + std::to_string(all[1]) +
                                                           " verifies of 1 row (fixed depth: " + std::to_string(one[0]) + " / " + std::to_string(all[0]) + "), 160 tokens");
  }
  {
    // lookup drafting: output that copies its prompt (period 40) and a drafter that is never right:
    // with BatchConfig:lookup the drafts come from the request's own tokens once its scored proposals lead, steps keep
    // up to 8 tokens and the output is the same as without; the drafter's passes of those steps are skipped (depth 0).
    std::vector<int32_t> out[2];
    int verifies[2] = {0, 0};
    uint64_t lk_steps[2] = {0, 0}, lk_acc[2] = {0, 0};
    bool ok = true;
    for (int lk = 0; lk < 2; ++lk) {
      FakeModel fm(1, 4096, 64, V);
      fm.depth = 7;
      fm.rows_max = 8;
      fm.all_wrong = true;
      fm.copy_period = 40;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.adaptive_depth = false;
      bc.lookup = lk ? 4 : 0;
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 200;
      p.ignore_eos = true;
      e.submit(1, prompt_of(5, 40), p);
      c.wait(1);
      const core::Stats st = e.stats();
      e.stop();
      ok &= c.toks[1].size() == 200 && fm.errors == 0;
      out[lk] = c.toks[1];
      verifies[lk] = fm.verifies;
      lk_steps[lk] = st.lookup_steps;
      lk_acc[lk] = st.lookup_accepted_tokens;
    }
    expect(ok && out[0] == out[1] && lk_steps[0] == 0 && lk_steps[1] > 0 && verifies[1] * 3 < verifies[0],
           "batch engine: lookup drafting on copied output: " + std::to_string(verifies[1]) + " verifies (off: " + std::to_string(verifies[0]) +
               "), " + std::to_string(lk_steps[1]) + " lookup steps, " + std::to_string(lk_acc[1]) + " lookup tokens accepted; output identical");
  }
  {
    // lookup drafting never drafts a prompt's image rows: a text, then an image (ids >= the vocabulary, as a vision
    // prompt's), and output that copies the text. Near the text's end its last 4 tokens continue only in the prompt, into
    // the image ids; a verify row outside the vocabulary would make a real model's embedding read past its table (a GPU
    // page fault on every card).
    FakeModel fm(1, 4096, 64, V);
    fm.depth = 7;
    fm.rows_max = 8;
    fm.all_wrong = true;
    std::vector<int32_t> prompt = prompt_of(5, 120);
    for (int k = 0; k < 16; ++k) prompt.push_back(V + k);
    fm.copy_period = static_cast<int>(prompt.size());  // the output copies the text from its first token
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.adaptive_depth = false;
    bc.lookup = 4;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 120;
    p.ignore_eos = true;
    e.submit(1, prompt, p);
    c.wait(1);
    const core::Stats st = e.stats();
    e.stop();
    expect(fm.errors == 0 && fm.oov_rows == 0 && st.lookup_steps > 0 && st.lookup_image_stops > 0 && c.toks[1].size() == 120,
           "batch engine: lookup drafting before a prompt's image: " + std::to_string(fm.oov_rows) + " verify rows outside the vocabulary, " +
               std::to_string(st.lookup_steps) + " lookup steps");
  }
  {
    // a drafter that drafts ids outside the vocabulary (every other draft), as a chain and as a tree: none reaches
    // a verify row, they are counted, and the output is plain greedy decoding's
    std::vector<int32_t> out[3];
    bool ok = true;
    uint64_t dropped[3] = {};
    int tree_verifies = 0;
    for (int run = 0; run < 3; ++run) {  // no drafter, chains, trees
      FakeModel fm(1, 4096, 64, V);
      fm.depth = run > 0 ? 3 : 0;
      fm.foreign_drafts = run > 0;
      fm.tree = run == 2;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 100;
      p.ignore_eos = true;
      e.submit(1, prompt_of(7, 30), p);
      c.wait(1);
      dropped[run] = e.stats().drafts_out_of_vocab;
      e.stop();
      ok &= fm.errors == 0 && fm.oov_rows == 0 && c.toks[1].size() == 100;
      out[run] = c.toks[1];
      tree_verifies += fm.tree_verifies;
    }
    expect(ok && out[0] == out[1] && out[0] == out[2] && dropped[0] == 0 && dropped[1] > 0 && dropped[2] > 0 && tree_verifies > 0,
           "batch engine: drafts outside the vocabulary never reach a verify row (" + std::to_string(dropped[1]) + " in chains, " + std::to_string(dropped[2]) + " in trees dropped), output identical");
  }
  {
    // adaptive depth up to a whole 8-row verify (depth 7, the DFlash drafter's block). Drafts right except where
    // the position hash says wrong, a verify nearly free per row: the adaptive pick keeps depth 7 (8-row verifies), as the
    // fixed depth does. Output == fixed depth.
    int full[2] = {0, 0}, all[2] = {0, 0};
    bool ok = true;
    std::vector<int32_t> out[2];
    for (int ad = 0; ad < 2; ++ad) {
      FakeModel fm(1, 4096, 16, V);
      fm.depth = 7;
      fm.rows_max = 8;
      fm.verify_us = 1500;
      fm.verify_us_row = 20;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.adaptive_depth = ad == 1;
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 200;
      p.ignore_eos = true;
      e.submit(1, prompt_of(3, 7), p);
      c.wait(1);
      e.stop();
      ok &= c.toks[1].size() == 200 && fm.errors == 0;
      out[ad] = c.toks[1];
      full[ad] = fm.full_verifies;
      all[ad] = fm.verifies;
    }
    expect(ok && out[0] == out[1] && full[0] * 10 > all[0] * 9 && full[1] * 10 > all[1] * 9,
           "batch engine: adaptive depth keeps depth 7 (8-row verifies: fixed " + std::to_string(full[0]) + " / " + std::to_string(all[0]) + ", adaptive " +
               std::to_string(full[1]) + " / " + std::to_string(all[1]) + "), output == fixed");
  }
  // speculative steps over several slots (MTP-3 alone, MTP-1 each for two, plain rows for
  // three or four, the drafter following every step) == each request alone, token for token
  for (int slots : {2, 4}) {
    FakeModel fm(slots, 4096, 16, V);
    fm.depth = 3;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    for (int i = 0; i < N; ++i) {
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 20 + i;
      e.submit(static_cast<uint64_t>(100 + i), prompt_of(i, lens[i]), p);
    }
    const bool all = c.wait(N);
    e.stop();
    bool eq = all;
    for (int i = 0; i < N; ++i) eq &= c.toks[static_cast<uint64_t>(100 + i)] == solo[static_cast<size_t>(i)];
    expect(eq && fm.errors == 0 && fm.max_spec_rows <= 4 && fm.two_by_two > 0,
           "batch engine: MTP over " + std::to_string(slots) + " slots (7 requests; " + std::to_string(fm.two_by_two) +
               " steps of 2 sequences x 2 rows, at most 4 rows a step) == each alone, token for token");
  }
  // Unequal segments (a depth per request) over 4 / 6 / 8 slots, greedy and sampled, drafts
  // wrong where the position hash says, 7 + 1 requests of other lengths: == each request alone, token for token (greedy);
  // sampled: two requests on one seed alike; the steps run unequal layouts.
  // 12 slots x 16 rows, plain from 5 sequences, the model's layout depth 1 (the 27B's MTP):
  // unequal layouts of 2-row segments only.
  // Two classes (12 slots x 32 rows; some requests draft 1 / 3 more than the one depth where the
  // step's rows are free): the steps run segments of B rows and then B2 > 1 rows.
  for (int var = 0; var < 6; ++var) {
    const int slots = var < 3 ? 4 + 2 * var : 12, deep = var < 4 ? 0 : var == 4 ? 1 : 3;
    FakeModel fm(slots, 4096, 16, V);
    fm.depth = 7;
    fm.rows_max = deep > 0 ? 32 : slots == 12 ? 16 : 8;
    if (slots == 12 && deep == 0) fm.plain_from = 5, fm.lay_depth = 1;
    fm.uneq = true;
    fm.classes = deep > 0, fm.deep = deep;
    fm.verify_us = 1500;
    fm.verify_us_row = deep > 0 ? 0 : 120;  // (two classes: free rows, so the deeper class wins wherever it fits)
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.depth_explore = 5;
    if (deep > 0) bc.depth_hold = 4;  // (the requests are short: the deeper class may start early)
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    for (int i = 0; i < N; ++i) {
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 60 + 7 * i;
      e.submit(static_cast<uint64_t>(100 + i), prompt_of(i, lens[i]), p);
    }
    core::SamplingParams q;
    q.temperature = 1.0f;
    q.has_seed = true;
    q.seed = 5;
    q.max_tokens = 50;
    q.ignore_eos = true;
    e.submit(1, prompt_of(3, 9), q);
    e.submit(2, prompt_of(3, 9), q);
    const bool all = c.wait(N + 2);
    e.stop();
    bool eq = all;
    std::vector<std::vector<int32_t>> solo_n;
    for (int i = 0; i < N; ++i) {  // each alone: the plain engine, one slot
      FakeModel f1(1, 4096, 16, V);
      core::BatchConfig b1;
      b1.eos_ids = {0};
      b1.log_interval_s = 0;
      core::BatchEngine e1(f1, b1);
      Collect c1;
      e1.start(&c1);
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 60 + 7 * i;
      e1.submit(1, prompt_of(i, lens[i]), p);
      c1.wait(1);
      e1.stop();
      eq &= c.toks[static_cast<uint64_t>(100 + i)] == c1.toks[1];
    }
    // the engine runs the held drafts' segment size with the most tokens per ms (4 slots: equal layouts win)
    expect(eq && fm.errors == 0 && (fm.het_verifies > 0 || slots == 4) && (fm.het2_verifies > 0) == (deep > 0) && c.toks[1] == c.toks[2] && c.toks[1].size() == 50,
           "batch engine: unequal segments over " + std::to_string(slots) + " slots" + (deep > 0 ? ", two classes (+" + std::to_string(deep) + " drafts)" : std::string()) +
               " (" + std::to_string(fm.het_verifies) + " / " + std::to_string(fm.verifies) + " verifies unequal, " + std::to_string(fm.het2_verifies) +
               " of two classes, at most " + std::to_string(fm.max_spec_rows) + " rows, unequal B <= " + std::to_string(fm.max_het_b) +
               ") == each alone, token for token; sampled on one seed alike");
  }
  // Rows by the drafts' confidence (BatchConfig::conf_rows): 8 slots x 32 rows, every request drafts 3 (4-row
  // blocks), the drafter's probabilities high where a draft is right: on, steps take two-class layouts k x 4 + rest x 2,
  // only ones whose graph is "recorded" (an even k: an odd k counts an error), every request == alone token for
  // token, sampled on one seed alike; off, no two-class verify.
  for (const bool conf : {false, true}) {
    FakeModel fm(8, 4096, 16, V);
    fm.depth = 3;
    fm.rows_max = 32;
    fm.uneq = true;
    fm.conf_d = 3;
    fm.verify_us = 1500;
    fm.verify_us_row = 120;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.conf_rows = conf;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    for (int i = 0; i < N; ++i) {
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 60 + 7 * i;
      e.submit(static_cast<uint64_t>(100 + i), prompt_of(i, lens[i]), p);
    }
    core::SamplingParams q;
    q.temperature = 1.0f;
    q.has_seed = true;
    q.seed = 5;
    q.max_tokens = 50;
    q.ignore_eos = true;
    e.submit(1, prompt_of(3, 9), q);
    e.submit(2, prompt_of(3, 9), q);
    const bool all = c.wait(N + 2);
    e.stop();
    bool eq = all;
    for (int i = 0; i < N; ++i) {  // each alone: the plain engine, one slot
      FakeModel f1(1, 4096, 16, V);
      core::BatchConfig b1;
      b1.eos_ids = {0};
      b1.log_interval_s = 0;
      core::BatchEngine e1(f1, b1);
      Collect c1;
      e1.start(&c1);
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 60 + 7 * i;
      e1.submit(1, prompt_of(i, lens[i]), p);
      c1.wait(1);
      e1.stop();
      eq &= c.toks[static_cast<uint64_t>(100 + i)] == c1.toks[1];
    }
    const bool shape_ok = conf ? fm.conf_verifies > 0 : fm.conf_verifies == 0;
    expect(eq && fm.errors == 0 && shape_ok && c.toks[1] == c.toks[2] && c.toks[1].size() == 50,
           "batch engine: rows by the drafts' confidence " + std::string(conf ? "on" : "off") + " over 8 slots (" + std::to_string(fm.conf_verifies) + " / " +
               std::to_string(fm.verifies) + " verifies of two classes, recorded layouts only) == each alone, token for token; sampled on one seed alike");
  }
  // StepModel:step_rows_at: 8 slots, 16-row steps from 5 sequences and 8-row steps below, depth 7,
  // one depth for all and unequal segments: no verify over its sequence count's budget, the 16 rows used from 5
  // sequences, every request == alone, token for token
  for (const bool uneq : {false, true}) {
    FakeModel fm(8, 4096, 16, V);
    fm.depth = 7;
    fm.rows_max = 16, fm.rows_small = 8, fm.rows_small_below = 5;
    fm.uneq = uneq;
    fm.verify_us = 1500;
    fm.verify_us_row = 60;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.depth_explore = 5;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    const int reqs = 8;
    for (int i = 0; i < reqs; ++i) {
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 30 + 15 * i;  // the requests end one by one: every sequence count from 8 down to 1
      e.submit(static_cast<uint64_t>(100 + i), prompt_of(i % N, lens[i % N]), p);
    }
    const bool all = c.wait(reqs);
    e.stop();
    bool eq = all;
    for (int i = 0; i < reqs; ++i) {
      FakeModel f1(1, 4096, 16, V);
      core::BatchConfig b1;
      b1.eos_ids = {0};
      b1.log_interval_s = 0;
      core::BatchEngine e1(f1, b1);
      Collect c1;
      e1.start(&c1);
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 30 + 15 * i;
      e1.submit(1, prompt_of(i % N, lens[i % N]), p);
      c1.wait(1);
      e1.stop();
      eq &= c.toks[static_cast<uint64_t>(100 + i)] == c1.toks[1];
    }
    expect(eq && fm.errors == 0 && fm.max_rows_small_steps <= 8 && fm.max_rows_large_steps > 8,
           std::string("batch engine: rows per step by sequence count (8 below 5 sequences, 16 from 5; ") + (uneq ? "unequal segments" : "one depth") +
               ": at most " + std::to_string(fm.max_rows_small_steps) + " / " + std::to_string(fm.max_rows_large_steps) +
               " rows) == each alone, token for token");
  }
  {
    // unequal segments with lookup drafting on (copying output, the drafter right where the position hash
    // says, 4 slots; the lookup proposes at the layout's largest depth, for all going requests, as it does at the one
    // depth without unequal segments), the output == each alone
    FakeModel fm(4, 4096, 64, V);
    fm.depth = 7;
    fm.rows_max = 8;
    fm.uneq = true;
    fm.copy_period = 40;
    fm.verify_us = 1500;
    fm.verify_us_row = 120;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 200;
    p.ignore_eos = true;
    for (int i = 0; i < 4; ++i) e.submit(static_cast<uint64_t>(10 + i), prompt_of(5 + i, 40), p);
    c.wait(4);
    const core::Stats st = e.stats();
    e.stop();
    bool eq = fm.errors == 0;
    for (int i = 0; i < 4; ++i) {
      FakeModel f1(1, 4096, 64, V);
      f1.copy_period = 40;
      core::BatchConfig b1;
      b1.eos_ids = {0};
      b1.log_interval_s = 0;
      core::BatchEngine e1(f1, b1);
      Collect c1;
      e1.start(&c1);
      e1.submit(1, prompt_of(5 + i, 40), p);
      c1.wait(1);
      e1.stop();
      eq &= c.toks[static_cast<uint64_t>(10 + i)] == c1.toks[1] && c1.toks[1].size() == 200;
    }
    expect(eq, "batch engine: unequal segments + lookup drafting over 4 slots (" + std::to_string(st.lookup_steps) + " lookup segments, " +
                   std::to_string(fm.het_verifies) + " / " + std::to_string(fm.verifies) + " verifies unequal) == each alone, token for token");
  }
  for (int reqs : {1, 2}) {
    // deep lookup on a model whose segment holds fewer rows than its step (an 8-row DFlash block in 32-row steps):
    // copying output proposes no more drafts than one segment carries (the model refuses a longer one), == each alone
    FakeModel fm(2, 4096, 64, V);
    fm.depth = 7;
    fm.rows_max = 32;
    fm.seg_rows = 8;
    fm.uneq = true;
    fm.copy_period = 40;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 4;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 200;
    p.ignore_eos = true;
    for (int i = 0; i < reqs; ++i) e.submit(static_cast<uint64_t>(10 + i), prompt_of(5 + i, 40), p);
    c.wait(static_cast<size_t>(reqs));
    const core::Stats st = e.stats();
    e.stop();
    bool eq = fm.errors == 0 && st.lookup_steps > 0 && fm.max_seg_rows == 8;
    for (int i = 0; i < reqs; ++i) {
      FakeModel f1(1, 4096, 64, V);
      f1.copy_period = 40;
      core::BatchConfig b1;
      b1.eos_ids = {0};
      b1.log_interval_s = 0;
      core::BatchEngine e1(f1, b1);
      Collect c1;
      e1.start(&c1);
      e1.submit(1, prompt_of(5 + i, 40), p);
      c1.wait(1);
      e1.stop();
      eq &= c.toks[static_cast<uint64_t>(10 + i)] == c1.toks[1] && c1.toks[1].size() == 200;
    }
    expect(eq, "batch engine: deep lookup within 8-row segments of 32-row steps, " + std::to_string(reqs) + " request(s) (" +
                   std::to_string(st.lookup_steps) + " lookup segments, the longest " + std::to_string(fm.max_seg_rows) + " rows, " +
                   std::to_string(fm.errors) + " refused) == each alone, token for token");
  }
  {
    // sampled, two slots: the same seed on both -> the same tokens (each segment verified by p(draft))
    FakeModel fm(2, 4096, 16, V);
    fm.depth = 3;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams q;
    q.temperature = 1.0f;
    q.has_seed = true;
    q.seed = 11;
    q.max_tokens = 40;
    q.ignore_eos = true;
    e.submit(1, prompt_of(3, 9), q);
    e.submit(2, prompt_of(3, 9), q);
    c.wait(2);
    e.stop();
    expect(c.toks[1] == c.toks[2] && c.toks[1].size() == 40 && fm.errors == 0 && fm.two_by_two > 0,
           "batch engine: sampled MTP on two slots, same seed -> the same 40 tokens");
  }
  // the prefill budget while requests decode, shortest prompt first, prompt logprobs
  for (bool aligned : {false, true}) {
    const auto long_p = prompt_of(9, 600), mid_p = prompt_of(10, 300);
    std::vector<int32_t> solo_long, solo_mid;
    for (int which = 0; which < 2; ++which) {
      FakeModel fm(1, 8192, 256, V);
      core::BatchConfig bc;
      bc.log_interval_s = 0;
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 10;
      e.submit(1, which ? mid_p : long_p, p);
      c.wait(1);
      e.stop();
      (which ? solo_mid : solo_long) = c.toks[1];
    }
    FakeModel fm(3, 8192, 256, V);
    fm.budget_align = aligned ? 64 : 0;
    fm.pf_us_fixed = 2000;  // 2 ms + 0.05 ms per row: a 6 ms stall budget fits 80 rows -> 64
    fm.pf_us_row = 50;
    core::BatchConfig bc;
    bc.log_interval_s = 0;
    bc.prefill_stall_ms = 6;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams dp;
    dp.temperature = 0;
    dp.max_tokens = 1 << 20;
    e.submit(1, prompt_of(8, 5), dp);  // decodes all along
    while (true) {
      {
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.toks[1].empty()) break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 10;
    e.submit(2, long_p, p);
    e.submit(3, mid_p, p);
    c.wait(2);
    e.cancel(1);
    c.wait(3);
    e.stop();
    bool budget = true;
    int long_calls = 0, mid_done_at = -1, long_after_mid = 0;
    for (size_t i = 0; i < fm.pf_log.size(); ++i) {
      const auto &pc = fm.pf_log[i];
      if (pc.slot == 0) continue;
      // A final aligned call absorbs a short tail even with token-level snapshots.
      budget &= aligned ? (pc.n >= 64 && pc.n < 128) : (pc.n > 0 && pc.n <= 64);
    }
    // slots: request 2 and 3 got slots 1 and 2 in admission order
    int pf_long = 0, pf_mid = 0, last_mid = -1, first_long_after = -1;
    for (size_t i = 0; i < fm.pf_log.size(); ++i) {
      const auto &pc = fm.pf_log[i];
      if (pc.slot == 1) pf_long += pc.n;
      if (pc.slot == 2) pf_mid += pc.n, last_mid = static_cast<int>(i);
    }
    for (size_t i = 0; i < fm.pf_log.size(); ++i)
      if (fm.pf_log[i].slot == 1 && static_cast<int>(i) < last_mid) ++long_calls;
    (void)mid_done_at, (void)long_after_mid, (void)first_long_after;
    expect(budget && pf_long == 600 && pf_mid == 300, "batch engine: while a request decodes, prefill calls respect the stall budget and model alignment");
    expect(long_calls <= 1, "batch engine: the shorter prompt prefills first (the long one ran " + std::to_string(long_calls) + " calls before it finished)");
    expect(c.toks[2] == solo_long && c.toks[3] == solo_mid, "batch engine: budgeted prefill + decode interleaving == each alone");
    expect(fm.errors == 0, "batch engine: no slot misuse with the prefill budget");
  }
  // prefill calls in parts while a request decodes: decode steps between the parts, the
  // same tokens as whole calls, a cancel mid-call aborts it
  {
    const auto long_p = prompt_of(9, 300), mid_p = prompt_of(10, 40);
    std::vector<int32_t> solo_long, solo_mid;
    for (int which = 0; which < 2; ++which) {
      FakeModel fm(1, 8192, 256, V);
      core::BatchConfig bc;
      bc.log_interval_s = 0;
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 10;
      e.submit(1, which ? mid_p : long_p, p);
      c.wait(1);
      e.stop();
      (which ? solo_mid : solo_long) = c.toks[1];
    }
    FakeModel fm(4, 8192, 256, V);
    fm.split_layers = 8;
    fm.step_us = 2000;
    fm.pf_us_fixed = 20000;  // a call costs 20 ms + 0.1 ms per row: 3+ parts of 10 ms
    fm.pf_us_row = 100;
    core::BatchConfig bc;
    bc.log_interval_s = 0;
    bc.prefill_part_ms = 10;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams dp;
    dp.temperature = 0;
    dp.max_tokens = 1 << 20;
    e.submit(1, prompt_of(8, 5), dp);  // decodes all along
    while (true) {
      {
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.toks[1].empty()) break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 10;
    e.submit(2, long_p, p);
    e.submit(3, mid_p, p);
    c.wait(2);
    const int begins = fm.split_begins;
    e.cancel(1);
    c.wait(3);
    // a cancel while its call is in parts: a long prompt beside a decoding request, cancelled at once
    e.submit(4, prompt_of(11, 5), dp);
    while (true) {
      {
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.toks[4].empty()) break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const int b0 = fm.split_begins;
    e.submit(5, prompt_of(12, 200), p);
    while (fm.split_begins == b0) std::this_thread::sleep_for(std::chrono::microseconds(100));
    e.cancel(5);
    c.wait(4);
    e.cancel(4);
    c.wait(5);
    e.stop();
    std::printf("  split calls %d, parts %d, decode steps between parts %d, aborts %d\n", fm.split_begins, fm.split_parts, fm.steps_between_parts, fm.split_aborts);
    expect(begins > 0 && fm.steps_between_parts > 0, "batch engine: while a request decodes, prefill calls run in parts with decode steps between them");
    expect(c.toks[2] == solo_long && c.toks[3] == solo_mid, "batch engine: prefill calls in parts == each request alone");
    expect(fm.split_aborts == 1 && c.fin.count(5) == 1, "batch engine: a cancel during a call in parts aborts the call");
    expect(fm.errors == 0, "batch engine: no slot misuse with prefill calls in parts");
  }
  {
    FakeModel fm(2, 4096, 16, V);
    core::BatchConfig bc;
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    struct PlSink final : core::EventSink {
      std::mutex mu;
      std::condition_variable cv;
      std::vector<core::TokenLogprob> plp;
      int done = 0;
      void on_events(const core::Event *e, size_t n) override {
        std::lock_guard<std::mutex> lk(mu);
        for (size_t i = 0; i < n; ++i) {
          if (!e[i].prompt_logprobs.empty()) plp = e[i].prompt_logprobs;
          done += e[i].finish != core::Finish::none;
        }
        cv.notify_all();
      }
    } sink;
    e.start(&sink);
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = 3;
    p.prompt_logprobs = 2;
    const auto pr = prompt_of(11, 37);
    e.submit(1, pr, p);
    {
      std::unique_lock<std::mutex> lk(sink.mu);
      sink.cv.wait_for(lk, std::chrono::seconds(10), [&] { return sink.done == 1; });
    }
    e.stop();
    // row j's logits put 8 on the fake's pick after pr[0..j]: token j + 1 scores hit or miss
    const double z = std::log(std::exp(8.0) + (V - 1));
    bool ok = sink.plp.size() == pr.size() && std::isnan(sink.plp[0].logprob);
    for (size_t j = 1; ok && j < pr.size(); ++j) {
      std::vector<int32_t> h(pr.begin(), pr.begin() + static_cast<std::ptrdiff_t>(j));
      const bool hit = fm.pick_after(h) == pr[j];
      const double want = hit ? 8.0 - z : -z;
      ok &= std::fabs(sink.plp[j].logprob - want) < 1e-4 && sink.plp[j].top.size() == 2 && sink.plp[j].top[0].first == fm.pick_after(h) &&
            sink.plp[j].rank == (hit ? 1 : 2);
    }
    expect(ok, "batch engine: prompt logprobs, one per prompt token ([0] NaN), each the row before's log-softmax with rank and top 2");
  }
  // logprobs on the model's side (device_logprobs) == the host path, for prompt logprobs and
  // greedy logprobs, plain steps on 3 slots and speculative steps (2 x 2 rows and MTP-3); with them no
  // logits rows are copied for greedy requests, and prompt logprobs take prefill_each
  {
    struct LpSink final : core::EventSink {
      std::mutex mu;
      std::condition_variable cv;
      std::map<uint64_t, std::vector<int32_t>> toks;
      std::map<uint64_t, std::vector<core::TokenLogprob>> lp, plp;
      int done = 0;
      void on_events(const core::Event *e, size_t n) override {
        std::lock_guard<std::mutex> lk(mu);
        for (size_t i = 0; i < n; ++i) {
          auto &t = toks[e[i].id];
          t.insert(t.end(), e[i].tokens, e[i].tokens + e[i].n);
          auto &l = lp[e[i].id];
          l.insert(l.end(), e[i].logprobs.begin(), e[i].logprobs.end());
          if (!e[i].prompt_logprobs.empty()) plp[e[i].id] = e[i].prompt_logprobs;
          done += e[i].finish != core::Finish::none;
        }
        cv.notify_all();
      }
    };
    auto same_lp = [](const core::TokenLogprob &a, const core::TokenLogprob &b) {
      if (std::isnan(a.logprob) || std::isnan(b.logprob)) return std::isnan(a.logprob) && std::isnan(b.logprob);
      return a.logprob == b.logprob && a.rank == b.rank && a.top == b.top;
    };
    for (const int depth : {0, 3}) {
      LpSink sinks[3];
      int logits_calls[3] = {}, lp_calls[3] = {}, each_calls[3] = {}, errs[3] = {}, rows_calls[3] = {};
      // dl 0: host logprobs; 1: device, a head per 4-row group (prefill_each); 2: device, prompt rows in
      // one call (prefill_row_logprobs)
      for (int dl = 0; dl < 3; ++dl) {
        FakeModel fm(3, 4096, 16, V);
        fm.dev_lp = dl >= 1;
        fm.rows_lp = dl == 2;
        fm.depth = depth;
        core::BatchConfig bc;
        bc.log_interval_s = 0;
        core::BatchEngine e(fm, bc);
        e.start(&sinks[dl]);
        for (int i = 0; i < 5; ++i) {
          core::SamplingParams p;
          p.temperature = 0;
          p.max_tokens = 9 + i;
          p.logprobs = i % 3;  // 0, 1, 2 alternatives
          p.prompt_logprobs = i % 2 ? 2 : -1;
          e.submit(static_cast<uint64_t>(1 + i), prompt_of(30 + i, 5 + 7 * i), p);
        }
        {
          std::unique_lock<std::mutex> lk(sinks[dl].mu);
          sinks[dl].cv.wait_for(lk, std::chrono::seconds(10), [&] { return sinks[dl].done == 5; });
        }
        e.stop();
        logits_calls[dl] = fm.logits_calls;
        lp_calls[dl] = fm.lp_calls;
        each_calls[dl] = fm.each_calls;
        rows_calls[dl] = fm.rows_lp_calls;
        errs[dl] = fm.errors;
      }
      bool ok = sinks[0].done == 5 && sinks[1].done == 5 && sinks[2].done == 5 && sinks[0].toks == sinks[1].toks && sinks[0].toks == sinks[2].toks;
      for (int o = 1; o <= 2; ++o)
        for (uint64_t id = 1; ok && id <= 5; ++id) {
          const auto &a = sinks[0].lp[id], &b = sinks[o].lp[id];
          ok &= a.size() == sinks[0].toks[id].size() && a.size() == b.size();
          for (size_t j = 0; ok && j < a.size(); ++j) ok &= same_lp(a[j], b[j]);
          const auto &pa = sinks[0].plp[id], &pb = sinks[o].plp[id];
          ok &= pa.size() == pb.size();
          for (size_t j = 0; ok && j < pa.size(); ++j) ok &= same_lp(pa[j], pb[j]);
        }
      const std::string tag = depth ? " (speculative steps, MTP-3 / 2 x 2)" : " (plain steps, 3 slots)";
      expect(ok, "batch engine: device logprobs (per 4-row group and all prompt rows in one call) == host logprobs, token for token, prompt and output" + tag);
      expect(logits_calls[1] == 0 && lp_calls[1] > 0 && each_calls[1] >= 2 && logits_calls[0] > 0 && lp_calls[0] == 0 && errs[0] == 0 && errs[1] == 0 &&
                 errs[2] == 0 && rows_calls[1] == 0 && each_calls[2] == 0 && rows_calls[2] >= 2 && logits_calls[2] == 0,
             "batch engine: with device logprobs no logits rows are copied for greedy requests (" + std::to_string(logits_calls[1]) + " vs " +
                 std::to_string(logits_calls[0]) + " copies), prompt logprobs by prefill_each, or by prefill_row_logprobs when the model has it" + tag);
    }
  }
}

// ---------------------------------------------------------------- structured output

// Walks documents through compiled schemas with a tokenizer: valid ones must be offered token by
// token and end complete; invalid ones must be refused at the token that breaks them; along every
// valid walk no state may offer nothing.
void constraint_cases(const text::Tokenizer &tok, int64_t vocab, int32_t eos, const std::string &label, bool timing) {
  const auto cv = text::ConstraintVocab::build(tok, vocab, {eos});
  struct Case {
    const char *schema;  // JSON schema text, or a JSON list for guided_choice (raw)
    bool raw;
    std::vector<const char *> good, bad;
  };
  const std::vector<Case> cases = {
      {R"({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"},"ok":{"type":"boolean"}},"required":["name","age"]})", false,
       {R"({"name":"Ann","age":31})", R"({"name": "B\"o\\b \u00e9", "age": -7, "ok": true})", "{\n  \"name\": \"x\",\n  \"age\": 0,\n  \"ok\": false\n}"},
       {R"({"age":31,"name":"Ann"})", R"({"name":"Ann"})", R"({"name":"Ann","age":3.5})", R"({"name":"Ann","age":31,"x":1})", R"({"name":"Ann","age":01})",
        R"({"name":"Ann","age":31,})", R"({"name":Ann})", "\n{\"name\":\"Ann\",\"age\":31}"}},
      {R"({"type":"array","items":{"type":"number"},"minItems":1,"maxItems":3})", false,
       {"[1]", "[1.5e3, -0.25, 7]", "[ 0 , 1E+2 ]"}, {"[]", "[1,2,3,4]", "[1,]", "[.5]", "[1e]", " [1]", "[1] "}},
      {R"({"enum":["red","green",3,null,true]})", false, {R"("red")", R"("green")", "3", "null", "true"}, {R"("blue")", "4", "false", R"("re")", " 3", "3 ", "\n\"red\""}},
      {R"({"type":["string","null"],"maxLength":3})", false, {R"("abc")", "null", R"("")", R"("\n\u0041")"}, {R"("abcd")", "nul", "1"}},
      {R"({"type":"string","minLength":2})", false, {R"("ab")", R"("éé")"}, {R"("a")", R"("")"}},
      {R"({"anyOf":[{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]},{"type":"object","properties":{"b":{"type":"string"}},"required":["b"]}]})", false,
       {R"({"a":1})", R"({"b":"x"})"}, {R"({"c":1})", R"({"a":"x"})", "{}"}},
      {R"({"$defs":{"node":{"type":"object","properties":{"v":{"type":"integer"},"next":{"anyOf":[{"$ref":"#/$defs/node"},{"type":"null"}]}},"required":["v","next"]}},"$ref":"#/$defs/node"})", false,
       {R"({"v":1,"next":{"v":2,"next":null}})"}, {R"({"v":1,"next":{"v":2}})"}},
      {R"({"type":"object"})", false, {"{}", R"({"k":[1,{"x":null}],"s":"t","n":-1.5e-3,"b":false})"}, {"[]", R"({"k":})", R"({"k":1}x)", "\n\n{}", " {}", "{}\n", "{} "}},
      {R"({"type":"object","properties":{"id":{"type":"integer"}},"additionalProperties":{"type":"string"}})", false,
       {R"({"id":1})", R"({"id":1,"x":"y"})", R"({"x":"y"})"}, {R"({"id":1,"x":2})"}},
      {R"({"type":"object","properties":{"t":{"const":"fixed"},"l":{"type":"array","items":{"type":"boolean"}}},"required":["t","l"]})", false,
       {R"({"t":"fixed","l":[true,false,true]})", R"({"t":"fixed","l":[]})"}, {R"({"t":"other","l":[]})", R"({"t":"fixed","l":[null]})"}},
      {R"(["yes","no","not sure","n"])", true, {"yes", "no", "not sure", "n"}, {"maybe", " yes", "yes!", "nope", "yes ", "\nno"}},
      // pattern: omp's bash tool (a service name: empty / blank, or 1-48 of [A-Za-z0-9._-] not starting with . _ -)
      {R"({"type":"object","properties":{"command":{"type":"string"},"name":{"type":"string","pattern":"^(?:\\s*|[A-Za-z0-9][A-Za-z0-9._-]{0,47})$"}},"required":["command"],"additionalProperties":false})", false,
       {R"({"command":"ls","name":"web-1.v2_x"})", R"({"command":"ls"})", R"({"command":"ls","name":""})", R"({"command":"ls","name":"  \t"})",
        R"({"command":"ls","name":"a23456789012345678901234567890123456789012345678"})"},
       {R"({"command":"ls","name":"-x"})", R"({"command":"ls","name":"a b"})", R"({"command":"ls","name":"a234567890123456789012345678901234567890123456789"})",
        R"({"command":"ls","name":"é"})"}},
      {R"({"type":"string","pattern":"^[0-9]{3}-[0-9]{4}$"})", false, {R"("555-1234")"}, {R"("5551234")", R"("555-12345")", R"("x555-1234")", R"("")"}},
      {R"({"type":"string","pattern":"ab"})", false, {R"("xxabyy")", R"("ab")", R"("éab")"}, {R"("a")", R"("ba")", R"("")"}},  // unanchored: anywhere
      {R"({"type":"string","pattern":"^a\\nb$|^\\/$"})", false, {R"("a\nb")", R"("a\u000ab")", R"("\/")", R"("/")"}, {R"("anb")", R"("a\\nb")"}},  // escapes decoded
      {R"({"type":"string","pattern":"^é+$"})", false, {R"("é")", R"("\u00e9é\u00E9")"}, {R"("\u00e8")", R"("e")", R"("\u0065")", R"("")"}},
      {R"({"type":"string","pattern":"^[α-ω]{2}[^a-z]$"})", false, {R"("αβZ")", R"("ωω😀")"}, {R"("αβz")", R"("ab1")", R"("α")"}},
      {R"({"type":"string","pattern":"^.$"})", false, {R"("😀")", R"("x")"}, {R"("\ud83d\ude00")", R"("\n")", R"("xy")"}},  // no surrogate escapes
      {R"({"enum":["ab","cd",1],"pattern":"^a"})", false, {R"("ab")", "1"}, {R"("cd")"}},
      {R"({"pattern":"^x"})", false, {R"("xy")", "3", "null", "[1]"}, {R"("yx")"}},  // no type: strings must match, other values pass
      {R"({"type":["string","null"],"pattern":"^[a-z]+$","maxLength":3})", false, {R"("abc")", "null"}, {R"("abcd")", R"("")", R"("A")"}},
      {R"({"type":"string","pattern":"^(?:foo|ba(?<x>r|z))+?\\d?$"})", false, {R"("foobar")", R"("baz7")", R"("foo")"}, {R"("fooba")", R"("")", R"("foo77")"}},
      // pattern + length bounds: a match must also have an allowed length
      {R"({"type":"string","pattern":"^a*b$","maxLength":3})", false, {R"("b")", R"("aab")"}, {R"("aaab")", R"("aaa")", R"("")"}},
      {R"({"type":"string","pattern":"^(?:aa)*$","minLength":3,"maxLength":5})", false, {R"("aaaa")"}, {R"("aa")", R"("aaa")", R"("aaaaaa")"}},
      {R"({"type":"string","pattern":"^[a-c]+$","minLength":4})", false, {R"("abca")", R"("abcabcabc")"}, {R"("abc")", R"("abcd")"}},
      {R"({"type":"string","pattern":"^(?:é|ab)+$","maxLength":3})", false, {R"("éab")", R"("\u00e9éé")"}, {R"("abab")", R"("ééab")"}},
      // pattern next to anyOf / oneOf / allOf: the same value, so a string branch must match it too
      {R"({"anyOf":[{"type":"string"},{"type":"integer"}],"pattern":"^a"})", false, {R"("ab")", "5"}, {R"("b")"}},
      {R"({"allOf":[{"type":"string","maxLength":2}],"pattern":"^a"})", false, {R"("a")", R"("ab")"}, {R"("b")", R"("abc")"}},
      {R"({"oneOf":[true,{"type":"null"}],"pattern":"^z"})", false, {R"("z1")", "null", "1"}, {R"("a")"}},
      {R"({"anyOf":[{"type":"string","pattern":"^a"}],"pattern":"^a"})", false, {R"("ab")"}, {R"("b")"}},  // the same pattern again
  };
  int good = 0, good_total = 0, bad = 0, bad_total = 0, computed = 0;
  std::string first_fail;
  for (const auto &c : cases) {
    json::Value s;
    json::parse(c.schema, s);
    std::string err;
    const auto spec = text::compile_json_constraint(s, c.raw, cv, -1, err);
    if (!spec) {
      first_fail = std::string("compile ") + c.schema + ": " + err;
      continue;
    }
    for (const char *d : c.good) {
      auto ids = tok.encode(d);
      const auto r = text::walk_constraint(*spec, ids);
      ++good_total;
      // every state on the walk offers something (no dead end) and EOS at the end
      bool live = true;
      {
        auto k = spec->start();
        for (int32_t t : ids) {
          const uint64_t *m = k->allowed();
          bool any = false;
          for (int64_t w = 0; m && w < (vocab + 63) / 64 && !any; ++w) any = m[w] != 0;
          live &= m && any;
          k->accept(t);
        }
        const uint64_t *m = k->allowed();
        live &= m && ((m[eos >> 6] >> (eos & 63)) & 1);
      }
      if (r.first_rejected < 0 && r.complete && live) ++good;
      else if (first_fail.empty())
        first_fail = std::string("valid ") + d + " under " + c.schema + ": rejected at token " + std::to_string(r.first_rejected) + (r.complete ? "" : ", not complete") +
                     (live ? "" : ", a dead state or no EOS at the end");
      computed += r.masks_computed;
    }
    for (const char *d : c.bad) {
      const auto r = text::walk_constraint(*spec, tok.encode(d));
      ++bad_total;
      if (r.first_rejected >= 0 || !r.complete) ++bad;
      else if (first_fail.empty()) first_fail = std::string("invalid ") + d + " under " + c.schema + " was accepted";
    }
  }
  expect(good == good_total, label + ": every valid document is offered token by token, ends complete, no dead state (" + std::to_string(good) + " / " +
                                 std::to_string(good_total) + ")" + (first_fail.empty() ? "" : "; " + first_fail));
  expect(bad == bad_total, label + ": every invalid document is refused (" + std::to_string(bad) + " / " + std::to_string(bad_total) + ")");
  if (text::xgrammar_available()) {
    // xgrammar serves the schemas the native grammar refuses; on the ones both take it must accept every document the
    // native grammar accepts (it may accept some the native one refuses: whitespace, property order; counted, shown)
    std::string xerr, miss, extra;
    const auto xv = text::XgrammarVocab::build(tok, vocab, {eos}, {}, xerr);
    int agree = 0, total = 0, looser = 0, known = 0;
    for (const auto &c : cases) {
      if (c.raw || !xv) continue;
      const auto xs = text::compile_xgrammar_constraint(*xv, text::XgrammarKind::json_schema, c.schema, -1, xerr);
      if (!xs) {
        miss += std::string(" [compile ") + c.schema + ": " + xerr + "]";
        continue;
      }
      for (const char *d : c.good) {
        ++total;
        const auto r = text::walk_xgrammar(*xs, tok.encode(d));
        if (r.first_rejected < 0 && r.complete) ++agree;
        else if (std::strchr(d, '\\') && std::strstr(c.schema, "Length")) ++known;  // xgrammar: a length-bounded string has no escapes
        else miss += std::string(" [") + d + "]";
      }
      for (const char *d : c.bad) {
        const auto r = text::walk_xgrammar(*xs, tok.encode(d));
        if (r.first_rejected < 0 && r.complete) {
          ++looser;
          extra += std::string(" [") + d + "]";
        }
      }
    }
    expect(xv && agree + known == total && known <= 1,
           label + ": xgrammar's JSON schemas accept every document the native grammar accepts (" + std::to_string(agree) + " / " + std::to_string(total) +
               ", " + std::to_string(known) + " the known difference: escapes in a length-bounded string)" + miss);
    std::printf("%s: xgrammar accepts %d documents the native grammar refuses:%s\n", label.c_str(), looser, extra.c_str());
  }
  {  // what a pattern may not use is refused with a reason that names it
    const std::vector<std::pair<const char *, const char *>> refused = {
        {"(?=a)b", "lookaround"}, {"(a)\\\\1", "backreference"}, {"a^", "'^'"}, {"a$b", "'$'"}, {"\\\\bx", "word boundar"}, {"[a-", "']'"},
        {"(a", "')'"}, {"a)", "')'"}, {"a{3,2}", "m < n"}, {"a{2000}", "above"}, {"[^\\\\s\\\\S]", "matches no string"}, {"\\\\p{L}", "property"},
        {"\\\\ud800", "surrogate"}, {"\\\\q", "escape"}, {"*a", "nothing to repeat"},
        {"(?:(?:|){1000}){30}a[ab]{11}", "too complex"}, {"a[ab]{12}$", "states"}};
    int ok = 0;
    std::string miss;
    for (const auto &[pat, why] : refused) {
      json::Value s;
      json::parse(std::string(R"({"type":"string","pattern":")") + pat + "\"}", s);
      std::string err;
      if (!text::compile_json_constraint(s, false, cv, -1, err) && err.find(why) != std::string::npos) ++ok;
      else if (miss.empty()) miss = std::string(pat) + ": " + (err.empty() ? "compiled" : err);
    }
    expect(ok == static_cast<int>(refused.size()), label + ": an unsupported pattern is refused with a reason (" + std::to_string(ok) + " / " +
                                                       std::to_string(refused.size()) + ")" + (miss.empty() ? "" : "; " + miss));
    // schemas the pattern support refuses as a whole
    const std::vector<std::pair<std::string, const char *>> schemas = {
        {R"({"$ref":"#/$defs/x","pattern":"a","$defs":{"x":{"type":"string"}}})", "$ref"},
        {R"({"anyOf":[{"$ref":"#/$defs/x"}],"pattern":"a","$defs":{"x":{"type":"string"}}})", "$ref"},
        {R"({"anyOf":[{"type":"string","pattern":"b"}],"pattern":"a"})", "two different patterns"},
        {R"({"type":"string","pattern":"^abc$","maxLength":2})", "no string matches both"},
        {R"({"type":"string","pattern":"^(?:aa)+$","minLength":3,"maxLength":3})", "no string matches both"},
        {R"({"type":"string","pattern":"^a{1,3}$","minLength":4})", "no string matches both"},
        {R"({"type":"string","pattern":")" + std::string(5000, 'a') + R"("})", "longer than"},
        {[] {  // distinct patterns are capped per schema; a pattern next to enum counts too
           std::string a = R"({"anyOf":[)";
           for (int i = 0; i <= 128; ++i) a += (i ? "," : "") + std::string(R"({"enum":["a"],"pattern":"^a|)") + std::to_string(i) + "\"}";
           return a + "]}";
         }(),
         "different patterns"},
    };
    int sok = 0;
    std::string smiss;
    for (const auto &[sc, why] : schemas) {
      json::Value s;
      json::parse(sc, s);
      std::string err;
      if (!text::compile_json_constraint(s, false, cv, -1, err) && err.find(why) != std::string::npos) ++sok;
      else if (smiss.empty()) smiss = sc.substr(0, 120) + ": " + (err.empty() ? "compiled" : err);
    }
    expect(sok == static_cast<int>(schemas.size()), label + ": a schema whose patterns cannot apply (with $ref, two patterns, no string in bounds, too long / many) is refused with a reason (" +
                                                        std::to_string(sok) + " / " + std::to_string(schemas.size()) + ")" + (smiss.empty() ? "" : "; " + smiss));
    json::Value s;
    json::parse(R"({"type":"string","not":{"const":"x"}})", s);
    std::string err;
    expect(!text::compile_json_constraint(s, false, cv, -1, err) && err.find("'not'") != std::string::npos, label + ": not is still refused with a reason");
  }
  {  // compile cost: a short pattern with a huge unrolled repeat compiles or is refused fast, and the same pattern used
     // many times in a schema is compiled once
    const auto t0 = std::chrono::steady_clock::now();
    int done = 0;
    for (const char *pat : {"(?:(?:){1000}){90}a[ab]{11}", "(?:(?:|){1000}){30}a[ab]{11}", "(?:(?:a|){1000}){20}a[ab]{11}", "(?:.{1000}){100}",
                            "(?:(?:(?:(?:){1000}){1000}){1000}){1000}", "(?:(?:(?:(?:a{0}){1000}){1000}){1000}){1000}x"}) {
      json::Value s;
      json::parse(std::string(R"({"type":"string","pattern":")") + pat + "\"}", s);
      std::string err;
      text::compile_json_constraint(s, false, cv, -1, err);
      ++done;
    }
    std::string many = R"({"type":"object","properties":{)";
    for (int i = 0; i < 64; ++i) many += (i ? "," : "") + std::string("\"p") + std::to_string(i) + R"(":{"type":"string","pattern":"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$"})";
    json::Value ms;
    json::parse(many + "}}", ms);
    std::string merr;
    bool many_ok = text::compile_json_constraint(ms, false, cv, -1, merr) != nullptr;
    // the same pattern and length bounds on many properties: one length table (each alone is ~2M units of work)
    std::string same = R"({"type":"object","properties":{)";
    for (int i = 0; i < 40; ++i) same += (i ? "," : "") + std::string("\"q") + std::to_string(i) + R"(":{"type":"string","pattern":"^[a-z0-9]{0,500}$","maxLength":1000})";
    json::Value ss;
    json::parse(same + "}}", ss);
    std::string serr;
    const bool same_ok = text::compile_json_constraint(ss, false, cv, -1, serr) != nullptr;
    if (!same_ok) merr = serr;
    many_ok = many_ok && same_ok;
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    expect(done == 6 && many_ok && secs < 3.0, label + ": pathological patterns compile or are refused in bounded time, a repeated pattern compiles once (" +
                                                  std::to_string(secs) + " s" + (many_ok ? "" : "; " + merr) + ")");
  }
  {  // no reachable state is a dead end: random walks over the masks never meet an empty one before the value can end
     // (pattern + length bounds, escapes after the last character a pattern takes, a backslash mid-UTF-8)
    const std::vector<const char *> walks = {
        R"({"type":"string","pattern":"^a*b$","maxLength":3})",
        R"({"type":"string","pattern":"^(?:aa)*$","minLength":3,"maxLength":5})",
        R"({"type":"string","pattern":"^[a-c]+$","minLength":4})",
        R"({"type":"string","pattern":"^(?:ab|é)+x?$","minLength":2,"maxLength":4})",
        R"({"type":"string","pattern":"^abc$"})",
        R"({"type":"string","pattern":"^é{1,2}😀?$"})",
        R"({"type":"string","pattern":"^\\n\\t\"$"})",
        R"({"type":"string","pattern":"^[\\u0001-\\u0003]{2}$"})",
        R"({"anyOf":[{"type":"string","maxLength":3}],"pattern":"^x+y$"})",
        R"({"type":"object","properties":{"k":{"type":"string","pattern":"^[0-9]{2,}$","maxLength":3}},"required":["k"]})",
    };
    std::mt19937 rng(11);
    const int n_walks = timing ? 12 : 300;
    int ok = 0;
    std::string why;
    for (const char *sc : walks) {
      json::Value s;
      json::parse(sc, s);
      std::string err;
      const auto spec = text::compile_json_constraint(s, false, cv, -1, err);
      if (!spec) {
        if (why.empty()) why = std::string("compile ") + sc + ": " + err;
        continue;
      }
      bool good = true;
      for (int w = 0; w < n_walks && good; ++w) {
        auto k = spec->start();
        std::string text;
        for (int step = 0; step < 40; ++step) {
          const uint64_t *m = k->allowed();
          if (!m) {
            good = false;
            why = std::string("an offered token was refused after ") + text + " under " + sc;
            break;
          }
          std::vector<int32_t> offered;
          for (int64_t wd = 0; wd < (vocab + 63) / 64; ++wd)
            for (uint64_t bits = m[wd]; bits; bits &= bits - 1) {
              const int32_t id = static_cast<int32_t>(wd * 64 + __builtin_ctzll(bits));
              if (id != eos) offered.push_back(id);
            }
          if (offered.empty()) {
            if (!((m[eos >> 6] >> (eos & 63)) & 1)) {
              good = false;
              why = std::string("dead end after ") + text + " under " + sc;
            }
            break;
          }
          const int32_t t = offered[rng() % offered.size()];
          tok.decode_piece(t, text, false);
          k->accept(t);
        }
      }
      ok += good;
    }
    expect(ok == static_cast<int>(walks.size()), label + ": random walks over pattern masks never reach a dead end (" + std::to_string(ok) + " / " +
                                                     std::to_string(walks.size()) + ")" + (why.empty() ? "" : "; " + why));
    // the reviewed cases, by prefix: after "aaa no character keeps ^a*b$ within maxLength 3 (so the third a is refused),
    // and after "abc under ^abc$ a backslash is refused (no escape can continue)
    auto rejected_at = [&](const char *schema, const std::vector<int32_t> &ids) {
      json::Value s;
      json::parse(schema, s);
      std::string err;
      const auto spec = text::compile_json_constraint(s, false, cv, -1, err);
      return spec ? text::walk_constraint(*spec, ids).first_rejected : -2;
    };
    const char *amax = R"({"type":"string","pattern":"^a*b$","maxLength":3})";
    const char *abc = R"({"type":"string","pattern":"^abc$"})";
    bool cases = rejected_at(amax, tok.encode(R"("aa)")) < 0 && rejected_at(amax, tok.encode(R"("aaa)")) >= 0 && rejected_at(abc, tok.encode(R"("abc)")) < 0 &&
                 rejected_at(abc, tok.encode(R"("abc\)")) >= 0;
    if (tok.encode("é").size() == 2) {  // byte tokens: a backslash between the two bytes of é
      const auto e = tok.encode("é");
      const auto q = tok.encode("\"");
      const auto bs = tok.encode("\\");
      cases &= rejected_at(R"({"type":"string","pattern":"^é$"})", {q[0], e[0]}) < 0 && rejected_at(R"({"type":"string","pattern":"^é$"})", {q[0], e[0], bs[0]}) == 2;
    }
    expect(cases, label + ": a pattern's dead ends are refused at the byte that leads there (maxLength, a backslash after the last character / mid-UTF-8)");
  }
  // one anyOf branch per tool (the schema of tool_choice "required"): every branch is offered, or the list is refused
  for (const int tools : {32, 33, 256, 257}) {
    std::string branches;
    for (int i = 0; i < tools; ++i)
      branches += std::string(i ? "," : "") + R"({"properties":{"name":{"type":"string","enum":["tool_)" + std::to_string(i) + R"("]}},"required":["name"]})";
    json::Value s;
    json::parse(R"({"type":"array","items":{"type":"object","anyOf":[)" + branches + "]}}", s);
    std::string err;
    const auto spec = text::compile_json_constraint(s, false, cv, -1, err);
    if (tools > 256) {
      expect(!spec && err.find("anyOf") != std::string::npos, label + ": anyOf with " + std::to_string(tools) + " alternatives is refused with a reason");
      continue;
    }
    int offered = 0;
    for (int i = 0; spec && i < tools; ++i) {
      const auto r = text::walk_constraint(*spec, tok.encode(R"([{"name":"tool_)" + std::to_string(i) + R"("}])"));
      offered += r.first_rejected < 0 && r.complete;
    }
    expect(offered == tools, label + ": every one of " + std::to_string(tools) + " anyOf alternatives is offered (" + std::to_string(offered) + ")" + (spec ? "" : ": " + err));
  }
  // nested lists multiply: n objects, each with a name of n constants under a common prefix, keep n x n alternatives open.
  // All are offered, or the constraint fails with the reason; none is dropped unsaid
  for (const int n : {20, 32, 33}) {
    std::string outer;
    for (int i = 0; i < n; ++i) {
      std::string names;
      for (int j = 0; j < n; ++j) names += std::string(j ? "," : "") + R"({"const":"tool_)" + std::to_string(i) + "_" + std::to_string(j) + "\"}";
      outer += std::string(i ? "," : "") + R"({"type":"object","properties":{"name":{"anyOf":[)" + names + R"(]}},"required":["name"]})";
    }
    json::Value s;
    json::parse("{\"anyOf\":[" + outer + "]}", s);
    std::string err;
    const auto spec = text::compile_json_constraint(s, false, cv, -1, err);
    const std::string what = label + ": nested anyOf, " + std::to_string(n) + " x " + std::to_string(n);
    expect(spec != nullptr, what + " compiles " + err);
    if (!spec) continue;
    if (n * n > 1024) {
      auto c = spec->start();
      for (const int32_t id : tok.encode(R"({"name":"tool_)")) c->accept(id);
      const bool unconstrained = !c->allowed();
      expect(unconstrained && c->failed() && c->failure().find("1024") != std::string::npos, what + ": too many open at once, the constraint fails naming the limit");
      continue;
    }
    int offered = 0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        const auto r = text::walk_constraint(*spec, tok.encode(R"({"name":"tool_)" + std::to_string(i) + "_" + std::to_string(j) + R"("})"));
        offered += r.first_rejected < 0 && r.complete;
      }
    expect(offered == n * n, what + ": every name is offered (" + std::to_string(offered) + ")");
  }
  // a $ref that reaches itself before any value starts would be followed forever
  for (const char *text : {R"({"$ref":"#"})", R"({"anyOf":[{"$ref":"#"},{"type":"null"}]})",
                           R"({"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}},"type":"array","items":{"$ref":"#/$defs/a"}})"}) {
    json::Value s;
    json::parse(text, s);
    std::string err;
    expect(!text::compile_json_constraint(s, false, cv, -1, err) && err.find("$ref") != std::string::npos, label + ": refused with a reason: " + text);
  }
  {  // whitespace runs are capped (a greedy model cannot stall on spaces)
    json::Value s;
    json::parse(R"({"type":"object"})", s);
    std::string err;
    const auto spec = text::compile_json_constraint(s, false, cv, -1, err);
    expect(text::walk_constraint(*spec, tok.encode("{" + std::string(32, ' ') + "}")).first_rejected < 0 &&
               text::walk_constraint(*spec, tok.encode("{" + std::string(40, ' ') + "}")).first_rejected >= 0,
           label + ": 32 whitespace bytes in a run pass, 40 are refused");
  }
  {  // the constraint starts after the reasoning end token
    json::Value s;
    json::parse(R"(["a","b"])", s);
    std::string err;
    const int32_t think_end = tok.token_id("</think>");
    const auto spec = text::compile_json_constraint(s, true, cv, think_end, err);
    std::vector<int32_t> ids = tok.encode("free text ");
    ids.push_back(think_end);
    const auto tail = tok.encode("b");
    ids.insert(ids.end(), tail.begin(), tail.end());
    const auto r = text::walk_constraint(*spec, ids);
    std::vector<int32_t> bad_ids = ids;
    bad_ids.back() = tok.encode("c")[0];
    expect(think_end >= 0 && r.first_rejected < 0 && r.complete && text::walk_constraint(*spec, bad_ids).first_rejected >= 0,
           label + ": a thinking chat is free until </think>, then constrained");
  }
  {  // no whitespace before the root value after </think>:
     // the first mask after </think> offers "{" but not "\n\n" / "\n" / " "
    json::Value s;
    json::parse(R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})", s);
    std::string err;
    const int32_t think_end = tok.token_id("</think>");
    const auto spec = text::compile_json_constraint(s, false, cv, think_end, err);
    std::vector<int32_t> ids = tok.encode("let me think");
    ids.push_back(think_end);
    auto k = spec->start();
    for (int32_t t : ids) k->accept(t);
    const uint64_t *m = k->allowed();
    auto offered = [&](const std::string &text) {
      const auto t = tok.encode(text);
      return m && t.size() == 1 && ((m[t[0] >> 6] >> (t[0] & 63)) & 1);
    };
    std::vector<int32_t> good = ids, bad = ids;
    for (int32_t t : tok.encode(R"({"city": "Paris"})")) good.push_back(t);
    for (int32_t t : tok.encode("\n\n{\"city\": \"Paris\"}")) bad.push_back(t);
    const auto rg = text::walk_constraint(*spec, good), rb = text::walk_constraint(*spec, bad);
    expect(offered("{") && !offered("\n\n") && !offered("\n") && !offered(" ") && rg.first_rejected < 0 && rg.complete && rb.first_rejected >= 0,
           label + ": after </think> the JSON starts at once (\"{\" offered, no whitespace before the root value)");
  }
  if (timing) {
    // mask cost on this vocabulary: a fresh schema, every state computed once, then cached
    json::Value s;
    json::parse(R"({"type":"object","properties":{"title":{"type":"string"},"year":{"type":"integer"},"tags":{"type":"array","items":{"type":"string"}}},"required":["title","year","tags"]})", s);
    std::string err;
    const auto spec = text::compile_json_constraint(s, false, cv, -1, err);
    const auto ids = tok.encode(R"({"title": "The quick brown fox jumps over the lazy dog", "year": 1999, "tags": ["animals", "classic", "pangram"]})");
    const auto t0 = std::chrono::steady_clock::now();
    const auto r1 = text::walk_constraint(*spec, ids);
    const double cold = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const auto t1 = std::chrono::steady_clock::now();
    const auto r2 = text::walk_constraint(*spec, ids);
    const double warm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    std::printf("%s: %zu-token document: %d states computed in %.1f ms (%.2f ms each); again, cached: %.2f ms (%d computed)\n", label.c_str(), ids.size(),
                r1.masks_computed, cold, r1.masks_computed ? cold / r1.masks_computed : 0.0, warm, r2.masks_computed);
    // the same with omp's bash tool schema (a pattern: no plain-string shortcut inside "name")
    json::parse(R"({"type":"object","properties":{"command":{"type":"string"},"name":{"type":"string","pattern":"^(?:\\s*|[A-Za-z0-9][A-Za-z0-9._-]{0,47})$"}},"required":["command"]})", s);
    const auto t2 = std::chrono::steady_clock::now();
    const auto ps = text::compile_json_constraint(s, false, cv, -1, err);
    const double compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();
    const auto pids = tok.encode(R"({"command": "npm run dev -- --port 5173", "name": "frontend-dev.server_01"})");
    const auto t3 = std::chrono::steady_clock::now();
    const auto r3 = ps ? text::walk_constraint(*ps, pids) : text::WalkResult{};
    const double pat_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t3).count();
    std::printf("%s: pattern schema compiled in %.2f ms; %zu-token document: %d states computed in %.1f ms (%.2f ms each)\n", label.c_str(), compile_ms, pids.size(),
                r3.masks_computed, pat_ms, r3.masks_computed ? pat_ms / r3.masks_computed : 0.0);
  }
  (void)computed;
}

// Alternatives that multiply through shared $defs are matched once each.
void test_schema_unions(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto cv = text::ConstraintVocab::build(tok, kVocab, {tok.token_id("<|im_end|>")});
  const auto compiled = [&](const std::string &schema) {
    json::Value s;
    err.clear();
    json::parse(schema, s);
    return text::compile_json_constraint(s, false, cv, -1, err);
  };
  const auto takes = [&](const std::shared_ptr<const core::ConstraintSpec> &spec, const char *doc) {
    const auto w = text::walk_constraint(*spec, tok.encode(doc));
    return w.first_rejected < 0 && w.complete;
  };
  // five levels of eight references each: 8^5 paths to one string
  std::string nested = R"({"$defs":{)";
  for (int i = 0; i < 5; ++i) {
    nested += std::string(i ? "," : "") + "\"a" + std::to_string(i) + "\":{\"anyOf\":[";
    for (int w = 0; w < 8; ++w) nested += std::string(w ? "," : "") + (i < 4 ? "{\"$ref\":\"#/$defs/a" + std::to_string(i + 1) + "\"}" : R"({"type":"string"})");
    nested += "]}";
  }
  const auto t0 = std::chrono::steady_clock::now();
  const auto deep = compiled(nested + R"(},"$ref":"#/$defs/a0"})");
  const bool deep_ok = deep && takes(deep, R"("ab")") && !takes(deep, "1");
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  expect(deep_ok && ms < 200, "structured output: five levels of anyOf over shared $defs are matched once each (" + std::to_string(ms) + " ms)");
  const auto list = compiled(R"({"$defs":{"n":{"type":"object","properties":{"next":{"anyOf":[{"$ref":"#/$defs/n"},{"type":"null"}]}},"required":["next"]}},"$ref":"#/$defs/n"})");
  expect(list && takes(list, R"({"next":{"next":null}})"), "structured output: recursion through a property is unchanged");
}

// The schema rules neither grammar enforces are found where the document can reach them, and nowhere else.
void test_unenforced_schema_rule() {
  const auto rule = [](const char *text) {
    json::Value s;
    return json::parse(text, s) ? text::unenforced_schema_rule(s) : std::string("bad test schema");
  };
  int found = 0, total = 0;
  for (const char *s : {R"({"not":{}})", R"({"if":{},"then":{}})", R"({"if":{},"else":{}})", R"({"allOf":[{},{}]})", R"({"properties":{"a":{"not":{}}}})", R"({"items":{"not":{}}})",
                        R"({"prefixItems":[{},{"not":{}}]})", R"({"anyOf":[{},{"not":{}}]})", R"({"oneOf":[{"not":{}}]})", R"({"allOf":[{"not":{}}]})", R"({"additionalProperties":{"not":{}}})",
                        R"({"patternProperties":{"^a":{"not":{}}}})", R"({"propertyNames":{"not":{}}})", R"({"$ref":"#/$defs/x","$defs":{"x":{"not":{}}}})",
                        R"({"$ref":"#/$defs/a~1b","$defs":{"a/b":{"not":{}}}})", R"({"items":{"$ref":"#/anyThing/1"},"anyThing":[0,{"not":{}}]})", R"({"enum":[1],"not":{}})"})
    ++total, found += !rule(s).empty();
  expect(found == total, "schema rules that cannot be enforced are found (" + std::to_string(found) + " / " + std::to_string(total) + ")");
  std::string wrong;
  for (const char *s : {"true", "{}", R"({"if":{}})", R"({"then":{}})", R"({"allOf":[{"type":"string"}]})", R"({"properties":{"not":{"type":"string"},"if":{},"then":{}}})", R"({"const":{"not":1}})",
                        R"({"enum":[{"not":1,"allOf":[1,2]}]})", R"({"type":"string","default":{"not":1}})", R"({"$defs":{"unused":{"not":{}}},"type":"string"})",
                        R"({"$ref":"#"})", R"({"$defs":{"n":{"properties":{"next":{"$ref":"#/$defs/n"}}}},"$ref":"#/$defs/n"})", R"({"$ref":"#/nowhere/5"})", R"({"$ref":"http://x/y"})",
                        R"({"type":"string","pattern":"^a$"})"})
    if (const std::string f = rule(s); !f.empty()) wrong += std::string(" ") + s + " -> " + f;
  expect(wrong.empty(), "schemas without such a rule are left alone, names and data that look like one included" + wrong);
  wrong.clear();
  for (const auto &[text, want] : {std::pair<const char *, bool>{R"({"type":"integer","minimum":1})", true}, {R"({"type":"number","exclusiveMaximum":1.5})", true},
                                   {R"({"type":["integer","null"],"maximum":3})", true}, {R"({"type":"array","items":{"type":"object","properties":{"n":{"type":"integer","maximum":9}}}})", true},
                                   {R"({"anyOf":[{"type":"string"},{"type":"integer","minimum":0}]})", true}, {R"({"$ref":"#/$defs/p","$defs":{"p":{"type":"number","minimum":0}}})", true},
                                   {R"({"type":"integer"})", false}, {R"({"type":"string","minimum":1})", false}, {R"({"type":"object","properties":{"minimum":{"type":"integer"}}})", false},
                                   {R"({"$defs":{"p":{"type":"number","minimum":0}},"type":"number"})", false}, {R"({"type":"integer","enum":[1,2],"minimum":1})", false}}) {
    json::Value s;
    if (!json::parse(text, s) || text::has_number_limits(s) != want) wrong += std::string(" ") + text;
  }
  expect(wrong.empty(), "schemas that limit a number are found" + wrong);
}

// xgrammar (regex, EBNF / Lark grammars, structural tags, the JSON schemas the native grammar refuses): the same walks.
// Skipped (one line) in a build without it.
void xgrammar_cases(const text::Tokenizer &tok, int64_t vocab, int32_t eos, const std::string &label, bool timing) {
  if (!text::xgrammar_available()) {
    std::printf("%s: built without xgrammar, its cases skipped\n", label.c_str());
    return;
  }
  std::string err;
  std::vector<int32_t> markup;
  for (const char *mk : {"<think>", "</think>", "<tool_call>", "</tool_call>"})
    if (const int32_t id = tok.token_id(mk); id >= 0 && tok.is_special(id)) markup.push_back(id);
  const auto xv = text::XgrammarVocab::build(tok, vocab, {eos}, markup, err);
  expect(xv != nullptr, label + ": xgrammar vocabulary built (" + err + ")");
  if (!xv) return;
  using K = text::XgrammarKind;
  struct Case {
    K kind;
    const char *src;
    std::vector<const char *> good, bad;
  };
  const std::vector<Case> cases = {
      {K::regex, R"([A-Z]{3}-[0-9]{4})", {"ABC-1234", "ZZZ-0000"}, {"AB-1234", "ABC-12345", "abc-1234", " ABC-1234"}},
      {K::regex, R"((yes|no|maybe)\.)", {"yes.", "maybe."}, {"yes", "nope.", "yes.."}},
      {K::grammar, R"(root ::= "SELECT " column " FROM " table " WHERE " column " = " number
column ::= "name" | "email"
table ::= "users" | "orders"
number ::= [0-9]+)",
       {"SELECT name FROM users WHERE email = 42"}, {"SELECT id FROM users WHERE email = 42", "SELECT name FROM users", "select name FROM users WHERE email = 1"}},
      {K::grammar, R"g(root ::= expr
expr ::= term (("+" | "-") term)*
term ::= [0-9]+ | "(" expr ")")g",
       {"1+2", "(1+2)-(3-(4+5))", "42"}, {"(1+2", "1++2", "()", "1+"}},
      {K::grammar, R"(start: ANSWER
ANSWER: "yes" | "no")", {"yes", "no"}, {"maybe", "yesno"}},
      {K::json_schema, R"({"type":"object","properties":{"code":{"type":"string","pattern":"^[a-z]{2}[0-9]$"}},"required":["code"]})",
       {R"({"code": "ab1"})", R"({"code":"zz9"})"}, {R"({"code": "AB1"})", R"({"code": "abc"})", R"({})"}},
      {K::structural_tag,
       R"({"type":"structural_tag","format":{"type":"triggered_tags","triggers":["<f>"],"tags":[{"type":"tag","begin":"<f>","content":{"type":"json_schema","json_schema":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}},"end":"</f>"}]}})",
       {"just text", "call <f>{\"a\": 1}</f> done"}, {"call <f>{\"a\": \"x\"}</f>", "call <f>{\"b\": 1}</f>"}},
      {K::structural_tag,  // the older form
       R"({"structures":[{"begin":"<f>","schema":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]},"end":"</f>"}],"triggers":["<f>"]})",
       {"x <f>{\"a\": 2}</f>"}, {"x <f>{\"a\": true}</f>"}},
  };
  int good = 0, good_total = 0, bad = 0, bad_total = 0;
  std::string fails;
  for (const auto &c : cases) {
    const auto spec = text::compile_xgrammar_constraint(*xv, c.kind, c.src, -1, err);
    if (!spec) {
      fails += std::string(" [") + text::xgrammar_kind_name(c.kind) + " did not compile: " + err + "]";
      good_total += static_cast<int>(c.good.size());
      bad_total += static_cast<int>(c.bad.size());
      continue;
    }
    for (const char *d : c.good) {
      ++good_total;
      const auto r = text::walk_xgrammar(*spec, tok.encode(d));
      if (r.first_rejected < 0 && r.complete) ++good;
      else fails += std::string(" [good ") + d + ": rejected at " + std::to_string(r.first_rejected) + (r.complete ? "" : ", incomplete") + "]";
    }
    for (const char *d : c.bad) {
      ++bad_total;
      const auto r = text::walk_xgrammar(*spec, tok.encode(d));
      if (r.first_rejected >= 0 || !r.complete) ++bad;
      else fails += std::string(" [bad accepted: ") + d + "]";
    }
  }
  expect(good == good_total && bad == bad_total, label + ": xgrammar " + std::to_string(good) + "/" + std::to_string(good_total) + " valid documents walk, " +
                                                     std::to_string(bad) + "/" + std::to_string(bad_total) + " invalid refused" + fails);
  {  // the tool-call tag (XEN_TOOL_GRAMMAR): a Qwen XML call is one of the offered tools with its parameters' types
    json::Value tools;
    json::parse(R"([{"type":"function","function":{"name":"click","parameters":{"type":"object","properties":{"x":{"type":"integer"},"y":{"type":"integer"}},"required":["x","y"]}}},
                    {"type":"function","function":{"name":"type_text","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}}])",
                tools);
    const json::Value tag = text::open_chat_format("qwen4")->tool_call_grammar(tools, true);
    {  // a tool's arguments schema: always an object (missing, empty, untyped), a typed one as sent
      auto schema = [](const char *tool) {
        json::Value t;
        json::parse(tool, t);
        return json::dump(text::tool_arguments_schema(t));
      };
      const std::string none = schema(R"({"type":"function","function":{"name":"f"}})"), empty = schema(R"({"function":{"name":"f","parameters":{}}})"),
                        untyped = schema(R"({"function":{"name":"f","parameters":{"properties":{"a":{"type":"string"}}}}})"),
                        typed = schema(R"({"function":{"name":"f","parameters":{"type":"object","properties":{"a":{"type":"string"}}}}})");
      expect(none == empty && none.find("\"type\":\"object\"") != std::string::npos && untyped.find("\"type\":\"object\"") != std::string::npos &&
                 typed.find("\"a\"") != std::string::npos,
             label + ": tool arguments schema: missing / empty / untyped parameters are an object (" + none + " " + untyped + ")");
    }
    std::string terr;
    const auto ts = tag.is_object() ? text::compile_xgrammar_constraint(*xv, K::structural_tag, json::dump(tag), -1, terr) : nullptr;
    const char *call = "<tool_call>\n<function=click>\n<parameter=x>\n5\n</parameter>\n<parameter=y>\n7\n</parameter>\n</function>\n</tool_call>";
    const std::pair<std::string, bool> texts[] = {  // (text, valid)
        {"Just text.", true},
        {std::string("Clicking.\n") + call, true},
        {"<tool_call>\n<function=type_text>\n<parameter=text>\nhello world\n</parameter>\n</function>\n</tool_call>", true},
        {"<tool_call>\n<function=left_click>\n<parameter=x>\n5\n</parameter>\n</function>\n</tool_call>", false},
        {"<tool_call>\n<function=click>\n<parameter=x>\nfive\n</parameter>\n<parameter=y>\n7\n</parameter>\n</function>\n</tool_call>", false},
        {"<tool_call>\n<function=click>\n<parameter=x>\n5\n</parameter>\n</function>\n</tool_call>", false},
        {"<tool_call>\n<function=click>\n<parameter=dx>\n5\n</parameter>\n<parameter=y>\n7\n</parameter>\n</function>\n</tool_call>", false}};
    int ok_good = 0, ok_bad = 0;
    std::string why;
    for (const auto &[d, valid] : texts)
      if (ts) {
        const auto w = text::walk_xgrammar(*ts, tok.encode(d));
        if ((w.first_rejected < 0) == valid) ++(valid ? ok_good : ok_bad);
        else why += std::string(valid ? " [valid refused at " + std::to_string(w.first_rejected) : " [malformed accepted") + ": " + d.substr(0, 60) + "]";
      }
    expect(ts && ok_good == 3 && ok_bad == 4, label + ": tool-call tag: " + std::to_string(ok_good) + "/3 valid texts and calls walk, " + std::to_string(ok_bad) +
                                                  "/4 malformed calls refused (unknown tool, wrong type, missing parameter, unknown parameter)" + (ts ? why : " [" + terr + "]"));
    {  // strict: optional parameters in any place, none lost to the schema's order; the required ones still all there
      json::Value run;
      json::parse(R"([{"type":"function","function":{"name":"run","parameters":{"type":"object","$defs":{"m":{"type":"object","additionalProperties":{"type":"string"}}},
                      "properties":{"command":{"type":"string"},"timeout":{"type":"integer"},"env":{"$ref":"#/$defs/m"},"mode":{"type":"string","enum":["a","b"]}},"required":["command","mode"]}}},
                      {"type":"function","function":{"name":"now"}}])", run);
      const auto rs = text::compile_xgrammar_constraint(*xv, K::structural_tag, json::dump(text::open_chat_format("qwen4")->tool_call_grammar(run, true, true)), -1, terr);
      const std::string cmd = "<parameter=command>\nmake test\n</parameter>\n", to = "<parameter=timeout>\n300\n</parameter>\n", env = "<parameter=env>\n{\"CI\": \"1\"}\n</parameter>\n",
                        mode = "<parameter=mode>\na\n</parameter>\n", tagged = "<parameter=command>\necho '<b>x</parameter>' done\n</parameter>\n";
      auto made = [](const std::string &ps) { return "<tool_call>\n<function=run>\n" + ps + "</function>\n</tool_call>"; };
      const std::pair<std::string, bool> rtexts[] = {{made(cmd + mode), true}, {made(cmd + to + env + mode), true}, {made(cmd + env + to + mode), true}, {made(cmd + mode + env + to), true},
                                                     {made(env + cmd + mode + to), true}, {made(tagged + mode), true}, {"<tool_call>\n<function=now>\n</function>\n</tool_call>", true},
                                                     {made(cmd + mode) + "\nLooks right.\n</think>\n\n" + made(cmd + mode), true},  // an example in the reasoning, then the call
                                                     {made(cmd), false}, {made(cmd + env + to), false}, {made(mode), false},
                                                     {made(cmd + "<parameter=timeout>\nsoon\n</parameter>\n" + mode), false}, {made(cmd + "<parameter=mode>\nc\n</parameter>\n"), false},
                                                     {made(cmd + mode + "<parameter=cwd>\n/\n</parameter>\n"), false}, {made(cmd + mode + "<parameter=env>\n{\"CI\": 1}\n</parameter>\n"), false}};
      int right = 0;
      std::string rwhy;
      for (const auto &[d, valid] : rtexts) {
        const bool walks = rs && text::walk_xgrammar(*rs, tok.encode(d)).first_rejected < 0;
        if (walks == valid) ++right;
        else rwhy += std::string(valid ? " [refused: " : " [accepted: ") + d.substr(20) + "]";
      }
      expect(rs && right == static_cast<int>(std::size(rtexts)), label + ": strict tool call: optional parameters in any place, required ones kept, " + std::to_string(right) + "/" +
                                                                   std::to_string(std::size(rtexts)) + " texts judged right" + (rs ? rwhy : " [" + terr + "]"));
      // a raw value: refused where the format's own parser would end it early, so no accepted call loses text
      const std::string cut = "<parameter=command>\necho '</function>'\n</parameter>\n", opened = "<parameter=command>\necho '<parameter=x>'\n</parameter>\n";
      std::string got;
      for (const char *format : {"qwen4", "qwen38"}) {
        const auto spec = text::compile_xgrammar_constraint(*xv, K::structural_tag, json::dump(text::open_chat_format(format)->tool_call_grammar(run, true, true)), -1, terr);
        for (const std::string &p : {cmd, tagged, cut, opened}) got += spec && text::walk_xgrammar(*spec, tok.encode(made(p + mode))).first_rejected < 0 ? '1' : '0';
      }
      expect(got == "11011000", label + ": strict tool call: a raw value ends where each format's parser ends it (" + got + ")");
    }
    {  // both levels: an argument may quote whole calls; strict: names beyond the schema where it allows them
      json::Value more;
      json::parse(R"([{"type":"function","function":{"name":"w","parameters":{"type":"object","properties":{"text":{"type":"string"},"n":{"type":"integer"}},"required":["text"],"additionalProperties":{"type":"string"}}}}])", more);
      auto made = [](const std::string &ps) { return "<tool_call>\n<function=w>\n" + ps + "</function>\n</tool_call>"; };
      const std::string plain = made("<parameter=text>\n1\n</parameter>\n"), n = "<parameter=n>\n5\n</parameter>\n", x = "<parameter=x>\ny\n</parameter>\n";
      const std::string quoting = "<parameter=text>\nA `<tool_call>`:\n" + plain + "\nand `<tool_call>` again.\n</parameter>\n", open = "<parameter=text>\n<tool_call>\n<function=N>\nand so on\n</parameter>\n";
      const std::tuple<std::string, bool, bool> cases[] = {{made(quoting), true, true}, {made(quoting + n) + "\n" + plain, true, true}, {made(open) + "\n" + plain, true, true},  // (text, syntax, strict)
                                                           {made(x + "<parameter=text>\n1\n</parameter>\n" + x + n), true, true}, {made(x + n), true, false},
                                                           {made("<parameter=text>\n1\n</parameter>\n<parameter=n>\nz\n</parameter>\n"), true, false},
                                                           {made("<parameter=text>\n1\n</parameter>\n<parameter=nn>\nz\n</parameter>\n<parameter=te>\nz\n</parameter>\n"), true, true}};
      int right = 0;
      std::string qwhy;
      for (const char *format : {"qwen4", "qwen38"})
        for (const bool strict : {false, true}) {
          const auto spec = text::compile_xgrammar_constraint(*xv, K::structural_tag, json::dump(text::open_chat_format(format)->tool_call_grammar(more, true, strict)), -1, terr);
          if (!spec) qwhy += " [" + terr + "]";
          for (const auto &[d, syntax_ok, strict_ok] : cases) {
            const bool walks = spec && text::walk_xgrammar(*spec, tok.encode(d)).first_rejected < 0;
            if (walks == (strict ? strict_ok : syntax_ok)) ++right;
            else qwhy += std::string(" [") + format + (strict ? " strict" : " syntax") + (walks ? " accepted: " : " refused: ") + d.substr(0, 90) + "]";
          }
        }
      expect(right == 28, label + ": tool-call grammar: quoted calls and further names, " + std::to_string(right) + "/28 judged right" + qwhy);
    }
    {  // a "</parameter>" line in a value: Qwen4's parser keeps one that text follows; a '<' there stays the call's
      auto made = [](const std::string &v) { return "<tool_call>\n<function=type_text>\n<parameter=text>\n" + v + "\n</parameter>\n</function>\n</tool_call>"; };
      const std::tuple<std::string, bool, bool> cases[] = {{made("one\n</parameter>\ntwo"), true, false},  // (text, qwen4, qwen38)
                                                           {made("one\n</parameter>\ntwo\n</parameter>\n```\n" + made("x") + "\nend"), true, false},
                                                           {made("one\n</parameter>\n</tool_call>"), false, false},
                                                           {made("one\n</parameter>\n\ntwo"), false, false},
                                                           {made("one\n</parameter>\n<b>"), false, false}};
      int right = 0;
      std::string lwhy;
      for (const char *format : {"qwen4", "qwen38"})
        for (const bool strict : {false, true}) {
          const auto spec = text::compile_xgrammar_constraint(*xv, K::structural_tag, json::dump(text::open_chat_format(format)->tool_call_grammar(tools, true, strict)), -1, terr);
          if (!spec) lwhy += " [" + terr + "]";
          for (const auto &[d, qwen4_ok, qwen38_ok] : cases) {
            const bool walks = spec && text::walk_xgrammar(*spec, tok.encode(d)).first_rejected < 0;
            if (walks == (std::string_view(format) == "qwen4" ? qwen4_ok : qwen38_ok)) ++right;
            else lwhy += std::string(" [") + format + (strict ? " strict" : " syntax") + (walks ? " accepted: " : " refused: ") + d.substr(46, 60) + "]";
          }
        }
      expect(right == 20, label + ": tool-call grammar: a </parameter> line in a value, " + std::to_string(right) + "/20 judged right" + lwhy);
    }
    {  // strict: a schema in variants (anyOf / oneOf / allOf / $ref at its top level): each keeps its own required set
      json::Value v;
      json::parse(R"([{"type":"function","function":{"name":"either","parameters":{"type":"object","properties":{"path":{"type":"string"},"url":{"type":"string"},"n":{"type":"integer"}},"anyOf":[{"required":["path"]},{"required":["url"]}]}}},
                      {"type":"function","function":{"name":"kind","parameters":{"type":"object","properties":{"k":{"type":"string"}},"required":["k"],"oneOf":[
                        {"properties":{"k":{"const":"a"},"x":{"type":"integer"}},"required":["x"]},{"$ref":"#/$defs/b"}],
                        "$defs":{"b":{"allOf":[{"properties":{"k":{"const":"b"}}},{"properties":{"y":{"type":"string"},"z":{"type":"integer"}},"required":["y"]}]}}}}}])", v);
      auto made = [](const char *f, std::initializer_list<std::pair<const char *, const char *>> ps) {
        std::string t = std::string("<tool_call>\n<function=") + f + ">\n";
        for (const auto &[k, x] : ps) t += std::string("<parameter=") + k + ">\n" + x + "\n</parameter>\n";
        return t + "</function>\n</tool_call>";
      };
      const std::pair<std::string, bool> vtexts[] = {{made("either", {{"path", "a"}}), true}, {made("either", {{"n", "1"}, {"url", "u"}}), true}, {made("either", {{"url", "u"}, {"n", "1"}, {"path", "a"}}), true},
                                                     {made("either", {{"n", "1"}}), false}, {made("kind", {{"k", "a"}, {"x", "1"}}), true}, {made("kind", {{"k", "b"}, {"z", "2"}, {"y", "t"}}), true},
                                                     {made("kind", {{"k", "a"}, {"y", "t"}}), false}, {made("kind", {{"k", "b"}, {"z", "2"}}), false}, {made("kind", {{"k", "c"}, {"x", "1"}}), false}};
      const auto spec = text::compile_xgrammar_constraint(*xv, K::structural_tag, json::dump(text::open_chat_format("qwen4")->tool_call_grammar(v, true, true)), -1, terr);
      int right = 0;
      std::string vwhy;
      for (const auto &[d, valid] : vtexts) {
        const bool walks = spec && text::walk_xgrammar(*spec, tok.encode(d)).first_rejected < 0;
        if (walks == valid) ++right;
        else vwhy += std::string(valid ? " [refused: " : " [accepted: ") + d + "]";
      }
      expect(right == static_cast<int>(std::size(vtexts)), label + ": strict tool call: schemas in variants, " + std::to_string(right) + "/" + std::to_string(std::size(vtexts)) + " judged right" + (spec ? vwhy : " [" + terr + "]"));
    }
    // syntax (the XEN_TOOL_GRAMMAR default): any name and any values pass, so a client still sees them; broken markup does not
    const json::Value stag = text::open_chat_format("qwen4")->tool_call_grammar(tools, true, false);
    const auto ss = stag.is_object() ? text::compile_xgrammar_constraint(*xv, K::structural_tag, json::dump(stag), -1, terr) : nullptr;
    const std::pair<std::string, bool> stexts[] = {  // (text, walks)
        {"Just text.", true},
        {std::string("Clicking.\n") + call, true},
        {"<tool_call>\n<function=left_click>\n<parameter=x>\n5\n</parameter>\n</function>\n</tool_call>", true},
        {"<tool_call>\n<function=click>\n<parameter=x>\nfive\n</parameter>\n<parameter=dx>\n<b>7</b>\n</parameter>\n</function>\n</tool_call>", true},
        {"<tool_call>\n<function=noargs>\n</function>\n</tool_call>", true},
        {"<tool_call>\n<function=click>\n<param x>\n5\n</param>\n</function>\n</tool_call>", false},
        {"<tool_call>\n<function=>\n</function>\n</tool_call>", false},
        {"<tool_call>\n{\"name\": \"click\", \"arguments\": {}}\n</tool_call>", false},
        {"<tool_call><function=click>\n</function>\n</tool_call>", false},
        {"<tool_call>\n<function=click\n<parameter=x>\n5\n</parameter>\n</function>\n</tool_call>", false}};
    int s_good = 0, s_bad = 0;
    std::string swhy;
    for (const auto &[d, valid] : stexts)
      if (ss) {
        const auto w = text::walk_xgrammar(*ss, tok.encode(d));
        if ((w.first_rejected < 0) == valid) ++(valid ? s_good : s_bad);
        else swhy += std::string(valid ? " [walking text refused at " + std::to_string(w.first_rejected) : " [broken markup accepted") + ": " + d.substr(0, 60) + "]";
      }
    expect(ss && s_good == 5 && s_bad == 5, label + ": tool-call syntax tag: " + std::to_string(s_good) + "/5 texts and calls (any name, any values) walk, " +
                                                std::to_string(s_bad) + "/5 broken markups refused (a JSON-style call and other spacing too)" + (ss ? swhy : " [" + terr + "]"));
  }
  {  // Muse's tool grammar follows the reply's messages: a header names self, commentary, user or an offered tool
    json::Value tl;
    json::parse(R"([{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"mode":{"type":"integer"},"kind":{"type":"string","enum":["a","b"]}},"required":["path","content"],"additionalProperties":false}}},
                    {"type":"function","function":{"name":"now"}}])", tl);
    auto P = [](const std::string &k, const std::string &v) { return "<atem:parameter name=\"" + k + "\">" + v + "</atem:parameter>\n"; };
    auto C = [](const std::string &n, const std::string &b) {
      return " to=" + n + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + n + "\">\n" + b + "</atem:invoke>\n</atem:function_calls>";
    };
    const std::string next = "<|eom|><|start|>assistant", self = " to=self<|message|>Plan <atem:invoke name=\"x\"> to=foo." + next,
                      two = P("path", "a") + P("content", "x < y </b>\n"),
                      quote = "See\n<atem:function_calls>\n<atem:invoke name=\"demo\">\n" + P("m", "1") + "</atem:invoke>\n</atem:function_calls>\ndone";
    // the markers are special tokens; this vocabulary has others in their places
    const int32_t message = tok.token_id("<|im_start|>");
    const auto mapped = [](std::string x) {
      for (const auto &[from, to] : {std::pair<std::string, std::string>{"<|message|>", "<|im_start|>"}, {"<|eom|>", "<|vision_start|>"}, {"<|start|>", "<|vision_end|>"}, {"[^ems<]", "[^iv<]"}})  // the last: their first letters
        for (size_t at; (at = x.find(from)) != std::string::npos;) x.replace(at, from.size(), to);
      return x;
    };
    std::string e;
    const auto mv = text::XgrammarVocab::build(tok, vocab, {eos}, {message, tok.token_id("<|vision_start|>"), tok.token_id("<|vision_end|>")}, e);
    if (!mv) return expect(false, label + ": Muse's markers in the vocabulary [" + e + "]");
    struct Case { std::string text; bool syntax, strict; };
    const Case cases[] = {{" to=user<|message|>Hi, to=bash <b>", true, true},
                          {self + " to=user<|message|>Hi", true, true},
                          {self + C("write", two), true, true},
                          {C("now", "") + next + C("write", two), true, true},
                          {C("write", P("mode", "420") + P("path", "a") + P("kind", "b") + P("content", "c")), true, true},
                          {C("write", P("path", "a") + P("content", quote) + P("mode", "1")) + next + " to=user<|message|>ok", true, true},
                          {self + C("bash", ""), false, false},
                          {C("write.write", two), false, false},
                          {" to=now<|message|><atem:function_calls>\n<atem:invoke name=\"write\">\n", false, false},
                          {" to=write<|message|>{\"path\": 1}", false, false},
                          {C("write", P("path", "a") + "oops"), false, false},
                          {C("write", P("path", "a")), true, false},
                          {C("write", two + P("mode", "abc")), true, false},
                          {C("write", two + P("kind", "z")), true, false},
                          {C("write", two + P("file", "z")), true, false}};
    int right = 0;
    std::string why;
    for (const bool strict : {false, true}) {
      const auto spec = text::compile_xgrammar_constraint(*mv, K::structural_tag, mapped(json::dump(text::open_chat_format("muse_glimmer")->tool_call_grammar(tl, true, strict))), -1, e);
      for (const Case &c : cases) {
        const auto w = spec ? text::walk_xgrammar(*spec, tok.encode(mapped(c.text))) : text::XgrammarWalk{};
        if (spec && (w.first_rejected < 0 && w.complete) == (strict ? c.strict : c.syntax)) ++right;
        else why += std::string(strict ? " [strict " : " [syntax ") + c.text.substr(0, 70) + ": " + std::to_string(w.first_rejected) + "]";
      }
    }
    expect(right == 2 * static_cast<int>(std::size(cases)), label + ": Muse tool grammar: " + std::to_string(right) + "/" + std::to_string(2 * std::size(cases)) + " replies judged right" + why + " [" + e + "]");
    {  // a marker is its token, not the same characters in ordinary ones
      const auto spec = text::compile_xgrammar_constraint(*mv, K::structural_tag, mapped(json::dump(text::open_chat_format("muse_glimmer")->tool_call_grammar(tl, true, false))), -1, e);
      std::vector<int32_t> ids = tok.encode(" to=user");
      const size_t n = ids.size();
      for (const int32_t t : tok.encode_data(mapped("<|message|>Hi"))) ids.push_back(t);
      const auto w = spec ? text::walk_xgrammar(*spec, ids) : text::XgrammarWalk{};
      expect(spec && w.first_rejected == static_cast<int>(n), label + ": Muse, a marker spelled out in ordinary tokens is refused (at " + std::to_string(w.first_rejected) + " of " + std::to_string(n) + ")");
    }
    {  // the rules of a string: null among the choices, a length, a pattern tied to both ends (others are not enforced)
      struct Rule { const char *schema; std::vector<const char *> good, bad; };
      const Rule rules[] = {{R"({"type":["string","null"],"enum":["red",null]})", {"red", "null"}, {"blue", "", "redd"}},
                            {R"({"type":"string","maxLength":4})", {"", "a", "a<b>", "\u00e4\u00f6\u00fc\u4e16", "</b>"}, {"abcde", "\u00e4\u00f6\u00fc\u4e16x"}},
                            {R"({"type":"string","minLength":2,"maxLength":2})", {"DE", "\U0001F600\U0001F600"}, {"D", "DEU", ""}},
                            {R"({"type":"string","maxLength":5})", {"abcde", "abcdef"}, {}},
                            {R"({"type":"string","pattern":"^.{1,200}$"})", {"", "x"}, {}},
                            {R"({"type":"string","maxLength":100000})", {"abc", "see <atem:invoke name=\"x\"> there"}, {}},
                            {R"({"type":"string","pattern":"^[A-Z]{2}-\\d+$"})", {"AB-1", "XY-2024"}, {"ab-1", "AB-", "AB-1x", "xAB-1"}},
                            {R"({"type":"string","pattern":"^(?:a|b)\\$$"})", {"a$", "b$"}, {"a", "c$"}},
                            {R"({"type":"string","pattern":"[0-9]"})", {"room 5", "none"}, {}},
                            {R"({"type":"string","pattern":"^a|b$"})", {"ax", "xb"}, {}},
                            {R"({"type":"string","pattern":"^(?=.*x)[a-z]+$"})", {"axb", "ab"}, {}},
                            {R"({"type":"string","pattern":"^\\bab\\b$"})", {"ab", "cd"}, {}},
                            {R"({"type":"string","pattern":"^ab\\$"})", {"xab$", "ab$"}, {}}};
      int good = 0, all = 0;
      why.clear();
      for (const Rule &r : rules) {
        json::Value one;
        json::parse(std::string(R"([{"type":"function","function":{"name":"t","parameters":{"type":"object","properties":{"s":)") + r.schema + R"(},"required":["s"]}}}])", one);
        const auto spec = text::compile_xgrammar_constraint(*mv, K::structural_tag, mapped(json::dump(text::open_chat_format("muse_glimmer")->tool_call_grammar(one, false, true))), -1, e);
        for (const bool fits : {true, false})
          for (const char *v : fits ? r.good : r.bad) {
            const auto w = spec ? text::walk_xgrammar(*spec, tok.encode(mapped(C("t", P("s", v))))) : text::XgrammarWalk{};
            ++all;
            if (spec && (w.first_rejected < 0 && w.complete) == fits) ++good;
            else why += std::string(" [") + r.schema + " " + v + "]";
          }
      }
      expect(good == all, label + ": Muse, the rules of a string: " + std::to_string(good) + "/" + std::to_string(all) + " values judged right" + why + " [" + e + "]");
    }
    // parallel_tool_calls false: the same messages, and the reply ends with its first call
    const Case single[] = {{" to=user<|message|>Hi", true, true},
                           {self + " to=commentary<|message|>I look." + next + C("write", two), true, true},
                           {C("write", two), true, true},
                           {C("now", ""), true, true},
                           {C("now", "") + next + C("write", two), false, false},
                           {self + C("now", "") + next + C("now", ""), false, false},
                           {C("now", "") + next + " to=user<|message|>ok", false, false},
                           {self + C("bash", ""), false, false},
                           {self + C("write", P("path", "a")), true, false}};
    int one = 0;
    why.clear();
    for (const bool strict : {false, true}) {
      const auto spec = text::compile_xgrammar_constraint(*mv, K::structural_tag, mapped(json::dump(text::open_chat_format("muse_glimmer")->tool_call_grammar(tl, false, strict))), -1, e);
      for (const Case &c : single) {
        const auto w = spec ? text::walk_xgrammar(*spec, tok.encode(mapped(c.text))) : text::XgrammarWalk{};
        if (spec && (w.first_rejected < 0 && w.complete) == (strict ? c.strict : c.syntax)) ++one;
        else why += std::string(strict ? " [strict " : " [syntax ") + c.text.substr(0, 70) + ": " + std::to_string(w.first_rejected) + "]";
      }
    }
    expect(one == 2 * static_cast<int>(std::size(single)), label + ": Muse tool grammar, one call: " + std::to_string(one) + "/" + std::to_string(2 * std::size(single)) + " replies judged right" + why + " [" + e + "]");
    // a format beside the tools: reasoning, then the answer in the format, or calls and no answer
    const std::string answer = " to=user<|message|>";
    struct Either { std::string text; bool many, one; };  // answers: right only where one is allowed
    const Either either[] = {{answer + "{\"a\":1}", true, true},
                             {self + answer + "{\"a\":1}", true, true},
                             {self + C("write", two), true, true},
                             {C("now", ""), true, true},
                             {C("now", "") + next + C("write", two), true, false},
                             {C("now", "") + next + self + C("write", two), true, false},
                             {C("now", "") + next + self, false, false},
                             {answer + "Hi", false, false},
                             {answer, false, false},
                             {self + answer + "{\"b\":1}", false, false},
                             {C("now", "") + next + answer + "{\"a\":1}", false, false},
                             {" to=commentary<|message|>I look." + next + C("now", ""), true, true},
                             {self + " to=commentary<|message|>I look." + next + self + C("write", two), true, true},
                             {" to=commentary<|message|>I look." + next + answer + "{\"a\":1}", false, false},
                             {" to=commentary<|message|>I look.", false, false},
                             {self, false, false}};
    int kept = 0;
    why.clear();
    const auto inner = text::compile_xgrammar_constraint(*mv, K::json_schema, R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false})", -1, e);
    for (const auto [many, may_answer] : {std::pair{true, true}, {false, true}, {true, false}, {false, false}}) {  // no answer: tool_choice required
      const auto reply = text::compile_xgrammar_constraint(*mv, K::structural_tag, mapped(json::dump(text::open_chat_format("muse_glimmer")->calls_or_answer_grammar(tl, many, false, may_answer))), -1, e);
      if (!inner || !reply) break;
      const auto spec = text::answer_or_calls_constraint(inner, reply, message, eos);
      for (const Either &c : either) {
        auto w = spec->start();
        bool good = true;
        for (const int32_t t : tok.encode(mapped(c.text))) {
          auto twin = w->clone();
          good = good && twin && core::mask_allows(w->allowed(), t) && twin->try_accept(t);
          if (!good) break;
          w->accept(t);
          const uint64_t *m1 = w->allowed(), *m2 = twin->allowed();
          for (size_t k = 0; good && k < static_cast<size_t>((vocab + 63) / 64); ++k) good = !m1 == !m2 && (!m1 || m1[k] == m2[k]);
        }
        good = good && !w->failed() && core::mask_allows(w->allowed(), eos);
        if (good == ((many ? c.many : c.one) && (may_answer || c.text.find(answer) == std::string::npos))) ++kept;
        else why += std::string(many ? " [many " : " [one ") + (may_answer ? "" : "required ") + c.text.substr(0, 70) + "]";
      }
    }
    expect(kept == 4 * static_cast<int>(std::size(either)), label + ": Muse, a format beside tools, or a call required: " + std::to_string(kept) + "/" + std::to_string(4 * std::size(either)) + " replies judged right" + why + " [" + e + "]");
  }
  {  // a schema inside a tag is the client's data: its "token" keys are neither resolved nor refused
    const char *src = R"({"type":"structural_tag","format":{"type":"json_schema","json_schema":{"const":{"token":"abc"}}}})";
    std::string e1, e2;
    const auto s1 = text::compile_xgrammar_constraint(*xv, K::structural_tag, src, -1, e1);
    // a const is matched as its compact JSON text
    const auto good = s1 ? text::walk_xgrammar(*s1, tok.encode(R"({"token":"abc"})")) : text::XgrammarWalk{0, false};
    const auto bad = s1 ? text::walk_xgrammar(*s1, tok.encode(R"({"token":5})")) : text::XgrammarWalk{};
    json::Value tl;
    json::parse(R"([{"type":"function","function":{"name":"login","parameters":{"type":"object","properties":{"auth":{"type":"object","properties":{"token":{"type":"string"}},"default":{"token":"no such token"}}},"required":["auth"]}}}])", tl);
    const json::Value tag = text::open_chat_format("qwen4")->tool_call_grammar(tl, true, true);
    const auto s2 = text::compile_xgrammar_constraint(*xv, K::structural_tag, json::dump(tag), -1, e2);
    expect(s1 && good.first_rejected < 0 && good.complete && bad.first_rejected >= 0 && s2,
           label + ": a schema's own \"token\" keys stay as sent (const: refused at " + std::to_string(good.first_rejected) + " / " +
               std::to_string(bad.first_rejected) + "; a strict tool's default) [" + e1 + "] [" + e2 + "]");
  }
  {  // errors are messages, not crashes
    std::string e1, e2, e3;
    const bool r1 = !text::compile_xgrammar_constraint(*xv, K::regex, "(ab", -1, e1);
    const bool r2 = !text::compile_xgrammar_constraint(*xv, K::grammar, "root ::= (", -1, e2);
    const bool r3 = !text::compile_xgrammar_constraint(*xv, K::structural_tag, "not json", -1, e3);
    expect(r1 && r2 && r3 && !e1.empty() && !e2.empty() && !e3.empty(), label + ": invalid regex / grammar / structural tag -> an error message (" + e1 + " | " + e2 + " | " + e3 + ")");
  }
  {  // the limits of a number: every document judged as the schema says (has_number_limits sends these to xgrammar)
    int judged = 0, bad = 0;
    std::string why, e;
    const auto check = [&](const std::string &schema, const std::string &doc, bool valid) {
      static std::map<std::string, std::shared_ptr<const core::ConstraintSpec>> kept;
      auto &spec = kept[label + schema];
      if (!spec) spec = text::compile_xgrammar_constraint(*xv, K::json_schema, schema, -1, e);
      const auto w = spec ? text::walk_xgrammar(*spec, tok.encode_data(doc)) : text::XgrammarWalk{};
      ++judged;
      if ((spec && w.first_rejected < 0 && w.complete) != valid && ++bad <= 6) why += " [" + schema + " " + doc + "]";
    };
    for (const auto &[lo, hi] : {std::pair<int, int>{0, 100}, {1, 10}, {-7, 23}, {-120, -8}, {95, 1005}, {5, 5}})
      for (int v = lo - 130; v <= hi + 130; ++v) {
        const std::string L = std::to_string(lo), H = std::to_string(hi), d = std::to_string(v);
        check("{\"type\":\"integer\",\"minimum\":" + L + ",\"maximum\":" + H + "}", d, v >= lo && v <= hi);
        check("{\"type\":\"integer\",\"minimum\":" + L + "}", d, v >= lo);
        check("{\"type\":\"integer\",\"exclusiveMaximum\":" + H + "}", d, v < hi);
      }
    for (int v = -300; v <= 300; ++v) {  // hundredths
      char d[16];
      std::snprintf(d, sizeof d, "%.2f", v / 100.0);
      if (v != 0) check(R"({"type":"number","minimum":-0.5,"maximum":1.25})", d, v >= -50 && v <= 125);
      if (v != 0) check(R"({"type":"number","exclusiveMinimum":0,"maximum":1})", d, v > 0 && v <= 100);
    }
    expect(bad == 0, label + ": limits of numbers: " + std::to_string(judged - bad) + "/" + std::to_string(judged) + " documents judged right" + why + " [" + e + "]");
  }
  {  // free until </think>, then constrained
    const int32_t think_end = tok.token_id("</think>");
    const auto spec = text::compile_xgrammar_constraint(*xv, K::regex, "[0-9]+", think_end, err);
    std::vector<int32_t> ids = tok.encode("thinking freely ");
    ids.push_back(think_end);
    const auto tail = tok.encode("123");
    ids.insert(ids.end(), tail.begin(), tail.end());
    std::vector<int32_t> bad_ids = ids;
    const auto x = tok.encode("x");
    bad_ids.insert(bad_ids.end(), x.begin(), x.end());
    const auto r = text::walk_xgrammar(*spec, ids);
    expect(think_end >= 0 && spec && r.first_rejected < 0 && r.complete && text::walk_xgrammar(*spec, bad_ids).first_rejected >= 0,
           label + ": xgrammar: a thinking chat is free until </think>, then constrained");
  }
  if (const int32_t te = tok.token_id("</think>"), tc = tok.token_id("<tool_call>"); te >= 0 && tc >= 0) {  // a call opened inside the reasoning
    json::Value tl;
    json::parse(R"([{"type":"function","function":{"name":"click","parameters":{"type":"object","properties":{}}}}])", tl);
    const auto spec = text::compile_xgrammar_constraint(*xv, K::structural_tag, json::dump(text::open_chat_format("qwen4")->tool_call_grammar(tl, true, false)), te, err, {tc, static_cast<int>(text::kCallOpening.size())});
    auto first = [&](const char *s) { return spec ? text::walk_xgrammar(*spec, tok.encode(s)).first_rejected : -2; };
    const char *call = "<tool_call>\n<function=click>\n</function>\n</tool_call>";
    int ok = 0;
    std::string why;
    const std::pair<std::string, bool> cases[] = {  // (text, walks)
        {std::string("so <function= or anything goes here ") + call, true},
        {"thinking <tool_call>\n<function=click\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>", false},
        {"I could write <tool_call> here, but no.</think>Done.", true},
        {"a <tool_call> and a <tool_call>\n<tool_call>\n<b>", true},
        {std::string("maybe <tool_call> now? yes: ") + call, true},
        {"maybe <tool_call> now? yes: <tool_call>\n<function=>\n</function>\n</tool_call>", false},
        {"I could write <tool_call></think>Now. <tool_call>{\"name\": \"click\"}</tool_call>", false},
        {std::string("thinking </think>Now. ") + call, true},
        {"thinking </think>Now. <tool_call>{\"name\": \"click\"}</tool_call>", false}};
    for (const auto &[d, walks] : cases) {
      const int f = first(d.c_str());
      if (f != -2 && (f < 0) == walks) ++ok;
      else why += " [" + d.substr(0, 60) + ": " + std::to_string(f) + "]";
    }
    int forced = 0;  // after a mention nothing is masked, on the state and on a copy of it
    if (spec) {
      auto k = spec->start();
      for (const int32_t t : tok.encode("I could write <tool_call>")) k->accept(t);
      auto c = k->clone();
      forced += k->allowed() != nullptr;
      forced += !c || c->allowed() != nullptr;
      if (c) {
        for (const int32_t t : tok.encode("\n<function=")) c->accept(t);
        forced += c->allowed() == nullptr || c->waiting_for() >= 0;  // the copy took the call; the original still watches
      }
      forced += k->allowed() != nullptr;
    }
    expect(ok == 9 && forced == 0, label + ": tool grammar and the reasoning: a call opened there is checked, a <tool_call> only mentioned forces nothing (" +
                                       std::to_string(ok) + "/9, " + std::to_string(forced) + ")" + why + " [" + err + "]");
  }
  {  // a complete document offers only EOS
    const auto spec = text::compile_xgrammar_constraint(*xv, K::regex, "ok", -1, err);
    auto k = spec->start();
    for (int32_t t : tok.encode("ok")) k->accept(t);
    const uint64_t *m = k->allowed();
    int on = 0;
    for (int64_t t = 0; m && t < vocab; ++t) on += (m[t >> 6] >> (t & 63)) & 1;
    expect(m && on == 1 && ((m[eos >> 6] >> (eos & 63)) & 1), label + ": xgrammar: a complete document offers only EOS (" + std::to_string(on) + " offered)");
  }
  if (const int32_t tc = tok.token_id("<tool_call>"), tce = tok.token_id("</tool_call>"); tc >= 0 && tce >= 0 && tok.is_special(tc)) {
    // a structural tag names the special tokens; they are matched as those tokens, not as their spelling
    const char *st = R"({"type":"structural_tag","format":{"type":"tag","begin":{"type":"token","token":"<tool_call>"},
      "content":{"type":"json_schema","json_schema":{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}},
      "end":{"type":"token","token":"</tool_call>"}}})";
    const auto spec = text::compile_xgrammar_constraint(*xv, K::structural_tag, st, -1, err);
    // encode() parses special-token text into the token; encode_data() keeps it as plain text (several tokens)
    std::vector<int32_t> good{tc}, spelled = tok.encode_data("<tool_call>");
    for (int32_t t : tok.encode(R"({"name": "desktop"})")) {
      good.push_back(t);
      spelled.push_back(t);
    }
    good.push_back(tce);
    for (int32_t t : tok.encode_data("</tool_call>")) spelled.push_back(t);
    const auto rg = spec ? text::walk_xgrammar(*spec, good) : text::XgrammarWalk{0, false};
    const auto rs = spec ? text::walk_xgrammar(*spec, spelled) : text::XgrammarWalk{};
    std::string e2, e3;
    const bool unknown = !text::compile_xgrammar_constraint(*xv, K::structural_tag,
                                                             R"({"type":"structural_tag","format":{"type":"token","token":"<no_such_token>"}})", -1, e2);
    const bool non_markup = !text::compile_xgrammar_constraint(*xv, K::structural_tag,
                                                                R"({"type":"structural_tag","format":{"type":"token","token":"<|im_start|>"}})", -1, e3);
    // free text with a call triggered by the special token, spelled as text in the tag (Qwen's tool call)
    const auto trig = text::compile_xgrammar_constraint(*xv, K::structural_tag,
        R"({"type":"structural_tag","format":{"type":"triggered_tags","triggers":["<tool_call>"],"tags":[{"type":"tag","begin":"<tool_call>",
          "content":{"type":"json_schema","json_schema":{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}},"end":"</tool_call>"}]}})",
        -1, err);
    std::vector<int32_t> tg = tok.encode("Sure. ");
    tg.insert(tg.end(), good.begin(), good.end());
    std::vector<int32_t> tb = tok.encode("Sure. ");
    tb.push_back(tc);
    for (int32_t t : tok.encode(R"({"nam": 1})")) tb.push_back(t);
    // the trigger spelled as plain text is still the tag's begin (matched by bytes)
    std::vector<int32_t> tsp = tok.encode("Sure. ");
    for (int32_t t : tok.encode_data("<tool_call>")) tsp.push_back(t);
    for (int32_t t : tok.encode(R"({"nam": 1})")) tsp.push_back(t);
    const auto rsp = trig ? text::walk_xgrammar(*trig, tsp) : text::XgrammarWalk{};
    std::printf("%s: xgrammar triggered tag, trigger spelled as text then a bad call: rejected at %d (of %zu tokens)\n", label.c_str(), rsp.first_rejected, tsp.size());
    const auto rt = trig ? text::walk_xgrammar(*trig, tg) : text::XgrammarWalk{0, false};
    const auto rtb = trig ? text::walk_xgrammar(*trig, tb) : text::XgrammarWalk{};
    expect(trig && rt.first_rejected < 0 && rt.complete && rtb.first_rejected >= 0,
           label + ": xgrammar triggered tag on <tool_call>: text, then the special token opens a schema-checked call (accepted; a bad call refused at " +
               std::to_string(rtb.first_rejected) + ")");
    expect(non_markup && e3.find("special token") != std::string::npos, label + ": a structural tag naming another special token is refused: " + e3);
    expect(spec && rg.first_rejected < 0 && rg.complete && rs.first_rejected >= 0 && unknown && e2.find("no_such_token") != std::string::npos,
           label + ": xgrammar structural tag: <tool_call> / </tool_call> by name match the special tokens, their spelling is refused, an unknown name is an error (" +
               (spec ? "" : "compile: " + err + "; ") + "by token: rejected at " + std::to_string(rg.first_rejected) + (rg.complete ? ", complete" : ", incomplete") +
               "; spelled: rejected at " + std::to_string(rs.first_rejected) + "; " + e2 + ")");
  }
  if (timing) {
    // a bigger grammar: JSON itself in EBNF, and a SQL subset
    struct T {
      const char *name;
      K kind;
      const char *src, *doc;
    };
    const std::vector<T> ts = {
        {"regex", K::regex, R"([A-Za-z ]+, [0-9]{4}-[0-9]{2}-[0-9]{2}\.)", "The quick brown fox jumps over the lazy dog, 2026-12-16."},
        {"EBNF arithmetic", K::grammar, R"g(root ::= expr
expr ::= term (("+" | "-" | "*") term)*
term ::= [0-9]+ | "(" expr ")")g", "(12+34)*(56-(7+8))-((9*10)+11)*12"},
        {"EBNF SQL subset", K::grammar, R"g(root ::= "SELECT " cols " FROM " ident (" WHERE " cond)? (" ORDER BY " ident (" ASC" | " DESC")?)? (" LIMIT " num)? ";"
cols ::= "*" | ident (", " ident)*
cond ::= pred ((" AND " | " OR ") pred)*
pred ::= ident (" = " | " < " | " > " | " <> ") value
value ::= num | "'" [^']* "'"
ident ::= [a-z_] [a-z0-9_]*
num ::= [0-9]+)g", "SELECT name, email FROM users WHERE age > 30 AND city = 'Chicago' ORDER BY name ASC LIMIT 10;"},
        {"Lark key=value lines", K::grammar, R"g(start: line+
line: KEY "=" VALUE "\n"
KEY: /[a-z]+/
VALUE: /[A-Za-z0-9 ]+/)g", "host=example\nport=8080\nmode=fast\n"},
        {"EBNF key=value lines (same language)", K::grammar, R"g(root ::= line+
line ::= [a-z]+ "=" [A-Za-z0-9 ]+ "\n")g", "host=example\nport=8080\nmode=fast\n"},
        {"regex key=value lines (same language)", K::regex, R"g(([a-z]+=[A-Za-z0-9 ]+\n)+)g", "host=example\nport=8080\nmode=fast\n"},
        {"JSON schema", K::json_schema, R"({"type":"object","properties":{"title":{"type":"string"},"year":{"type":"integer"},"tags":{"type":"array","items":{"type":"string"}}},"required":["title","year","tags"]})",
         R"({"title": "The quick brown fox jumps over the lazy dog", "year": 1999, "tags": ["animals", "classic", "pangram"]})"},
    };
    for (const auto &t : ts) {
      const auto c0 = std::chrono::steady_clock::now();
      const auto spec = text::compile_xgrammar_constraint(*xv, t.kind, t.src, -1, err);
      const double compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
      if (!spec) continue;
      const auto ids = tok.encode(t.doc);
      auto k = spec->start();
      std::vector<double> us;
      for (int32_t id : ids) {
        const auto m0 = std::chrono::steady_clock::now();
        k->allowed();
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - m0).count());
        k->accept(id);
      }
      std::sort(us.begin(), us.end());
      std::printf("%s: xgrammar %s: compile %.1f ms; mask per token over %zu tokens: median %.0f us, max %.0f us\n", label.c_str(), t.name, compile_ms,
                  us.size(), us[us.size() / 2], us.back());
    }
  }
}

// Jump-forward on real answers (XEN_TEST_JF_SAMPLES: [{schema, ids}] from a model, XEN_TEST_TOKENIZER its tokenizer):
// at each step the forced tokens, those equal to what the model wrote accepted plus one model token. Prints the steps
// against plain decoding, for the native grammar and xgrammar, and the cost of a forced() call. Measurement only.
void jf_replay() {
  const char *path = std::getenv("XEN_TEST_JF_SAMPLES"), *tokdir = std::getenv("XEN_TEST_TOKENIZER");
  if (!path || !tokdir) return;
  std::string text, err;
  {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    text = ss.str();
  }
  json::Value all;
  text::Tokenizer tok;
  if (!json::parse(text, all) || !all.is_array() || !tok.load(tokdir, err)) {
    std::printf("jf replay: cannot read %s / %s\n", path, tokdir);
    return;
  }
  const int64_t V = tok.vocab_size();
  const int32_t eos = tok.token_id("<|im_end|>");
  const auto cv = text::ConstraintVocab::build(tok, V, {eos});
  const auto xv = text::xgrammar_available() ? text::XgrammarVocab::build(tok, V, {eos}, {}, err) : nullptr;
  for (int which = 0; which < 2; ++which) {
    if (which == 1 && !xv) continue;
    long long toks = 0, steps = 0, jf = 0, calls = 0;
    double us = 0;
    std::map<std::string, std::array<long long, 3>> per;
    for (const auto &smp : all.arr) {
      const json::Value *sch = smp.get_object("schema");
      const json::Value *ids = smp.get_array("ids");
      const std::string *name = smp.get_string("name");
      if (!sch || !ids) continue;
      std::shared_ptr<const core::ConstraintSpec> spec;
      if (which == 0) spec = text::compile_json_constraint(*sch, false, cv, -1, err);
      else spec = text::compile_xgrammar_constraint(*xv, text::XgrammarKind::json_schema, json::dump(*sch), -1, err);
      if (!spec) {
        std::printf("jf replay: compile: %s\n", err.c_str());
        continue;
      }
      std::vector<int32_t> t;
      for (const auto &x : ids->arr) t.push_back(static_cast<int32_t>(x.num));
      auto k = spec->start();
      std::vector<int32_t> F;
      size_t i = 0;
      long long st = 0, got = 0;
      while (i < t.size()) {
        const auto c0 = std::chrono::steady_clock::now();
        k->forced(F, 16);
        us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - c0).count();
        ++calls;
        size_t m = 0;
        while (m < F.size() && i + m < t.size() && F[m] == t[i + m]) ++m;
        for (size_t q = i; q < std::min(t.size(), i + m + 1); ++q) k->accept(t[q]);
        i += m + 1;
        ++st;
        got += static_cast<long long>(m);
      }
      toks += static_cast<long long>(t.size()), steps += st, jf += got;
      auto &pp = per[name ? *name : "?"];
      pp[0] += static_cast<long long>(t.size()), pp[1] += st, pp[2] += got;
    }
    std::printf("jf replay (%s): %lld tokens in %lld steps with forced drafts only (%.2f tokens/step; %.1f%% of tokens forced); forced(): %.1f us a call\n",
                which ? "xgrammar" : "native", toks, steps, steps ? double(toks) / double(steps) : 0.0, toks ? 100.0 * double(jf) / double(toks) : 0.0,
                calls ? us / double(calls) : 0.0);
    for (const auto &[n, v] : per)
      std::printf("  %-8s %5lld tokens  %5lld steps  %5.1f%% forced\n", n.c_str(), v[0], v[1], v[0] ? 100.0 * double(v[2]) / double(v[0]) : 0.0);
  }
}

// minLength / maxLength: a long string does not take a mask per character, and the bounds still hold to the character.
void test_schema_lengths(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto cv = text::ConstraintVocab::build(tok, kVocab, {tok.token_id("<|im_end|>")});
  const auto compiled = [&](const std::string &schema) {
    json::Value s;
    json::parse(schema, s);
    return text::compile_json_constraint(s, false, cv, -1, err);
  };
  for (const char *bounds : {R"("minLength":1)", R"("maxLength":2000)", R"("minLength":3,"maxLength":900)"}) {
    const auto spec = compiled(std::string(R"({"type":"object","properties":{"fact":{"type":"string",)") + bounds + R"(}},"required":["fact"]})");
    const auto w = spec ? text::walk_constraint(*spec, tok.encode("{\"fact\":\"" + std::string(600, 'a') + "\"}")) : text::WalkResult{};
    expect(spec && w.first_rejected < 0 && w.complete && w.masks_computed <= 30,
           std::string("structured output: a string of 600 characters with ") + bounds + " takes a few masks (" + std::to_string(w.masks_computed) + ")");
  }
  struct Bound {
    const char *schema;
    int min, max;
  };
  for (const Bound &b : {Bound{R"({"type":"string","minLength":3,"maxLength":40})", 3, 40}, {R"({"type":"string","minLength":20})", 20, 1000}, {R"({"type":"string","maxLength":5})", 0, 5}}) {
    const auto spec = compiled(b.schema);
    int wrong = spec ? -1 : 0;
    for (int n = 0; spec && n <= 60 && wrong < 0; ++n) {
      std::string s = "\"";
      for (int i = 0; i < n; ++i) s += i % 2 ? "\u00e9" : "b";
      const auto w = text::walk_constraint(*spec, tok.encode(s + "\""));
      if ((n >= b.min && n <= b.max) != (w.first_rejected < 0 && w.complete)) wrong = n;
    }
    expect(wrong < 0, std::string("structured output: lengths 0 to 60 under ") + b.schema + (wrong < 0 ? "" : ": wrong at " + std::to_string(wrong)));
  }
  const auto items = compiled(R"({"type":"array","items":{"type":"integer"},"minItems":2})");
  expect(items && !text::walk_constraint(*items, tok.encode("[1]")).complete && text::walk_constraint(*items, tok.encode("[1,2,3,4,5]")).complete,
         "structured output: minItems without maxItems");
}

void test_constraint(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  constraint_cases(tok, kVocab, tok.token_id("<|im_end|>"), "structured output (byte vocab)", false);
  xgrammar_cases(tok, kVocab, tok.token_id("<|im_end|>"), "structured output (byte vocab)", false);
  jf_replay();
  // XEN_TEST_TOKENIZER: another real tokenizer directory (only its tokenizer files are read) for xgrammar's cases + timing
  if (const char *xt = std::getenv("XEN_TEST_TOKENIZER"); xt && *xt) {
    text::Tokenizer xtok;
    if (xtok.load(xt, err)) xgrammar_cases(xtok, xtok.vocab_size(), xtok.token_id("<|im_end|>"), std::string("structured output (") + xt + ")", true);
    else std::printf("XEN_TEST_TOKENIZER %s: %s\n", xt, err.c_str());
  }
  const char *home = std::getenv("HOME");
  const std::string real = home ? std::string(home) + "/models/qwen38-w4a16" : "";
  text::Tokenizer qt;
  if (!real.empty() && std::filesystem::exists(real + "/tokenizer.json") && qt.load(real, err))
    constraint_cases(qt, 248320, qt.token_id("<|im_end|>"), "structured output (qwen38 vocab)", true);
  else
    std::printf("structured output: no ~/models/qwen38-w4a16 tokenizer, real-vocab cases skipped\n");
}

// ---------------------------------------------------------------- server end to end

struct Running {
  std::unique_ptr<xenithium::server::Server> srv;
  std::thread th;
  std::string base;
  ~Running() {
    if (srv) srv->stop();
    if (th.joinable()) th.join();
  }
};

void start_server(Running &r, core::Engine &e, const text::Tokenizer &tok, const text::ChatFormat *chat, int max_queue = 0,
                  std::vector<int32_t> eos = {}, int prepare_threads = 2, xenithium::server::MediaHook *media = nullptr, int64_t vocab = 0,
                  const xenithium::util::FetchOptions *fetch = nullptr, const std::function<void(xenithium::server::Config &)> &more = {}) {
  xenithium::server::Config cfg;
  cfg.sse_keepalive_ms = 0;  // a test that wants the comments asks for them in `more`
  if (fetch) cfg.fetch = *fetch;
  cfg.prepare_threads = prepare_threads;
  cfg.media = media;
  cfg.vocab = vocab;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.max_queue = max_queue;
  cfg.eos_ids = std::move(eos);
  if (more) more(cfg);  // what GET /v1/models reports beyond the engine (cards, build, launch), the console's settings, another host
  r.srv = std::make_unique<xenithium::server::Server>(cfg, e, tok, chat);
  std::string err;
  if (!r.srv->listen(err)) {
    std::printf("listen: %s\n", err.c_str());
    std::exit(1);
  }
  e.start(r.srv->sink());
  r.base = "http://127.0.0.1:" + std::to_string(r.srv->port());
  r.th = std::thread([&r] { r.srv->run(); });
}

json::Value post(const std::string &url, const std::string &body, int *status = nullptr) {
  const auto res = xenithium::http::request("POST", url, body, 30);
  if (status) *status = res.status;
  json::Value v;
  json::parse(res.body, v);
  return v;
}

// SSE body -> the data payloads (without [DONE]) and whether [DONE] came.
std::vector<json::Value> sse(const std::string &body, bool &done) {
  std::vector<json::Value> out;
  done = false;
  size_t p = 0;
  while ((p = body.find("data: ", p)) != std::string::npos) {
    const size_t e = body.find("\n\n", p);
    const std::string d = body.substr(p + 6, e - p - 6);
    p = e;
    if (d == "[DONE]") {
      done = true;
      continue;
    }
    json::Value v;
    if (json::parse(d, v)) out.push_back(v);
  }
  return out;
}

// A raw keep-alive connection: send bytes, read until the server closes (or the timeout).
int raw_connect(int port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<uint16_t>(port));
  a.sin_addr.s_addr = htonl(0x7f000001);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof a) != 0) {
    ::close(fd);
    return -1;
  }
  timeval tv{20, 0};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  return fd;
}
std::string raw_post(const std::string &path, const std::string &body, bool close) {
  return "POST " + path + " HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
         (close ? "\r\nConnection: close" : "") + "\r\n\r\n" + body;
}
void raw_send(int fd, const std::string &s) {
  for (size_t off = 0; off < s.size();) {
    const ssize_t w = ::send(fd, s.data() + off, s.size() - off, MSG_NOSIGNAL);
    if (w <= 0) return;
    off += static_cast<size_t>(w);
  }
}
std::string raw_read_all(int fd) {
  std::string out;
  char b[65536];
  while (true) {
    const ssize_t r = ::recv(fd, b, sizeof b, 0);
    if (r <= 0) break;
    out.append(b, static_cast<size_t>(r));
  }
  return out;
}
std::vector<int> statuses(const std::string &s) {
  std::vector<int> v;
  for (size_t p = 0; (p = s.find("HTTP/1.1 ", p)) != std::string::npos; p += 9) v.push_back(std::atoi(s.c_str() + p + 9));
  return v;
}

// Generation requests are parsed, rendered and tokenized on prepare threads.
// A request whose preparation is slow (a multi-MB prompt) must not stall the loop: /health answers
// while it is prepared (with prepare_threads 0 it waits behind it); pipelined requests on one
// connection keep their order; a client that leaves mid-preparation is dropped cleanly.
void test_prepare(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  // ~3 MB of varied words: a slow tokenize on the test vocabulary; over max_model_len, so the answer
  // is a 400 after the full preparation (no engine time)
  std::string big;
  {
    std::mt19937 rng(7);
    while (big.size() < 3u << 20) {
      const int len = 2 + static_cast<int>(rng() % 9);
      for (int i = 0; i < len; ++i) big += static_cast<char>('a' + rng() % 26);
      big += rng() % 13 == 0 ? ". " : " ";
    }
  }
  const auto t0 = std::chrono::steady_clock::now();
  const size_t ntok = tok.encode(big).size();
  const double tok_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::string big_body = "{\"prompt\":\"" + big + "\",\"max_tokens\":4}";
  const std::string small_body = "{\"prompt\":\"hi\",\"max_tokens\":5,\"temperature\":0}";
  double health_ms[2] = {}, big_ms[2] = {};
  int big_status[2] = {};
  for (const int threads : {0, 2}) {
    core::StubConfig sc;
    sc.model.name = "test-model";
    sc.model.max_model_len = 4096;
    sc.script = tok.encode("Let me think.</think>The answer is 4.");
    sc.eos_ids = {tok.token_id("<|im_end|>")};
    sc.step_ms = 1;
    sc.slots = 2;
    core::StubEngine stub(sc);
    Running r;
    start_server(r, stub, tok, chat.get(), 0, {}, threads);
    const int k = threads ? 1 : 0;
    std::thread th([&] {
      const auto a = std::chrono::steady_clock::now();
      big_status[k] = xenithium::http::request("POST", r.base + "/v1/completions", big_body, 60).status;
      big_ms[k] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int>(tok_ms / 4)));  // the body is in, preparation under way
    const auto a = std::chrono::steady_clock::now();
    const int hs = xenithium::http::request("GET", r.base + "/health", "", 60).status;
    health_ms[k] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    th.join();
    if (hs != 200) health_ms[k] = 1e9;
    if (threads) {
      // pipelined: a slow request, then a fast one, then one with Connection: close, in one write
      const int fd = raw_connect(r.srv->port());
      raw_send(fd, raw_post("/v1/completions", big_body, false) + raw_post("/v1/completions", small_body, false) +
                       raw_post("/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"2+2?\"}],\"max_tokens\":8}", true));
      const auto got = raw_read_all(fd);
      ::close(fd);
      const auto st = statuses(got);
      expect(st == std::vector<int>({400, 200, 200}) && got.find("maximum context length") < got.find("The answer") ,
             "server: pipelined requests answered in order across the prepare threads (400 slow, 200, 200 + close; got " + std::to_string(st.size()) + ")");
      // clients that leave while their request is prepared: dropped, the server keeps serving
      for (int i = 0; i < 4; ++i) {
        const int f = raw_connect(r.srv->port());
        raw_send(f, raw_post("/v1/completions", big_body, false));
        ::close(f);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int>(tok_ms) + 50));
      int st2 = 0;
      const auto v = post(r.base + "/v1/completions", small_body, &st2);
      expect(st2 == 200 && r.srv->live_generations() == 0, "server: clients gone mid-preparation are dropped; the next request answers 200");
    }
  }
  std::printf("server: a %zu-token prompt (%.1f MB) tokenizes in %.0f ms; /health during its preparation %.1f ms with prepare threads, %.1f ms on the loop thread\n",
              ntok, big.size() / 1048576.0, tok_ms, health_ms[1], health_ms[0]);
  expect(big_status[0] == 400 && big_status[1] == 400, "server: the multi-MB prompt is prepared and refused (over max_model_len) in both modes");
  // relative, so a slow or loaded host does not fail it: the loop-thread probe waits out the rest of the
  // tokenization (a tenth of its time is the floor that shows it stalled at all); the prepare-thread one does not
  expect(health_ms[1] < 50 && health_ms[1] * 4 < health_ms[0] && health_ms[0] > tok_ms / 10,
         "server: /health is not stalled by a slow preparation with prepare threads (" + std::to_string(health_ms[1]) + " ms vs " + std::to_string(health_ms[0]) +
             " ms on the loop thread)");
}

// An engine over the stub whose prefill takes `delay_ms`: submit reaches the stub only after it.
struct SlowPrefillEngine final : core::Engine {
  SlowPrefillEngine(core::StubEngine &s, int ms) : stub(s), delay_ms(ms) {}
  ~SlowPrefillEngine() override {
    for (auto &t : threads)
      if (t.joinable()) t.join();
  }
  core::StubEngine &stub;
  int delay_ms;
  std::vector<std::thread> threads;
  void start(core::EventSink *sink) override { stub.start(sink); }
  void stop() override { stub.stop(); }
  void submit(uint64_t id, std::vector<int32_t> prompt, const core::SamplingParams &p) override {
    threads.emplace_back([this, id, pr = std::move(prompt), p]() mutable {
      std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
      stub.submit(id, std::move(pr), p);
    });
  }
  void cancel(uint64_t id) override { stub.cancel(id); }
  core::Stats stats() const override { return stub.stats(); }
  const core::ModelInfo &model() const override { return stub.model(); }
};

// the chunked body's payload: chunk sizes dropped, the headers cut
std::string dechunk(const std::string &resp) {
  const size_t h = resp.find("\r\n\r\n");
  std::string out;
  if (h == std::string::npos) return out;
  size_t p = h + 4;
  while (p < resp.size()) {
    const size_t e = resp.find("\r\n", p);
    if (e == std::string::npos) break;
    const size_t n = std::strtoul(resp.substr(p, e - p).c_str(), nullptr, 16);
    if (n == 0) break;
    out.append(resp, e + 2, n);
    p = e + 2 + n + 2;
  }
  return out;
}

// every string value of `key` ("content", "text", "delta"), concatenated
std::string json_strings(const std::string &s, const std::string &key) {
  const std::string pat = "\"" + key + "\":\"";
  std::string out;
  for (size_t p = 0; (p = s.find(pat, p)) != std::string::npos;) {
    p += pat.size();
    while (p < s.size() && s[p] != '"') {
      if (s[p] == '\\' && p + 1 < s.size()) out += s[p++];
      out += s[p++];
    }
  }
  return out;
}

size_t count_of(const std::string &s, const std::string &sub) {
  size_t n = 0;
  for (size_t p = 0; (p = s.find(sub, p)) != std::string::npos; p += sub.size()) ++n;
  return n;
}

// A streaming request whose prefill is slow gets SSE comment lines (": keep-alive") while it waits;
// its events are the same as without them. Non-streaming requests and a server with the interval 0 get none.
void test_sse_keepalive(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode("Let me think.</think>The answer is 4.");
  sc.script.push_back(tok.token_id("<|im_end|>"));
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.tokens_per_step = 2;
  sc.slots = 2;
  const std::string chat_body = "{\"messages\":[{\"role\":\"user\",\"content\":\"2+2?\"}],\"max_tokens\":64,\"temperature\":0,\"stream\":true}";
  const std::string comp_body = "{\"prompt\":\"hi\",\"max_tokens\":64,\"temperature\":0,\"stream\":true}";
  const std::string resp_body = "{\"input\":\"2+2?\",\"max_output_tokens\":64,\"temperature\":0,\"stream\":true}";
  const std::string chat_plain = "{\"messages\":[{\"role\":\"user\",\"content\":\"2+2?\"}],\"max_tokens\":64,\"temperature\":0}";
  const std::string kl = ": keep-alive\n\n";
  struct Run {
    std::string payload[3], plain;
    size_t ka[3] = {0, 0, 0};
    double ms[3] = {0, 0, 0};
  };
  auto run = [&](int ka_ms, int delay_ms) {
    core::StubEngine stub(sc);
    SlowPrefillEngine slow(stub, delay_ms);
    Running r;
    start_server(r, slow, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [ka_ms](xenithium::server::Config &c) { c.sse_keepalive_ms = ka_ms; });
    Run out;
    const std::pair<const char *, const std::string *> reqs[3] = {
        {"/v1/chat/completions", &chat_body}, {"/v1/completions", &comp_body}, {"/v1/responses", &resp_body}};
    for (int i = 0; i < 3; ++i) {
      const auto a = std::chrono::steady_clock::now();
      const int fd = raw_connect(r.srv->port());
      raw_send(fd, raw_post(reqs[i].first, *reqs[i].second, true));
      const std::string got = raw_read_all(fd);
      ::close(fd);
      out.ms[i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
      out.payload[i] = dechunk(got);
      out.ka[i] = count_of(out.payload[i], kl);
    }
    const int fd = raw_connect(r.srv->port());
    raw_send(fd, raw_post("/v1/chat/completions", chat_plain, true));
    out.plain = raw_read_all(fd);
    ::close(fd);
    return out;
  };
  auto strip = [&](std::string s) {
    for (size_t p; (p = s.find(kl)) != std::string::npos;) s.erase(p, kl.size());
    return s;
  };
  auto text_of = [&](const std::string &s, int i) {
    return i == 0 ? json_strings(s, "content") + "|" + json_strings(s, "reasoning_content")
           : i == 1 ? json_strings(s, "text")
                    : json_strings(s, "delta");
  };
  const Run base = run(0, 700);
  const Run ka = run(150, 700);
  const char *names[3] = {"chat", "completions", "responses"};
  for (int i = 0; i < 3; ++i) {
    expect(base.ka[i] == 0, std::string("server: keep-alive off sends no comment lines (") + names[i] + ")");
    expect(ka.ka[i] >= 2 && ka.ka[i] <= 8, std::string("server: a slow prefill gets keep-alive comments (") + names[i] + ", " + std::to_string(ka.ka[i]) + " in " +
                                               std::to_string(static_cast<int>(ka.ms[i])) + " ms)");
    expect(ka.payload[i].find(kl) != std::string::npos && ka.payload[i].find(kl) < ka.payload[i].find("The answer"),
           std::string("server: the comments arrive before the first token (") + names[i] + ")");
    const std::string ta = text_of(strip(ka.payload[i]), i), tb = text_of(base.payload[i], i);
    expect(!tb.empty() && ta == tb, std::string("server: the streamed text is identical with and without comments (") + names[i] + ")");
    if (i < 2)
      expect(ka.payload[i].size() > 14 && ka.payload[i].compare(ka.payload[i].size() - 14, 14, "data: [DONE]\n\n") == 0,
             std::string("server: the stream still ends with [DONE] (") + names[i] + ")");
    else
      expect(ka.payload[i].find("response.completed") != std::string::npos, "server: the responses stream still completes");
  }
  expect(ka.plain.find(": keep-alive") == std::string::npos && ka.plain.find("The answer") != std::string::npos,
         "server: a non-streaming request gets no comment lines");
  // fast prefill: no comments at all at the default interval
  const Run quick = run(5000, 0);
  expect(quick.ka[0] + quick.ka[1] + quick.ka[2] == 0, "server: a stream that is never silent gets no comment lines");
}

// the server marks a chat request for the prefix cache at its last message header (the generation
// prompt's <|im_start|>); a completions request has no mark. An engine that records what it is given, over the stub.
struct RecEngine final : core::Engine {
  explicit RecEngine(core::StubEngine &s) : stub(s) {}
  core::StubEngine &stub;
  std::mutex mu;
  std::vector<std::pair<std::vector<int32_t>, int32_t>> got;  // (prompt, prefix_mark)
  std::vector<bool> spec;                                      // each submit's SamplingParams::speculative
  std::vector<core::SamplingParams> sampling;                  // each submit's whole SamplingParams
  core::SteerParams steer;  // the last request's
  bool deny_tokens = false;  // the last request's
  std::vector<int32_t> heads;  // prefix_head
  void start(core::EventSink *sink) override { stub.start(sink); }
  void stop() override { stub.stop(); }
  void submit(uint64_t id, std::vector<int32_t> prompt, const core::SamplingParams &p) override {
    {
      std::lock_guard<std::mutex> lk(mu);
      got.push_back({prompt, p.prefix_mark});
      spec.push_back(p.speculative);
      sampling.push_back(p);
      steer = p.steer;
      deny_tokens = p.deny_tokens;
      heads.push_back(p.prefix_head);
    }
    stub.submit(id, std::move(prompt), p);
  }
  void cancel(uint64_t id) override { stub.cancel(id); }
  core::Stats stats() const override { return stub.stats(); }
  const core::ModelInfo &model() const override { return stub.model(); }
  bool ready() const override { return stub.ready(); }
};

// A local http server for media URL cases: GET path -> body (404 otherwise), one connection at a time.
class FileServer {
 public:
  explicit FileServer(std::map<std::string, std::string> files) : files_(std::move(files)) {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ::bind(fd_, reinterpret_cast<sockaddr *>(&a), sizeof a);
    ::listen(fd_, 16);
    socklen_t len = sizeof a;
    getsockname(fd_, reinterpret_cast<sockaddr *>(&a), &len);
    port_ = ntohs(a.sin_port);
    th_ = std::thread([this] {
      while (!stop_) {
        pollfd p{fd_, POLLIN, 0};
        if (::poll(&p, 1, 50) <= 0) continue;
        const int c = ::accept(fd_, nullptr, nullptr);
        if (c < 0) continue;
        std::string req;
        char buf[4096];
        while (req.find("\r\n\r\n") == std::string::npos) {
          const ssize_t n = ::recv(c, buf, sizeof buf, 0);
          if (n <= 0) break;
          req.append(buf, static_cast<size_t>(n));
        }
        const size_t sp = req.find(' ');
        const std::string path = sp == std::string::npos ? "" : req.substr(sp + 1, req.find(' ', sp + 1) - sp - 1);
        const auto it = files_.find(path);
        const std::string out = it == files_.end() ? std::string("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")
                                                   : "HTTP/1.1 200 OK\r\nContent-Length: " + std::to_string(it->second.size()) + "\r\n\r\n" + it->second;
        for (size_t off = 0; off < out.size();) {
          const ssize_t n = ::send(c, out.data() + off, out.size() - off, MSG_NOSIGNAL);
          if (n <= 0) break;
          off += static_cast<size_t>(n);
        }
        ::close(c);
      }
    });
  }
  ~FileServer() {
    stop_ = true;
    th_.join();
    ::close(fd_);
  }
  int port() const { return port_; }

 private:
  std::map<std::string, std::string> files_;
  int fd_ = -1, port_ = 0;
  std::atomic<bool> stop_{false};
  std::thread th_;
};

// Image parts. A fake MediaHook hands out id ranges (the real one: arch:VisionStore through serve:
// make_vision_hook); the server must put each image's ids where the template's image placeholder is, in order, take
// image_url (object or string) and input_image parts, refuse what the hook cannot take or a server without image input.
struct FakeMedia final : xenithium::server::MediaHook {
  int32_t pad = -1;
  int64_t next = 300000;
  std::vector<std::pair<int, int>> sizes;  // (w, h) of the decoded images, in order
  std::vector<xenithium::util::ImageHostMs> host;  // the server's fetch / decode times, in order
  bool explicit_ids = false;  // NemoChonk-style Tokens::ids: features interleaved with real break / end marker ids
  bool add_image(const xenithium::util::Image &img, const xenithium::util::ImageHostMs &h, Tokens &out, int &status, std::string &err) override {
    if (img.w > 4000) {
      status = 400, err = "too big";
      return false;
    }
    sizes.push_back({img.w, img.h});
    host.push_back(h);
    out.base = next;
    if (explicit_ids) {
      out.ids = {static_cast<int32_t>(next), static_cast<int32_t>(next) + 1, 12, static_cast<int32_t>(next) + 2,
                 static_cast<int32_t>(next) + 3, 13};
      out.count = static_cast<int>(out.ids.size());
    } else {
      out.count = 5 + static_cast<int>(sizes.size());  // 6, 7...
    }
    out.lease = std::make_shared<int>(0);
    next += 1000;
    return true;
  }
  // the counters /metrics shows: every image counted, its host parts summed
  std::optional<Stats> stats() const override {
    Stats s{.images = sizes.size(), .hits = 1, .encoded = sizes.size() - 1, .evicted = 0, .encode_ms = 1500, .build_ms = 250};
    for (const auto &h : host) s.host += h;
    s.placed[0] = {.encoded = 1, .encode_ms = 400, .build_ms = 250};  // the cards
    s.placed[1] = {.encoded = 2, .encode_ms = 9000, .build_ms = 1500};  // the host CPU
    return s;
  }
  int32_t image_token() const override { return pad; }
  int64_t max_pixels() const override { return 1 << 20; }
  // a video = 2 frames of 3 ids each, with their timestamps
  int32_t vpad = -1, vs = -1, ve = -1;
  size_t video_bytes = 0;
  std::chrono::steady_clock::time_point video_deadline{};  // the deadline the server gave the last video
  bool add_video(const std::string &bytes, std::chrono::steady_clock::time_point deadline, std::vector<Tokens> &frames, std::vector<std::string> &stamps,
                 int &status, std::string &err) override {
    if (bytes.size() < 4) {
      status = 400, err = "not a video";
      return false;
    }
    video_bytes = bytes.size();
    video_deadline = deadline;
    for (int f = 0; f < 2; ++f) {
      Tokens t;
      t.base = next, t.count = 3;
      t.lease = std::make_shared<int>(0);
      next += 1000;
      frames.push_back(std::move(t));
      stamps.push_back(f == 0 ? "<0.5 seconds>" : "<1.5 seconds>");
    }
    return true;
  }
  int32_t video_token() const override { return vpad; }
  int32_t vision_start() const override { return vs; }
  int32_t vision_end() const override { return ve; }
};

// A message that quotes a placeholder's text (a pasted chat log, engine source) next to a real image: the quote is read
// as text, the image fills the template's placeholder; a request without media keeps the tokenizer's plain encoding.
template <class Body>
void test_placeholder_literals(const std::string &base, RecEngine &rec, const FakeMedia &media, const text::Tokenizer &tok,
                               const text::ChatFormat &chat, const std::string &img_obj, Body body) {
  const std::string quote = "Quoted: <|video_pad|> and <|image_pad|>, twice <|image_pad|>.";
  {  // the tokenizer: spans read their bytes as text, no spans == encode(text)
    const text::Tokenizer::TextSpan spans[] = {{.begin = 8, .end = 21}, {.begin = 26, .end = 39}};
    const auto plain = tok.encode(quote), as_text = tok.encode(quote, spans);
    const bool same = tok.encode(quote, {}) == plain;
    const auto pads = std::count(as_text.begin(), as_text.end(), media.pad) + std::count(as_text.begin(), as_text.end(), media.vpad);
    expect(same && pads == 1 && tok.decode(as_text, false) == quote,
           "tokenizer: bytes inside an as-text span are not parsed as special tokens (" + std::to_string(pads) + " left of 3), no spans == encode");
  }
  auto last_prompt = [&] {
    std::lock_guard<std::mutex> lk(rec.mu);
    return rec.got.empty() ? std::vector<int32_t>{} : rec.got.back().first;
  };
  const std::string tools =
      R"(,"tools":[{"type":"function","function":{"name":"look","description":"reads <|image_pad|> tokens","parameters":{"type":"object","properties":{}}}}])";
  int st = 0;
  const auto v = post(base + "/v1/chat/completions", body(R"({"type":"text","text":")" + quote + R"("},)" + img_obj, tools), &st);
  if (st != 200) std::printf("  quoted placeholders: %s\n", json::dump(v).c_str());
  const auto got = last_prompt();
  const int64_t img0 = media.next - 1000;
  int image_ids = 0;
  for (int32_t t : got) image_ids += t >= img0 && t < img0 + 1000;
  const auto pads = std::count(got.begin(), got.end(), media.pad) + std::count(got.begin(), got.end(), media.vpad);
  const std::string text = tok.decode(got, false);
  expect(st == 200 && pads == 0 && image_ids > 0 && text.find(quote) != std::string::npos && text.find("reads <|image_pad|> tokens") != std::string::npos,
         "server: an image beside text quoting <|image_pad|> / <|video_pad|> (message and tool text): the quotes stay text, the image fills its part (" +
             std::to_string(st) + ", " + std::to_string(pads) + " placeholder ids left)");
  // no media: the prompt is the tokenizer's plain encoding of the render, quotes parsed as before
  int st2 = 0;
  const std::string req = R"({"messages":[{"role":"user","content":")" + quote + R"("}],"max_tokens":4})";
  post(base + "/v1/chat/completions", req, &st2);
  json::Value parsed;
  json::parse(req, parsed);
  text::ChatOptions opt;
  opt.images = true;
  std::string rendered, err;
  chat.render(*parsed.get("messages"), nullptr, opt, rendered, err);
  expect(st2 == 200 && last_prompt() == tok.encode(rendered), "server: text quoting a placeholder without media is encoded as before (" + std::to_string(st2) + ")");
}

// An image the store refuses is answered by why: one that never fits is the client's to shrink (400), one the rows
// cannot hold now is to retry (503). The status follows the store's reason, not its message's wording.
void test_image_refusal_status() {
  using xenithium::arch::ImageRefusal;
  expect(xenithium::serve::image_refusal_status(ImageRefusal::never_fits) == 400, "image refusal: never fits = 400");
  expect(xenithium::serve::image_refusal_status(ImageRefusal::not_now) == 503, "image refusal: not now = 503");
}

void test_images(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 8192;
  sc.script = tok.encode("A red square.");
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.slots = 2;
  const std::string png = [] {
    std::ifstream f(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/vision/c_rgb.png", std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
  }();
  const std::string data = "data:image/png;base64," + xenithium::util::base64_encode(png);
  const std::string img_obj = "{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + data + "\"}}";
  const std::string img_in = "{\"type\":\"input_image\",\"image_url\":\"" + data + "\"}";
  auto body = [](const std::string &content, const std::string &extra = "") {
    return "{\"messages\":[{\"role\":\"user\",\"content\":[" + content + "]}],\"max_tokens\":4" + extra + "}";
  };
  {  // no image input: 400 naming the switch
    core::StubEngine stub(sc);
    Running r;
    start_server(r, stub, tok, chat.get());
    int st = 0;
    const auto v = post(r.base + "/v1/chat/completions", body(img_obj + ",{\"type\":\"text\",\"text\":\"hi\"}"), &st);
    const json::Value *e = v.get("error");
    const std::string *msg = e ? e->get_string("message") : nullptr;
    expect(st == 400 && msg && msg->find("XEN_VISION") != std::string::npos, "server: image parts without image input get 400 naming XEN_VISION (" + std::to_string(st) + ")");
  }
  core::StubEngine stub(sc);
  RecEngine rec(stub);
  FakeMedia media;
  media.pad = tok.token_id("<|image_pad|>");
  const int32_t vs = tok.token_id("<|vision_start|>"), ve = tok.token_id("<|vision_end|>");
  Running r;
  xenithium::util::FetchOptions local;  // the file server below is on loopback: listed, and a cap of one image and a half per request
  local.allowed_domains = {"127.0.0.1"};
  local.max_bytes = png.size() * 3 / 2;
  start_server(r, rec, tok, chat.get(), 0, {}, 2, &media, kVocab, &local);
  int st = 0;
  const auto v2 = post(r.base + "/v1/chat/completions", body("{\"type\":\"text\",\"text\":\"Compare\"}," + img_obj + "," + img_in), &st);
  if (st != 200) std::printf("  two images: %s\n", json::dump(v2).c_str());
  std::vector<int32_t> got;
  {
    std::lock_guard<std::mutex> lk(rec.mu);
    if (!rec.got.empty()) got = rec.got.back().first;
  }
  // expect <|vision_start|> 300000..300005 <|vision_end|> <|vision_start|> 301000..301006 <|vision_end|>, no pad left
  bool ok = st == 200 && media.pad >= 0 && media.sizes.size() == 2 && media.sizes[0].first > 0 && std::count(got.begin(), got.end(), media.pad) == 0;
  int found = 0;
  for (size_t i = 0; ok && i < got.size(); ++i) {
    if (got[i] != vs) continue;
    const int64_t base = found == 0 ? 300000 : 301000;
    const int n = found == 0 ? 6 : 7;
    for (int k = 0; k < n; ++k) ok = ok && i + 1 + k < got.size() && got[i + 1 + k] == base + k;
    ok = ok && i + 1 + n < got.size() && got[i + 1 + n] == ve;
    ++found;
  }
  expect(ok && found == 2, "server: two image parts (image_url object, input_image string) -> each image's ids between its vision markers, in order (" +
                               std::to_string(st) + ", " + std::to_string(found) + " found, " + std::to_string(media.sizes.size()) + " decoded)");
  {  // the server times each image's fetch and decode for the hook; /metrics shows the hook's image counters
    const bool timed = media.host.size() == 2 && media.host[0].fetch_ms > 0 && media.host[0].decode_ms > 0 && media.host[0].resize_ms == 0;
    const auto m = xenithium::http::request("GET", r.base + "/metrics", "", 10);
    auto line = [&](const std::string &series) {  // the series' value, -1 when absent
      const size_t at = m.body.find("\n" + series);
      if (at == std::string::npos) return -1.0;
      const size_t sp = m.body.find("} ", at);
      return sp == std::string::npos ? -1.0 : std::strtod(m.body.c_str() + sp + 2, nullptr);
    };
    const double images = line("xenithium:vision_images_total"), enc_s = line("xenithium:vision_encode_seconds_total"),
                 build_s = line("xenithium:vision_build_seconds_total"), decode_s = line("xenithium:vision_host_seconds_total{model_name=\"test-model\",part=\"decode\"");
    expect(timed && images == 2 && enc_s == 1.5 && build_s == 0.25 && decode_s > 0 && line("xenithium:vision_cache_hits_total") == 1,
           "server: images get their fetch / decode ms; /metrics has the xenithium:vision_* counters (" + std::to_string(images) + " images, " +
               std::to_string(enc_s) + " s encode, decode " + std::to_string(decode_s) + " s)");
    expect(line("xenithium:vision_encoded_by_placement_total{model_name=\"test-model\",placement=\"host\"") == 2 &&
               line("xenithium:vision_encoded_by_placement_total{model_name=\"test-model\",placement=\"card\"") == 1 &&
               line("xenithium:vision_encode_seconds_by_placement_total{model_name=\"test-model\",placement=\"host\"") == 9.0 &&
               line("xenithium:vision_encode_seconds_by_placement_total{model_name=\"test-model\",placement=\"card\"") == 0.4 &&
               line("xenithium:vision_build_seconds_by_placement_total{model_name=\"test-model\",placement=\"host\"") == 1.5 &&
               line("xenithium:vision_build_seconds_by_placement_total{model_name=\"test-model\",placement=\"card\"") == 0.25,
           "server: /metrics splits the vision encoder's images, time and build time by placement (card / host)");
  }
  int s1 = 0, s2 = 0, s3 = 0, s4 = 0;
  post(r.base + "/v1/chat/completions", body("{\"type\":\"image_url\",\"image_url\":{\"url\":\"file:///tmp/a.png\"}}"), &s1);
  post(r.base + "/v1/chat/completions", body("{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AAAA\"}}"), &s2);
  post(r.base + "/v1/chat/completions",
       "{\"messages\":[{\"role\":\"system\",\"content\":[" + img_obj + "]},{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4}", &s3);
  const auto lp = post(r.base + "/v1/chat/completions", body(img_obj, ",\"prompt_logprobs\":0"), &s4);
  const json::Value *pl = lp.get("prompt_logprobs");
  bool pad_listed = false;
  if (pl && pl->is_array())
    for (const auto &e : pl->arr)
      if (e.is_object())
        for (const auto &kv : e.obj)
          if (kv.first == std::to_string(media.pad)) pad_listed = true;
  expect(s1 == 400 && s2 == 400 && s3 == 400, "server: a file: image URL, undecodable data and a system-message image get 400 (" + std::to_string(s1) + " / " +
                                                  std::to_string(s2) + " / " + std::to_string(s3) + ")");
  expect(s4 == 200 && pad_listed, "server: prompt logprobs with an image list the image token at its positions (" + std::to_string(s4) + ")");

  {  // /v1/responses with input_text + input_image parts
    int rs = 0;
    const size_t n0 = media.sizes.size();
    post(r.base + "/v1/responses", "{\"input\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"What is it?\"}," + img_in + "]}],\"max_output_tokens\":4}", &rs);
    std::vector<int32_t> g;
    {
      std::lock_guard<std::mutex> lk(rec.mu);
      if (!rec.got.empty()) g = rec.got.back().first;
    }
    bool has = false;
    for (size_t i = 0; i + 1 < g.size(); ++i) has |= g[i] == vs && g[i + 1] >= 300000;
    expect(rs == 200 && media.sizes.size() == n0 + 1 && has, "server: /v1/responses takes input_image parts (" + std::to_string(rs) + ")");
  }
  {  // the chat route takes the Responses API's part names too (a bridge that passes them through)
    int st = 0;
    post(r.base + "/v1/chat/completions", body("{\"type\":\"input_text\",\"text\":\"What is it?\"},{\"type\":\"text\",\"text\":\"?\"}"), &st);
    expect(st == 200, "server: /v1/chat/completions takes input_text parts (" + std::to_string(st) + ")");
  }
  {  // a video_url part -> per frame: timestamp tokens, <|vision_start|>, its ids, <|vision_end|>, inside the template's markers
    media.vpad = tok.token_id("<|video_pad|>"), media.vs = vs, media.ve = ve;
    int st2 = 0;
    const std::string vid = "data:video/mp4;base64," + xenithium::util::base64_encode("fake video bytes");
    const auto v = post(r.base + "/v1/chat/completions", body("{\"type\":\"text\",\"text\":\"What happens?\"},{\"type\":\"video_url\",\"video_url\":{\"url\":\"" + vid + "\"}}"), &st2);
    if (st2 != 200) std::printf("  video: %s\n", json::dump(v).c_str());
    std::vector<int32_t> g;
    {
      std::lock_guard<std::mutex> lk(rec.mu);
      if (!rec.got.empty()) g = rec.got.back().first;
    }
    std::vector<int32_t> want = {vs};
    const int64_t b0 = media.next - 2000;
    for (int f = 0; f < 2; ++f) {
      for (int32_t t : tok.encode(f == 0 ? "<0.5 seconds>" : "<1.5 seconds>")) want.push_back(t);
      want.push_back(vs);
      for (int i = 0; i < 3; ++i) want.push_back(static_cast<int32_t>(b0 + f * 1000 + i));
      want.push_back(ve);
    }
    want.push_back(ve);
    const bool has = std::search(g.begin(), g.end(), want.begin(), want.end()) != g.end();
    expect(st2 == 200 && has && media.video_bytes == 16 && std::count(g.begin(), g.end(), media.vpad) == 0,
           "server: a video_url part -> the frames' timestamps and ids between the template's vision markers (" + std::to_string(st2) + ")");
    const auto video_time_left = media.video_deadline - std::chrono::steady_clock::now();
    expect(video_time_left > std::chrono::seconds(0) && video_time_left <= xenithium::server::Config{}.media_work,
           "server: the video hook gets the request's media deadline, within media_work of the request");
    int st3 = 0;
    post(r.base + "/v1/chat/completions", body("{\"type\":\"video_url\",\"video_url\":{\"url\":\"data:video/mp4;base64,AAAA\"}}"), &st3);
    expect(st3 == 400, "server: a video the hook refuses gets 400 (" + std::to_string(st3) + ")");
  }
  test_placeholder_literals(r.base, rec, media, tok, *chat, img_obj, body);
  {  // copies of one small image past the context: refused at the image that passes it, the rest never decoded
    constexpr int kCopies = 2000;  // the fake hook's images take 6, 7, 8... tokens: about 120 fill the 8192 context
    std::string parts;
    for (int i = 0; i < kCopies; ++i) parts += (i ? "," : "") + img_obj;
    const size_t decoded_before = media.sizes.size();
    int st3 = 0;
    const auto v = post(r.base + "/v1/chat/completions", body(parts), &st3);
    const json::Value *e = v.get("error");
    const std::string *msg = e ? e->get_string("message") : nullptr;
    const size_t decoded = media.sizes.size() - decoded_before;
    expect(st3 == 400 && msg && msg->find("maximum context length") != std::string::npos && decoded < kCopies / 10,
           "server: images past the context are refused at the one that passes it, the rest not decoded (" + std::to_string(st3) + ", " +
               std::to_string(decoded) + " of " + std::to_string(kCopies) + " decoded)");
  }
  // http(s) image URLs, fetched by the server (a local file server; the fetcher's own gate is test-fetch)
  FileServer files({{"/c.png", png}});
  const std::string url = "http://127.0.0.1:" + std::to_string(files.port());
  const size_t before = media.sizes.size();
  int u1 = 0, u2 = 0, u3 = 0;
  post(r.base + "/v1/chat/completions", body("{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + url + "/c.png\"}}"), &u1);
  const bool same = media.sizes.size() == before + 1 && media.sizes.back() == media.sizes.front();
  const auto e2 = post(r.base + "/v1/chat/completions", body("{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + url + "/missing.png\"}}"), &u2);
  const json::Value *ee = e2.get("error");
  const std::string *em = ee ? ee->get_string("message") : nullptr;
  expect(u1 == 200 && same, "server: an http image URL is fetched and decoded like its data: URL (" + std::to_string(u1) + ")");
  expect(u2 == 400 && em && em->find("HTTP 404") != std::string::npos, "server: a missing http image gets 400 with the status (" + std::to_string(u2) + ")");
  {  // a request's links share one download cap: the second copy goes past it
    int u4 = 0;
    const std::string link = "{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + url + "/c.png\"}}";
    const auto e4 = post(r.base + "/v1/chat/completions", body(link + "," + link), &u4);
    const json::Value *e4e = e4.get("error");
    const std::string *e4m = e4e ? e4e->get_string("message") : nullptr;
    expect(u4 == 400 && e4m && e4m->find("image 2:") != std::string::npos && e4m->find("together") != std::string::npos,
           "server: two links past the request's download cap get 400 on the second (" + std::to_string(u4) + ")");
  }
  {  // without XEN_MEDIA_DOMAINS a link to this machine is refused before any connect
    core::StubEngine stub3(sc);
    FakeMedia media3;
    media3.pad = media.pad;
    Running r3;
    start_server(r3, stub3, tok, chat.get(), 0, {}, 2, &media3, kVocab);
    int u5 = 0;
    const auto e5 = post(r3.base + "/v1/chat/completions", body("{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + url + "/c.png\"}}"), &u5);
    const json::Value *e5e = e5.get("error");
    const std::string *e5m = e5e ? e5e->get_string("message") : nullptr;
    expect(u5 == 400 && e5m && e5m->find("XEN_MEDIA_DOMAINS") != std::string::npos && media3.sizes.empty(),
           "server: a loopback image link without an allow-list gets 400 naming XEN_MEDIA_DOMAINS (" + std::to_string(u5) + ")");
  }
  {
    core::StubEngine stub2(sc);
    FakeMedia media2;
    media2.pad = media.pad;
    xenithium::util::FetchOptions off;
    off.enabled = false;
    Running r2;
    start_server(r2, stub2, tok, chat.get(), 0, {}, 2, &media2, kVocab, &off);
    const auto e3 = post(r2.base + "/v1/chat/completions", body("{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + url + "/c.png\"}}"), &u3);
    const json::Value *e3e = e3.get("error");
    const std::string *e3m = e3e ? e3e->get_string("message") : nullptr;
    expect(u3 == 400 && e3m && e3m->find("XEN_MEDIA_URLS") != std::string::npos, "server: --media-urls 0 refuses http URLs naming the switch (" + std::to_string(u3) + ")");
  }
  {  // explicit Tokens::ids (NemoChonk's [IMG] rows + [IMG_BREAK] / [IMG_END] markers) replace the placeholder in order
    core::StubEngine stub4(sc);
    RecEngine rec4(stub4);
    FakeMedia media4;
    media4.pad = media.pad;
    media4.explicit_ids = true;
    Running r4;
    start_server(r4, rec4, tok, chat.get(), 0, {}, 2, &media4, kVocab);
    int st4 = 0;
    const auto v4 = post(r4.base + "/v1/chat/completions", body("{\"type\":\"text\",\"text\":\"Look\"}," + img_obj, ",\"prompt_logprobs\":0"), &st4);
    std::vector<int32_t> g;
    {
      std::lock_guard<std::mutex> lk(rec4.mu);
      if (!rec4.got.empty()) g = rec4.got.back().first;
    }
    const std::vector<int32_t> want = {vs, 300000, 300001, 12, 300002, 300003, 13, ve};
    const bool found = std::search(g.begin(), g.end(), want.begin(), want.end()) != g.end();
    bool pad_listed = false;
    if (const json::Value *pl = v4.get_array("prompt_logprobs"))
      for (const auto &entry : pl->arr)
        if (entry.is_object())
          for (const auto &kv : entry.obj) pad_listed |= kv.first == std::to_string(media4.pad);
    expect(st4 == 200 && found && pad_listed && std::count(g.begin(), g.end(), media4.pad) == 0,
           "server: explicit Tokens::ids replace the image placeholder in order; prompt_logprobs list the image token (" + std::to_string(st4) +
               ", found " + std::to_string(found) + ", pad " + std::to_string(pad_listed) + ")");
  }
}

// A media hook whose images take until the test releases them: stands in for a slow download, decode or video.
struct HeldMedia final : xenithium::server::MediaHook {
  int32_t pad = -1;
  std::mutex mu;
  std::condition_variable cv;
  int entered = 0;
  bool released = false;
  bool add_image(const xenithium::util::Image &, const xenithium::util::ImageHostMs &, Tokens &out, int &, std::string &) override {
    std::unique_lock<std::mutex> lk(mu);
    ++entered;
    cv.notify_all();
    cv.wait(lk, [&] { return released; });
    out.base = 400000, out.count = 4;
    out.lease = std::make_shared<int>(0);
    return true;
  }
  int32_t image_token() const override { return pad; }
  int64_t max_pixels() const override { return 1 << 20; }
  bool wait_entered(int n, std::chrono::milliseconds limit) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, limit, [&] { return entered >= n; });
  }
  void release() {
    std::lock_guard<std::mutex> lk(mu);
    released = true;
    cv.notify_all();
  }
};

// A stub engine for the media tests: a short scripted answer, two slots.
core::StubConfig media_stub_config(const text::Tokenizer &tok) {
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 8192;
  sc.script = tok.encode("Fine.");
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.slots = 2;
  return sc;
}

// A chat request whose user message is `images` copies of one small PNG, as data: URLs, sent raw on a new connection
// (the caller reads or closes it).
int send_png_request(int port, int images) {
  std::ifstream f(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/vision/c_rgb.png", std::ios::binary);
  std::stringstream png;
  png << f.rdbuf();
  const std::string part = "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," + xenithium::util::base64_encode(png.str()) + "\"}}";
  std::string parts;
  for (int i = 0; i < images; ++i) parts += (i ? "," : "") + part;
  const std::string body = "{\"messages\":[{\"role\":\"user\",\"content\":[" + parts + "]}],\"max_tokens\":4}";
  const int fd = raw_connect(port);
  raw_send(fd, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                   std::to_string(body.size()) + "\r\n\r\n" + body);
  return fd;
}

int entered_count(HeldMedia &media) {
  std::lock_guard<std::mutex> lk(media.mu);
  return media.entered;
}

// A client that leaves while its images are prepared stops its media work at the image it is on: the next ones are
// never fetched, decoded or handed to the vision store.
void test_media_client_left(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubEngine stub(media_stub_config(tok));
  HeldMedia media;
  media.pad = tok.token_id("<|image_pad|>");
  Running r;
  start_server(r, stub, tok, chat.get(), 0, {}, 2, &media, kVocab);
  constexpr int kImages = 5;
  const int fd = send_png_request(r.srv->port(), kImages);
  const bool in_media = media.wait_entered(1, std::chrono::seconds(5));
  ::close(fd);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));  // the server sees the close
  media.release();
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  const int entered = entered_count(media);
  expect(in_media && entered == 1, "server: a client that leaves during its first image stops the rest (" + std::to_string(entered) + " of " +
                                       std::to_string(kImages) + " images reached the vision store)");
}

// One request's media work has one deadline (Config::media_work): a request whose first image outlasts it gets 400
// naming the limit before its next image is decoded, so many parts cannot hold a media lane for hours.
void test_media_deadline(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubEngine stub(media_stub_config(tok));
  HeldMedia media;
  media.pad = tok.token_id("<|image_pad|>");
  Running r;
  constexpr std::chrono::seconds kMediaWork{1};
  start_server(r, stub, tok, chat.get(), 0, {}, 2, &media, kVocab, nullptr, [&](xenithium::server::Config &cfg) { cfg.media_work = kMediaWork; });
  constexpr int kImages = 5;
  const int fd = send_png_request(r.srv->port(), kImages);
  const bool in_media = media.wait_entered(1, std::chrono::seconds(5));
  std::this_thread::sleep_for(kMediaWork + std::chrono::milliseconds(200));  // the first image outlasts the request's media time
  media.release();
  const std::string answer = read_within(fd, 3000);  // a short answer: one read
  ::close(fd);
  const int entered = entered_count(media);
  expect(in_media && answer.starts_with("HTTP/1.1 400") && answer.find("took longer than the 1 s") != std::string::npos && entered == 1,
         "server: a request's media work past its deadline gets 400 before the next image (" + std::to_string(entered) + " of " +
             std::to_string(kImages) + " images reached the vision store; '" + answer.substr(0, 12) + "')");
}

// Requests with images or videos run on all prepare threads but one, so slow media work never holds every thread:
// with two threads and two image requests stuck in their media, a text request is still prepared and answered. A
// request that hides its media keys behind JSON escapes (so the server cannot tell it from text) is refused.
void test_media_lane(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 8192;
  sc.script = tok.encode("Fine.");
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.slots = 4;
  core::StubEngine stub(sc);
  HeldMedia media;
  media.pad = tok.token_id("<|image_pad|>");
  Running r;
  start_server(r, stub, tok, chat.get(), 0, {}, 2, &media, kVocab);
  const std::string png = [] {
    std::ifstream f(std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/vision/c_rgb.png", std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
  }();
  const std::string data = "data:image/png;base64," + xenithium::util::base64_encode(png);
  const std::string image_body =
      "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + data + "\"}}]}],\"max_tokens\":4}";
  int image_status[2] = {};
  std::vector<std::thread> held;
  for (int i = 0; i < 2; ++i)
    held.emplace_back([&, i] { image_status[i] = xenithium::http::request("POST", r.base + "/v1/chat/completions", image_body, 30).status; });
  media.wait_entered(1, std::chrono::seconds(5));
  std::this_thread::sleep_for(std::chrono::milliseconds(200));  // the second image request is queued (or, unlaned, held too)
  const auto t0 = std::chrono::steady_clock::now();
  int text_status = 0;  // 0: no answer within 3 s (every prepare thread held)
  try {
    text_status =
        xenithium::http::request("POST", r.base + "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4}", 3).status;
  } catch (const std::exception &) {
  }
  const double text_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  int entered_while_held = 0;
  {
    std::lock_guard<std::mutex> lk(media.mu);
    entered_while_held = media.entered;
  }
  media.release();
  for (auto &t : held) t.join();
  expect(text_status == 200 && entered_while_held == 1,
         "server: a text request is answered while image requests hold their prepare lane (" + std::to_string(text_status) + " in " +
             std::to_string(static_cast<int>(text_ms)) + " ms, " + std::to_string(entered_while_held) + " image(s) in their media at once)");
  expect(image_status[0] == 200 && image_status[1] == 200,
         "server: the held image requests finish once released (" + std::to_string(image_status[0]) + ", " + std::to_string(image_status[1]) + ")");
  int escaped = 0;
  const auto ev = post(r.base + "/v1/chat/completions",
                       "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"\\u0069mage_url\",\"\\u0069mage_url\":{\"url\":\"" + data +
                           "\"}}]}],\"max_tokens\":4}",
                       &escaped);
  const json::Value *ee = ev.get("error");
  const std::string *em = ee ? ee->get_string("message") : nullptr;
  expect(escaped == 400 && em && em->find("escape") != std::string::npos,
         "server: media keys written with JSON escapes are refused (" + std::to_string(escaped) + ")");
}

// A client grammar not compiled yet leaves its prepare thread for its lane's worker, so slow grammars never hold every
// prepare thread: with two threads, a regex (one lane) and a schema with number limits (the other lane) both stuck in
// the grammar check, a plain chat is still answered. A third grammar queued behind the held regex is told to retry when
// the lanes' wait (SpecCache::max_wait) is over, not when the regex ends; the held ones finish once released. With no
// prepare threads the loop thread defers it the same way.
void test_grammar_lanes(const std::string &tokdir) {
  if (!text::xgrammar_available()) {
    std::printf("server: built without xgrammar, the grammar lanes' cases skipped\n");
    return;
  }
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 8192;
  sc.script = tok.encode("Fine.");
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.slots = 4;
  core::StubEngine stub(sc);
  const auto dir = std::filesystem::temp_directory_path() / ("xen-test-grammar-lanes-" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  std::filesystem::remove(dir / "release");
  // The grammar checker's child, played by a shell: a source naming "hold" (the regexes) or "minimum" (the schema)
  // marks itself held (a file per kind) and passes once the test makes the release file; any other source passes.
  const std::string d = dir.string();
  const std::string child = "echo ready; while read kind n; do s=$(head -c $n); case $s in *hold*|*minimum*) touch " + d +
                            "/held-$kind; while [ ! -e " + d + "/release ]; do sleep 0.01; done;; esac; echo '{\"ok\":true}'; done";
  Running r;
  start_server(r, stub, tok, chat.get(), 0, {}, 2, nullptr, kVocab, nullptr,
               [&](xenithium::server::Config &cfg) { cfg.grammar_check = {"/bin/sh", "-c", child}; });
  const auto completion_status = [&](const std::string &guided) {
    try {
      return xenithium::http::request("POST", r.base + "/v1/completions", "{\"prompt\":\"x\",\"max_tokens\":4," + guided + "}", 30).status;
    } catch (const std::exception &) {
      return 0;
    }
  };
  int regex_status = 0, schema_status = 0;
  std::thread regex([&] { regex_status = completion_status("\"guided_regex\":\"holdA\""); });
  std::thread schema([&] { schema_status = completion_status(R"("guided_json":{"type":"integer","minimum":1,"maximum":10})"); });
  const auto held = [&](const char *kind) { return std::filesystem::exists(dir / (std::string("held-") + kind)); };
  for (int i = 0; i < 500 && !(held("regex") && held("json_schema")); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  const bool both_held = held("regex") && held("json_schema");
  xenithium::http::Response behind;
  std::thread queued([&] {
    try {
      behind = xenithium::http::request("POST", r.base + "/v1/completions", R"({"prompt":"x","max_tokens":4,"guided_regex":"holdC"})", 6);
    } catch (const std::exception &) {  // no answer within 6 s: status 0
    }
  });
  int text_status = 0;  // 0: no answer within 3 s (every prepare thread held)
  try {
    text_status = xenithium::http::request("POST", r.base + "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4}", 3).status;
  } catch (const std::exception &) {
  }
  queued.join();  // answered at the lanes' wait while the regex in front of it is still held
  const bool still_held = !std::filesystem::exists(dir / "release");
  std::ofstream(dir / "release").put('\n');
  regex.join();
  schema.join();
  expect(both_held && text_status == 200, "server: a chat is answered while a regex and a schema with number limits hold their grammar check (" +
                                              std::to_string(text_status) + ")");
  expect(still_held && behind.status == 503 && behind.body.find("retry later") != std::string::npos,
         "server: a grammar queued behind a held one is told to retry at the lanes' wait (" + std::to_string(behind.status) + ")");
  expect(regex_status == 200 && schema_status == 200,
         "server: the held grammars finish once released (" + std::to_string(regex_status) + ", " + std::to_string(schema_status) + ")");

  core::StubEngine inline_stub(sc);
  Running inline_server;
  start_server(inline_server, inline_stub, tok, chat.get(), 0, {}, 0, nullptr, kVocab, nullptr,
               [&](xenithium::server::Config &cfg) { cfg.grammar_check = {"/bin/sh", "-c", child}; });
  int inline_status = 0;
  post(inline_server.base + "/v1/completions", "{\"prompt\":\"x\",\"max_tokens\":4,\"guided_regex\":\"b+\"}", &inline_status);
  expect(inline_status == 200, "server: with no prepare threads a client grammar is compiled on its lane's worker (" + std::to_string(inline_status) + ")");
  std::filesystem::remove_all(dir);
}


// POST /v1/responses (stateless, over the chat path). The input -> messages translation is checked on the
// rendered prompt (RecEngine), the output items and the streamed events on the stub's scripted reply.
std::vector<std::pair<std::string, json::Value>> sse_events(const std::string &body) {
  std::vector<std::pair<std::string, json::Value>> out;
  size_t p = 0;
  while ((p = body.find("event: ", p)) != std::string::npos) {
    const size_t nl = body.find('\n', p);
    const std::string type = body.substr(p + 7, nl - p - 7);
    const size_t d = body.find("data: ", nl);
    const size_t e = body.find("\n\n", d);
    json::Value v;
    json::parse(body.substr(d + 6, e - d - 6), v);
    out.emplace_back(type, v);
    p = e;
  }
  return out;
}

void test_responses(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  const std::string script = "Let me think.</think>The answer is 4.";
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode(script);
  sc.script.push_back(tok.token_id("<|im_end|>"));
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.tokens_per_step = 2;
  sc.slots = 2;
  core::StubEngine stub(sc);
  RecEngine rec(stub);
  Running r;
  start_server(r, rec, tok, chat.get());
  const int n_script = static_cast<int>(tok.encode(script).size());
  auto last_prompt = [&] {
    std::lock_guard<std::mutex> lk(rec.mu);
    std::string s;
    if (!rec.got.empty())
      for (int32_t t : rec.got.back().first) tok.decode_piece(t, s, false);
    return s;
  };
  {  // string input + instructions, non-streaming
    int st = 0;
    const auto v = post(r.base + "/v1/responses", "{\"input\":\"2+2?\",\"instructions\":\"Be brief.\",\"max_output_tokens\":64,\"temperature\":0}", &st);
    const std::string prompt = last_prompt();
    const json::Value *out = v.get_array("output");
    const std::string *id = v.get_string("id"), *obj = v.get_string("object"), *status = v.get_string("status");
    std::string reasoning, text, types;
    if (out)
      for (const auto &it : out->arr) {
        types += (types.empty() ? "" : ",") + (it.get_string("type") ? *it.get_string("type") : std::string("?"));
        if (const json::Value *c = it.get_array("content"); c && !c->arr.empty()) {
          if (const std::string *t = c->arr[0].get_string("text")) (*it.get_string("type") == "reasoning" ? reasoning : text) = *t;
        }
      }
    const json::Value *u = v.get_object("usage");
    expect(st == 200 && id && id->rfind("resp_", 0) == 0 && obj && *obj == "response" && status && *status == "completed" &&
               types == "reasoning,message" && reasoning == "Let me think." && text == "The answer is 4." && u && u->get("input_tokens") &&
               u->get("output_tokens") && u->get("output_tokens")->num == n_script + 1 && u->get_object("output_tokens_details") &&
               u->get_object("output_tokens_details")->get("reasoning_tokens")->num > 0,
           "server: /v1/responses: reasoning item + message, usage with reasoning tokens (" + std::to_string(st) + ", " + types + ", \"" + reasoning +
               "\" / \"" + text + "\")");
    expect(prompt.rfind("<|im_start|>system\n", 0) == 0 && prompt.find("Be brief.<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n") != std::string::npos,
           "server: /v1/responses: instructions -> system message, input string -> user message (" + prompt + ")");
    const std::string *ins = v.get_string("instructions");
    expect(ins && *ins == "Be brief." && v.get("max_output_tokens") && v.get("max_output_tokens")->num == 64 && v.get("tools") &&
               v.get("tools")->is_array() && v.get_string("tool_choice") && *v.get_string("tool_choice") == "auto",
           "server: /v1/responses: the response echoes instructions, max_output_tokens, tools, tool_choice");
  }
  {  // the token limit: incomplete
    int st = 0;
    const auto v = post(r.base + "/v1/responses", "{\"input\":\"x\",\"max_output_tokens\":3}", &st);
    const std::string *status = v.get_string("status");
    const json::Value *inc = v.get_object("incomplete_details");
    expect(st == 200 && status && *status == "incomplete" && inc && inc->get_string("reason") && *inc->get_string("reason") == "max_output_tokens",
           "server: /v1/responses: max_output_tokens reached -> status incomplete, reason max_output_tokens");
  }
  {  // items: messages with input_text parts, a function call and its output, an assistant message; function tools
    int st = 0;
    const std::string body =
        "{\"input\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"Weather in Paris?\"}]},"
        "{\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\": \\\"Paris\\\"}\"},"
        "{\"type\":\"function_call_output\",\"call_id\":\"call_1\",\"output\":\"sunny, 21 C\"},"
        "{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"It is sunny.\"}]},"
        "{\"role\":\"user\",\"content\":\"thanks\"}],"
        "\"tools\":[{\"type\":\"function\",\"name\":\"get_weather\",\"description\":\"weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}],"
        "\"max_output_tokens\":4}";
    post(r.base + "/v1/responses", body, &st);
    const std::string prompt = last_prompt();
    const bool tools = prompt.find("\"name\": \"get_weather\"") != std::string::npos;
    const bool call = prompt.find("<function=get_weather>") != std::string::npos && prompt.find("Paris") != std::string::npos;
    const bool result = prompt.find("<tool_response>\nsunny, 21 C\n</tool_response>") != std::string::npos;
    const bool order = prompt.find("Weather in Paris?") < prompt.find("<function=get_weather>") &&
                       prompt.find("sunny, 21 C") < prompt.find("It is sunny.") && prompt.find("It is sunny.") < prompt.find("thanks");
    expect(st == 200 && tools && call && result && order,
           "server: /v1/responses: input_text parts, function_call / function_call_output items and an assistant message render as the chat turns, flat tools as chat tools (" +
               std::to_string(st) + std::string(tools ? "" : " no-tools") + (call ? "" : " no-call") + (result ? "" : " no-result") + (order ? "" : " order") + ")");
  }
  {  // refusals
    int s1 = 0, s3 = 0, s4 = 0, s5 = 0;
    post(r.base + "/v1/responses", "{\"input\":\"x\",\"previous_response_id\":\"resp_1\"}", &s1);
    post(r.base + "/v1/responses", "{\"input\":[{\"type\":\"item_reference\",\"id\":\"x\"}]}", &s3);
    post(r.base + "/v1/responses", "{\"instructions\":\"x\"}", &s4);
    const auto g = xenithium::http::request("GET", r.base + "/v1/responses/resp_123", "", 10);
    s5 = g.status;
    expect(s1 == 400 && s3 == 400 && s4 == 400 && s5 == 404,
           "server: /v1/responses refuses previous_response_id, item references, a missing input (400) and retrieval (404) (" +
               std::to_string(s1) + " " + std::to_string(s3) + " " + std::to_string(s4) + " " + std::to_string(s5) + ")");
  }
  {  // to_chat names the types it left out, in the request's order
    json::Value req, chat_req;
    std::string e, param;
    std::vector<std::string> left_out;
    const bool parsed = json::parse("{\"input\":\"x\",\"tools\":[{\"type\":\"web_search\"},{\"type\":\"function\",\"name\":\"f\"},{\"type\":\"image_generation\"}]}", req, &e);
    const bool ok = parsed && xenithium::server::responses::to_chat(req, chat_req, e, param, &left_out);
    expect(ok && left_out == std::vector<std::string>{"web_search", "image_generation"}, "responses: to_chat names the tool types it left out");
  }
  {  // a malformed tool is refused, not left out; so is a forced call when no function tool is left
    const std::string fn = "{\"type\":\"function\",\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}";
    const std::string search = "\"tools\":[{\"type\":\"web_search\"}]";
    const struct {
      const char *what;
      std::string fields;
      int status;
    } cases[] = {
        {"a tool without a type", "\"tools\":[" + fn + ",{\"name\":\"lost\"}]", 400},
        {"a tool with an empty type", "\"tools\":[{\"type\":\"\",\"name\":\"lost\"}]", 400},
        {"a tool that is a string", "\"tools\":[\"get_weather\"]", 400},
        {"a namespace without its tools", "\"tools\":[{\"type\":\"namespace\",\"name\":\"goals\"}]", 400},
        {"only web_search, a call required", search + ",\"tool_choice\":\"required\"", 400},
        {"only web_search, a function named", search + ",\"tool_choice\":{\"type\":\"function\",\"name\":\"get_weather\"}", 400},
        {"only web_search, tool_choice auto", search + ",\"tool_choice\":\"auto\"", 200},
        {"only web_search, tool_choice none", search + ",\"tool_choice\":\"none\"", 200},
    };
    for (const auto &c : cases) {
      int st = 0;
      post(r.base + "/v1/responses", "{\"input\":\"x\"," + c.fields + ",\"max_output_tokens\":4}", &st);
      expect(st == c.status, "server: /v1/responses: " + std::string(c.what) + " -> " + std::to_string(c.status) + " (" + std::to_string(st) + ")");
    }
  }
  {  // hosted tools are left out of the prompt; a namespace's members are offered under "namespace.name"
    int st = 0;
    post(r.base + "/v1/responses",
         "{\"input\":\"x\",\"tools\":[{\"type\":\"web_search\"},"
         "{\"type\":\"namespace\",\"name\":\"goals\",\"tools\":[{\"type\":\"function\",\"name\":\"create_goal\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}]},"
         "{\"type\":\"function\",\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}],\"max_output_tokens\":4}",
         &st);
    const std::string prompt = last_prompt();
    const bool kept = prompt.find("\"name\": \"get_weather\"") != std::string::npos;
    const bool grouped = prompt.find("\"name\": \"goals.create_goal\"") != std::string::npos;
    const bool left_out = prompt.find("web_search") == std::string::npos;
    expect(st == 200 && kept && grouped && left_out,
           "server: /v1/responses leaves web_search out of the prompt and offers function and namespace tools (" + std::to_string(st) +
               std::string(kept ? "" : " no-function-tool") + (grouped ? "" : " no-namespace-tool") + (left_out ? "" : " not-left-out") + ")");
  }
  {  // streaming: the event sequence
    const auto res = xenithium::http::request("POST", r.base + "/v1/responses",
                                              "{\"input\":\"x\",\"stream\":true,\"max_output_tokens\":64}", 30);
    const auto ev = sse_events(res.body);
    std::string seq, reasoning, text;
    bool numbered = true;
    std::string final_status, final_text;
    for (size_t i = 0; i < ev.size(); ++i) {
      const auto &[type, v] = ev[i];
      const json::Value *sn = v.get("sequence_number");
      numbered = numbered && sn && sn->num == static_cast<double>(i) && v.get_string("type") && *v.get_string("type") == type;
      if (type == "response.reasoning_text.delta" || type == "response.output_text.delta") {
        (type == "response.output_text.delta" ? text : reasoning) += v.get_string("delta") ? *v.get_string("delta") : "";
        if (seq.size() < 7 || seq.substr(seq.size() - 6) != "delta,") seq += "delta,";
        continue;
      }
      seq += type.substr(type.find('.') + 1) + ",";
      if (type == "response.completed")
        if (const json::Value *resp = v.get_object("response")) {
          final_status = resp->get_string("status") ? *resp->get_string("status") : "";
          if (const json::Value *o = resp->get_array("output"); o && o->arr.size() == 2)
            if (const json::Value *c = o->arr[1].get_array("content"); c && !c->arr.empty() && c->arr[0].get_string("text")) final_text = *c->arr[0].get_string("text");
        }
    }
    const std::string want = "created,in_progress,output_item.added,reasoning_part.added,delta,reasoning_text.done,reasoning_part.done,output_item.done,"
                             "output_item.added,content_part.added,delta,output_text.done,content_part.done,output_item.done,completed,";
    expect(res.status == 200 && numbered && seq == want && reasoning == "Let me think." && text == "The answer is 4." && final_status == "completed" &&
               final_text == text && res.body.find("[DONE]") == std::string::npos,
           "server: /v1/responses stream: the reference's events in order, numbered, deltas == the final output (" + seq + " \"" + reasoning + "\" / \"" +
               text + "\" / " + final_status + " / \"" + final_text + "\" " + (numbered ? "numbered" : "unnumbered") + ")");
  }
  std::printf("  responses: %d script tokens\n", n_script);
}

void test_responses_tools(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  const std::string script = "ok</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode(script);
  sc.script.push_back(tok.token_id("<|im_end|>"));
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.tokens_per_step = 3;
  sc.slots = 2;
  core::StubEngine stub(sc);
  Running r;
  start_server(r, stub, tok, chat.get());
  const std::string tools = "\"tools\":[{\"type\":\"function\",\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}]";
  int st = 0;
  const auto v = post(r.base + "/v1/responses", "{\"input\":\"Weather in Paris?\"," + tools + "}", &st);
  const json::Value *out = v.get_array("output");
  const json::Value *fc = nullptr;
  if (out)
    for (const auto &it : out->arr)
      if (it.get_string("type") && *it.get_string("type") == "function_call") fc = &it;
  const std::string *args = fc ? fc->get_string("arguments") : nullptr;
  expect(st == 200 && fc && fc->get_string("name") && *fc->get_string("name") == "get_weather" && args && *args == "{\"city\": \"Paris\"}" &&
             fc->get_string("call_id") && fc->get_string("id") && fc->get_string("id")->rfind("fc_", 0) == 0,
         "server: /v1/responses: a tool call becomes a function_call item (name, arguments, call_id)");
  const auto res = xenithium::http::request("POST", r.base + "/v1/responses", "{\"input\":\"Weather in Paris?\",\"stream\":true," + tools + "}", 30);
  const auto ev = sse_events(res.body);
  std::string streamed, done_args, added_name;
  for (const auto &[type, e] : ev) {
    if (type == "response.function_call_arguments.delta" && e.get_string("delta")) streamed += *e.get_string("delta");
    if (type == "response.function_call_arguments.done" && e.get_string("arguments")) done_args = *e.get_string("arguments");
    if (type == "response.output_item.added")
      if (const json::Value *it = e.get_object("item"); it && it->get_string("name")) added_name = *it->get_string("name");
  }
  expect(res.status == 200 && added_name == "get_weather" && streamed == "{\"city\": \"Paris\"}" && done_args == streamed && !ev.empty() &&
             ev.back().first == "response.completed",
         "server: /v1/responses stream: function_call item added, argument deltas, arguments done, completed");
}

// The tools as Codex sends them: declared in an additional_tools input item, grouped in namespaces ("functions" is the
// default one), one of them "custom" (raw text in place of JSON arguments).
const std::string kCodexTools =
    "{\"type\":\"additional_tools\",\"role\":\"developer\",\"tools\":["
    "{\"type\":\"namespace\",\"name\":\"functions\",\"tools\":[{\"type\":\"custom\",\"name\":\"exec\",\"description\":\"Run code.\","
    "\"format\":{\"type\":\"grammar\",\"syntax\":\"lark\",\"definition\":\"start: SOURCE\"}}]},"
    "{\"type\":\"namespace\",\"name\":\"clock\",\"tools\":[{\"type\":\"function\",\"name\":\"sleep\","
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"ms\":{\"type\":\"integer\"}}}}]}]}";

// The input items and the tools of a Codex conversation, as the chat request they mean.
void test_responses_codex_translation() {
  const std::string input =
      "{\"input\":[" + kCodexTools +
      ",{\"type\":\"message\",\"role\":\"user\",\"content\":\"go\"},"
      "{\"type\":\"custom_tool_call\",\"call_id\":\"c1\",\"name\":\"exec\",\"input\":\"text(1)\\n\"},"
      "{\"type\":\"function_call\",\"call_id\":\"c2\",\"namespace\":\"clock\",\"name\":\"sleep\",\"arguments\":\"{}\"},"
      "{\"type\":\"custom_tool_call_output\",\"call_id\":\"c1\",\"output\":[{\"type\":\"input_text\",\"text\":\"one\"}]},"
      "{\"type\":\"function_call_output\",\"call_id\":\"c2\",\"output\":\"slept\"}]}";
  json::Value req, chat;
  std::string err, param;
  xenithium::server::responses::ToolNames names;
  const bool ok = json::parse(input, req, &err) && xenithium::server::responses::to_chat(req, chat, err, param, nullptr, &names);
  const std::string got = json::dump(chat);
  auto has = [&](const std::string &part) { return got.find(part) != std::string::npos; };
  expect(ok && has("\"name\":\"exec\"") && has("\"name\":\"clock.sleep\"") && has("start: SOURCE"),
         "responses: additional_tools become chat tools, namespaced ones by \"namespace.name\" (" + err + ")");
  const json::Value *messages = ok ? chat.get_array("messages") : nullptr;
  const json::Value *calls = messages && messages->arr.size() == 4 ? messages->arr[1].get_array("tool_calls") : nullptr;
  expect(calls && calls->arr.size() == 2 && has("\"arguments\":\"{\\\"input\\\": \\\"text(1)\\\\n\\\"}\"") &&
             has("\"content\":[{\"type\":\"text\",\"text\":\"one\"}]"),
         "responses: past custom and namespaced calls share one assistant turn, outputs become tool messages (" + got.substr(0, 400) + ")");
  json::Value mail, mailed;
  const std::string agent =
      "{\"input\":[{\"type\":\"agent_message\",\"author\":\"/root/a\",\"recipient\":\"/root\",\"content\":["
      "{\"type\":\"input_text\",\"text\":\"Payload: \"},{\"type\":\"encrypted_content\",\"encrypted_content\":\"done\"}]}]}";
  const bool read = json::parse(agent, mail, &err) && xenithium::server::responses::to_chat(mail, mailed, err, param);
  expect(read && json::dump(mailed).find("{\"role\":\"user\",\"content\":\"Payload: done\"}") != std::string::npos,
         "responses: an agent_message is input text of the turn (" + err + ")");
  const auto exec = xenithium::server::responses::resolve_tool(names, "exec");
  const auto sleep = xenithium::server::responses::resolve_tool(names, "clock.sleep");
  expect(exec.custom && exec.name == "exec" && exec.ns.empty() && !sleep.custom && sleep.name == "sleep" && sleep.ns == "clock",
         "responses: a prompt name resolves to its tool, its namespace and kind");
  expect(xenithium::server::responses::custom_input("{\"input\": \"a\\nb\"}") == "a\nb" &&
             xenithium::server::responses::custom_input("raw text") == "raw text",
         "responses: a custom call's input is read from its arguments, else they are the input");
}

// The same tools served: the model's calls come back as the items Codex dispatches, whole and streamed.
void test_responses_codex_calls(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  const std::string script =
      "ok</think><tool_call>\n<function=exec>\n<parameter=input>\ntext(1)\n</parameter>\n</function>\n</tool_call>\n"
      "<tool_call>\n<function=clock.sleep>\n<parameter=ms>\n5\n</parameter>\n</function>\n</tool_call>";
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode(script);
  sc.script.push_back(tok.token_id("<|im_end|>"));
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.tokens_per_step = 3;
  sc.slots = 2;
  core::StubEngine stub(sc);
  Running r;
  start_server(r, stub, tok, chat.get());
  const std::string input = "\"input\":[" + kCodexTools + ",{\"type\":\"message\",\"role\":\"user\",\"content\":\"go\"}]";
  // the two calls, as their items say them
  auto calls_of = [](const std::vector<const json::Value *> &items) {
    std::string s;
    for (const json::Value *it : items) {
      auto field = [&](const char *k) { return it->get_string(k) ? *it->get_string(k) : std::string("-"); };
      s += field("type") + " " + field("namespace") + " " + field("name") + " " + field("input") + " " + field("arguments") + ";";
    }
    return s;
  };
  const std::string want = "custom_tool_call - exec text(1) -;function_call clock sleep - {\"ms\": 5};";
  int st = 0;
  const auto v = post(r.base + "/v1/responses", "{" + input + "}", &st);
  std::vector<const json::Value *> items;
  if (const json::Value *out = v.get_array("output"))
    for (const auto &it : out->arr)
      if (it.get_string("type") && it.get_string("type")->ends_with("_call")) items.push_back(&it);
  expect(st == 200 && calls_of(items) == want, "server: /v1/responses: custom and namespaced calls (" + calls_of(items) + ")");
  const auto res = xenithium::http::request("POST", r.base + "/v1/responses", "{\"stream\":true," + input + "}", 30);
  const auto ev = sse_events(res.body);
  std::vector<const json::Value *> done;
  std::string custom_delta, function_delta;
  for (const auto &[type, e] : ev) {
    if (type == "response.custom_tool_call_input.delta" && e.get_string("delta")) custom_delta += *e.get_string("delta");
    if (type == "response.function_call_arguments.delta" && e.get_string("delta")) function_delta += *e.get_string("delta");
    if (type == "response.output_item.done")
      if (const json::Value *it = e.get_object("item"); it && it->get_string("type")->ends_with("_call")) done.push_back(it);
  }
  expect(res.status == 200 && calls_of(done) == want && custom_delta == "text(1)" && function_delta == "{\"ms\": 5}" && !ev.empty() &&
             ev.back().first == "response.completed",
         "server: /v1/responses stream: custom input and function arguments deltas, done items (" + calls_of(done) + ")");
  std::string sent, completed;
  const auto ids = [](const json::Value &it) { return *it.get_string("call_id") + " " + *it.get_string("id") + ";"; };
  for (const json::Value *it : done) sent += ids(*it);
  if (const json::Value *resp = ev.empty() ? nullptr : ev.back().second.get_object("response"))
    if (const json::Value *out = resp->get_array("output"))
      for (const auto &it : out->arr)
        if (it.get_string("type") && it.get_string("type")->ends_with("_call")) completed += ids(it);
  expect(!sent.empty() && sent == completed, "server: /v1/responses stream: response.completed repeats the streamed call ids (" + sent + " / " + completed + ")");
}

// tool_choice required over tools that each define an "Item" (one in the older spelling), and one whose schema refers to itself:
// every call is held to its own tool's schema.
void test_required_defs(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode("ok");
  sc.script.push_back(tok.token_id("<|im_end|>"));
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.slots = 4;
  core::StubEngine stub(sc);
  RecEngine rec(stub);
  Running r;
  start_server(r, rec, tok, chat.get());
  int st = 0;
  post(r.base + "/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":8,"chat_template_kwargs":{"enable_thinking":false},"tool_choice":"required","tools":[
    {"type":"function","function":{"name":"buy","parameters":{"type":"object","properties":{"item":{"$ref":"#/$defs/Item"}},"required":["item"],"$defs":{"Item":{"type":"object","properties":{"sku":{"type":"string"}},"required":["sku"]}}}}},
    {"type":"function","function":{"name":"note","parameters":{"type":"object","properties":{"item":{"$ref":"#/$defs/Item"}},"required":["item"],"$defs":{"Item":{"type":"object","properties":{"text":{"type":"integer"}},"required":["text"]}}}}}]})", &st);
  const auto constraint = [&] {
    std::lock_guard<std::mutex> lk(rec.mu);
    return rec.sampling.empty() ? nullptr : rec.sampling.back().constraint;
  };
  const auto takes = [&](const char *doc) {
    const auto spec = constraint();
    if (!spec) return false;
    const auto w = text::walk_constraint(*spec, tok.encode(doc));
    return w.first_rejected < 0 && w.complete;
  };
  expect(st == 200 && takes(R"([{"name":"buy","parameters":{"item":{"sku":"a"}}}])") && !takes(R"([{"name":"buy","parameters":{"item":{"text":1}}}])") &&
             takes(R"([{"name":"note","parameters":{"item":{"text":1}}}])") && !takes(R"([{"name":"note","parameters":{"item":{"sku":"a"}}}])"),
         "server: tool_choice required, two tools with a $defs of the same name: each call follows its own");
  post(r.base + "/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":8,"chat_template_kwargs":{"enable_thinking":false},"tool_choice":"required","tools":[
    {"type":"function","function":{"name":"old","parameters":{"type":"object","properties":{"item":{"$ref":"#/definitions/Item"}},"required":["item"],"definitions":{"Item":{"type":"boolean"}}}}},
    {"type":"function","function":{"name":"tree","parameters":{"type":"object","properties":{"v":{"type":"integer"},"child":{"$ref":"#"}},"required":["v"]}}}]})", &st);
  expect(st == 200 && takes(R"([{"name":"old","parameters":{"item":true}}])") && takes(R"([{"name":"tree","parameters":{"v":1,"child":{"v":2}}}])"),
         "server: tool_choice required, definitions are found and \"#\" is the tool's own schema (" + std::to_string(st) + ")");
}

// POST /v1/messages (the Anthropic Messages API over the chat path) and /v1/messages/count_tokens. The block -> message
// translation is checked on the rendered prompt (RecEngine), the content blocks and the streamed events on the stub's scripted reply.
// The Messages -> chat translation of what Claude Code sends. chat_of: the chat request, null on a refusal (err).
json::Value messages_chat_of(const std::string &body, bool system_turns, std::string &err) {
  json::Value r, chat;
  std::string param;
  err.clear();
  if (!json::parse(body, r, &err)) return json::Value();
  if (!xenithium::server::messages::to_chat(r, chat, err, param, system_turns)) return json::Value();
  return chat;
}
std::string messages_roles(const json::Value &chat) {
  std::string s;
  if (const json::Value *m = chat.is_object() ? chat.get_array("messages") : nullptr)
    for (const auto &x : m->arr) s += (s.empty() ? "" : ",") + (x.get_string("role") ? *x.get_string("role") : std::string("?"));
  return s;
}

void test_messages_translation() {
  std::string err;
  {  // the ids of requests, items and tool calls: n random hex digits from the kernel
    const std::string a = xenithium::util::random_hex(24), b = xenithium::util::random_hex(24), odd = xenithium::util::random_hex(7);
    const bool hex = std::all_of(a.begin(), a.end(), [](char c) { return std::isxdigit(static_cast<unsigned char>(c)) && !std::isupper(static_cast<unsigned char>(c)); });
    expect(a.size() == 24 && odd.size() == 7 && hex && a != b, "util: random_hex gives n lower-case hex digits, a new draw each time (" + a + ", " + odd + ")");
  }
  {  // system entries inside messages (Claude Code's reminders): a system turn where the template takes one there, else a
     // marked user turn; one without text (it only carries per-turn settings) is dropped
    const std::string body = "{\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"system\",\"content\":"
                             "[{\"type\":\"text\",\"text\":\"Answer in French.\"}]},{\"role\":\"system\",\"content\":[]}]}";
    const json::Value a = messages_chat_of(body, true, err), b = messages_chat_of(body, false, err);
    const json::Value *bm = b.is_object() ? b.get_array("messages") : nullptr;
    const std::string *text = bm && bm->arr.size() == 2 ? bm->arr[1].get_string("content") : nullptr;
    expect(messages_roles(a) == "user,system" && messages_roles(b) == "user,user" && text && *text == "<system-reminder>\nAnswer in French.\n</system-reminder>",
           "messages: a system entry inside messages is a system turn, or a marked user turn where the template takes none; an empty one is dropped (" +
               messages_roles(a) + " / " + messages_roles(b) + " " + err + ")");
  }
  {  // an image in a tool_result (Claude Code reading a picture): the tool turns stay together, the images follow them in a
     // user turn before the message's own text
    const std::string img = "{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"AAAA\"}}";
    const std::string body = "{\"messages\":[{\"role\":\"user\",\"content\":\"read both\"},{\"role\":\"assistant\",\"content\":["
                             "{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"Read\",\"input\":{}},{\"type\":\"tool_use\",\"id\":\"t2\",\"name\":\"Read\",\"input\":{}}]},"
                             "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t1\",\"content\":[" + img + "]},"
                             "{\"type\":\"tool_result\",\"tool_use_id\":\"t2\",\"content\":\"a text file\"},{\"type\":\"text\",\"text\":\"go on\"}]}]}";
    const json::Value c = messages_chat_of(body, false, err);
    const json::Value *m = c.is_object() ? c.get_array("messages") : nullptr;
    std::string parts, note;
    if (m && m->arr.size() == 5) {
      if (const json::Value *p = m->arr[4].get_array("content"))
        for (const auto &x : p->arr) parts += (parts.empty() ? "" : ",") + (x.get_string("type") ? *x.get_string("type") : std::string("?"));
      if (const std::string *t = m->arr[2].get_string("content")) note = *t;
    }
    expect(messages_roles(c) == "user,assistant,tool,tool,user" && parts == "image_url,text" && note.find("image") != std::string::npos,
           "messages: a tool_result's image follows the tool turns in a user turn, the tool turn says so (" + messages_roles(c) + " / " + parts + " / " + note +
               " " + err + ")");
  }
  {  // tool search (defer_loading) is refused at once: Claude Code then sends every tool up front
    const json::Value d = messages_chat_of("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":[{\"name\":\"Read\",\"input_schema\":{\"type\":\"object\"}},"
                                           "{\"name\":\"Later\",\"defer_loading\":true,\"input_schema\":{\"type\":\"object\"}}]}",
                                           false, err);
    expect(d.is_null() && err.find("tool search") != std::string::npos, "messages: a deferred tool is refused, naming tool search (" + err + ")");
  }
  {  // structured output: output_config.format's schema guides the answer like guided_json; another format type is refused
    const std::string head = "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"output_config\":{\"effort\":\"low\",\"format\":";
    const json::Value f = messages_chat_of(head + "{\"type\":\"json_schema\",\"schema\":{\"type\":\"object\",\"properties\":{\"title\":{\"type\":\"string\"}}}}}}", false, err);
    const json::Value *gj = f.is_object() ? f.get_object("guided_json") : nullptr;
    const json::Value g = messages_chat_of(head + "{\"type\":\"text\"}}}", false, err);
    expect(gj && gj->get_object("properties") && g.is_null() && err.find("output_config.format") != std::string::npos,
           "messages: output_config.format json_schema becomes guided_json, another type is refused (" + err + ")");
  }
  {  // a tool_result with is_error: the tool turn says the call failed
    const json::Value e = messages_chat_of("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\","
                                           "\"id\":\"t1\",\"name\":\"Read\",\"input\":{}}]},{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\","
                                           "\"tool_use_id\":\"t1\",\"is_error\":true,\"content\":\"no such file\"}]}]}",
                                           false, err);
    const json::Value *m = e.is_object() ? e.get_array("messages") : nullptr;
    const std::string *t = m && m->arr.size() == 3 ? m->arr[2].get_string("content") : nullptr;
    expect(t && *t == "The tool call failed:\nno such file", "messages: a tool_result with is_error says the call failed (" + (t ? *t : err) + ")");
  }
}

void test_messages(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  const std::string script = "Let me think.</think>The answer is 4.";
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode(script);
  sc.script.push_back(tok.token_id("<|im_end|>"));
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.tokens_per_step = 2;
  sc.slots = 2;
  core::StubEngine stub(sc);
  RecEngine rec(stub);
  Running r;
  start_server(r, rec, tok, chat.get());
  const int n_script = static_cast<int>(tok.encode(script).size());
  auto last_prompt = [&] {
    std::lock_guard<std::mutex> lk(rec.mu);
    std::string s;
    if (!rec.got.empty())
      for (int32_t t : rec.got.back().first) tok.decode_piece(t, s, false);
    return s;
  };
  auto type_of = [](const json::Value &v) { return v.get_string("type") ? *v.get_string("type") : std::string("?"); };
  long long input_total = 0;
  {  // system + a user string, non-streaming; a Claude model name runs on the served model
    int st = 0;
    const auto v = post(r.base + "/v1/messages",
                        "{\"model\":\"claude-sonnet-x\",\"system\":\"Be brief.\",\"messages\":[{\"role\":\"user\",\"content\":\"2+2?\"}],\"max_tokens\":64,\"temperature\":0}", &st);
    const std::string prompt = last_prompt();
    const json::Value *content = v.get_array("content");
    std::string types, thinking, text;
    if (content)
      for (const auto &b : content->arr) {
        types += (types.empty() ? "" : ",") + type_of(b);
        if (type_of(b) == "thinking" && b.get_string("thinking")) thinking = *b.get_string("thinking");
        if (type_of(b) == "text" && b.get_string("text")) text = *b.get_string("text");
      }
    const json::Value *u = v.get_object("usage");
    const std::string *id = v.get_string("id"), *sr = v.get_string("stop_reason"), *role = v.get_string("role"), *model = v.get_string("model");
    expect(st == 200 && id && id->rfind("msg_", 0) == 0 && type_of(v) == "message" && role && *role == "assistant" && model && *model == "test-model" &&
               types == "thinking,text" && thinking == "Let me think." && text == "The answer is 4." && sr && *sr == "end_turn" && u &&
               u->get("output_tokens") && u->get("output_tokens")->num == n_script + 1 && u->get("input_tokens") && u->get("cache_read_input_tokens"),
           "server: /v1/messages: thinking + text blocks, end_turn, usage (" + std::to_string(st) + ", " + types + ", \"" + thinking + "\" / \"" + text + "\")");
    expect(prompt.rfind("<|im_start|>system\n", 0) == 0 && prompt.find("Be brief.<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n") != std::string::npos,
           "server: /v1/messages: system -> system message, user string -> user message (" + prompt + ")");
    if (u) input_total = static_cast<long long>(u->get("input_tokens")->num + u->get("cache_read_input_tokens")->num);
  }
  {  // the token limit
    int st = 0;
    const auto v = post(r.base + "/v1/messages", "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":3}", &st);
    const std::string *sr = v.get_string("stop_reason");
    expect(st == 200 && sr && *sr == "max_tokens", "server: /v1/messages: max_tokens reached -> stop_reason max_tokens");
  }
  {  // a stop sequence: stop_reason stop_sequence and the string that matched, in the answer and in the stream
    int st = 0;
    const std::string body = "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":64,\"stop_sequences\":[\"zzz\",\"answer\"]";
    const auto v = post(r.base + "/v1/messages", body + "}", &st);
    const auto s = xenithium::http::request("POST", r.base + "/v1/messages", body + ",\"stream\":true}", 30);
    std::string why, seq;
    for (const auto &[type, e] : sse_events(s.body))
      if (type == "message_delta")
        if (const json::Value *d = e.get_object("delta")) {
          if (d->get_string("stop_reason")) why = *d->get_string("stop_reason");
          if (d->get_string("stop_sequence")) seq = *d->get_string("stop_sequence");
        }
    const std::string *sr = v.get_string("stop_reason"), *ss = v.get_string("stop_sequence");
    expect(st == 200 && sr && *sr == "stop_sequence" && ss && *ss == "answer" && why == "stop_sequence" && seq == "answer",
           "server: /v1/messages: a stop sequence ends with stop_reason stop_sequence and names it (" + (sr ? *sr : std::string("none")) + " " +
               (ss ? *ss : std::string("null")) + " / " + why + " " + seq + ")");
  }
  {  // a limit past the context's room (a client sends its own model's output limit) is cut to the room
    int st = 0, over = 0;
    const auto v = post(r.base + "/v1/messages", "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":128000}", &st);
    const std::string *sr = v.get_string("stop_reason");
    std::string words;
    for (int i = 0; i < 5000; ++i) words += "word ";
    post(r.base + "/v1/messages", "{\"messages\":[{\"role\":\"user\",\"content\":\"" + words + "\"}],\"max_tokens\":128000}", &over);
    expect(st == 200 && sr && *sr == "end_turn" && over == 400,
           "server: /v1/messages: max_tokens past the context's room is cut to it, a prompt past the context is refused (" + std::to_string(st) + ", " + std::to_string(over) + ")");
  }
  {  // blocks: text parts, tool_use / tool_result, thinking, tools with input_schema
    int st = 0;
    const std::string body =
        "{\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Weather in Paris?\"}]},"
        "{\"role\":\"assistant\",\"content\":[{\"type\":\"thinking\",\"thinking\":\"need the tool\",\"signature\":\"s\"},"
        "{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"get_weather\",\"input\":{\"city\":\"Paris\"}}]},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_1\",\"content\":\"sunny, 21 C\"},"
        "{\"type\":\"text\",\"text\":\"thanks\"}]}],"
        "\"tools\":[{\"name\":\"get_weather\",\"description\":\"weather\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}]}";
    post(r.base + "/v1/messages", body, &st);
    const std::string prompt = last_prompt();
    const bool tools = prompt.find("\"name\": \"get_weather\"") != std::string::npos;
    const bool call = prompt.find("<function=get_weather>") != std::string::npos && prompt.find("Paris") != std::string::npos;
    const bool result = prompt.find("<tool_response>\nsunny, 21 C\n</tool_response>") != std::string::npos;
    const bool order = prompt.find("Weather in Paris?") < prompt.find("<function=get_weather>") && prompt.find("sunny, 21 C") < prompt.find("thanks");
    expect(st == 200 && tools && call && result && order,
           "server: /v1/messages: tool_use / tool_result blocks render as the chat turns, input_schema tools as chat tools (" + std::to_string(st) +
               std::string(tools ? "" : " no-tools") + (call ? "" : " no-call") + (result ? "" : " no-result") + (order ? "" : " order") + ")");
  }
  {  // refusals, in the API's error envelope
    int s1 = 0, s2 = 0, s3 = 0, s4 = 0;
    const auto e1 = post(r.base + "/v1/messages", "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":[{\"type\":\"web_search_20250305\",\"name\":\"web_search\"}]}", &s1);
    post(r.base + "/v1/messages", "{\"max_tokens\":4}", &s2);
    const auto e3 = post(r.base + "/v1/messages", "{\"model\":\"gpt-x\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":4}", &s3);
    const auto g = xenithium::http::request("GET", r.base + "/v1/messages", "", 10);
    s4 = g.status;
    const json::Value *i1 = e1.get_object("error"), *i3 = e3.get_object("error");
    expect(s1 == 400 && s2 == 400 && s3 == 404 && s4 == 405 && type_of(e1) == "error" && i1 && i1->get_string("type") && *i1->get_string("type") == "invalid_request_error" &&
               i3 && i3->get_string("type") && *i3->get_string("type") == "not_found_error",
           "server: /v1/messages refuses server tools, a missing messages (400), another model name (404) and GET (405), in the API's error envelope (" + std::to_string(s1) + " " +
               std::to_string(s2) + " " + std::to_string(s3) + " " + std::to_string(s4) + ")");
  }
  {  // count_tokens: the prompt's size, the same the message reported
    int st = 0;
    const auto v = post(r.base + "/v1/messages/count_tokens",
                        "{\"model\":\"claude-sonnet-x\",\"system\":\"Be brief.\",\"messages\":[{\"role\":\"user\",\"content\":\"2+2?\"}]}", &st);
    const json::Value *n = v.get("input_tokens");
    expect(st == 200 && n && n->num > 0 && static_cast<long long>(n->num) == input_total,
           "server: /v1/messages/count_tokens: input_tokens is the prompt's size (" + std::to_string(st) + ", " + (n ? std::to_string(static_cast<long long>(n->num)) : "none") +
               " vs " + std::to_string(input_total) + ")");
  }
  {  // streaming: the event sequence
    const auto res = xenithium::http::request("POST", r.base + "/v1/messages",
                                              "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true,\"max_tokens\":64}", 30);
    const auto ev = sse_events(res.body);
    std::string seq, thinking, text, stop;
    long long out_tokens = 0;
    bool typed = true;
    for (const auto &[type, v] : ev) {
      typed = typed && v.get_string("type") && *v.get_string("type") == type;
      std::string name = type;
      if (type == "content_block_delta")
        if (const json::Value *d = v.get_object("delta")) {
          name = type_of(*d);
          if (name == "thinking_delta" && d->get_string("thinking")) thinking += *d->get_string("thinking");
          if (name == "text_delta" && d->get_string("text")) text += *d->get_string("text");
        }
      if (type == "message_delta") {
        if (const json::Value *d = v.get_object("delta"); d && d->get_string("stop_reason")) stop = *d->get_string("stop_reason");
        if (const json::Value *u = v.get_object("usage"); u && u->get("output_tokens")) out_tokens = static_cast<long long>(u->get("output_tokens")->num);
      }
      if (seq.size() < name.size() + 1 || seq.substr(seq.size() - name.size() - 1) != name + ",") seq += name + ",";
    }
    const std::string want = "message_start,content_block_start,thinking_delta,signature_delta,content_block_stop,content_block_start,text_delta,"
                             "content_block_stop,message_delta,message_stop,";
    expect(res.status == 200 && typed && seq == want && thinking == "Let me think." && text == "The answer is 4." && stop == "end_turn" && out_tokens == n_script + 1 &&
               res.body.find("[DONE]") == std::string::npos,
           "server: /v1/messages stream: the reference's events in order, deltas == the content, stop_reason and output tokens in message_delta (" + seq + " \"" + thinking +
               "\" / \"" + text + "\" / " + stop + ")");
  }
  std::printf("  messages: %d script tokens\n", n_script);
}

void test_messages_tools(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  const std::string script = "ok</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode(script);
  sc.script.push_back(tok.token_id("<|im_end|>"));
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.tokens_per_step = 3;
  sc.slots = 2;
  core::StubEngine stub(sc);
  Running r;
  start_server(r, stub, tok, chat.get());
  std::printf("  messages tools: %d script tokens\n", static_cast<int>(sc.script.size()));
  const std::string tools = "\"tools\":[{\"name\":\"get_weather\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}]";
  int st = 0;
  const auto v = post(r.base + "/v1/messages", "{\"max_tokens\":256,\"messages\":[{\"role\":\"user\",\"content\":\"Weather in Paris?\"}]," + tools + "}", &st);
  const json::Value *content = v.get_array("content");
  const json::Value *tu = nullptr;
  if (content)
    for (const auto &b : content->arr)
      if (b.get_string("type") && *b.get_string("type") == "tool_use") tu = &b;
  const json::Value *input = tu ? tu->get_object("input") : nullptr;
  const std::string *sr = v.get_string("stop_reason");
  expect(st == 200 && tu && tu->get_string("name") && *tu->get_string("name") == "get_weather" && tu->get_string("id") && tu->get_string("id")->rfind("toolu_", 0) == 0 &&
             input && input->get_string("city") && *input->get_string("city") == "Paris" && sr && *sr == "tool_use",
         "server: /v1/messages: a tool call becomes a tool_use block (id, name, input object), stop_reason tool_use");
  {  // a call the token limit cut is not a call to run: the client learns it from stop_reason
    const int cut = static_cast<int>(tok.encode("ok</think><tool_call>\n<function=get_weather>\n<parameter=city>\nPar").size());
    const std::string body = "{\"max_tokens\":" + std::to_string(cut) + ",\"messages\":[{\"role\":\"user\",\"content\":\"Weather in Paris?\"}]," + tools;
    const auto c = post(r.base + "/v1/messages", body + "}", &st);
    const std::string *why = c.get_string("stop_reason");
    const auto s = xenithium::http::request("POST", r.base + "/v1/messages", body + ",\"stream\":true}", 30);
    std::string why_stream;
    for (const auto &[type, e] : sse_events(s.body))
      if (type == "message_delta")
        if (const json::Value *d = e.get_object("delta"); d && d->get_string("stop_reason")) why_stream = *d->get_string("stop_reason");
    expect(st == 200 && why && *why == "max_tokens" && why_stream == "max_tokens",
           "server: /v1/messages: a tool call cut by max_tokens ends with stop_reason max_tokens, not tool_use (" + (why ? *why : std::string("none")) + " / " + why_stream + ")");
  }
  const auto res = xenithium::http::request("POST", r.base + "/v1/messages",
                                            "{\"max_tokens\":256,\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Weather in Paris?\"}]," + tools + "}", 30);
  const auto ev = sse_events(res.body);
  std::string streamed, started_name, stop;
  for (const auto &[type, e] : ev) {
    if (type == "content_block_delta")
      if (const json::Value *d = e.get_object("delta"); d && d->get_string("type") && *d->get_string("type") == "input_json_delta" && d->get_string("partial_json"))
        streamed += *d->get_string("partial_json");
    if (type == "content_block_start")
      if (const json::Value *b = e.get_object("content_block"); b && b->get_string("type") && *b->get_string("type") == "tool_use" && b->get_string("name"))
        started_name = *b->get_string("name");
    if (type == "message_delta")
      if (const json::Value *d = e.get_object("delta"); d && d->get_string("stop_reason")) stop = *d->get_string("stop_reason");
  }
  expect(res.status == 200 && started_name == "get_weather" && streamed == "{\"city\": \"Paris\"}" && stop == "tool_use" && !ev.empty() && ev.back().first == "message_stop",
         "server: /v1/messages stream: tool_use block started, input_json deltas, stop_reason tool_use, message_stop");
}

// A checkpoint whose think / tool_call tags are special tokens: the chat split still happens (the detokenizer keeps the parser's
// markup), a call inside the thinking block is returned when the request has tools and stays reasoning when it has none, and
// reasoning_effort "off" renders the empty think block and answers in content.
void test_chat_special_markup() {
  const std::string tokdir = write_tokenizer_dir(true);
  text::Tokenizer tok;
  std::string err;
  const bool loaded = tok.load(tokdir, err);
  std::filesystem::remove_all(tokdir);
  if (!loaded) return;
  const std::string tools = "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\","
                            "\"properties\":{\"city\":{\"type\":\"string\"}}}}}]";
  const std::string msgs = "\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]";
  auto serve = [&](const char *format, const std::string &script, const std::function<void(Running &, RecEngine &)> &run) {
    const auto chat = text::open_chat_format(format);
    core::StubConfig sc;
    sc.model.name = "test-model";
    sc.model.max_model_len = 4096;
    sc.script = tok.encode(script);
    sc.script.push_back(tok.token_id("<|im_end|>"));
    sc.eos_ids = {tok.token_id("<|im_end|>")};
    sc.step_ms = 1;
    sc.tokens_per_step = 3;
    sc.slots = 2;
    core::StubEngine stub(sc);
    RecEngine rec(stub);
    Running r;
    start_server(r, rec, tok, chat.get());
    run(r, rec);
  };
  struct Out {
    std::string reasoning, content, finish;
    int calls = 0;
  };
  auto ask = [&](Running &r, const std::string &body) {
    Out o;
    const auto v = post(r.base + "/v1/chat/completions", body);
    const json::Value *c = v.get_array("choices");
    const json::Value *m = c && !c->arr.empty() ? c->arr[0].get_object("message") : nullptr;
    if (!m) return o;
    if (const std::string *x = m->get_string("reasoning")) o.reasoning = *x;
    if (const std::string *x = m->get_string("content")) o.content = *x;
    if (const std::string *x = c->arr[0].get_string("finish_reason")) o.finish = *x;
    if (const json::Value *tc = m->get_array("tool_calls")) o.calls = static_cast<int>(tc->arr.size());
    return o;
  };
  serve("qwen38", "Let me think.</think>The answer is 4.", [&](Running &r, RecEngine &) {
    const Out o = ask(r, "{" + msgs + ",\"max_tokens\":64}");
    expect(o.reasoning == "Let me think." && o.content == "The answer is 4.",
           "server: chat with special think tags splits reasoning and content (\"" + o.reasoning + "\" / \"" + o.content + "\")");
    const auto res = xenithium::http::request("POST", r.base + "/v1/chat/completions", "{" + msgs + ",\"max_tokens\":64,\"stream\":true}", 30);
    bool done = false;
    std::string reasoning, content;
    for (const auto &e : sse(res.body, done))
      if (const json::Value *c = e.get_array("choices"); c && !c->arr.empty())
        if (const json::Value *d = c->arr[0].get_object("delta")) {
          if (const std::string *x = d->get_string("reasoning")) reasoning += *x;
          if (const std::string *x = d->get_string("content")) content += *x;
        }
    expect(reasoning == "Let me think." && content == "The answer is 4.",
           "server: streamed chat with special think tags splits reasoning and content (\"" + reasoning + "\" / \"" + content + "\")");
  });
  const std::string inline_call = "Let me check.\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>";
  serve("qwen38", inline_call, [&](Running &r, RecEngine &) {
    const Out with = ask(r, "{" + msgs + "," + tools + ",\"max_tokens\":200}");
    expect(with.calls == 1 && with.finish == "tool_calls" && with.content.empty(),
           "server: a call inside the thinking block is returned when the request has tools (" + std::to_string(with.calls) + " calls, " + with.finish + ")");
    const auto res = xenithium::http::request("POST", r.base + "/v1/chat/completions", "{" + msgs + "," + tools + ",\"max_tokens\":200,\"stream\":true}", 30);
    bool done = false;
    std::string args, finish;
    for (const auto &e : sse(res.body, done))
      if (const json::Value *c = e.get_array("choices"); c && !c->arr.empty()) {
        if (const std::string *f = c->arr[0].get_string("finish_reason")) finish = *f;
        if (const json::Value *d = c->arr[0].get_object("delta"))
          if (const json::Value *tc = d->get_array("tool_calls"); tc && !tc->arr.empty())
            if (const json::Value *fn = tc->arr[0].get_object("function"); fn && fn->get_string("arguments")) args += *fn->get_string("arguments");
    }
    expect(finish == "tool_calls" && args == "{\"city\": \"Paris\"}", "server: streamed, a call inside the thinking block is returned (" + finish + ", " + args + ")");
    const Out without = ask(r, "{" + msgs + ",\"max_tokens\":200}");
    expect(without.calls == 0 && without.finish == "stop" && without.reasoning.find("<function=get_weather>") != std::string::npos,
           "server: with no tools a call inside the thinking block stays reasoning (" + std::to_string(without.calls) + " calls)");
  });
  serve("qwen4", "The answer is 4.", [&](Running &r, RecEngine &rec) {
    const Out o = ask(r, "{" + msgs + ",\"reasoning_effort\":\"off\",\"max_tokens\":64}");
    std::string prompt;
    {
      std::lock_guard<std::mutex> lk(rec.mu);
      if (!rec.got.empty())
        for (int32_t t : rec.got.back().first) tok.decode_piece(t, prompt, false);
    }
    expect(prompt.size() > 15 && prompt.compare(prompt.size() - 15, 15, "<think></think>") == 0 && o.content == "The answer is 4." && o.reasoning.empty(),
           "server: reasoning_effort off disables thinking on qwen4 (prompt ends \"" + prompt.substr(prompt.size() > 40 ? prompt.size() - 40 : 0) + "\", content \"" + o.content + "\")");
  });
}

// Muse's template states a reasoning effort in every prompt, xhigh when none is given. With thinking off the prompt states
// the lowest, whatever switched it off and whatever effort came along, unless the request has tools; with thinking on the
// request's effort stands.
void test_muse_effort_thinking_off() {
  const std::string tokdir = write_tokenizer_dir(true);
  std::ofstream(std::filesystem::path(tokdir) / "chat_template.jinja")
      << "{{ reasoning_effort | default('xhigh', true) }}|{% for m in messages %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endfor %}";
  text::Tokenizer tok;
  std::string err, note;
  const bool loaded = tok.load(tokdir, err);
  const auto chat = text::open_chat_format("muse_glimmer", tokdir, "jinja", &note);
  std::filesystem::remove_all(tokdir);
  expect(loaded && chat != nullptr, "server: Muse effort: tokenizer and template (" + err + note + ")");
  if (!loaded || !chat) return;
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode("ok");
  sc.script.push_back(tok.token_id("<|im_end|>"));
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.slots = 2;
  core::StubEngine stub(sc);
  RecEngine rec(stub);
  Running r;
  start_server(r, rec, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [](xenithium::server::Config &cfg) { cfg.arch = "muse_glimmer"; });
  const struct {
    const char *fields, *effort;
  } cases[] = {
      {"", "xhigh"},
      {",\"reasoning_effort\":\"high\"", "high"},
      {",\"enable_thinking\":false", "low"},
      {",\"thinking\":{\"type\":\"disabled\"}", "low"},
      {",\"chat_template_kwargs\":{\"enable_thinking\":false}", "low"},
      {",\"chat_template_kwargs\":{\"enable_thinking\":false,\"reasoning_effort\":\"none\"}", "low"},
      {",\"reasoning_effort\":\"none\"", "low"},
      {",\"enable_thinking\":false,\"tools\":null", "low"},
      {",\"enable_thinking\":false,\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"now\",\"parameters\":{\"type\":\"object\"}}}]", "xhigh"},
  };
  for (const auto &cs : cases) {
    int status = 0;
    post(r.base + "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":4" + std::string(cs.fields) + "}", &status);
    std::string prompt;
    {
      std::lock_guard<std::mutex> lk(rec.mu);
      if (!rec.got.empty())
        for (int32_t t : rec.got.back().first) tok.decode_piece(t, prompt, false);
    }
    expect(status == 200 && prompt.starts_with(std::string(cs.effort) + "|"),
           "server: Muse, request {" + std::string(cs.fields) + " } states effort " + cs.effort + " (status " + std::to_string(status) + ", prompt \"" +
               prompt.substr(0, 40) + "\")");
  }
}

// --thinking: a chat request that chooses neither enable_thinking nor reasoning_effort (absent or null) gets the
// launch's default; one that chooses either keeps its own choice, so on qwen4 an effort never meets a conflicting
// default. Each case's prompt equals the prompt of a request that states the expected choice itself.
void test_thinking_default() {
  const std::string tokdir = write_tokenizer_dir(true);
  text::Tokenizer tok;
  std::string err;
  const bool loaded = tok.load(tokdir, err);
  std::filesystem::remove_all(tokdir);
  if (!loaded) return;
  const std::string script = "Let me think.</think>The answer is 4.";
  const std::string off = ",\"chat_template_kwargs\":{\"enable_thinking\":false}", on = ",\"chat_template_kwargs\":{\"enable_thinking\":true}";
  const struct {
    const char *format;
    std::optional<bool> thinking;
    std::string choice, same_as;  // the request's own fields; a request whose prompt it must match
    bool thinks;
  } cases[] = {
      {"qwen38", false, "", off, false},
      {"qwen38", false, ",\"chat_template_kwargs\":{\"enable_thinking\":null}", off, false},
      {"qwen38", false, on, on, true},
      {"qwen38", true, ",\"reasoning_effort\":\"none\"", off, false},
      {"qwen38", true, "", on, true},
      {"qwen38", std::nullopt, "", on, true},
      {"qwen4", false, "", ",\"reasoning_effort\":\"off\"", false},
      {"qwen4", false, ",\"reasoning_effort\":\"high\"", ",\"reasoning_effort\":\"high\"", true},
      {"qwen4", true, ",\"chat_template_kwargs\":{\"reasoning_effort\":\"off\"}", ",\"reasoning_effort\":\"off\"", false},
  };
  for (const auto &cs : cases) {
    const auto chat = text::open_chat_format(cs.format);
    core::StubConfig sc;
    sc.model.name = "test-model";
    sc.model.max_model_len = 4096;
    sc.script = tok.encode(script);
    sc.script.push_back(tok.token_id("<|im_end|>"));
    sc.eos_ids = {tok.token_id("<|im_end|>")};
    sc.step_ms = 1;
    sc.tokens_per_step = 3;
    sc.slots = 2;
    core::StubEngine stub(sc);
    RecEngine rec(stub);
    Running r;
    start_server(r, rec, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [&](xenithium::server::Config &cfg) { cfg.thinking = cs.thinking; });
    auto ask = [&](const std::string &fields, std::string &prompt, int &status) {
      const auto v = post(r.base + "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":64" + fields + "}", &status);
      std::lock_guard<std::mutex> lk(rec.mu);
      prompt.clear();
      if (!rec.got.empty())
        for (int32_t t : rec.got.back().first) tok.decode_piece(t, prompt, false);
      const json::Value *c = v.get_array("choices");
      const json::Value *m = c && !c->arr.empty() ? c->arr[0].get_object("message") : nullptr;
      const std::string *x = m ? m->get_string("reasoning") : nullptr;
      return x ? *x : std::string();
    };
    std::string prompt, expected_prompt;
    int status = 0, expected_status = 0;
    const std::string reasoning = ask(cs.choice, prompt, status);
    ask(cs.same_as, expected_prompt, expected_status);
    const std::string label = std::string(cs.format) + ", --thinking " + (cs.thinking ? (*cs.thinking ? "on" : "off") : "auto") + ", request {" +
                              cs.choice + " }";
    expect(status == 200 && expected_status == 200 && prompt == expected_prompt && (reasoning == "Let me think.") == cs.thinks,
           "server: " + label + (cs.thinks ? " thinks" : " does not think") + " (status " + std::to_string(status) + ", reasoning \"" + reasoning +
               "\", prompt ends \"" + prompt.substr(prompt.size() > 30 ? prompt.size() - 30 : 0) + "\")");
  }
}

// The request field "steering" with a bundle loaded and without one, and what reaches the engine.
void test_steering(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  for (const bool bundle : {true, false}) {
    core::StubConfig sc;
    sc.model.name = "test-model";
    sc.model.max_model_len = 4096;
    if (bundle) sc.model.steering = std::vector<std::string>{"default", "agentic-safe"};
    sc.script = tok.encode("ok");
    sc.script.push_back(tok.token_id("<|im_end|>"));
    sc.eos_ids = {tok.token_id("<|im_end|>")};
    sc.step_ms = 1;
    core::StubEngine stub(sc);
    RecEngine rec(stub);
    Running r;
    start_server(r, rec, tok, chat.get());
    auto ask = [&](const std::string &fields, int &status) {
      post(r.base + "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":8" + fields + "}", &status);
      std::lock_guard<std::mutex> lk(rec.mu);
      return rec.steer;
    };
    const std::string with = bundle ? "server: steering, with a bundle: " : "server: steering, without a bundle: ";
    int st = 0;
    auto s = ask("", st);
    expect(st == 200 && s.on == bundle && s.profile.empty(), with + "a request that says nothing");
    s = ask(",\"steering\":false", st);
    expect(st == 200 && !s.on, with + "false is off");
    s = ask(",\"steering\":null", st);
    expect(st == 200 && s.on == bundle, with + "null is the default");
    const size_t before = rec.got.size();
    ask(",\"steering\":\"nope\"", st);
    expect(st == 400 && rec.got.size() == before, with + "an unknown profile is refused");
    ask(",\"steering\":3", st);
    expect(st == 400 && rec.got.size() == before, with + "a number is refused");
    s = ask(",\"steering\":true", st);
    expect(st == (bundle ? 200 : 400) && (!bundle || s.on), with + "true");
    s = ask(",\"steering\":\"agentic-safe\",\"reasoning_effort\":\"low\"", st);
    expect(st == (bundle ? 200 : 400) && (!bundle || (s.on && s.profile == "agentic-safe" && s.effort == "low")), with + "a profile by name");
    s = ask(",\"steering\":\"Agentic-Safe\"", st);
    expect(st == (bundle ? 200 : 400) && (!bundle || (s.on && s.profile == "Agentic-Safe")), with + "a profile's name in another case");
  }
}

// Calls the qwen3_xml reference parser loses (a Hermes JSON body in <tool_call>, a call missing its `<function`
// prefix) come back as tool calls with finish_reason tool_calls, streamed and not.
void test_chat_tool_recovery(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  const struct {
    const char *what, *script;
  } cases[] = {
      {"a JSON call in <tool_call>",
       "ok</think>Now the driver:\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>"},
      {"a call missing its <function prefix", "ok</think>Re-running:\n\n=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"},
  };
  const std::string tools =
      "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}]";
  for (const auto &cs : cases) {
    core::StubConfig sc;
    sc.model.name = "test-model";
    sc.model.max_model_len = 4096;
    sc.script = tok.encode(cs.script);
    sc.script.push_back(tok.token_id("<|im_end|>"));
    sc.eos_ids = {tok.token_id("<|im_end|>")};
    sc.step_ms = 1;
    sc.tokens_per_step = 3;
    sc.slots = 2;
    core::StubEngine stub(sc);
    Running r;
    start_server(r, stub, tok, chat.get());
    const std::string body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Weather in Paris?\"}]," + tools;
    int st = 0;
    const auto v = post(r.base + "/v1/chat/completions", body + "}", &st);
    const json::Value *c = v.get_array("choices");
    const json::Value *msg = c && !c->arr.empty() ? c->arr[0].get_object("message") : nullptr;
    const json::Value *calls = msg ? msg->get_array("tool_calls") : nullptr;
    const std::string *f = c && !c->arr.empty() ? c->arr[0].get_string("finish_reason") : nullptr;
    const json::Value *fn = calls && calls->arr.size() == 1 ? calls->arr[0].get_object("function") : nullptr;
    expect(st == 200 && fn && fn->get_string("name") && *fn->get_string("name") == "get_weather" && fn->get_string("arguments") &&
               *fn->get_string("arguments") == "{\"city\": \"Paris\"}" && f && *f == "tool_calls",
           std::string("server: ") + cs.what + " -> a tool call, finish tool_calls (" + json::dump(v).substr(0, 400) + ")");
    const auto res = xenithium::http::request("POST", r.base + "/v1/chat/completions", body + ",\"stream\":true}", 30);
    std::string name, args, finish;
    for (size_t p = 0; (p = res.body.find("data: ", p)) != std::string::npos;) {
      const size_t e = res.body.find("\n\n", p);
      json::Value ev;
      if (json::parse(res.body.substr(p + 6, e - p - 6), ev))
        if (const json::Value *ch = ev.get_array("choices"); ch && !ch->arr.empty()) {
          if (const std::string *fr = ch->arr[0].get_string("finish_reason")) finish = *fr;
          const json::Value *d = ch->arr[0].get_object("delta");
          if (const json::Value *tc = d ? d->get_array("tool_calls") : nullptr)
            for (const auto &x : tc->arr)
              if (const json::Value *xf = x.get_object("function")) {
                if (const std::string *s = xf->get_string("name")) name += *s;
                if (const std::string *s = xf->get_string("arguments")) args += *s;
              }
        }
      p = e == std::string::npos ? res.body.size() : e;
    }
    expect(res.status == 200 && name == "get_weather" && args == "{\"city\": \"Paris\"}" && finish == "tool_calls",
           std::string("server stream: ") + cs.what + " -> the same tool call, finish tool_calls (" + name + " " + args + " " + finish + ")");
  }
}

// usage.prompt_tokens_details.cached_tokens is the request's own prefix-cache share (the stub's cache: the longest
// prefix shared with an earlier prompt, up to the last token), on every endpoint, streamed or not
void test_cached_usage(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode("The answer is 4.");
  sc.step_ms = 1;
  sc.slots = 2;
  sc.prefix_cache = true;
  core::StubEngine stub(sc);
  Running r;
  start_server(r, stub, tok, chat.get());
  auto details = [](const json::Value &u, const char *key) -> int {
    const json::Value *d = u.get_object(key);
    const json::Value *c = d ? d->get("cached_tokens") : nullptr;
    return c && c->is_number() ? static_cast<int>(c->num) : -1;
  };
  const std::string body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Tell me about the prefix cache and its tokens.\"}],\"max_tokens\":6,\"temperature\":0";
  int prompt = -1, cold = -2, warm = -2;
  for (int k = 0; k < 2; ++k) {
    const auto v = post(r.base + "/v1/chat/completions", body + "}");
    if (const json::Value *u = v.get_object("usage")) {
      prompt = u->get("prompt_tokens") ? static_cast<int>(u->get("prompt_tokens")->num) : -1;
      (k == 0 ? cold : warm) = details(*u, "prompt_tokens_details");
    }
  }
  expect(prompt > 1 && cold == 0 && warm == prompt - 1, "server: chat usage reports the request's cached prompt tokens (cold " + std::to_string(cold) +
                                                            ", again " + std::to_string(warm) + " of " + std::to_string(prompt) + ")");
  {
    const auto res = xenithium::http::request("POST", r.base + "/v1/chat/completions", body + ",\"stream\":true,\"stream_options\":{\"include_usage\":true}}", 30);
    bool done = false;
    int got = -2;
    for (const auto &e : sse(res.body, done))
      if (const json::Value *u = e.get_object("usage")) got = details(*u, "prompt_tokens_details");
    expect(done && got == prompt - 1, "server: the streamed usage chunk carries cached_tokens (" + std::to_string(got) + ")");
  }
  {
    int st = 0;
    const auto a = post(r.base + "/v1/completions", "{\"prompt\":[5,6,7,8,9,10,11,12,13,14,15,16],\"max_tokens\":3}", &st);
    const auto b = post(r.base + "/v1/completions", "{\"prompt\":[5,6,7,8,9,10,11,12,40,41],\"max_tokens\":3}", &st);
    const json::Value *ua = a.get_object("usage"), *ub = b.get_object("usage");
    const int ca = ua ? details(*ua, "prompt_tokens_details") : -2, cb = ub ? details(*ub, "prompt_tokens_details") : -2;
    expect(st == 200 && ca == 0 && cb == 8, "server: completions usage: a new prompt 0 cached, one sharing 8 tokens 8 (" + std::to_string(ca) + ", " + std::to_string(cb) + ")");
  }
  {
    const std::string rb = "{\"input\":\"Tell me about the cached responses.\",\"max_output_tokens\":6,\"temperature\":0}";
    post(r.base + "/v1/responses", rb);
    const auto v = post(r.base + "/v1/responses", rb);
    const json::Value *u = v.get_object("usage");
    const int in = u && u->get("input_tokens") ? static_cast<int>(u->get("input_tokens")->num) : -1;
    const int c = u ? details(*u, "input_tokens_details") : -2;
    expect(in > 1 && c == in - 1, "server: /v1/responses usage reports input_tokens_details.cached_tokens (" + std::to_string(c) + " of " + std::to_string(in) + ")");
  }
}

// n with a seed: every draw is a function of the seed and the position, so each choice needs a seed of its own.
void test_seed_per_choice(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode("ok");
  sc.script.push_back(tok.token_id("<|im_end|>"));
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.slots = 4;
  core::StubEngine stub(sc);
  RecEngine rec(stub);
  Running r;
  start_server(r, rec, tok, chat.get());
  int st = 0;
  post(r.base + "/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"n":3,"seed":42})", &st);
  std::lock_guard<std::mutex> lk(rec.mu);
  std::set<uint64_t> seeds;
  for (const auto &p : rec.sampling) seeds.insert(p.seed);
  expect(st == 200 && rec.sampling.size() == 3 && seeds.size() == 3 && rec.sampling[0].seed == 42, "server: n 3 with a seed: three seeds, the first as sent");
}

// A prompt longer than the window with no max_tokens is a context-length error, not "max_tokens must be at least 1":
// the default (the room left) is negative there. A sent max_tokens < 1 is still the max_tokens error.
void test_context_error(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 256;
  sc.script = tok.encode("The answer is 4.");
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.slots = 1;
  core::StubEngine stub(sc);
  Running r;
  start_server(r, stub, tok, chat.get());
  auto message_of = [](const json::Value &v) {
    const json::Value *e = v.get_object("error");
    const std::string *m = e ? e->get_string("message") : nullptr;
    return m ? *m : std::string();
  };
  std::string words;
  for (int i = 0; i < 400; ++i) words += "hello ";  // over 256 tokens whatever the merges
  const std::string over = "[{\"role\":\"user\",\"content\":\"" + words + "\"}]";
  int st = 0;
  auto v = post(r.base + "/v1/chat/completions", "{\"messages\":" + over + "}", &st);
  std::string m = message_of(v);
  expect(st == 400 && m.find("maximum context length is 256 tokens") != std::string::npos && m.find("max_tokens must") == std::string::npos,
         "server: an over-long chat prompt without max_tokens gets the context-length error (" + std::to_string(st) + ": " + m.substr(0, 120) + ")");
  v = post(r.base + "/v1/chat/completions", "{\"messages\":" + over + ",\"max_tokens\":16}", &st);
  m = message_of(v);
  expect(st == 400 && m.find("maximum context length is 256 tokens") != std::string::npos,
         "server: an over-long chat prompt with a max_tokens gets the context-length error (" + m.substr(0, 120) + ")");
  for (const char *key : {"max_tokens", "max_completion_tokens"}) {
    v = post(r.base + "/v1/chat/completions",
             std::string("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"") + key + "\":0}", &st);
    m = message_of(v);
    expect(st == 400 && m == "max_tokens must be at least 1", std::string("server: a sent ") + key + " of 0 is \"max_tokens must be at least 1\" (" + m + ")");
  }
  // an over-long prompt reports no negative output request
  v = post(r.base + "/v1/chat/completions", "{\"messages\":" + over + "}", &st);
  m = message_of(v);
  expect(m.find("requested 0 output tokens") != std::string::npos && m.find("requested -") == std::string::npos,
         "server: the context-length error for an unset cap does not report a negative request (" + m.substr(0, 120) + ")");
  // completions: a prompt of exactly max_model_len tokens, and a cap past the room, are context errors; the last token fits
  auto ids = [](int n) {
    std::string a = "[";
    for (int i = 0; i < n; ++i) a += (i ? ",5" : "5");
    return a + "]";
  };
  for (const auto& [n, cap, ok] : {std::tuple<int, int, bool>{256, 1, false}, {255, 2, false}, {255, 1, true}}) {
    v = post(r.base + "/v1/completions", "{\"prompt\":" + ids(n) + ",\"max_tokens\":" + std::to_string(cap) + "}", &st);
    m = message_of(v);
    expect(ok ? st == 200 : st == 400 && m.find("maximum context length is 256 tokens") != std::string::npos,
           "server: completions prompt " + std::to_string(n) + " + max_tokens " + std::to_string(cap) + (ok ? " fits" : " is a context-length error") +
               " (" + std::to_string(st) + ": " + m.substr(0, 80) + ")");
  }
  // max_completion_tokens wins over max_tokens when both are sent: a valid one rescues an invalid max_tokens
  v = post(r.base + "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_completion_tokens\":4,\"max_tokens\":0}", &st);
  expect(st == 200, "server: max_completion_tokens takes precedence over max_tokens (" + std::to_string(st) + ")");
  // a prompt that fits, no max_tokens: the cap is the room left (ignore_eos runs the stub to it)
  v = post(r.base + "/v1/chat/completions",
           "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"ignore_eos\":true,\"temperature\":0}", &st);
  const json::Value *u = v.get_object("usage");
  const json::Value *pt = u ? u->get("prompt_tokens") : nullptr, *ct = u ? u->get("completion_tokens") : nullptr;
  expect(st == 200 && pt && ct && static_cast<long long>(pt->num + ct->num) == 256,
         "server: a chat prompt that fits, without max_tokens, may use the rest of the window (" + std::to_string(st) + ", " +
             (pt && ct ? std::to_string(static_cast<long long>(pt->num)) + "+" + std::to_string(static_cast<long long>(ct->num)) : std::string("?")) + ")");
  r.srv->stop();
  r.th.join();
}

// Which requests the Chinese character mask holds (Config::cjk_mask): the request's cjk_mask, the three defaults, the last
// user message, an output format that holds Han; without the setting the field is checked and not used.
void test_cjk_mask_route(const std::string &tokdir) {
  using Mask = xenithium::server::Config::CjkMask;
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode("ok");
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.slots = 2;
  struct Ask {
    const char *path, *body;
    int want;  // 1 held, 0 free, 400 refused
  };
  const auto check = [&](std::optional<Mask> mode, const char *name, std::initializer_list<Ask> asks) {
    core::StubEngine stub(sc);
    RecEngine rec(stub);
    Running r;
    start_server(r, rec, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [&](xenithium::server::Config &c) { c.cjk_mask = mode; });
    for (const Ask &a : asks) {
      int st = 0;
      post(r.base + a.path, std::string("{\"max_tokens\":2,") + a.body + "}", &st);
      std::lock_guard<std::mutex> lk(rec.mu);
      expect(a.want == 400 ? st == 400 : st == 200 && rec.deny_tokens == (a.want == 1), std::string("cjk mask, ") + name + ": " + a.body + " -> " + std::to_string(a.want));
    }
  };
  const char *chat_path = "/v1/chat/completions", *plain_path = "/v1/completions";
  const char *english = R"("messages":[{"role":"user","content":"Hello"}])";
  const char *own_no = R"("cjk_mask":false,"messages":[{"role":"user","content":"Hello"}])";
  const char *own_yes = R"("cjk_mask":true,"messages":[{"role":"user","content":"Write it in Chinese"}])";
  const char *han_format = R"("messages":[{"role":"user","content":"Hello"}],"guided_choice":["正面","负面"])";
  check(Mask::automatic, "auto",
        {{chat_path, english, 1},
         {chat_path, R"("messages":[{"role":"user","content":"Преведи го на японски"}])", 0},
         {chat_path, R"("messages":[{"role":"system","content":"用中文"},{"role":"user","content":"用中文"},{"role":"assistant","content":"好"},{"role":"user","content":"Hello"}])", 1},
         {chat_path, R"("messages":[{"role":"user","content":[{"type":"text","text":"Hello"},{"type":"text","text":"用中文"}]}])", 0},
         {chat_path, own_no, 0},
         {chat_path, own_yes, 1},
         {chat_path, han_format, 0},
         {chat_path, R"("messages":[{"role":"user","content":"Hello"}],"guided_choice":["good","bad"])", 1},
         {chat_path, R"("cjk_mask":true,"messages":[{"role":"user","content":"Hello"}],"guided_choice":["正面"])", 400},
         {chat_path, R"("cjk_mask":"maybe","messages":[{"role":"user","content":"Hello"}])", 400},
         {plain_path, R"("prompt":"Hello")", 1},
         {plain_path, R"("prompt":"你好")", 0}});
  check(Mask::on, "on", {{chat_path, R"("messages":[{"role":"user","content":"用中文"}])", 1}, {chat_path, own_no, 0}, {chat_path, han_format, 0}});
  check(Mask::off, "off", {{chat_path, english, 0}, {chat_path, own_yes, 1}});
  check(std::nullopt, "no mask", {{chat_path, english, 0}, {chat_path, own_yes, 0}, {chat_path, R"("cjk_mask":"maybe","messages":[{"role":"user","content":"Hello"}])", 400}});
}

void test_prefix_mark(const std::string &tokdir, const char *format = "qwen38") {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format(format);
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode("The answer is 4.");
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.slots = 2;
  core::StubEngine stub(sc);
  RecEngine rec(stub);
  Running r;
  start_server(r, rec, tok, chat.get(), 0, {}, 2);
  int st1 = 0, st2 = 0;
  post(r.base + "/v1/chat/completions",
       "{\"messages\":[{\"role\":\"system\",\"content\":\"Be brief.\"},{\"role\":\"user\",\"content\":\"2+2?\"},{\"role\":\"assistant\",\"content\":\"4\"},"
       "{\"role\":\"user\",\"content\":\"and 3+3?\"}],\"max_tokens\":4}",
       &st1);
  post(r.base + "/v1/completions", "{\"prompt\":\"<|im_start|>user hi\",\"max_tokens\":4}", &st2);
  int st3 = 0;
  post(r.base + "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"2+2?\"},{\"role\":\"assistant\",\"content\":\"4\"},"
       "{\"role\":\"user\",\"content\":\"and 3+3?\"}],\"max_tokens\":4}", &st3);
  std::vector<std::pair<std::vector<int32_t>, int32_t>> got;
  std::vector<int32_t> heads;
  {
    std::lock_guard<std::mutex> lk(rec.mu);
    got = rec.got;
    heads = rec.heads;
  }
  {  // the head mark: where the leading system turns end (the request's own, or the one the template renders when the
     // request has none); none on a completion
    const int32_t ims0 = tok.token_id("<|im_start|>");
    // the first header that is not a system turn (the template may render more than one system turn first)
    auto first_other = [&](const std::vector<int32_t> &pr) {
      for (size_t i = 1; i < pr.size(); ++i)
        if (pr[i] == ims0) {
          std::string role;
          for (size_t k = i + 1; k < pr.size() && k < i + 9 && role.size() < 6; ++k) tok.decode_piece(pr[k], role, false);
          if (role.rfind("system", 0) != 0) return static_cast<int32_t>(i);
        }
      return int32_t{-1};
    };
    const int32_t want_h = got.size() == 3 ? first_other(got[0].first) : -2, want_d = got.size() == 3 ? first_other(got[2].first) : -2;
    expect(st3 == 200 && heads.size() == 3 && want_h > 0 && heads[0] == want_h && heads[1] == -1 && want_d > 0 && heads[2] == want_d,
           "server: a chat request's head mark is where its system block ends (" + std::to_string(heads.empty() ? -2 : heads[0]) + " of " +
               std::to_string(want_h) + "; the template's own system block " + std::to_string(heads.size() > 2 ? heads[2] : -9) + " of " +
               std::to_string(want_d) + "); none on a completion (" + std::to_string(heads.size() > 1 ? heads[1] : -9) + ")");
    if (got.size() == 3) got.pop_back();
  }
  const int32_t ims = tok.token_id("<|im_start|>");
  bool ok = st1 == 200 && st2 == 200 && got.size() == 2 && ims >= 0;
  int32_t want = -1;
  if (ok)
    for (size_t i = 0; i < got[0].first.size(); ++i)
      if (got[0].first[i] == ims) want = static_cast<int32_t>(i);
  ok = ok && want > 0 && got[0].second == want && got[1].second == -1;
  expect(ok, "server: a chat request's prefix mark is its last <|im_start|> (" + std::to_string(got.empty() ? -2 : got[0].second) + " of " + std::to_string(want) +
                 "; status " + std::to_string(st1) + " / " + std::to_string(st2) + ", " + std::to_string(got.size()) + " submits, token " + std::to_string(ims) +
                 "), a completion has none");
}

// /health and /ping must return 503 until startup prefix-cache host-buffer pinning finishes, and any early
// generation request must wait until all snapshot host buffers are pinned before running prefill.
void test_health_readiness(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  {
    FakeModel fm(2, 4096, 16, kVocab);
    fm.snap_cap = 4;
    fm.prepin_total = 4;
    fm.prepin_gate = 0;  // hold inside snap_prepin until released
    core::BatchConfig bc;
    bc.model.name = "fake";
    bc.eos_ids = {tok.token_id("<|im_end|>")};
    bc.log_interval_s = 0;
    bc.prefix_cache = true;
    core::BatchEngine be(fm, bc);
    expect(!be.ready(), "readiness: BatchEngine is not ready while prefix-cache snapshots are unpinned");
    Running r;
    start_server(r, be, tok, chat.get());
    const auto h1 = xenithium::http::request("GET", r.base + "/health", "", 10);
    const auto p1 = xenithium::http::request("GET", r.base + "/ping", "", 10);
    expect(h1.status == 503 && h1.body.find("loading") != std::string::npos,
           "readiness: /health returns 503 while pinning runs (status " + std::to_string(h1.status) + ")");
    expect(p1.status == 503, "readiness: /ping returns 503 while pinning runs (status " + std::to_string(p1.status) + ")");

    // Send a request before pinning completes: it must wait for pinning rather than racing into prefill.
    int req_status = 0;
    std::thread req_th([&] {
      (void)post(r.base + "/v1/chat/completions",
                 "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4}", &req_status);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    expect(fm.prefills == 0 && fm.prefills_before_pin.load() == 0,
           "readiness: early request waits for prefix-cache pinning before prefill runs");

    fm.prepin_gate = 1;
    req_th.join();
    const auto h2 = xenithium::http::request("GET", r.base + "/health", "", 10);
    const auto p2 = xenithium::http::request("GET", r.base + "/ping", "", 10);
    expect(req_status == 200 && fm.prepin_done.load() == 4 && fm.prefills > 0 && fm.prefills_before_pin.load() == 0,
           "readiness: early request succeeds after all 4 snapshots finish pinning (status " + std::to_string(req_status) +
               ", pinned " + std::to_string(fm.prepin_done.load()) + ", before_pin " + std::to_string(fm.prefills_before_pin.load()) + ")");
    expect(h2.status == 200 && p2.status == 200 && be.ready(),
           "readiness: /health and /ping return 200 once pinning completes");
    r.srv->stop();
    r.th.join();
    be.stop();
  }
  {
    // With warm_up(), pinning completes during warm-up so /health is 200 immediately when the server listens.
    FakeModel fm(2, 4096, 16, kVocab);
    fm.snap_cap = 3;
    fm.prepin_total = 3;
    core::BatchConfig bc;
    bc.model.name = "fake";
    bc.eos_ids = {tok.token_id("<|im_end|>")};
    bc.log_interval_s = 0;
    bc.prefix_cache = true;
    core::BatchEngine be(fm, bc);
    core::SamplingParams sp;
    sp.temperature = 0;
    sp.max_tokens = 2;
    be.warm_up({{{tok.encode("hi"), sp}}});
    expect(be.ready() && fm.prepin_done.load() == 3 && fm.prefills_before_pin.load() == 0,
           "readiness: warm_up pins all snapshots before any warm-up prefill and marks engine ready");
    Running r;
    start_server(r, be, tok, chat.get());
    const auto h = xenithium::http::request("GET", r.base + "/health", "", 10);
    expect(h.status == 200, "readiness: /health is 200 immediately after warm_up");
    r.srv->stop();
    r.th.join();
    be.stop();
  }
  {
    // The backend's start pins synchronously (BatchEngine::prepin) before the listener opens: no request ever sees a
    // snapshot buffer pinned on demand, and /health is 200 from the first probe.
    FakeModel fm(2, 4096, 16, kVocab);
    fm.snap_cap = 5;
    fm.prepin_total = 5;
    core::BatchConfig bc;
    bc.model.name = "fake";
    bc.eos_ids = {tok.token_id("<|im_end|>")};
    bc.log_interval_s = 0;
    bc.prefix_cache = true;
    core::BatchEngine be(fm, bc);
    expect(!be.ready(), "readiness: not ready before the start's prepin");
    const int pinned = be.prepin();
    expect(pinned == 5 && fm.prepin_done.load() == 5 && be.ready() && be.prepin() == 0,
           "readiness: prepin() pins all 5 snapshots on the calling thread, ready() follows, a second call pins none (" + std::to_string(pinned) + ")");
    Running r;
    start_server(r, be, tok, chat.get());
    const auto h = xenithium::http::request("GET", r.base + "/health", "", 10);
    int st = 0;
    (void)post(r.base + "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4}", &st);
    expect(h.status == 200 && st == 200 && fm.prefills_before_pin.load() == 0,
           "readiness: /health 200 and a first request served with every snapshot already pinned (" + std::to_string(h.status) + " / " + std::to_string(st) + ")");
    r.srv->stop();
    r.th.join();
    be.stop();
  }
}

// The Han mask's server half (text/han_mask over HTTP): the per-request flag, the launch default, the auto rule on the chat
// turns and the prompt tokens, the Responses field, the checks that hold with the mask off, the metrics.
void test_cjk_mask(const std::string &tokdir) {
  using Mask = xenithium::server::Config::CjkMask;
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  struct Setup {
    core::StubConfig sc;
    std::unique_ptr<core::StubEngine> stub;
    std::unique_ptr<RecEngine> rec;
    Running r;
  };
  auto launch = [&](Setup &s, bool on, Mask mode) {
    s.sc.model.name = "test-model";
    s.sc.model.max_model_len = 4096;
    s.sc.script = tok.encode("The answer is 4.");
    s.sc.eos_ids = {tok.token_id("<|im_end|>")};
    s.sc.step_ms = 1;
    s.sc.slots = 2;
    s.stub = std::make_unique<core::StubEngine>(s.sc);
    s.rec = std::make_unique<RecEngine>(*s.stub);
    start_server(s.r, *s.rec, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [&](xenithium::server::Config &c) {
      if (!on) return;
      c.cjk_mask = mode;
      c.cjk_mask_denied_ids = 6;
    });
  };
  auto chat_body = [](const std::string &user, const std::string &extra = "") {
    json::Value m = json::Value::object();
    m.set("role", json::Value::string("user"));
    m.set("content", json::Value::string(user));
    return "{\"messages\":[" + json::dump(m) + "],\"max_tokens\":4" + (extra.empty() ? "" : "," + extra) + "}";
  };
  // submits one request, returns its resolved flag (-1: not submitted) and the status
  auto ask = [&](Setup &s, const std::string &path, const std::string &body, int &status) {
    size_t before;
    {
      std::lock_guard<std::mutex> lk(s.rec->mu);
      before = s.rec->sampling.size();
    }
    post(s.r.base + path, body, &status);
    std::lock_guard<std::mutex> lk(s.rec->mu);
    return s.rec->sampling.size() == before + 1 ? static_cast<int>(s.rec->sampling.back().deny_tokens) : -1;
  };
  const std::string bg = "Здравей, как си?", zh = "用中文解释", asked = "Напиши го на китайски", en_ask = "Please translate this into Chinese.";

  {  // auto (the launch default)
    Setup s;
    launch(s, true, Mask::automatic);
    int st = 0;
    expect(ask(s, "/v1/chat/completions", chat_body(bg), st) == 1 && st == 200, "cjk mask: auto, a Bulgarian turn is masked");
    expect(ask(s, "/v1/chat/completions", chat_body("What is a hash table?"), st) == 1, "cjk mask: auto, an English turn is masked");
    expect(ask(s, "/v1/chat/completions", chat_body(zh), st) == 0 && st == 200, "cjk mask: auto, a turn with Han is not");
    expect(ask(s, "/v1/chat/completions", chat_body(asked), st) == 0, "cjk mask: auto, a Bulgarian ask for Chinese is not");
    expect(ask(s, "/v1/chat/completions", chat_body(en_ask), st) == 0, "cjk mask: auto, an English ask for Chinese is not");
    expect(ask(s, "/v1/chat/completions", chat_body("Don't answer in Chinese."), st) == 1, "cjk mask: auto, talk about Chinese is masked");
    expect(ask(s, "/v1/chat/completions", chat_body(bg + "\n\n<memory-context>\n- 蒙 leaked\n</memory-context>"), st) == 1, "cjk mask: auto, Han inside a recalled-memory fence is masked");
    expect(ask(s, "/v1/chat/completions", chat_body(bg, "\"cjk_mask\":false"), st) == 0, "cjk mask: the request's false wins");
    expect(ask(s, "/v1/chat/completions", chat_body(zh, "\"cjk_mask\":true"), st) == 1, "cjk mask: the request's true wins over Han");
    expect(ask(s, "/v1/chat/completions", chat_body(asked, "\"cjk_mask\":\"on\""), st) == 1, "cjk mask: a word spelling");
    expect(ask(s, "/v1/chat/completions", chat_body(bg, "\"cjk_mask\":0"), st) == 0, "cjk mask: 0");
    expect(ask(s, "/v1/chat/completions", chat_body(bg, "\"vllm_xargs\":{\"cjk_mask\":false}"), st) == 0, "cjk mask: vllm_xargs.cjk_mask");
    expect(ask(s, "/v1/chat/completions", chat_body(bg, "\"vllm_xargs\":{\"cjk_mask\":false},\"cjk_mask\":true"), st) == -1 && st == 400,
           "cjk mask: both spellings in one request get 400 (they are the same field), not a silent precedence");
    expect(ask(s, "/v1/chat/completions", chat_body(bg, "\"cjk_mask\":null"), st) == 1, "cjk mask: null = absent");
    for (const char *bad : {"\"cjk_mask\":\"maybe\"", "\"cjk_mask\":2", "\"cjk_mask\":[true]", "\"vllm_xargs\":{\"cjk_mask\":\"x\"}"}) {
      const int flag = ask(s, "/v1/chat/completions", chat_body(bg, bad), st);
      expect(flag == -1 && st == 400, std::string("cjk mask: 400 for ") + bad);
    }
    {
      int st2 = 0;
      const json::Value v = post(s.r.base + "/v1/chat/completions", chat_body(bg, "\"cjk_mask\":\"maybe\""), &st2);
      const json::Value *e = v.get_object("error");
      const std::string *param = e ? e->get_string("param") : nullptr;
      expect(st2 == 400 && param && *param == "cjk_mask", "cjk mask: the 400 names param cjk_mask");
    }
    // no chat turns: the prompt tokens decide in auto
    expect(ask(s, "/v1/completions", "{\"prompt\":\"hello there\",\"max_tokens\":4}", st) == 1, "cjk mask: auto, a completion with a plain prompt is masked");
    expect(ask(s, "/v1/completions", "{\"prompt\":\"说 用中文解释\",\"max_tokens\":4}", st) == 0, "cjk mask: auto, a completion whose prompt has Han is not");
    expect(ask(s, "/v1/completions", "{\"prompt\":\"说 用中文解释\",\"max_tokens\":4,\"cjk_mask\":true}", st) == 1, "cjk mask: a completion's flag wins");
    expect(ask(s, "/v1/responses", "{\"input\":\"Здравей\",\"max_output_tokens\":4,\"cjk_mask\":false}", st) == 0 && st == 200, "cjk mask: the Responses field");
    expect(ask(s, "/v1/responses", "{\"input\":\"Здравей\",\"max_output_tokens\":4}", st) == 1, "cjk mask: Responses, auto");
    const std::string m = xenithium::http::request("GET", s.r.base + "/metrics", "", 30).body;
    auto count_of = [&](const std::string &name) {
      const size_t at = m.find("\n" + name);
      if (at == std::string::npos) return -1.0;
      const size_t sp = m.find(' ', at + 1);
      return std::strtod(m.c_str() + sp + 1, nullptr);
    };
    expect(count_of("xenithium:cjk_mask_requests_total{model_name=\"test-model\"}") == 10, "cjk mask: /metrics counts the masked requests (" +
                                                                                                  std::to_string(count_of("xenithium:cjk_mask_requests_total{model_name=\"test-model\"}")) + ")");
    expect(count_of("xenithium:cjk_mask_off_total{model_name=\"test-model\",rule=\"explicit\"}") == 4 &&  // (the request that gave both spellings is refused, not counted)
               count_of("xenithium:cjk_mask_off_total{model_name=\"test-model\",rule=\"auto-latest-user-han\"}") == 1 &&
               count_of("xenithium:cjk_mask_off_total{model_name=\"test-model\",rule=\"auto-asked-chinese\"}") == 2 &&
               count_of("xenithium:cjk_mask_off_total{model_name=\"test-model\",rule=\"auto-prompt-han\"}") == 1 &&
               count_of("xenithium:cjk_mask_off_total{model_name=\"test-model\",rule=\"default-off\"}") == 0,
           "cjk mask: /metrics counts the unmasked ones by rule");
    expect(ask(s, "/v1/chat/completions", chat_body("Translate to Japanese: good morning"), st) == 0 && ask(s, "/v1/chat/completions", chat_body("これをもっとやさしくして"), st) == 0 &&
               ask(s, "/v1/chat/completions", chat_body("What is the Chinese character for water?"), st) == 0,
           "cjk mask: auto, an ask for Japanese, a turn in kana and a question for a character are not masked");
    const std::string labels = "\"guided_choice\":[\"正面\",\"负面\"]";
    expect(ask(s, "/v1/chat/completions", chat_body("Classify: good", labels), st) == 0 && ask(s, "/v1/chat/completions", chat_body("Classify: good", labels + ",\"cjk_mask\":true"), st) == -1 && st == 400,
           "cjk mask: auto, a format that holds Han is not masked; with the request's own true it is refused");
    expect(count_of("xenithium:cjk_mask_denied_ids{model_name=\"test-model\"}") == 6, "cjk mask: /metrics reports the denied ids");
  }
  {  // the launch default on / off
    Setup s_on, s_off;
    launch(s_on, true, Mask::on);
    launch(s_off, true, Mask::off);
    int st = 0;
    expect(ask(s_on, "/v1/chat/completions", chat_body(zh), st) == 1 && ask(s_on, "/v1/chat/completions", chat_body(asked), st) == 1, "cjk mask: default on masks a Han turn and an ask");
    expect(ask(s_on, "/v1/chat/completions", chat_body(bg, "\"cjk_mask\":false"), st) == 0, "cjk mask: default on, the request's false wins");
    expect(ask(s_on, "/v1/completions", "{\"prompt\":\"说 用中文解释\",\"max_tokens\":4}", st) == 1, "cjk mask: default on, a completion with Han");
    expect(ask(s_off, "/v1/chat/completions", chat_body(bg), st) == 0, "cjk mask: default off masks nothing");
    expect(ask(s_off, "/v1/chat/completions", chat_body(bg, "\"cjk_mask\":true"), st) == 1, "cjk mask: default off, the request's true wins");
    const std::string m = xenithium::http::request("GET", s_off.r.base + "/metrics", "", 30).body;
    expect(m.find("xenithium:cjk_mask_off_total{model_name=\"test-model\",rule=\"default-off\"} 1") != std::string::npos, "cjk mask: default-off is counted by its rule");
  }
  {  // off at the launch: the field is checked, nothing is resolved, no series
    Setup s;
    launch(s, false, Mask::automatic);
    int st = 0;
    expect(ask(s, "/v1/chat/completions", chat_body(bg, "\"cjk_mask\":true"), st) == 0 && st == 200, "cjk mask: master off, a request's true is ignored");
    expect(ask(s, "/v1/chat/completions", chat_body(bg), st) == 0, "cjk mask: master off, no request is masked");
    expect(ask(s, "/v1/chat/completions", chat_body(bg, "\"cjk_mask\":\"maybe\""), st) == -1 && st == 400, "cjk mask: master off, a bad value still gets 400");
    const std::string m = xenithium::http::request("GET", s.r.base + "/metrics", "", 30).body;
    expect(m.find("xenithium:cjk_mask") == std::string::npos, "cjk mask: master off, no cjk_mask series");
  }
}

void test_server(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) {
    expect(false, "server: the test tokenizer loads (" + err + ")");
    return;
  }
  expect(tok.vocab_size() == kVocab, "server: test tokenizer vocab " + std::to_string(tok.vocab_size()));
  const auto chat = text::open_chat_format("qwen38");
  expect(chat != nullptr, "server: qwen38 has a chat format");

  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode("Let me think.</think>The answer is 4.");
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.tokens_per_step = 3;
  sc.slots = 2;
  core::StubEngine stub(sc);
  Running r;
  start_server(r, stub, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [](xenithium::server::Config &cfg) {
    cfg.devices = {{.name = "Card A", .memory_bytes = 1ull << 30, .memory_gb = 1, .pci = "0000:03:00.0", .driver = "1.17.39395+16"}, {.name = "Card A", .memory_bytes = 1ull << 30}};
    cfg.tensor_parallel = 2;
    cfg.build = "abc1234", cfg.oneapi = "2025.3.0", cfg.drafter = "dspine+mtp";
    cfg.machine = {.os = "Ubuntu 26.04.1 LTS", .kernel = "7.0.0-43-generic", .cpu = "AMD EPYC 7282", .cpu_threads = 16, .memory_gib = 46};
    cfg.launch_args = {"--model", "/m/ckpt", "--kv", "int8-v4", "--report-launch"};
    cfg.launch_env = {{"XEN_QSA_GATHER", "1"}};
  });

  {
    const auto h = xenithium::http::request("GET", r.base + "/health", "", 10);
    expect(h.status == 200, "server: /health 200");
    expect(xenithium::http::request("GET", r.base + "/version", "", 10).body == "{\"version\":\"abc1234\"}",
           "server: /version reports the build's revision, the same as /v1/models' build");
    json::Value m;
    json::parse(xenithium::http::request("GET", r.base + "/v1/models", "", 10).body, m);
    const json::Value *d = m.get_array("data");
    expect(d && d->arr.size() == 1 && d->arr[0].get_string("id") && *d->arr[0].get_string("id") == "test-model", "server: /v1/models lists the served name");
    if (d && d->arr.size() == 1) {  // max_model_len = one request; the KV of all slots (the stub: fixed per slot) beside it
      const json::Value &e = d->arr[0];
      const json::Value *len = e.get("max_model_len"), *sl = e.get("slots"), *pool = e.get("kv_pool_tokens");
      expect(len && len->num == 4096 && sl && sl->num == 2 && pool && pool->num == 2 * 4096 && e.get_string("kv_layout") &&
                 *e.get_string("kv_layout") == "per_slot",
             "server: /v1/models reports max_model_len per request plus slots, kv_layout and kv_pool_tokens");
      const json::Value *tp = e.get("tensor_parallel"), *devs = e.get_array("devices");
      expect(tp && tp->num == 2 && devs && devs->arr.size() == 2 && devs->arr[0].get_string("name") && *devs->arr[0].get_string("name") == "Card A" &&
                 devs->arr[0].get("memory_bytes") && devs->arr[0].get("memory_bytes")->num == 1073741824.0 && devs->arr[0].get_string("pci") &&
                 *devs->arr[0].get_string("pci") == "0000:03:00.0" && devs->arr[0].get("memory_gb") && devs->arr[0].get("memory_gb")->num == 1 &&
                 !devs->arr[1].get("pci") && !devs->arr[1].get("memory_gb"),
             "server: /v1/models reports the TP width and the cards in rank order (no pci or memory_gb field where none is known)");
      const json::Value *launch = e.get_object("launch");
      const json::Value *args = launch ? launch->get_array("args") : nullptr, *env = launch ? launch->get_object("env") : nullptr;
      auto text = [&](const char *key) { return e.get_string(key) ? *e.get_string(key) : std::string(); };
      expect(text("build") == "abc1234" && text("oneapi") == "2025.3.0" && text("drafter") == "dspine+mtp" && devs && devs->arr[0].get_string("driver") &&
                 *devs->arr[0].get_string("driver") == "1.17.39395+16" && args && args->arr.size() == 5 && args->arr[3].str == "int8-v4" && env &&
                 env->get_string("XEN_QSA_GATHER") && *env->get_string("XEN_QSA_GATHER") == "1" && e.get_object("machine") &&
                 e.get_object("machine")->get_string("kernel") && *e.get_object("machine")->get_string("kernel") == "7.0.0-43-generic" &&
                 e.get_object("machine")->get("memory_gib") && e.get_object("machine")->get("memory_gib")->num == 46,
             "server: /v1/models reports its build, oneAPI, drafter, machine, the cards' driver and its launch (arguments, XEN_ variables)");
      json::Value one;  // retrieve one model: the same entry, every field
      json::parse(xenithium::http::request("GET", r.base + "/v1/models/test-model", "", 10).body, one);
      const json::Value *one_launch = one.get_object("launch");
      expect(one.get_string("build") && *one.get_string("build") == "abc1234" && one.get_string("drafter") && *one.get_string("drafter") == "dspine+mtp" &&
                 one.get_array("devices") && one.get_array("devices")->arr.size() == 2 && one.get_object("machine") && one_launch &&
                 one_launch->get_array("args") && one_launch->get_array("args")->arr.size() == 5,
             "server: /v1/models/<id> carries the same build, drafter, cards, machine and launch as the list");
    }
    {
      std::istringstream good("MemFree: 1 kB\nMemTotal:       48234496 kB\n"), bad("MemTotal: lots\n"), huge("MemTotal: 99999999999999999999999 kB\n"),
          none("MemFree: 1 kB\n");
      expect(xenithium::util::memory_gib_from(good) == 46 && xenithium::util::memory_gib_from(bad) == 0 && xenithium::util::memory_gib_from(none) == 0 &&
                 xenithium::util::memory_gib_from(huge) > 0,
             "machine: MemTotal in GiB; a malformed, missing or out-of-range line never throws (0 = not known when it is not a number)");
    }
    expect(xenithium::server::secret_name("XEN_BENCH_API_KEY") && xenithium::server::secret_name("--api-key") && xenithium::server::secret_name("HF_TOKEN") &&
               !xenithium::server::secret_name("XEN_KV_POOL_TOKENS") && !xenithium::server::secret_name("--kv-pool-tokens") && !xenithium::server::secret_name("XEN_KV_LEND_KEEP"),
           "server: secret-looking names (key, token) are hidden from the launch report, counts of tokens are not");
    {
      namespace sv = xenithium::server;
      expect(sv::secret_name("XEN_AUTHORIZATION") && sv::secret_name("XEN_JWT") && sv::secret_name("XEN_OAUTH_CLIENT") &&
                 sv::secret_name("XEN_DB_PASSWORD") && sv::secret_name("XEN_SESSION_COOKIE") && !sv::secret_name("XEN_PREFILL_SHARE"),
             "server: AUTH, JWT, PASSW, COOKIE inside a name hide it (XEN_AUTHORIZATION), ordinary names stay");
      expect(sv::hide_url_credentials("http://user:pa55@proxy:3128") == "http://user:(hidden)@proxy:3128" &&
                 sv::hide_url_credentials("a=https://u:p@x/y,b=http://plain/z") == "a=https://u:(hidden)@x/y,b=http://plain/z" &&
                 sv::hide_url_credentials("http://user@host/x") == "http://user@host/x" && sv::hide_url_credentials("/models/q@1") == "/models/q@1",
             "server: a URL's password is hidden, a user name alone and a path with @ are kept");
      expect(sv::secret_value("hf_abcdefghijklmnopqrstuvwxyz") && sv::secret_value("Bearer abc") &&
                 sv::secret_value("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig") && !sv::secret_value("hf_short") &&
                 !sv::secret_value("/models/Qwen/Qwen3.8-27B") && !sv::secret_value("sk-x"),
             "server: token-looking values (hf_, Bearer, a JWT) are secret whatever their name, paths and short words are not");
      sv::Config c;
      sv::fill_launch(c,
                      {"--model", "/m", "--api-key", "k1", "--x-token=k2", "--served-model-name", "hf_abcdefghijklmnopqrstuvwxyz",
                       "--name=sk-abcdefghijklmnopqrstuv", "--proxy", "http://u:p@h:1"},
                      {"XEN_B=1", "XEN_AUTHORIZATION=abc", "XEN_HTTP_PROXY=http://u:p@h:1", "HOME=/home/x", "XEN_A=ghp_abcdefghijklmnopqrstu"});
      const std::vector<std::string> want_args = {"--model", "/m", "--api-key", "(hidden)", "--x-token=(hidden)", "--served-model-name",
                                                  "(hidden)", "--name=(hidden)", "--proxy", "http://u:(hidden)@h:1"};
      const std::vector<std::pair<std::string, std::string>> want_env = {
          {"XEN_A", "(hidden)"}, {"XEN_AUTHORIZATION", "(hidden)"}, {"XEN_B", "1"}, {"XEN_HTTP_PROXY", "http://u:(hidden)@h:1"}};
      bool env_ok = c.launch_env.size() == want_env.size();
      for (size_t k = 0; env_ok && k < want_env.size(); ++k) env_ok = c.launch_env[k].first == want_env[k].first && c.launch_env[k].second == want_env[k].second;
      expect(c.launch_args == want_args && env_ok,
             "server: the launch report hides a secret flag's value (both forms), a token passed under an ordinary flag, a URL's "
             "password, and keeps only XEN_ variables, sorted");
    }
    expect(xenithium::http::request("GET", r.base + "/nope", "", 10).status == 404, "server: unknown path 404");
  }
  const std::string script_text = "Let me think.</think>The answer is 4.";
  {
    int st = 0;
    const auto v = post(r.base + "/v1/completions", "{\"prompt\":\"hi\",\"max_tokens\":64,\"temperature\":0}", &st);
    const json::Value *c = v.get_array("choices");
    const std::string *t = c && !c->arr.empty() ? c->arr[0].get_string("text") : nullptr;
    expect(st == 200 && t && t->rfind(script_text, 0) == 0, "server: /v1/completions 200, the text starts with the stub's script");
    const json::Value *u = v.get_object("usage");
    expect(u && u->get("completion_tokens") && u->get("completion_tokens")->num == 64 && u->get("prompt_tokens")->num == 2,
           "server: usage counts 2 prompt + 64 completion tokens");
  }
  {
    const auto res = xenithium::http::request("POST", r.base + "/v1/completions", "{\"prompt\":[1,2,3],\"max_tokens\":30,\"stream\":true,\"stop\":[\"think\"]}", 30);
    bool done = false;
    const auto ev = sse(res.body, done);
    std::string all;
    std::string finish;
    int empty = 0;
    for (const auto &e : ev)
      if (const json::Value *c = e.get_array("choices"); c && !c->arr.empty()) {
        const std::string *t = c->arr[0].get_string("text");
        if (t) all += *t;
        if (const std::string *f = c->arr[0].get_string("finish_reason")) finish = *f;
        else empty += t && t->empty();
      }
    expect(res.status == 200 && done && all == "Let me " && finish == "stop", "server: streamed completion with a stop string ends before it (got \"" + all + "\", " + finish + ")");
    // tokens whose text is held back (a possible stop-string prefix) still get a chunk,
    // with empty text
    expect(empty > 0, "server: streamed completion sends a chunk per step even when its text is held back (" + std::to_string(empty) + " empty-text chunks)");
  }
  {
    int st = 0;
    const auto v = post(r.base + "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"2+2?\"}],\"max_tokens\":" +
                                                             std::to_string(tok.encode(script_text).size()) + "}", &st);
    const json::Value *c = v.get_array("choices");
    const json::Value *msg = c && !c->arr.empty() ? c->arr[0].get_object("message") : nullptr;
    const std::string *reasoning = msg ? msg->get_string("reasoning") : nullptr;
    const std::string *content = msg ? msg->get_string("content") : nullptr;
    expect(st == 200 && reasoning && content, "server: chat completion 200 with reasoning and content");
    if (reasoning && content)
      expect(*reasoning == "Let me think." && *content == "The answer is 4.",
             "server: chat output split at </think> (reasoning \"" + *reasoning + "\", content \"" + *content + "\")");
  }
  {
    const auto res = xenithium::http::request("POST", r.base + "/v1/chat/completions",
                                              "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":40,\"stream\":true,"
                                              "\"stream_options\":{\"include_usage\":true}}", 30);
    bool done = false;
    const auto ev = sse(res.body, done);
    std::string reasoning, content;
    bool usage = false;
    for (const auto &e : ev) {
      if (e.get_object("usage")) usage = true;
      if (const json::Value *c = e.get_array("choices"); c && !c->arr.empty())
        if (const json::Value *d = c->arr[0].get_object("delta")) {
          if (const std::string *t = d->get_string("reasoning")) reasoning += *t;
          if (const std::string *t = d->get_string("content")) content += *t;
        }
    }
    expect(done && usage && reasoning == "Let me think." && content.rfind("The answer", 0) == 0,
           "server: streamed chat deltas: reasoning then content, usage chunk, [DONE] (reasoning \"" + reasoning + "\", content \"" + content + "\")");
  }
  {
    int st = 0;
    for (const char *s : {R"({"type":"object","properties":{"a":{"type":"integer"}},"if":{"required":["a"]},"then":{"required":["b"]}})", R"({"not":{"type":"string"}})",
                          R"({"allOf":[{"type":"object"},{"type":"object","required":["b"]}]})"}) {  // rules xgrammar would drop
      const std::string body = json::dump(post(r.base + "/v1/completions", std::string("{\"prompt\":\"x\",\"max_tokens\":4,\"guided_json\":") + s + "}", &st));
      expect(st == 400 && body.find("cannot be enforced") != std::string::npos, std::string("server: a schema rule that cannot be enforced answers 400 (") + std::to_string(st) + ") " + s);
    }
    for (const auto &[s, with] : {std::pair<const char *, int>{R"({"type":"integer","minimum":1,"maximum":10})", 200}, {R"({"type":"integer","minimum":10,"maximum":1})", 400}}) {
      post(r.base + "/v1/completions", std::string("{\"prompt\":\"x\",\"max_tokens\":4,\"guided_json\":") + s + "}", &st);
      expect(st == (text::xgrammar_available() ? with : 200), std::string("server: a schema that limits a number answers ") + std::to_string(st) + " " + s);
    }
    if (text::xgrammar_available()) {  // a grammar check process that cannot start: the limits are dropped (said once), not a 503 each time
      core::StubEngine stub_nc(sc);
      Running nc;
      start_server(nc, stub_nc, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr,
                   [](xenithium::server::Config &cfg) { cfg.grammar_check = {"/nonexistent/xenithium-grammar-check"}; });
      for (int i = 0; i < 2; ++i) {
        post(nc.base + "/v1/completions", R"({"prompt":"x","max_tokens":4,"guided_json":{"type":"integer","minimum":1,"maximum":10}})", &st);
        expect(st == 200, "server: number limits with a grammar checker that cannot start: served without them, try " + std::to_string(i + 1) + " (" +
                              std::to_string(st) + ")");
      }
    }
    // regex, grammars, structural tags and the schemas the native grammar refuses (pattern) go to xgrammar: served when it
    // is built in, 400 with the reason otherwise
    const bool xg = text::xgrammar_available();
    const int want = xg ? 200 : 400;
    const std::string how = xg ? " (xgrammar)" : " (built without xgrammar: 400)";
    post(r.base + "/v1/completions", "{\"prompt\":\"x\",\"max_tokens\":4,\"guided_regex\":\"a+\"}", &st);
    expect(st == want, "server: guided_regex answers " + std::to_string(st) + how);
    // patterns are in the native grammar here (json_regex); one it cannot express goes to xgrammar, else 400
    post(r.base + "/v1/completions", "{\"prompt\":\"x\",\"max_tokens\":4,\"guided_json\":{\"type\":\"string\",\"pattern\":\"a\"}}", &st);
    expect(st == 200, "server: a schema with pattern answers " + std::to_string(st));
    if (!xg) {
      post(r.base + "/v1/completions", "{\"prompt\":\"x\",\"guided_json\":{\"type\":\"string\",\"pattern\":\"(?=a)\"}}", &st);
      expect(st == 400, "server: a schema with a pattern the grammar cannot express (lookahead) answers 400");
    }
    post(r.base + "/v1/completions", "{\"prompt\":\"x\",\"max_tokens\":4,\"structured_outputs\":{\"grammar\":\"root ::= \\\"a\\\"+\"}}", &st);
    expect(st == want, "server: structured_outputs.grammar answers " + std::to_string(st) + how);
    post(r.base + "/v1/completions",
         "{\"prompt\":\"x\",\"max_tokens\":4,\"response_format\":{\"type\":\"structural_tag\",\"format\":{\"type\":\"const_string\",\"value\":\"a\"}}}", &st);
    expect(st == want, "server: response_format structural_tag answers " + std::to_string(st) + how);
    post(r.base + "/v1/completions", "{\"prompt\":\"x\",\"guided_regex\":\"(a\"}", &st);
    expect(st == 400, "server: an invalid guided_regex answers 400");
    post(r.base + "/v1/completions", "{\"prompt\":\"x\",\"guided_grammar\":5}", &st);
    expect(st == 400, "server: a guided_grammar that is not a string answers 400");
    const json::Value two = post(r.base + "/v1/completions", "{\"prompt\":\"x\",\"guided_regex\":\"a\",\"guided_grammar\":\"root ::= \\\"a\\\"\"}", &st);
    const std::string two_s = json::dump(two);
    expect(st == 400 && two_s.find("only one kind") != std::string::npos, "server: two kinds of structured output in one request answer 400 (" + two_s.substr(0, 160) + ")");
    for (const char* both : {"\"guided_json\":{\"type\":\"string\"},\"guided_choice\":[\"a\"]", "\"guided_json\":{\"type\":\"string\"},\"guided_regex\":\"a\"",
                             "\"guided_regex\":\"a\",\"structured_outputs\":{\"json\":{\"type\":\"string\"}}",
                             "\"guided_choice\":[\"a\"],\"structured_outputs\":{\"json\":{\"type\":\"string\"}}"}) {
      post(r.base + "/v1/completions", std::string("{\"prompt\":\"x\",\"max_tokens\":4,") + both + "}", &st);
      expect(st == 200, std::string("server: a schema or choices next to another guided field is served, as before regex and grammars (") + both + ": " + std::to_string(st) + ")");
    }
    const std::string long_s = json::dump(post(r.base + "/v1/completions", "{\"prompt\":\"x\",\"guided_regex\":\"" + std::string(300000, 'a') + "\"}", &st));
    expect(st == 400 && long_s.find("longer than 262144 bytes") != std::string::npos, "server: a guided_regex past the size limit answers 400 (" + long_s.substr(0, 160) + ")");
    post(r.base + "/v1/completions", "{\"prompt\":\"x\",\"max_tokens\":4,\"guided_regex\":\"a\",\"response_format\":{\"type\":\"text\"}}", &st);
    expect(st == want, "server: response_format text next to a guided field is no second kind (" + std::to_string(st) + ")");
    post(r.base + "/v1/completions", "{\"prompt\":\"x\",\"max_tokens\":4,\"guided_json\":{\"type\":\"string\"},\"response_format\":{\"type\":\"json_object\"}}", &st);
    expect(st == 200, "server: guided_json next to response_format json_object takes precedence, as before (" + std::to_string(st) + ")");
    post(r.base + "/v1/completions", "{\"prompt\":\"x\",\"max_tokens\":0}", &st);
    expect(st == 400, "server: max_tokens 0 answers 400");
    post(r.base + "/v1/completions", "{\"prompt\":\"x\",\"model\":\"other\"}", &st);
    expect(st == 404, "server: an unknown model answers 404");
    post(r.base + "/v1/completions", "{\"prompt\":\"x\",\"max_tokens\":5000}", &st);
    expect(st == 400, "server: prompt + max_tokens over max_model_len answers 400");
  }
  {
    int st = 0;
    const auto v = post(r.base + "/v1/completions", "{\"prompt\":\"hi\",\"max_tokens\":6,\"n\":3,\"temperature\":0}", &st);
    const json::Value *c = v.get_array("choices");
    expect(st == 200 && c && c->arr.size() == 3, "server: n 3 gives 3 choices");
  }
  {
    const auto res = xenithium::http::request("GET", r.base + "/metrics", "", 10);
    expect(res.status == 200 && res.body.find("vllm:generation_tokens_total") != std::string::npos &&
               res.body.find("vllm:time_to_first_token_seconds_bucket") != std::string::npos,
           "server: /metrics carries the vllm:* counters and histograms");
    expect(res.body.find("xenithium:vision_") == std::string::npos, "server: /metrics without image input has no xenithium:vision_* series");
  }
  r.srv->stop();
  r.th.join();
  stub.stop();

  // The batch engine over the fake model behind the server: greedy completions, 6 at once.
  {
    FakeModel fm(4, 4096, 16, kVocab);
    fm.step_us = 2000;  // requests arrive over HTTP slower than a free fake step: let them overlap
    core::BatchConfig bc;
    bc.model.name = "fake";
    bc.eos_ids = {-1};
    bc.log_interval_s = 0;
    core::BatchEngine be(fm, bc);
    Running r2;
    start_server(r2, be, tok, chat.get());
    std::vector<std::thread> th;
    std::vector<int> ntok(6, 0), status(6, 0);
    for (int i = 0; i < 6; ++i)
      th.emplace_back([&, i] {
        const auto p = prompt_of(i, 10 + 30 * i);
        std::string arr = "[";
        for (size_t k = 0; k < p.size(); ++k) arr += (k ? "," : "") + std::to_string(p[k]);
        arr += "]";
        const auto v = post(r2.base + "/v1/completions", "{\"prompt\":" + arr + ",\"max_tokens\":" + std::to_string(12 + i) + ",\"temperature\":0}", &status[i]);
        if (const json::Value *u = v.get_object("usage"))
          if (const json::Value *ct = u->get("completion_tokens")) ntok[i] = static_cast<int>(ct->num);
      });
    for (auto &t : th) t.join();
    bool ok = true;
    for (int i = 0; i < 6; ++i) ok &= status[i] == 200 && ntok[i] == 12 + i;
    expect(ok, "server + batch engine: 6 concurrent completions on 4 slots, each its max_tokens");
    expect(fm.errors == 0 && fm.max_batch >= 2, "server + batch engine: no slot misuse, steps batched (max " + std::to_string(fm.max_batch) + ")");
    r2.srv->stop();
    r2.th.join();
    be.stop();
  }
  // Structured output end to end: the fake model's logits favour nothing allowed, so a greedy
  // constrained pick is the lowest allowed id at each step; the answers must still be valid.
  {
    FakeModel fm(2, 4096, 16, kVocab);
    core::BatchConfig bc;
    bc.model.name = "fake";
    const int32_t eos = tok.token_id("<|im_end|>");
    bc.eos_ids = {eos};
    bc.log_interval_s = 0;
    core::BatchEngine be(fm, bc);
    Running r3;
    start_server(r3, be, tok, chat.get(), 0, {eos});
    int st = 0;
    auto v = post(r3.base + "/v1/completions", "{\"prompt\":\"pick\",\"max_tokens\":20,\"temperature\":0,\"guided_choice\":[\"yes\",\"no\"]}", &st);
    const json::Value *c = v.get_array("choices");
    const std::string *t = c && !c->arr.empty() ? c->arr[0].get_string("text") : nullptr;
    const std::string *f = c && !c->arr.empty() ? c->arr[0].get_string("finish_reason") : nullptr;
    expect(st == 200 && t && f && (*t == "yes" || *t == "no") && *f == "stop",
           "server + batch engine: guided_choice answers one of the choices, then stops (" + (t ? *t : std::string("?")) + ")");
    v = post(r3.base + "/v1/completions",
             "{\"prompt\":\"x\",\"max_tokens\":200,\"temperature\":0.9,\"seed\":3,\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"r\",\"schema\":"
             "{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"},\"n\":{\"enum\":[1,2,3]}},\"required\":[\"ok\",\"n\"]}}}}",
             &st);
    c = v.get_array("choices");
    t = c && !c->arr.empty() ? c->arr[0].get_string("text") : nullptr;
    json::Value doc;
    const bool parsed = t && json::parse(*t, doc) && doc.is_object() && doc.get("ok") && doc.get("ok")->is_bool() && doc.get("n") && doc.get("n")->is_number();
    expect(st == 200 && parsed, "server + batch engine: a sampled json_schema answer parses and has its required typed fields (" + (t ? *t : std::string("?")) + ")");
    // tool_choice required, one call (parallel_tool_calls false): the answer is the call
    const std::string tools = "[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}},"
                              "{\"type\":\"function\",\"function\":{\"name\":\"get_date\"}}]";
    v = post(r3.base + "/v1/chat/completions",
             "{\"messages\":[{\"role\":\"user\",\"content\":\"time?\"}],\"max_tokens\":1500,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false},"
             "\"tools\":" + tools + ",\"tool_choice\":\"required\",\"parallel_tool_calls\":false}",
             &st);
    c = v.get_array("choices");
    const json::Value *msg = c && !c->arr.empty() ? c->arr[0].get_object("message") : nullptr;
    const json::Value *calls = msg ? msg->get_array("tool_calls") : nullptr;
    f = c && !c->arr.empty() ? c->arr[0].get_string("finish_reason") : nullptr;
    const json::Value *fn = calls && calls->arr.size() == 1 ? calls->arr[0].get_object("function") : nullptr;
    expect(st == 200 && fn && fn->get_string("name") && *fn->get_string("arguments") == "{}" && f && *f == "tool_calls" && msg->get_string("content") &&
               msg->get_string("content")->empty(),
           "server + batch engine: tool_choice required -> one tool call from the guided JSON, finish tool_calls, content \"\" (" + json::dump(v).substr(0, 600) + ")");
    v = post(r3.base + "/v1/chat/completions",
             "{\"messages\":[{\"role\":\"user\",\"content\":\"time?\"}],\"max_tokens\":40,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false},"
             "\"tools\":" + tools + ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_date\"}}}",
             &st);
    c = v.get_array("choices");
    msg = c && !c->arr.empty() ? c->arr[0].get_object("message") : nullptr;
    calls = msg ? msg->get_array("tool_calls") : nullptr;
    fn = calls && calls->arr.size() == 1 ? calls->arr[0].get_object("function") : nullptr;
    const std::string *args = fn ? fn->get_string("arguments") : nullptr;
    expect(st == 200 && fn && *fn->get_string("name") == "get_date" && args && !args->empty() && args->front() == '{',
           "server + batch engine: a named tool_choice -> that function, its arguments the guided JSON text, starting at \"{\" (" + (args ? *args : std::string("?")) + ")");
    // a named tool whose parameters have a pattern: the arguments match it
    const std::string ptools = "[{\"type\":\"function\",\"function\":{\"name\":\"svc\",\"parameters\":{\"type\":\"object\",\"properties\":"
                               "{\"name\":{\"type\":\"string\",\"pattern\":\"^[a-z][a-z0-9-]{1,3}$\"}},\"required\":[\"name\"]}}}]";
    v = post(r3.base + "/v1/chat/completions",
             "{\"messages\":[{\"role\":\"user\",\"content\":\"go\"}],\"max_tokens\":200,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false},"
             "\"tools\":" + ptools + ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"svc\"}}}",
             &st);
    c = v.get_array("choices");
    msg = c && !c->arr.empty() ? c->arr[0].get_object("message") : nullptr;
    calls = msg ? msg->get_array("tool_calls") : nullptr;
    fn = calls && calls->arr.size() == 1 ? calls->arr[0].get_object("function") : nullptr;
    args = fn ? fn->get_string("arguments") : nullptr;
    json::Value pargs;
    const std::string *pname = args && json::parse(*args, pargs) ? pargs.get_string("name") : nullptr;
    bool pname_ok = pname && pname->size() >= 2 && pname->size() <= 4 && (*pname)[0] >= 'a' && (*pname)[0] <= 'z';
    for (size_t i = 1; pname_ok && i < pname->size(); ++i) pname_ok = std::islower(static_cast<unsigned char>((*pname)[i])) || std::isdigit(static_cast<unsigned char>((*pname)[i])) || (*pname)[i] == '-';
    expect(st == 200 && pname_ok, "server + batch engine: a named tool_choice with a pattern in its schema -> arguments that match it (" + json::dump(v).substr(0, 600) + ")");
    // a tool schema the grammar cannot express: the 400 names tool_choice, not response_format
    const std::string ntools = "[{\"type\":\"function\",\"function\":{\"name\":\"svc\",\"parameters\":{\"type\":\"object\",\"properties\":"
                               "{\"name\":{\"not\":{\"const\":\"x\"}}}}}}]";
    v = post(r3.base + "/v1/chat/completions",
             "{\"messages\":[{\"role\":\"user\",\"content\":\"go\"}],\"max_tokens\":20,\"tools\":" + ntools +
                 ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"svc\"}}}",
             &st);
    const json::Value *eo = v.get_object("error");
    const std::string *eparam = eo ? eo->get_string("param") : nullptr;
    expect(st == 400 && eparam && *eparam == "tool_choice", "server: a forced tool's schema that cannot compile is a 400 with param tool_choice (" + json::dump(v).substr(0, 300) + ")");
    // a rule that cannot be enforced in a tool's parameters does not refuse the forced call (the same schema as a format: 400)
    for (const char *choice : {"\"required\"", "{\"type\":\"function\",\"function\":{\"name\":\"get_any\"}}"}) {
      post(r3.base + "/v1/chat/completions",
           std::string("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":8,\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_any\",\"parameters\":"
                       "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"not\":{\"required\":[\"b\"]}}}}],\"tool_choice\":") + choice + "}",
           &st);
      expect(st == (text::xgrammar_available() ? 200 : 400), std::string("server: a forced call of a tool with such a schema rule answers ") + std::to_string(st) + " (" + choice + ")");
    }
    r3.srv->stop();
    r3.th.join();
    be.stop();
  }
}

// The warm-up runs scratch waves through the step loop before serving, then
// leaves no trace: stats cleared, every slot free, and the requests after it == each alone.
void test_warm_up() {
  const int V = kVocab;
  const int N = 6;
  const int lens[N] = {2, 9, 16, 33, 70, 140};
  for (int depth : {0, 3}) {
    const std::string tag = depth ? " (drafter)" : "";
    std::vector<std::vector<int32_t>> solo(N);
    for (int i = 0; i < N; ++i) {
      FakeModel fm(1, 4096, 16, V);
      fm.depth = depth;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 15 + i;
      e.submit(1, prompt_of(i, lens[i]), p);
      c.wait(1);
      e.stop();
      solo[static_cast<size_t>(i)] = c.toks[1];
    }
    FakeModel fm(4, 4096, 16, V);
    fm.depth = depth;
    fm.split_layers = 4;
    fm.dev_lp = true;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.prefill_stall_ms = 100;
    bc.prefill_part_ms = 1e-6;  // every single-call prompt beside decoding runs in parts
    core::BatchEngine e(fm, bc);
    auto wr = [&](int i, int len, int max_tokens) {
      core::WarmRequest r;
      r.prompt = prompt_of(50 + i, len);
      r.params.temperature = 0;
      r.params.max_tokens = max_tokens;
      r.params.ignore_eos = true;
      return r;
    };
    std::vector<std::vector<core::WarmRequest>> waves(3);
    waves[0].push_back(wr(0, 40, 16));
    waves[1].push_back(wr(0, 40, 16));
    waves[2].push_back(wr(1, 5, 28));
    auto s = wr(2, 30, 20);
    s.params.temperature = 0.7f;
    s.params.has_seed = true;
    s.params.logprobs = 2;
    waves[2].push_back(s);
    auto l = wr(3, 12, 16);
    l.params.logprobs = 1;
    l.params.prompt_logprobs = 1;
    waves[2].push_back(l);
    waves[2].push_back(wr(4, 7, 12));
    const double ms = e.warm_up(waves);
    const auto st = e.stats();
    expect(ms >= 0 && fm.errors == 0 && fm.prefills >= 6 && fm.max_batch == 4 && fm.split_begins > 0,
           "warm-up" + tag + ": its waves ran (6 requests, a 4-sequence step, a prefill call in parts)");
    expect(st.requests_finished == 0 && st.prompt_tokens == 0 && st.generation_tokens == 0 && st.steps == 0 && st.ttft.count == 0 &&
               st.finished_by[static_cast<int>(core::Finish::length)] == 0 && st.running == 0 && st.waiting == 0 && st.slots == 4,
           "warm-up" + tag + ": the stats are cleared (slots kept)");
    expect(e.pf_fit() == core::BatchEngine(fm, bc).pf_fit(), "warm-up" + tag + ": the prefill cost model is back at its defaults");
    Collect c;
    e.start(&c);
    for (int i = 0; i < N; ++i) {
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 15 + i;
      e.submit(static_cast<uint64_t>(1 + i), prompt_of(i, lens[i]), p);
    }
    expect(c.wait(N), "warm-up" + tag + ": the requests after it all finish");
    e.stop();
    bool eq = true;
    for (int i = 0; i < N; ++i) eq &= c.toks[static_cast<uint64_t>(1 + i)] == solo[static_cast<size_t>(i)];
    expect(eq && fm.errors == 0, "warm-up" + tag + ": 6 requests on 4 slots after it == each alone");
    expect(e.stats().requests_finished == N, "warm-up" + tag + ": the stats count only the requests after it");
    // a warm-up request that cannot run is an error, not a silent skip
    FakeModel fe(1, 64, 16, V);
    core::BatchEngine ee(fe, bc);
    bool threw = false;
    try {
      ee.warm_up({{wr(0, 100, 4)}});
    } catch (const std::runtime_error &) {
      threw = true;
    }
    expect(threw, "warm-up" + tag + ": a prompt longer than the context throws");
  }
}

}  // namespace

// YaRN tiers (FakeModel tier limits 128 / 256 / capacity 1,024). A request starts in the smallest
// tier holding its prompt plus room to grow; one that grows past its tier resumes (re-prefills) in the next: every
// output == the same requests without tiers, no write past a slot's tier, a prefix reused only within its tier.
void test_yarn_tiers() {
  struct Q {
    int prompt, max_tokens, retiers;  // retiers: tier crossings expected
  };
  // 20+40: tier 0; 30 -> 230: crosses 128; 150+50: tier 1; 300+100: the last; 20 -> 620: crosses 128 and 256
  const std::vector<Q> qs = {{20, 40, 0}, {30, 200, 1}, {150, 50, 0}, {300, 100, 0}, {20, 600, 2}};
  auto run = [&](bool tiers, int slots, int pool_pages, int depth, bool cache, int rounds, std::map<uint64_t, std::vector<int32_t>> &toks, core::Stats &st,
                 FakeModel *&keep) {
    auto *fm = new FakeModel(slots, 1024, 16, kVocab);
    if (tiers) fm->tier_limits = {128, 256, 1024};
    fm->pool_pages = pool_pages;
    fm->depth = depth;
    fm->snap_cap = cache ? 16 : 0;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.prefix_cache = cache;
    bc.prefix_min_tokens = 16;
    bc.prefix_mark_min = 16;
    bool ok = true;
    {
      core::BatchEngine e(*fm, bc);
      Collect c;
      e.start(&c);
      uint64_t id = 0;
      for (int r = 0; r < rounds && ok; ++r) {
        for (size_t i = 0; i < qs.size(); ++i) {
          core::SamplingParams p;
          p.temperature = 0.0f;
          p.ignore_eos = true;
          p.max_tokens = qs[i].max_tokens;
          p.prefix_mark = qs[i].prompt - 3;  // a 3-token "generation prompt"
          // Repeats 's prompts: a cached prefix of the same request (same tier) is reused
          e.submit(++id, prompt_of(static_cast<int>(i), qs[i].prompt), p);
        }
        ok = c.wait(static_cast<size_t>(id), 60);
      }
      e.stop();
      toks = c.toks;
      st = e.stats();
      for (uint64_t k = 1; k <= id; ++k) ok &= c.fin[k] == core::Finish::length && c.toks[k].size() == static_cast<size_t>(qs[(k - 1) % qs.size()].max_tokens);
    }
    keep = fm;
    return ok;
  };
  int want_retiers = 0;
  for (const auto &q : qs) want_retiers += q.retiers;
  struct Case {
    const char *name;
    int slots, pool_pages, depth;
    bool cache;
    int rounds;
  };
  for (const Case &k : {Case{"1 slot, fixed layout", 1, 0, 0, false, 1}, Case{"3 slots, fixed layout", 3, 0, 0, false, 1},
                        Case{"3 slots, drafter", 3, 0, 3, false, 1}, Case{"3 slots, shared pool 1,600 tokens", 3, 200, 0, false, 1}}) {
    const std::string tag = std::string("yarn tiers (") + k.name + "): ";
    std::map<uint64_t, std::vector<int32_t>> ref, got;
    core::Stats st0, st;
    FakeModel *f0 = nullptr, *f1 = nullptr;
    const bool ok0 = run(false, k.slots, k.pool_pages, k.depth, k.cache, k.rounds, ref, st0, f0);
    const bool ok1 = run(true, k.slots, k.pool_pages, k.depth, k.cache, k.rounds, got, st, f1);
    expect(ok0 && ok1, tag + "every request runs to max_tokens");
    expect(got == ref, tag + "every output == the same requests without tiers");
    expect(f0->errors == 0 && f1->errors == 0 && f1->tier_misses == 0,
           tag + "no write past a slot's tier, no tier set on a used sequence, no snapshot of another tier (" + std::to_string(f1->tier_misses) + " misses, " +
               std::to_string(f1->errors) + " errors)");
    const int rt = static_cast<int>(st.yarn_retiers);
    expect(rt == want_retiers * k.rounds && st0.yarn_retiers == 0 && f1->tier_sets >= static_cast<int>(qs.size()) * k.rounds,
           tag + std::to_string(rt) + " tier crossings (want " + std::to_string(want_retiers * k.rounds) + "), " + std::to_string(f1->tier_sets) + " tiers set");
    delete f0;
    delete f1;
  }
  // the prefix cache: A (40 tokens, tier 0) twice, then B = A's prompt grown to 200 tokens (tier 1): the second A reuses
  // the first's prefix; B may not (another tier's rows) and runs from position 0; without tiers B reuses it too
  for (const bool tiers : {false, true}) {
    FakeModel fm(2, 1024, 16, kVocab);
    if (tiers) fm.tier_limits = {128, 256, 1024};
    fm.snap_cap = 16;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.prefix_min_tokens = 16;
    bc.prefix_mark_min = 16;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    const auto a = prompt_of(1, 40);
    auto b = a;
    const auto more = prompt_of(2, 160);
    b.insert(b.end(), more.begin(), more.end());
    std::vector<uint64_t> hits;
    uint64_t id = 0;
    bool ok = true;
    for (const std::vector<int32_t> *pr : {&a, &a, static_cast<const std::vector<int32_t> *>(&b)}) {
      core::SamplingParams p;
      p.temperature = 0.0f;
      p.ignore_eos = true;
      p.max_tokens = 20;
      p.prefix_mark = 37;  // the shared part's end
      e.submit(++id, *pr, p);
      ok &= c.wait(static_cast<size_t>(id), 30);
      hits.push_back(e.stats().prefix_hits);
    }
    e.stop();
    const std::string tag = std::string("yarn tiers (prefix cache, ") + (tiers ? "tiers" : "one factor") + "): ";
    const bool a2 = hits[1] > hits[0], b2 = hits[2] > hits[1];
    expect(ok && fm.errors == 0 && fm.tier_misses == 0 && a2 && b2 == !tiers,
           tag + "the repeated prompt reuses its prefix (" + (a2 ? "yes" : "no") + "), the longer prompt in tier 1 " + (b2 ? "reuses it" : "does not") +
               " (want " + (tiers ? "not" : "reuse") + "), no tier misuse");
  }
}

// prefix_mark_head: prompts A and B share a 48-token head (a system message with tools) and differ after it. With the head
// mark B continues from the snapshot at the head (aligned to snap_align 8); without it B reads its prompt from the start.
// Every output is the same as the prompt run alone on a fresh engine.
void test_prefix_head() {
  const auto head = prompt_of(5, 48);
  auto a = head, b = head;
  const auto ta = prompt_of(6, 40), tb = prompt_of(7, 40);
  a.insert(a.end(), ta.begin(), ta.end());
  b.insert(b.end(), tb.begin(), tb.end());
  auto run = [&](bool on, const std::vector<std::vector<int32_t>> &prs, std::vector<std::vector<int32_t>> &out, uint64_t &hits, int &errs, int min_rows = 0) {
    FakeModel fm(2, 1024, 1024, kVocab);  // one prefill call per prompt, as the real model's 4096-row chunks give
    fm.snap_cap = 16;
    fm.align = 8;
    fm.min_rows = min_rows, fm.inside = min_rows > 0;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.prefix_min_tokens = 16;
    bc.prefix_mark_min = 16;
    bc.prefix_mark_last = true;
    bc.prefix_slot_reserve = true;
    bc.prefix_mark_head = on;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    bool ok = true;
    uint64_t id = 0;
    for (const auto &pr : prs) {
      core::SamplingParams p;
      p.temperature = 0.0f;
      p.ignore_eos = true;
      p.max_tokens = 12;
      p.prefix_mark = static_cast<int32_t>(pr.size()) - 3;  // a 3-token generation prompt
      p.prefix_head = 45;                                    // the head's end (aligned down: 40)
      e.submit(++id, pr, p);
      ok &= c.wait(static_cast<size_t>(id), 30);
    }
    e.stop();
    hits = e.stats().prefix_hits;
    errs = fm.errors;
    for (uint64_t i = 1; i <= id; ++i) out.push_back(c.toks[i]);
    return ok;
  };
  std::vector<std::vector<int32_t>> on, off, alone_a, alone_b;
  uint64_t h_on = 0, h_off = 0, h0 = 0;
  int e_on = 0, e_off = 0, e0 = 0;
  const bool ok = run(true, {a, b}, on, h_on, e_on) && run(false, {a, b}, off, h_off, e_off) && run(false, {a}, alone_a, h0, e0) &&
                  run(false, {b}, alone_b, h0, e0);
  expect(ok && e_on == 0 && e_off == 0, "prefix head: every request runs to max_tokens, no model misuse");
  expect(h_on >= 40 && h_off == 0, "prefix head: B continues from the shared head's snapshot with the mark (" + std::to_string(h_on) +
                                       " tokens), from nothing without it (" + std::to_string(h_off) + ")");
  expect(on.size() == 2 && off.size() == 2 && on == off && on[0] == alone_a[0] && on[1] == alone_b[0],
         "prefix head: outputs are the same with and without the mark and as each prompt alone");
  std::vector<std::vector<int32_t>> least;  // calls of 16 rows or more, the reply cut taken inside a call
  uint64_t h_least = 0;
  int e_least = 0;
  expect(run(true, {a, b}, least, h_least, e_least, 16) && e_least == 0 && h_least >= 40 && least == on,
         "prefix head: with a least call size too (" + std::to_string(h_least) + " tokens continued)");
}

// Two chats with one system prompt take turns. Continuing from the shared head's snapshot must not cost the other chat
// the snapshots its own next turn continues from: with a second slot every later turn continues where it does without the
// head mark; on one slot the chats have to share it. The replies are the same in every case.
void test_prefix_head_two_chats() {
  constexpr int kHead = 200, kTurn = 40, kTurns = 5;
  struct Run {
    std::vector<uint64_t> hits;  // continued tokens per request, the chats in turn
    std::vector<std::vector<int32_t>> replies;
    bool ok = true;
  };
  auto run = [&](bool mark_head, int slots) {
    FakeModel fm(slots, 4096, 4096, kVocab);
    fm.snap_cap = 32;
    fm.align = 8;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.prefix_min_tokens = 16;
    bc.prefix_mark_min = 16;
    bc.prefix_mark_last = true;
    bc.prefix_slot_reserve = true;
    bc.prefix_mark_head = mark_head;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    Run out;
    const auto head = prompt_of(5, kHead), generation_prompt = prompt_of(9, 3);
    std::vector<std::vector<int32_t>> chats = {head, head};
    uint64_t id = 0, before = 0;
    for (int t = 0; t < kTurns; ++t)
      for (size_t k = 0; k < chats.size(); ++k) {
        const auto user = prompt_of(100 + 10 * t + static_cast<int>(k), kTurn);
        chats[k].insert(chats[k].end(), user.begin(), user.end());
        auto prompt = chats[k];
        prompt.insert(prompt.end(), generation_prompt.begin(), generation_prompt.end());
        core::SamplingParams p;
        p.temperature = 0.0f;
        p.ignore_eos = true;
        p.max_tokens = 4;
        p.prefix_mark = static_cast<int32_t>(chats[k].size());
        p.prefix_head = kHead;
        e.submit(++id, prompt, p);
        out.ok &= c.wait(static_cast<size_t>(id), 30);
        const uint64_t hits = e.stats().prefix_hits;
        out.hits.push_back(hits - before);
        before = hits;
      }
    e.stop();
    out.ok &= fm.errors == 0;
    for (uint64_t i = 1; i <= id; ++i) out.replies.push_back(c.toks[i]);
    return out;
  };
  auto list = [](const std::vector<uint64_t> &v) {
    std::string l;
    for (uint64_t x : v) l += (l.empty() ? "" : " ") + std::to_string(x);
    return l;
  };
  const Run off = run(false, 4), on = run(true, 4), one_slot = run(true, 1);
  expect(off.ok && on.ok && one_slot.ok && on.replies == off.replies && one_slot.replies == off.replies,
         "prefix head, two chats: every reply is the same with and without the mark, no model misuse");
  expect(on.hits[1] == kHead && std::equal(on.hits.begin() + 2, on.hits.end(), off.hits.begin() + 2),
         "prefix head, two chats: the second starts at the shared head, every later turn continues its own chat (" + list(on.hits) +
             "; without the mark " + list(off.hits) + ")");
  expect(std::all_of(one_slot.hits.begin() + 1, one_slot.hits.end(), [](uint64_t h) { return h == kHead; }),
         "prefix head, two chats on one slot: each turn continues from the shared head (" + list(one_slot.hits) + ")");
}

// a KV pool shared by the slots (FakeModel pages of 8 tokens). A pool too small for every running
// request preempts the youngest; it recomputes its prompt + output and continues: every output == the request alone.
// KV lending vs the prefix cache (BatchConfig:lend_park_s / lend_pressure): a parked sequence above the lend keep is
// dropped after the park timeout while idle; under reservation pressure (lru / idle) before the experts go back.
void test_kv_lend_park() {
  const int V = kVocab;
  struct R {
    int64_t held_a = 0;
    core::Stats st;
    int errors = 0;
    bool ok = false;
  };
  auto run = [&](double park_s, const std::string &pressure, double grace_s, bool big_b, double idle_wait_s) {
    R r;
    FakeModel fm(2, 1024, 16, V);
    fm.pool_pages = 128;  // 1,024 tokens
    fm.snap_cap = 8;
    fm.lend_keep = 64, fm.lend_limit = 400;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.prefix_min_tokens = 16;
    bc.lend_park_s = park_s;
    bc.lend_pressure = pressure;
    bc.lend_grace_s = grace_s;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.ignore_eos = true;
    p.max_tokens = 20;
    e.submit(1, prompt_of(1, 300), p);  // A: 320 tokens, parked above the keep
    r.ok = c.wait(1, 30);
    std::this_thread::sleep_for(std::chrono::duration<double>(idle_wait_s));
    if (big_b) {
      e.submit(2, prompt_of(2, 200), p);  // B: 220 more tokens: past the lend limit with A parked
      r.ok = r.ok && c.wait(2, 30);
    }
    r.st = e.stats();
    e.stop();
    r.held_a = fm.kv_held_tokens(0) + fm.kv_held_tokens(1);  // A parked (and B parked after it)
    r.errors = fm.errors;
    return r;
  };
  const R t1 = run(0.2, "kv", 60, false, 0.6), t0 = run(0, "kv", 60, false, 0.6);
  expect(t1.ok && t1.held_a == 0 && t1.st.lend_park_drops == 1 && t1.errors == 0, "kv lend: a parked sequence above the keep is dropped after the park timeout while idle");
  expect(t0.ok && t0.held_a > 0 && t0.st.lend_park_drops == 0, "kv lend: park timeout 0 keeps it");
  const R kv = run(0, "kv", 60, true, 0), lru = run(0, "lru", 60, true, 0), idle = run(0, "idle", 60, true, 0), idle0 = run(0, "idle", 0.1, true, 0.3);
  expect(kv.ok && kv.st.lend_pressure_drops == 0 && kv.held_a > 0, "kv lend pressure kv: the parked sequence stays (the experts go)");
  expect(lru.ok && lru.st.lend_pressure_drops == 1 && lru.held_a < kv.held_a && lru.errors == 0, "kv lend pressure lru: the parked sequence is dropped first");
  expect(idle.ok && idle.st.lend_pressure_drops == 0 && idle0.ok && idle0.st.lend_pressure_drops == 1,
         "kv lend pressure idle: only a sequence parked past the grace is dropped");
}

// A finished request parks its pages on its slot (the prefix cache): they stay in use, but are cached-free (a request that
// needs pages takes them first), so vLLM's usage counts the pool as free while a request still running holds its own.
void test_kv_cached_free() {
  const int V = kVocab;
  FakeModel fm(2, 1024, 16, V);
  fm.pool_pages = 128;  // 1,024 tokens
  fm.snap_cap = 8;
  core::BatchConfig bc;
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  bc.prefix_min_tokens = 16;
  core::BatchEngine e(fm, bc);
  Collect c;
  e.start(&c);
  core::SamplingParams p;
  p.temperature = 0;
  p.ignore_eos = true;
  p.max_tokens = 20;
  e.submit(1, prompt_of(1, 300), p);
  const bool done = c.wait(1, 30);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  const core::Stats st = e.stats();
  e.stop();
  expect(done && st.kv_pool_tokens == 1024 && st.kv_used_tokens > 0, "kv cached free: a finished request's pages stay in use on its parked slot");
  expect(st.kv_cached_free_tokens == st.kv_used_tokens, "kv cached free: with nothing running, every page in use is cached-free (" + std::to_string(st.kv_cached_free_tokens) +
                                                           " of " + std::to_string(st.kv_used_tokens) + ")");
  expect(xenithium::memory::kv_usage_fraction(st.kv_pool_tokens, st.kv_used_tokens, st.kv_cached_free_tokens) == 0.0,
         "kv cached free: vllm:kv_cache_usage_perc counts parked prefix pages as free");
}

// A wait between the cards expired in a model call (util::WireTimeoutError): the requests of that call alone are computed
// again, and every output is the one of a run without it; a request that meets it again and again ends with an error and
// the server serves on. (After khr0za's test of core::WaitTimeout, f9b36c24.)
void test_wire_timeouts() {
  const int V = kVocab, N = 6;
  const int lens[N] = {5, 40, 17, 90, 3, 61};
  struct Out {
    std::map<uint64_t, std::vector<int32_t>> toks;
    std::map<uint64_t, core::Finish> fin;
    int errors = 0;
    core::Stats st;
    bool ok = false, next_ok = false;
  };
  struct Setup {
    int pool = 128, depth = 0, split = 0, merge = 1, host = 0;
    bool prefix = false, all = false;
  };
  auto run = [&](const Setup &u, std::set<int> faults) {
    FakeModel fm(4, 256, u.split > 0 ? 128 : 16, V);
    fm.pool_pages = u.pool;
    fm.host_pages = u.host;
    fm.depth = u.depth;
    fm.split_layers = u.split;
    fm.merge_max = u.merge;
    fm.merge_min = 8;
    if (u.prefix) fm.snap_cap = 8;
    fm.faults = std::move(faults);
    fm.fault_all = u.all;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.prefill_merge = u.merge;
    if (u.split > 0) bc.prefill_part_ms = 0.001;
    if (u.prefix) bc.prefix_cache = true, bc.prefix_min_tokens = 16;
    core::BatchEngine e(fm, bc);
    Collect c;
    auto params = [](int i) {
      core::SamplingParams p;
      p.temperature = 0.0f;
      p.ignore_eos = true;
      p.max_tokens = 30 + 7 * i;
      return p;
    };
    for (int i = 0; i < N; ++i) e.submit(static_cast<uint64_t>(i + 1), prompt_of(i, lens[i]), params(i));
    e.start(&c);
    Out o;
    o.ok = c.wait(N, 60);
    if (u.all) {  // the waits hold again
      fm.fault_all = false;
      e.submit(100, prompt_of(9, 20), params(0));
      o.next_ok = c.wait(N + 1, 60);
    }
    o.st = e.stats();
    e.stop();
    o.toks = c.toks, o.fin = c.fin, o.errors = fm.errors;
    return o;
  };
  auto complete = [&](const Out &o) {
    bool ok = o.ok && o.errors == 0;
    for (int i = 0; i < N; ++i) {
      const auto id = static_cast<uint64_t>(i + 1);
      ok = ok && o.fin.contains(id) && o.fin.at(id) == core::Finish::length && o.toks.contains(id) && o.toks.at(id).size() == static_cast<size_t>(30 + 7 * i);
    }
    return ok;
  };
  for (const int depth : {0, 3})
    for (const auto &[name, u] : std::initializer_list<std::pair<const char *, Setup>>{
             {"whole calls", {.depth = depth}},
             {"whole calls, prefix cache", {.depth = depth, .prefix = true}},
             {"shared calls in parts", {.depth = depth, .split = 4, .merge = 4}},
             {"shared calls in parts, prefix cache", {.depth = depth, .split = 4, .merge = 4, .prefix = true}},
             {"parts beside steps", {.depth = depth, .split = 4}},
             {"others paused in host memory", {.pool = 26, .depth = depth, .host = 256, .prefix = true}}}) {
      const std::string tag = std::string("expired waits (") + (depth ? "drafter, " : "") + name + "): ";
      const Out ref = run(u, {});
      if (u.host > 0) expect(ref.st.preemptions_paused > 0, tag + std::to_string(ref.st.preemptions_paused) + " requests paused");
      bool same = true;
      int bad = 0;
      for (int at = 1; at <= 40; ++at) {  // one call each, whichever it is
        const Out o = run(u, {at});
        if (!complete(o) || o.toks != ref.toks || o.st.wire_recomputed < 1 || o.st.wire_timeouts.empty() || o.st.wire_timeouts[0].n != 1) same = false, ++bad;
      }
      expect(complete(ref) && same, tag + "one of the first 40 model calls hit, each in its own run: every output is the same (" + std::to_string(bad) + " differ)");
      const Out many = run(u, {2, 9, 30, 31, 47});
      expect(complete(many) && many.toks == ref.toks, tag + "five calls hit, two in a row: every output is the same");
    }
  for (const int depth : {0, 3}) {  // a member of a shared call is cancelled, the call runs to its end for the others, and a wait expires there
    FakeModel fm(5, 1024, 256, V);
    fm.pool_pages = 512;
    fm.depth = depth;
    fm.split_layers = 64;
    fm.merge_max = 8;
    fm.fault_rushed = true;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.prefill_merge = 8;
    bc.prefill_part_ms = 1e-6;  // every call beside decoding in parts of one layer
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.ignore_eos = true;
    p.max_tokens = 900;
    e.submit(1, prompt_of(0, 6), p);
    fm.step_hold.arm();
    bool held = fm.step_hold.wait_held(std::chrono::seconds(10));
    p.max_tokens = 10;
    for (int i = 0; i < 3; ++i) e.submit(static_cast<uint64_t>(i + 2), prompt_of(30 + i, 60 + 20 * i), p);
    fm.part_hold.arm();
    fm.step_hold.release();
    held = held && fm.part_hold.wait_held(std::chrono::seconds(10));
    e.cancel(3);
    fm.part_hold.release();
    {
      std::unique_lock<std::mutex> lk(c.mu);
      c.cv.wait_for(lk, std::chrono::seconds(20), [&] { return c.fin.count(2) && c.fin.count(4); });
    }
    const core::Stats st = e.stats();
    e.cancel(1);
    e.stop();
    const auto alone = [&](int seed, int len) {
      FakeModel f1(1, 1024, 256, V);
      core::BatchConfig b1;
      b1.eos_ids = {0};
      b1.log_interval_s = 0;
      core::BatchEngine e1(f1, b1);
      Collect c1;
      e1.start(&c1);
      e1.submit(1, prompt_of(seed, len), p);
      c1.wait(1);
      e1.stop();
      return c1.toks[1];
    };
    const bool same = c.toks[2] == alone(30, 60) && c.toks[4] == alone(32, 100);
    expect(held && fm.merge_rushed == 1 && fm.errors == 0 && st.wire_recomputed == 2 && same,
           "expired waits: in a shared call that ends early for a cancelled member (depth " + std::to_string(depth) + "): the others are computed again before their next call (" +
               std::to_string(st.wire_recomputed) + " requests, " + std::to_string(fm.errors) + " calls on a lost slot, tokens " + (same ? "equal" : "differ") + ")");
  }
  {  // only the failed call's requests: one prompt call beside three running answers
    FakeModel fm(4, 256, 64, V);
    fm.pool_pages = 128;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    core::SamplingParams p;
    p.temperature = 0;
    p.ignore_eos = true;
    p.max_tokens = 12;
    fm.faults = {2};  // the second prompt's only call
    for (int i = 0; i < 3; ++i) e.submit(static_cast<uint64_t>(i + 1), prompt_of(i, 20 + i), p);
    e.start(&c);
    const bool ok = c.wait(3);
    const core::Stats st = e.stats();
    e.stop();
    expect(ok && fm.errors == 0 && st.wire_recomputed == 1 && fm.prefills == 4, "expired waits: a prompt call's request alone is computed again (" + std::to_string(st.wire_recomputed) +
                                                                                    " request, " + std::to_string(fm.prefills) + " prompt calls for 3 prompts)");
  }
  {
    const Out o = run({.all = true}, {});
    bool all = o.ok && o.errors == 0;
    for (int i = 0; i < N; ++i) all = all && o.fin.contains(static_cast<uint64_t>(i + 1)) && o.fin.at(static_cast<uint64_t>(i + 1)) == core::Finish::error;
    expect(all, "expired waits: a model whose every call fails ends each request with an error");
    expect(o.next_ok && o.fin.contains(100) && o.fin.at(100) == core::Finish::length, "expired waits: then the server serves the next request");
  }
  {
    const Out ref = run({.pool = 0}, {}), o = run({.pool = 0}, {14});  // a step, with tokens sent that were not kept
    int err = 0, same = 0;
    for (int i = 0; i < N; ++i) {
      const auto id = static_cast<uint64_t>(i + 1);
      if (o.fin.contains(id) && o.fin.at(id) == core::Finish::error) ++err;
      else if (o.fin.contains(id) && o.toks.contains(id) && o.toks.at(id) == ref.toks.at(id)) ++same;
    }
    expect(o.ok && err > 0 && err + same == N && o.errors == 0, "expired waits, no KV pool: " + std::to_string(err) + " request(s) end with an error, the other " + std::to_string(same) + " are the same");
  }
}

// Parked sequences in host memory (StepModel::kv_move_out / kv_move_in): six chats take turns over a pool that holds
// about two of them. With room in host memory every turn continues its own chat as over a pool that holds them all;
// without it the evicted chats are read again; the replies are the same everywhere.
void test_kv_host_pool() {
  constexpr int kChats = 6, kTurns = 4, kWholePool = 1024, kSmallPool = 96;  // pages of FakeModel::kPage tokens
  struct Run {
    std::vector<std::vector<int32_t>> replies;
    core::Stats st;
    int errors = 0, moves_out = 0, moves_in = 0;
    bool ok = true;
  };
  auto run = [&](int pool_pages, int host_pages, bool live, int depth) {
    FakeModel fm(kChats + 2, 2048, 16, kVocab);
    fm.rows_max = kChats + 2;  // the engine runs no more slots than a step has rows: a slot per chat and two spare
    fm.pool_pages = pool_pages, fm.host_pages = host_pages, fm.snap_cap = 64, fm.depth = depth;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.prefix_min_tokens = 16;
    bc.prefix_live = live;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.ignore_eos = true;
    p.max_tokens = 20;
    Run r;
    std::vector<std::vector<int32_t>> chats;
    for (int k = 0; k < kChats; ++k) chats.push_back(prompt_of(k, 200));
    uint64_t id = 0;
    auto ask = [&](const std::vector<int32_t> &prompt) {
      e.submit(++id, prompt, p);
      r.ok &= c.wait(static_cast<size_t>(id), 30);
      std::lock_guard<std::mutex> lk(c.mu);
      r.replies.push_back(c.toks[id]);
      return r.replies.back();
    };
    for (int turn = 0; turn < kTurns; ++turn) {
      for (int k = 0; k < kChats; ++k) {
        std::vector<int32_t> &chat = chats[static_cast<size_t>(k)];
        const std::vector<int32_t> reply = ask(chat);
        chat.insert(chat.end(), reply.begin(), reply.end());
        const std::vector<int32_t> next = prompt_of(100 + kChats * turn + k, 17);
        chat.insert(chat.end(), next.begin(), next.end());
      }
      if (turn > 0) continue;
      // another chat from the head of chat 0, which is in host memory by now: a copy into another slot
      std::vector<int32_t> branch = prompt_of(0, 100);
      const std::vector<int32_t> tail = prompt_of(77, 60);
      branch.insert(branch.end(), tail.begin(), tail.end());
      ask(branch);
    }
    r.st = e.stats();
    e.stop();
    r.errors = fm.errors, r.moves_out = fm.moves_out, r.moves_in = fm.moves_in;
    return r;
  };
  for (const bool live : {false, true})
    for (const int depth : {0, 3}) {
      const std::string name = std::string("kv host pool, ") + (live ? "live resumes" : "snapshots") + ", depth " + std::to_string(depth) + ": ";
      const Run whole = run(kWholePool, 0, live, depth), dropped = run(kSmallPool, 0, live, depth), moved = run(kSmallPool, kWholePool, live, depth),
                tight = run(kSmallPool, kSmallPool, live, depth);
      expect(whole.ok && dropped.ok && moved.ok && tight.ok && whole.errors + dropped.errors + moved.errors + tight.errors == 0,
             name + "every request ends, no model misuse");
      expect(dropped.replies == whole.replies && moved.replies == whole.replies && tight.replies == whole.replies, name + "the replies are the same");
      expect(moved.st.prefix_hits == whole.st.prefix_hits && dropped.st.prefix_hits < whole.st.prefix_hits,
             name + "every turn continues as over a pool that holds them all (" + std::to_string(moved.st.prefix_hits) + " prompt tokens; dropped: " +
                 std::to_string(dropped.st.prefix_hits) + ")");
      expect(moved.moves_out > 0 && moved.moves_in > 0 && moved.st.kv_host_moves_out == static_cast<uint64_t>(moved.moves_out) && moved.st.kv_host_drops == 0,
             name + "moved out and back, none dropped");
      expect(moved.st.prefix_forks > 0 && moved.st.kv_host_moves_in > static_cast<uint64_t>(moved.moves_in), name + "a fork reads its source in host memory");
      expect(tight.st.kv_host_drops > 0 && tight.st.kv_host_used_tokens <= tight.st.kv_host_tokens, name + "a full host pool drops its oldest sequences");
      expect(dropped.st.kv_host_moves_out == 0 && dropped.st.kv_host_tokens == 0, name + "no host pool, no moves");
    }
}

// What `body` writes to stderr (the engine's log).
template <class Body>
std::string stderr_of(Body &&body) {
  std::FILE *file = std::tmpfile();
  if (!file) return {};
  std::fflush(stderr);
  const int saved = ::dup(STDERR_FILENO);
  ::dup2(::fileno(file), STDERR_FILENO);
  body();
  std::fflush(stderr);
  ::dup2(saved, STDERR_FILENO);
  ::close(saved);
  std::rewind(file);
  std::string text;
  for (int ch = 0; (ch = std::fgetc(file)) != EOF;) text.push_back(static_cast<char>(ch));
  std::fclose(file);
  return text;
}

// Disk checkpoints (BatchConfig::prefix_disk_dir) across a restart: a second engine over a fresh model continues what the
// first one wrote, and every reply is the one of a run without a cache.
void test_prefix_disk_tier() {
  namespace fs = std::filesystem;
  constexpr int kPrompt = 100;  // tokens
  const fs::path base = fs::temp_directory_path() / ("xen-test-prefix-disk-tier-" + std::to_string(::getpid()));
  fs::remove_all(base);
  using Prompts = std::vector<std::vector<int32_t>>;
  struct Run {
    Prompts replies;
    core::Stats st;
    bool ok = true;
  };
  // the prompts one after the other on a fresh engine; its checkpoints are on disk when this returns
  auto run = [&](FakeModel &fm, const std::string &dir, const Prompts &prompts, bool live, std::optional<double> cap_gib = std::nullopt) {
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.prefix_min_tokens = 16;
    bc.prefix_disk_gib = cap_gib;
    bc.prefix_cache = !dir.empty();
    bc.prefix_live = live;
    bc.prefix_disk_dir = dir;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.ignore_eos = true;
    p.max_tokens = 12;
    Run r;
    for (size_t i = 0; i < prompts.size(); ++i) {
      e.submit(i + 1, prompts[i], p);
      r.ok &= c.wait(i + 1, 30);
      std::lock_guard<std::mutex> lk(c.mu);
      r.replies.push_back(c.toks[i + 1]);
    }
    r.st = e.stats();
    e.stop();
    return r;
  };
  auto model = [](bool disk) {
    auto fm = std::make_unique<FakeModel>(1, 2048, 16, kVocab);
    fm->snap_cap = 16, fm->disk_snaps = disk;
    return fm;
  };
  auto cold = [&](const Prompts &prompts) { return run(*model(false), "", prompts, false).replies; };
  auto then = [](std::vector<int32_t> a, const std::vector<int32_t> &b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
  };
  auto files = [](const fs::path &dir) { return std::ranges::count_if(fs::directory_iterator(dir), [](const auto &f) { return f.path().extension() == ".bin"; }); };
  const std::vector<int32_t> first = prompt_of(0, kPrompt), more = prompt_of(5, 30);

  {
    const std::string dir = (base / "restart").string();
    const auto before = model(true), after = model(true);
    const Run wrote = run(*before, dir, {first}, false);
    const Prompts next = {then(then(first, wrote.replies[0]), more)};
    const Run read = run(*after, dir, next, false);
    expect(wrote.ok && read.ok && before->errors + after->errors == 0 && read.st.prefix_disk_restores == 1 && read.st.prefix_hits == kPrompt && read.replies == cold(next),
           "prefix disk tier: after a restart the next turn continues from disk (" + std::to_string(read.st.prefix_hits) + " tokens), the same reply");
  }
  {  // a checkpoint over the cap is not written, and the log says so without a debug switch
    const std::string dir = (base / "small-cap").string();
    constexpr double kCapGib = 200.0 / (1ull << 30);  // 200 bytes: under the 800 of the prompt's state
    const auto fm = model(true);
    Run r;
    const std::string log = stderr_of([&] { r = run(*fm, dir, {first}, false, kCapGib); });
    expect(r.ok && files(dir) == 0 && log.find("a prompt of 100 tokens is not kept") != std::string::npos && log.find("XEN_PREFIX_CACHE_DISK_GIB") != std::string::npos,
           "prefix disk tier: a checkpoint over the cap is refused, and the log names the prompt and the setting");
  }
  {  // image ids are numbered anew by every server: the same ids name another image after a restart
    const std::string dir = (base / "images").string();
    std::vector<int32_t> with_image = first;
    for (int i = 20; i < 30; ++i) with_image[static_cast<size_t>(i)] = kVocab + i;
    const auto before = model(true), after = model(true);
    const Run wrote = run(*before, dir, {with_image}, false), read = run(*after, dir, {then(with_image, more)}, false);
    expect(wrote.ok && read.ok && files(dir) == 0 && read.st.prefix_disk_restores == 0, "prefix disk tier: a prompt with an image is not kept on disk");
  }
  for (const bool prefill_only : {false, true}) {  // the finished reply's state, where the model can save it
    const std::string dir = (base / ("live-" + std::to_string(prefill_only))).string(), name = std::string("prefix disk tier, live resumes, ") +
                            (prefill_only ? "saves only behind a prefill: " : "saves after any step: ");
    const auto before = model(true), after = model(true);
    before->prefill_saves_only = after->prefill_saves_only = prefill_only;
    const Run wrote = run(*before, dir, {first}, true);
    const Run read = run(*after, dir, {then(then(first, wrote.replies[0]), more)}, true);
    expect(wrote.ok && read.ok && before->errors + after->errors == 0 && read.st.prefix_disk_restores == 1 && (read.st.prefix_hits > kPrompt) == !prefill_only,
           name + std::to_string(read.st.prefix_hits) + " tokens from disk, no model misuse");
  }
  {  // the only slot holds a shorter prefix in RAM; restoring the longer one from disk fails after the slot was cleared
    const std::string dir = (base / "unreadable").string();
    const auto before = model(true), after = model(true);
    after->disk_import_fails = true;
    std::vector<int32_t> shorter(first.begin(), first.begin() + 60);
    shorter.push_back(first[60] + 1);
    const Prompts next = {shorter, then(first, more)};
    const Run wrote = run(*before, dir, {first}, false), read = run(*after, dir, next, false);
    expect(wrote.ok && read.ok && before->errors + after->errors == 0 && read.st.prefix_disk_restores == 0 && read.replies == cold(next),
           "prefix disk tier: a checkpoint that does not restore leaves the request to the other slots or a full read");
  }
  fs::remove_all(base);
}

// Preempted requests in host memory: a pool too small for the running requests moves the youngest one's KV out, and it
// continues on its slot where it stopped. Every output == the request alone, and with room for all of them no prompt or
// output token is computed twice; a small host pool pauses some and recomputes the others.
void test_kv_preempt_to_host() {
  constexpr int kRequests = 8, kSlots = 4, kSmallPool = 40, kRoomyHost = 256, kTightHost = 20;  // pages of FakeModel::kPage tokens
  constexpr int kPromptTokens[kRequests] = {5, 40, 17, 90, 3, 61, 120, 33};
  struct Setup {
    int slots = kSlots, pool_pages = kSmallPool, host_pages = 0, depth = 0, split_layers = 0;
    bool sampled = false;
  };
  struct Run {
    std::map<uint64_t, std::vector<int32_t>> replies;
    core::Stats st;
    int errors = 0, moves_out = 0, moves_in = 0, aborts = 0;
    bool ok = false;
  };
  auto run = [&](const Setup &u) {
    FakeModel fm(u.slots, 256, 16, kVocab);
    fm.pool_pages = u.pool_pages, fm.host_pages = u.host_pages, fm.snap_cap = 64, fm.depth = u.depth, fm.split_layers = u.split_layers;
    fm.long_parts = u.split_layers > 0;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    if (u.split_layers > 0) bc.prefill_part_ms = 0.001;  // every prompt call beside a decode step runs in parts
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    for (int i = 0; i < kRequests; ++i) {
      core::SamplingParams p;
      p.temperature = u.sampled ? 0.8f : 0.0f;
      p.has_seed = u.sampled;
      p.seed = 7 + static_cast<uint64_t>(i);
      p.ignore_eos = true;
      p.max_tokens = 60 + 11 * i;
      e.submit(static_cast<uint64_t>(i + 1), prompt_of(i, kPromptTokens[i]), p);
    }
    Run r;
    r.ok = c.wait(kRequests, 60);
    e.stop();
    r.replies = c.toks, r.st = e.stats();
    r.errors = fm.errors, r.moves_out = fm.moves_out, r.moves_in = fm.moves_in, r.aborts = fm.split_aborts;
    return r;
  };
  const Setup setups[] = {{}, {.sampled = true}, {.depth = 3}, {.split_layers = 4}, {.depth = 3, .split_layers = 4}};
  int split_aborts = 0;
  for (const Setup &u : setups) {
    const std::string name = "kv preempt to host (depth " + std::to_string(u.depth) + (u.sampled ? ", sampled" : "") + (u.split_layers > 0 ? ", split calls" : "") + "): ";
    auto with = [&](int slots, int pool_pages, int host_pages) {
      Setup v = u;
      v.slots = slots, v.pool_pages = pool_pages, v.host_pages = host_pages;
      return run(v);
    };
    const Run alone = with(1, 0, 0), recomputed = with(kSlots, kSmallPool, 0), paused = with(kSlots, kSmallPool, kRoomyHost), tight = with(kSlots, kSmallPool, kTightHost);
    expect(alone.ok && recomputed.ok && paused.ok && tight.ok && alone.errors + recomputed.errors + paused.errors + tight.errors == 0,
           name + "every request ends, no step on a sequence in host memory");
    expect(recomputed.replies == alone.replies && paused.replies == alone.replies && tight.replies == alone.replies, name + "every output == the request alone");
    expect(paused.st.preemptions_paused > 0 && recomputed.st.preemptions > 0 && recomputed.st.preemptions_paused == 0,
           name + std::to_string(paused.st.preemptions_paused) + " of " + std::to_string(paused.st.preemptions) + " preemptions paused; without a host pool none of " +
               std::to_string(recomputed.st.preemptions));
    if (u.split_layers > 0) split_aborts += recomputed.aborts;
    // (a request preempted before its first prompt row has nothing to move: it is admitted again)
    expect(paused.aborts == 0 && paused.st.prompt_tokens_computed == alone.st.prompt_tokens_computed &&
               recomputed.st.prompt_tokens_computed > alone.st.prompt_tokens_computed,
           name + "nothing is computed twice (" + std::to_string(paused.st.prompt_tokens_computed) + " prompt rows; recomputed: " +
               std::to_string(recomputed.st.prompt_tokens_computed) + "), no prefill call dropped");
    expect(paused.st.kv_host_moves_out == static_cast<uint64_t>(paused.moves_out) && paused.moves_in > 0 && paused.st.prompt_tokens == alone.st.prompt_tokens &&
               paused.st.ttft.count == kRequests && paused.st.running == 0 && paused.st.waiting == 0,
           name + "stats: the moves, one prompt and one TTFT sample per request, nothing left");
  }
  expect(split_aborts > 0, "kv preempt to host: the split cases preempt inside a prefill call (without a host pool " + std::to_string(split_aborts) + " calls dropped)");
}

// Cancels of running and paused requests: each ends once, and a paused one's slot and host pages serve later requests.
void test_kv_preempt_to_host_cancel() {
  constexpr int kRequests = 6;
  FakeModel fm(4, 256, 16, kVocab);
  fm.pool_pages = 40, fm.host_pages = 256, fm.snap_cap = 64, fm.step_us = 200;
  core::BatchConfig bc;
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  core::BatchEngine e(fm, bc);
  Collect c;
  e.start(&c);
  core::SamplingParams p;
  p.temperature = 0;
  p.ignore_eos = true;
  p.max_tokens = 1000;
  for (int i = 0; i < kRequests; ++i) e.submit(static_cast<uint64_t>(50 + i), prompt_of(i, 30), p);
  for (int ms = 0; ms < 5000 && e.stats().preemptions_paused == 0; ++ms) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  const uint64_t paused = e.stats().preemptions_paused;
  for (int i = 0; i < kRequests; ++i) e.cancel(static_cast<uint64_t>(50 + i));
  const bool ended = c.wait(kRequests, 20);
  p.max_tokens = 20;
  for (int i = 0; i < kRequests; ++i) e.submit(static_cast<uint64_t>(80 + i), prompt_of(20 + i, 100), p);
  const bool served = c.wait(2 * kRequests, 20);
  e.stop();
  const core::Stats st = e.stats();
  expect(paused > 0 && ended && served && fm.errors == 0 && st.running == 0 && st.waiting == 0,
         "kv preempt to host: cancels end running and paused requests (" + std::to_string(paused) + " paused), the slots serve the next ones");
}

void test_kv_pool() {
  const int V = kVocab;
  const int N = 8;
  const int lens[N] = {5, 40, 17, 90, 3, 61, 120, 33};
  auto run = [&](int slots, int pool_pages, int depth, bool sampled, std::map<uint64_t, std::vector<int32_t>> &toks, core::Stats &st, int &errors,
                 int &max_held) {
    FakeModel fm(slots, 256, 16, V);
    fm.pool_pages = pool_pages;
    fm.depth = depth;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    for (int i = 0; i < N; ++i) {
      core::SamplingParams p;
      p.temperature = sampled ? 0.8f : 0.0f;
      p.has_seed = sampled;
      p.seed = 7 + static_cast<uint64_t>(i);
      p.ignore_eos = true;
      p.max_tokens = 60 + 11 * i;
      if (i == 2) p.logprobs = 1;
      e.submit(static_cast<uint64_t>(i + 1), prompt_of(i, lens[i]), p);
    }
    const bool ok = c.wait(N, 60);
    e.stop();
    toks = c.toks;
    st = e.stats();
    errors = fm.errors;
    max_held = fm.max_held;
    bool all_len = ok;
    for (int i = 0; i < N; ++i) all_len &= c.fin[static_cast<uint64_t>(i + 1)] == core::Finish::length && c.toks[static_cast<uint64_t>(i + 1)].size() == static_cast<size_t>(60 + 11 * i);
    return all_len;
  };
  for (const int depth : {0, 3}) {
    for (const bool sampled : {false, true}) {
      if (depth && sampled) continue;  // speculative sampling depends on the drafts, which depend on the batch: not "== alone"
      const std::string tag = std::string("kv pool (") + (depth ? "drafter, " : "plain, ") + (sampled ? "sampled" : "greedy") + "): ";
      std::map<uint64_t, std::vector<int32_t>> ref, got;
      core::Stats st0, st;
      int e0 = 0, e1 = 0, h0 = 0, h1 = 0;
      const bool ok0 = run(1, 0, depth, sampled, ref, st0, e0, h0);  // one slot, fixed layout: every request alone
      const bool ok1 = run(4, 40, depth, sampled, got, st, e1, h1);  // 4 slots on 320 tokens of pool (fixed would need 1,024)
      expect(ok0 && ok1, tag + "every request runs to max_tokens");
      expect(got == ref, tag + "every output == the request alone on one slot");
      expect(e0 == 0 && e1 == 0, tag + "no write past a slot's reserved pages, no slot misuse");
      expect(st.preemptions > 0 && st.kv_pool_tokens == 320 && st.kv_used_tokens == 0 && h1 <= 320,
             tag + "preemptions " + std::to_string(st.preemptions) + ", pool 320 tokens, peak held " + std::to_string(h1) + ", nothing held at the end");
      expect(st.prompt_tokens == st0.prompt_tokens && st.ttft.count == static_cast<uint64_t>(N) && st.running == 0 && st.waiting == 0,
             tag + "stats: prompt tokens as without preemption, one TTFT sample per request, nothing left");
    }
  }
  {  // a big pool: no preemption, the same outputs
    std::map<uint64_t, std::vector<int32_t>> ref, got;
    core::Stats st0, st;
    int e0 = 0, e1 = 0, h0 = 0, h1 = 0;
    run(1, 0, 3, false, ref, st0, e0, h0);
    run(4, 4 * 32, 3, false, got, st, e1, h1);
    expect(got == ref && st.preemptions == 0 && e1 == 0, "kv pool: a pool of slots x capacity never preempts, same outputs");
  }
  {  // cancels of running and preempted requests
    FakeModel fm(4, 256, 16, V);
    fm.pool_pages = 40;
    fm.step_us = 200;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    for (int i = 0; i < 6; ++i) {
      core::SamplingParams p;
      p.temperature = 0;
      p.ignore_eos = true;
      p.max_tokens = 1000;
      e.submit(static_cast<uint64_t>(50 + i), prompt_of(i, 30), p);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    for (int i = 0; i < 6; ++i) e.cancel(static_cast<uint64_t>(50 + i));
    const bool ok = c.wait(6, 20);
    e.stop();
    int ended = 0;
    for (int i = 0; i < 6; ++i) {
      const auto f = c.fin[static_cast<uint64_t>(50 + i)];
      ended += f == core::Finish::cancelled || f == core::Finish::length;
    }
    const auto st = e.stats();
    expect(ok && ended == 6 && fm.errors == 0 && st.running == 0 && st.waiting == 0 && st.kv_used_tokens == 0,
           "kv pool: cancels end running and preempted requests (" + std::to_string(st.preemptions) + " preemptions), nothing held after");
  }
}

// the prefix cache. Sessions of turns (a turn's prompt = the previous prompt + its output + new
// tokens; or with the last tokens before the output re-rendered, like a chat template's generation prompt; or an edit that
// keeps two thirds) run through an engine with the cache and through one without: every output must be the same (the
// fake's pick hashes the whole history), no snapshot may be restored over overwritten rows or into the wrong slot, and
// with a drafter the row before a resumed position must come from the prompt's token there.
struct PcRun {
  std::map<uint64_t, std::vector<int32_t>> toks;
  core::Stats st;
  int errors = 0, snap_errors = 0, strict_errors = 0, restores = 0, forks = 0, resumes = 0, saves = 0;
  bool ok = true;
  // per-request prefix-cache reports: each request reported once, 0 <= cached < its prompt; their sum
  bool cached_once = true;
  uint64_t cached_sum = 0;
};

// the snapshot policy switches of a run (BatchConfig::prefix_mark_last ...)
struct PcPolicy {
  bool last = false, reserve = false;
  bool fork = false;  // prefix_fork_unshared, on a fake whose forks share the pages below the snapshot
  int min_rows = 0;     // StepModel::prefill_min_rows
  bool inside = false;  // StepModel::snap_inside
};

PcRun pc_run(bool cache, int slots, int pool_pages, int depth, int snap_cap, bool sampled, int turns = 6, int extra = 0, int sessions = 3, int align = 1, bool live = false,
             const PcPolicy &pol = {}) {
  PcRun res;
  FakeModel fm(slots, 1024, 16, kVocab);
  fm.align = align;
  fm.pool_pages = pool_pages;
  fm.depth = depth;
  fm.snap_cap = snap_cap;
  fm.fork_shares = pol.fork;
  fm.min_rows = pol.min_rows, fm.inside = pol.inside;
  core::BatchConfig bc;
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  bc.prefix_cache = cache;
  bc.prefix_min_tokens = 16;
  bc.prefix_mark_min = 16;
  bc.prefix_live = live;
  bc.prefix_fork_unshared = pol.fork;
  bc.prefix_mark_last = pol.last;
  bc.prefix_slot_reserve = pol.reserve;
  core::BatchEngine e(fm, bc);
  Collect c;
  e.start(&c);
  const auto sys = prompt_of(99, 70);  // every session starts with it (a shared system prompt)
  std::vector<std::vector<int32_t>> prompt(static_cast<size_t>(sessions));
  for (int s = 0; s < sessions; ++s) {
    prompt[static_cast<size_t>(s)] = sys;
    const auto own = prompt_of(s, 20 + 15 * s);
    prompt[static_cast<size_t>(s)].insert(prompt[static_cast<size_t>(s)].end(), own.begin(), own.end());
  }
  uint64_t id = 0;
  size_t want = 0;
  std::map<uint64_t, size_t> plen;
  for (int t = 0; t < turns && res.ok; ++t) {
    std::vector<uint64_t> ids(static_cast<size_t>(sessions));
    for (int s = 0; s < sessions; ++s) {
      core::SamplingParams p;
      p.temperature = sampled ? 0.8f : 0.0f;
      p.has_seed = sampled;
      p.seed = 100 + static_cast<uint64_t>(s * 10 + t);
      p.ignore_eos = true;
      p.max_tokens = 12 + 3 * s + t + extra;
      p.prefix_mark = static_cast<int32_t>(prompt[static_cast<size_t>(s)].size()) - 3;  // a 3-token "generation prompt"
      ids[static_cast<size_t>(s)] = ++id;
      plen[id] = prompt[static_cast<size_t>(s)].size();
      e.submit(id, prompt[static_cast<size_t>(s)], p);
    }
    want += static_cast<size_t>(sessions);
    if (!c.wait(want, 30)) {
      const core::Stats st = e.stats();
      std::fprintf(stderr, "pc_run(cache %d, slots %d, pool %d, depth %d, live %d): turn %d timed out: %u running, %u waiting, kv used %llu\n", cache, slots, pool_pages,
                   depth, live, t, st.running, st.waiting, static_cast<unsigned long long>(st.kv_used_tokens));
      res.ok = false;
      break;
    }
    for (int s = 0; s < sessions; ++s) {
      std::vector<int32_t> out;
      {
        std::lock_guard<std::mutex> lk(c.mu);
        out = c.toks[ids[static_cast<size_t>(s)]];
      }
      auto &P = prompt[static_cast<size_t>(s)];
      std::vector<int32_t> next;
      switch ((s + t) % 3) {
        case 0:  // the whole history
          next = P;
          next.insert(next.end(), out.begin(), out.end());
          break;
        case 1:  // the last 2 prompt tokens and the first output token rendered differently
          next.assign(P.begin(), P.end() - 2);
          next.push_back(7);
          next.insert(next.end(), out.begin() + 1, out.end());
          break;
        default:  // an edit: the last third of the prompt replaced
          next.assign(P.begin(), P.begin() + static_cast<std::ptrdiff_t>(P.size() * 2 / 3));
          break;
      }
      const auto add = prompt_of(1000 + s * 17 + t, 10 + 7 * t);
      next.insert(next.end(), add.begin(), add.end());
      P = std::move(next);
    }
  }
  e.stop();
  res.toks = c.toks;
  res.st = e.stats();
  for (const auto &[rid, len] : plen) {
    const auto it = c.cached.find(rid);
    if (it == c.cached.end() || it->second.size() != 1 || static_cast<size_t>(it->second[0]) >= len) res.cached_once = false;
    else res.cached_sum += static_cast<uint64_t>(it->second[0]);
  }
  res.errors = fm.errors;
  res.snap_errors = fm.snap_errors;
  res.strict_errors = fm.strict_errors;
  res.restores = fm.restores;
  res.forks = fm.forks;
  res.resumes = fm.resumes;
  res.saves = fm.saves;
  return res;
}

void test_prefix_cache() {
  struct Case {
    const char *name;
    int slots, pool_pages, depth, snap_cap;
    bool sampled;
    int turns = 6, extra = 0;  // turns per session (3 sessions), output tokens added to each request's
    bool preempts = false;
    int align = 1;  // the model's snap_align
    bool live = false;  // BatchConfig:prefix_live
    PcPolicy pol = {};
  };
  const Case cases[] = {
      // the snapshot policy switches (snapshots at multiples of 8 with 16-row calls: an engine with snap_align ==
      // prefill_chunk and calls sized to a stall budget is not modelled here, see test_prefix_policy)
      {"3 slots, store of 4, multiples of 8, mark at the last call start + slot reserve", 3, 0, 0, 4, false, 6, 0, false, 8, false, {true, true}},
      {"3 slots, store of 4, multiples of 8, policy, drafter", 3, 0, 3, 4, false, 6, 0, false, 8, false, {true, true}},
      {"4 slots, store of 3, slot reserve", 4, 0, 0, 3, false, 6, 0, false, 1, false, {false, true}},
      {"3 slots, tight pool, forks reserve unshared pages", 3, 64, 0, 64, false, 6, 0, false, 8, false, {false, false, true}},
      {"3 slots, tight pool, forks reserve unshared pages, drafter", 3, 64, 3, 64, false, 6, 0, false, 8, false, {false, false, true}},
      {"3 slots, long outputs on a tight pool, forks reserve unshared pages, all switches", 3, 100, 0, 6, false, 3, 150, true, 8, false, {true, true, true}},
      // one route for every call size: snapshots at multiples of 4 / 8 under 16-row calls of 4 rows or more, cuts inside calls
      {"3 slots, multiples of 4, calls of 4+ rows, cuts inside calls, drafter", 3, 0, 3, 64, false, 6, 0, false, 4, false, {true, true, false, 4, true}},
      {"3 slots, multiples of 8, calls of 4+ rows, cuts inside calls, store of 4, drafter", 3, 0, 3, 4, false, 6, 0, false, 8, false, {true, true, false, 4, true}},
      {"3 slots, multiples of 4, calls of 4+ rows, cuts end calls", 3, 0, 0, 64, false, 6, 0, false, 4, false, {true, true, false, 4, false}},
      {"3 slots, multiples of 4, calls of 8+ rows, cuts inside calls, drafter", 3, 0, 3, 64, false, 6, 0, false, 4, false, {true, true, false, 8, true}},
      {"3 slots, multiples of 4, calls of 8+ rows, cuts end calls", 3, 0, 0, 64, false, 6, 0, false, 4, false, {true, true, false, 8, false}},
      {"3 slots, multiples of 4, calls of 4+ rows, long outputs on a tight pool, drafter", 3, 100, 3, 64, false, 3, 150, true, 4, false, {true, true, false, 4, true}},
      {"2 slots, fixed KV, plain", 2, 0, 0, 64, false},
      {"2 slots, fixed KV, plain, live resumes", 2, 0, 0, 64, false, 6, 0, false, 1, true},
      {"2 slots, fixed KV, drafter", 2, 0, 3, 64, false},
      {"2 slots, fixed KV, drafter, live resumes", 2, 0, 3, 64, false, 6, 0, false, 1, true},
      {"3 slots, tight pool, drafter, live resumes", 3, 64, 3, 64, false, 6, 0, false, 1, true},
      {"3 slots, sampled", 3, 0, 0, 64, true},
      {"3 slots, tight pool (parked sequences evicted)", 3, 64, 0, 64, false},
      {"3 slots, tight pool, drafter", 3, 64, 3, 64, false},
      {"3 slots, long outputs on a tight pool (preemptions)", 3, 100, 0, 64, false, 3, 150, true},
      {"3 slots, long outputs on a tight pool, drafter", 3, 100, 3, 64, false, 3, 150, true},
      {"4 slots, store of 3 snapshots", 4, 0, 0, 3, false},
      {"1 slot", 1, 0, 0, 64, false},
      {"3 slots, snapshots at multiples of 8", 3, 0, 0, 64, false, 6, 0, false, 8},
      {"3 slots, snapshots at multiples of 8, drafter", 3, 0, 3, 64, false, 6, 0, false, 8},
  };
  int restores = 0, forks = 0, resumes = 0;
  for (const Case &k : cases) {
    const std::string tag = std::string("prefix cache (") + k.name + "): ";
    const PcRun ref = pc_run(false, k.slots, k.pool_pages, k.depth, k.snap_cap, k.sampled, k.turns, k.extra, 3, k.align, k.live);
    const PcRun got = pc_run(true, k.slots, k.pool_pages, k.depth, k.snap_cap, k.sampled, k.turns, k.extra, 3, k.align, k.live, k.pol);
    const size_t n = 3 * static_cast<size_t>(k.turns);
    expect(ref.ok && got.ok && ref.toks.size() == n && got.toks.size() == n, tag + "every turn of every session ends");
    if (k.preempts) expect(got.st.preemptions > 0, tag + "the pool preempted running requests (" + std::to_string(got.st.preemptions) + ")");
    expect(got.toks == ref.toks, tag + "every output == the engine without the cache");
    expect(ref.errors == 0 && got.errors == 0, tag + "no model misuse (" + std::to_string(got.snap_errors) + " snapshot, " +
                                                    std::to_string(got.strict_errors) + " drafter-row errors; " + std::to_string(got.errors) + " in all, " +
                                                    std::to_string(ref.errors) + " without the cache)");
    expect(got.st.prefix_hits > 0 && got.st.prefix_hits < got.st.prefix_queries && ref.st.prefix_hits == 0,
           tag + std::to_string(got.st.prefix_hits) + " of " + std::to_string(got.st.prefix_queries) + " prompt tokens from the cache (" +
               std::to_string(got.resumes) + " live, " + std::to_string(got.restores) + " restores, " + std::to_string(got.forks) + " forks, " +
               std::to_string(got.saves) + " snapshots taken)");
    expect(got.st.prompt_tokens == ref.st.prompt_tokens && got.st.running == 0 && got.st.waiting == 0 && got.st.ttft.count == ref.st.ttft.count,
           tag + "stats: the same prompt tokens and TTFT samples, nothing left running (" + std::to_string(got.st.preemptions) + " preemptions, " +
               std::to_string(ref.st.preemptions) + " without the cache)");
    expect(got.st.prefix_host_bytes == uint64_t{got.st.prefix_snapshots} * FakeModel::kSnapHostBytes && !ref.st.prefix_host_bytes,
           tag + "stats: the snapshots' host bytes = snapshots held x the model's bytes per snapshot (" + std::to_string(got.st.prefix_snapshots) +
               " held); none without the cache");
    // place() counts a preempted request's every placement, the reports its first token's: equal without preemptions
    expect(ref.cached_once && got.cached_once && ref.cached_sum == 0 &&
               (got.st.preemptions == 0 ? got.cached_sum == got.st.prefix_hits : got.cached_sum <= got.st.prefix_hits) && got.cached_sum > 0,
           tag + "each request reports its cached prompt tokens once (" + std::to_string(got.cached_sum) + " of the " +
               std::to_string(got.st.prefix_hits) + " hit tokens)");
    restores += got.restores, forks += got.forks, resumes += got.resumes;
  }
  expect(restores > 0 && forks > 0 && resumes > 0, "prefix cache: the matrix ran live resumes (" + std::to_string(resumes) + "), restores (" +
                                                       std::to_string(restores) + ") and forks (" + std::to_string(forks) + ")");
  {  // a prompt-logprobs request never continues a cached prefix (every prompt row's logits are needed)
    FakeModel fm(2, 1024, 16, kVocab);
    fm.snap_cap = 16;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.prefix_min_tokens = 16;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.ignore_eos = true;
    p.max_tokens = 4;
    const auto pr = prompt_of(5, 100);
    e.submit(1, pr, p);
    c.wait(1);
    const uint64_t h1 = e.stats().prefix_hits;
    p.prompt_logprobs = 1;
    e.submit(2, pr, p);
    c.wait(2);
    p.prompt_logprobs = -1;
    e.submit(3, pr, p);
    c.wait(3);
    e.stop();
    const auto st = e.stats();
    expect(h1 == 0 && st.prefix_hits > 0 && st.prefix_hits < 100 && c.toks[1] == c.toks[2] && c.toks[1] == c.toks[3] && fm.errors == 0,
           "prefix cache: a prompt-logprobs request starts cold (" + std::to_string(st.prefix_hits) + " hit tokens from the third request only)");
  }
  for (const int depth : {0, 3}) {  // a follow-up that adds fewer than snap_align rows past the parked slot's live state
    struct Short {
      int resumes = 0, errors = 0;
      uint64_t hits = 0;
      std::vector<int32_t> second;
    };
    auto run = [&](bool cache, bool live, bool steered = false) {
      FakeModel fm(2, 1024, 16, kVocab);
      fm.align = 16;
      fm.depth = depth;
      fm.snap_cap = 16;
      core::BatchConfig bc;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.prefix_cache = cache;
      bc.prefix_min_tokens = 16;
      bc.prefix_mark_min = 16;
      bc.prefix_live = live;
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      core::SamplingParams p;
      p.temperature = 0;
      p.ignore_eos = true;
      p.max_tokens = 12;
      p.steer.on = steered;  // the first reply only: its decode rows are steered
      auto pr = prompt_of(6, 90);
      p.prefix_mark = static_cast<int32_t>(pr.size()) - 3;
      e.submit(1, pr, p);
      c.wait(1);
      pr.insert(pr.end(), c.toks[1].begin(), c.toks[1].end());
      const auto add = prompt_of(77, 5);  // with the reply's last token: 6 rows past the live state, under 16
      pr.insert(pr.end(), add.begin(), add.end());
      p.prefix_mark = static_cast<int32_t>(pr.size()) - 3;
      p.steer.on = false;
      e.submit(2, pr, p);
      c.wait(2);
      e.stop();
      return Short{fm.resumes, fm.errors, e.stats().prefix_hits, c.toks[2]};
    };
    const std::string tag = std::string("prefix cache (a short follow-up") + (depth > 0 ? ", drafter" : "") + "): ";
    const Short cold = run(false, false), live = run(true, true), exact = run(true, false);
    // prefix_live gives up a cold prefill's numerics for the live state already: it continues the short tail
    expect(live.resumes == 1 && live.second == cold.second && live.errors == 0,
           tag + "live resumes continue the live state (" + std::to_string(live.resumes) + " resumes, " + std::to_string(live.hits) + " hit tokens)");
    // without it the live state (decode rows) is no continuation: the snapshot at the first prompt's mark is
    expect(exact.resumes == 0 && exact.hits > 0 && exact.second == cold.second && exact.errors == 0,
           tag + "without live resumes the mark's snapshot continues it (" + std::to_string(exact.hits) + " hit tokens)");
    // decode rows written under activation steering are not what a prompt read gives (a prompt is read unsteered):
    // their live state continues nothing, even with live resumes; the mark's snapshot (prefill rows) still does
    const Short steered = run(true, true, true);
    expect(steered.resumes == 0 && steered.hits > 0 && steered.second == cold.second && steered.errors == 0,
           tag + "a steered reply's live state is not continued (" + std::to_string(steered.resumes) + " resumes, " + std::to_string(steered.hits) +
               " hit tokens)");
  }
  {  // a request cancelled inside a prefill call in parts: its slot's live state is never resumed; the same prompt again
     // continues from the snapshots of its earlier calls (or cold) and gives the uncancelled output
    auto make = [&](FakeModel &fm, core::BatchConfig &bc) {
      fm.split_layers = 4;
      fm.snap_cap = 16;
      fm.pf_us_fixed = 3000;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.prefill_part_ms = 1e-6;  // every single-call prompt beside decoding runs in parts
      bc.prefix_min_tokens = 16;
    };
    core::SamplingParams p;
    p.temperature = 0;
    p.ignore_eos = true;
    p.max_tokens = 6;
    const auto pr = prompt_of(8, 120);
    std::vector<int32_t> ref;
    {
      FakeModel fm(2, 1024, 256, kVocab);
      core::BatchConfig bc;
      make(fm, bc);
      bc.prefix_cache = false;
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      e.submit(1, pr, p);
      c.wait(1);
      e.stop();
      ref = c.toks[1];
    }
    FakeModel fm(2, 1024, 256, kVocab);
    core::BatchConfig bc;
    make(fm, bc);
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams lp = p;
    lp.max_tokens = 100000;
    fm.step_us = 300;
    e.submit(9, prompt_of(9, 30), lp);  // decodes beside: the next prompt runs in parts
    for (int k = 0; k < 2000 && fm.steps < 1; ++k) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    fm.part_hold.arm();  // the cancel is queued while a part of request 1's call runs: it lands mid-call
    e.submit(1, pr, p);
    const bool held = fm.part_hold.wait_held(std::chrono::seconds(10));
    e.cancel(1);
    fm.part_hold.release();
    c.wait(1);
    e.submit(2, pr, p);
    for (int k = 0; k < 2000; ++k) {
      {
        std::lock_guard<std::mutex> lk(c.mu);
        if (c.fin.count(2)) break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    e.cancel(9);
    c.wait(3);
    e.stop();
    expect(held && fm.split_aborts == 1 && c.fin[1] == core::Finish::cancelled && c.toks[2] == ref && fm.errors == 0 && fm.resumes == 0,
           "prefix cache: a request cancelled inside a split call (" + std::to_string(fm.split_aborts) +
               " aborts) leaves no live state to resume; the same prompt again gives the uncancelled output");
  }
  // In-flight prefix sharing (BatchConfig:prefix_share): requests that arrive together on one long common prefix. The
  // first is prefilled; the others wait for its prefill to pass the common part and fork from the snapshot of the call
  // that ends there, instead of each prefilling it again. Every output == the engine without the cache.
  {
    struct Share {
      const char *name;
      int slots, depth, pool_pages, align;
      bool beside;  // a request decodes all along: the prompts' calls run in parts
    };
    const Share cases[] = {
        {"4 slots", 4, 0, 0, 8, false},
        {"4 slots, drafter", 4, 3, 0, 8, false},
        {"5 slots, a request decoding beside (calls in parts)", 5, 0, 0, 8, true},
        {"5 slots, drafter, a request decoding beside", 5, 3, 0, 8, true},
        {"4 slots, shared pool", 4, 0, 400, 8, false},
        {"4 slots, snapshots anywhere", 4, 0, 0, 1, false},
    };
    const auto doc = prompt_of(5, 600);
    const int N = 4;
    std::vector<std::vector<int32_t>> prompts;
    for (int i = 0; i < N; ++i) {
      auto pr = doc;
      const auto q = prompt_of(50 + i, 12 + 3 * i);
      pr.insert(pr.end(), q.begin(), q.end());
      prompts.push_back(std::move(pr));
    }
    struct Out {
      std::map<uint64_t, std::vector<int32_t>> toks;
      core::Stats st;
      int errors = 0, forks = 0, rows = 0;
      bool ok = false;
    };
    for (const Share &k : cases) {
      auto run = [&](bool cache, bool share) {
        Out o;
        FakeModel fm(k.slots, 4096, 64, kVocab);
        fm.align = k.align;
        fm.depth = k.depth;
        fm.pool_pages = k.pool_pages;
        fm.snap_cap = 64;
        fm.pf_us_fixed = 5000;  // the first request is still prefilling when the others arrive
        if (k.beside) fm.split_layers = 4, fm.step_us = 300, fm.rows_max = 8;  // 5 sequences in a step
        core::BatchConfig bc;
        bc.eos_ids = {0};
        bc.log_interval_s = 0;
        bc.prefix_cache = cache;
        bc.prefix_share = share;
        bc.prefix_min_tokens = 16;
        bc.prefix_mark_min = 16;
        if (k.beside) bc.prefill_part_ms = 1e-6;
        core::BatchEngine e(fm, bc);
        Collect c;
        e.start(&c);
        core::SamplingParams p;
        p.temperature = 0;
        p.ignore_eos = true;
        p.max_tokens = 6;
        size_t want = static_cast<size_t>(N);
        if (k.beside) {
          core::SamplingParams lp = p;
          lp.max_tokens = 1 << 20;
          e.submit(99, prompt_of(9, 30), lp);
          for (int w = 0; w < 2000; ++w) {
            {
              std::lock_guard<std::mutex> lk(c.mu);
              if (!c.toks[99].empty()) break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
          }
        }
        const int rows0 = [&] { int r = 0; for (const auto &l : fm.pf_log) r += l.n; return r; }();
        for (int i = 0; i < N; ++i) {
          p.prefix_mark = static_cast<int32_t>(prompts[static_cast<size_t>(i)].size()) - 3;
          e.submit(static_cast<uint64_t>(i + 1), prompts[static_cast<size_t>(i)], p);
        }
        o.ok = c.wait(want, 30);
        if (k.beside) {
          e.cancel(99);
          o.ok = c.wait(want + 1, 30) && o.ok;
        }
        e.stop();
        o.toks = c.toks;
        o.toks.erase(99);
        o.st = e.stats();
        o.errors = fm.errors;
        o.forks = fm.forks;
        for (const auto &l : fm.pf_log) o.rows += l.n;
        o.rows -= rows0;
        return o;
      };
      const Out ref = run(false, false), off = run(true, false), on = run(true, true);
      const std::string tag = std::string("prefix sharing (") + k.name + "): ";
      int total = 0;
      for (const auto &pr : prompts) total += static_cast<int>(pr.size());
      // the common part every follower can continue: the document, cut at the alignment (a drafter needs the next token too)
      const int cut = (600 - (k.depth > 0 ? 1 : 0)) / k.align * k.align;
      expect(ref.ok && off.ok && on.ok && on.toks == ref.toks && off.toks == ref.toks && on.toks.size() == static_cast<size_t>(N), tag + "every output == the engine without the cache");
      expect(ref.errors == 0 && off.errors == 0 && on.errors == 0, tag + "no model misuse");
      expect(on.st.prefix_holds == static_cast<uint64_t>(N - 1) && on.forks == N - 1 && on.st.prefix_hits == static_cast<uint64_t>((N - 1) * cut) && on.rows == total - (N - 1) * cut,
             tag + std::to_string(on.st.prefix_holds) + " requests waited and forked at " + std::to_string(cut) + ": " + std::to_string(on.rows) + " rows prefilled of " +
                 std::to_string(total) + " (" + std::to_string(off.rows) + " with sharing off, " + std::to_string(ref.rows) + " without the cache)");
      expect(off.st.prefix_holds == 0 && off.rows > on.rows && ref.rows == total, tag + "with sharing off nothing waits and more rows are prefilled");
      expect(on.st.running == 0 && on.st.waiting == 0 && on.st.prompt_tokens == ref.st.prompt_tokens && on.st.ttft.count == ref.st.ttft.count,
             tag + "stats: the same prompt tokens and TTFT samples, nothing left waiting");
    }
  }
  {  // the leader is cancelled inside its prefill: the request waiting for it is released and gives its own output;
     // and a waiting request keeps a free slot (an unrelated request behind it takes the other one, not its)
    const auto doc = prompt_of(5, 600);
    auto with = [&](int i) {
      auto pr = doc;
      const auto q = prompt_of(50 + i, 12 + 3 * i);
      pr.insert(pr.end(), q.begin(), q.end());
      return pr;
    };
    core::SamplingParams p;
    p.temperature = 0;
    p.ignore_eos = true;
    p.max_tokens = 6;
    auto make = [&](FakeModel &fm, core::BatchConfig &bc, bool cache) {
      fm.align = 8;
      fm.snap_cap = 64;
      fm.pf_us_fixed = 5000;
      bc.eos_ids = {0};
      bc.log_interval_s = 0;
      bc.prefix_cache = cache;
      bc.prefix_min_tokens = 16;
    };
    std::map<uint64_t, std::vector<int32_t>> ref;
    {
      FakeModel fm(3, 4096, 64, kVocab);
      core::BatchConfig bc;
      make(fm, bc, false);
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      e.submit(2, with(1), p);
      e.submit(3, prompt_of(77, 200), p);
      e.submit(4, with(2), p);
      c.wait(3);
      e.stop();
      ref = c.toks;
    }
    {
      FakeModel fm(3, 4096, 64, kVocab);
      core::BatchConfig bc;
      make(fm, bc, true);
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      e.submit(1, with(0), p);
      e.submit(2, with(1), p);
      for (int k = 0; k < 2000 && e.stats().prefix_holds < 1; ++k) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      const uint64_t holds = e.stats().prefix_holds;
      e.cancel(1);
      const bool ok = c.wait(2);
      e.stop();
      expect(ok && holds == 1 && c.fin[1] == core::Finish::cancelled && c.toks[2] == ref[2] && fm.errors == 0,
             "prefix sharing: the request a waiting one waits for is cancelled inside its prefill: the waiting request runs and gives its own output");
    }
    {
      FakeModel fm(2, 4096, 64, kVocab);
      core::BatchConfig bc;
      make(fm, bc, true);
      core::BatchEngine e(fm, bc);
      Collect c;
      e.start(&c);
      e.submit(2, with(1), p);
      e.submit(4, with(2), p);  // waits for request 2's prefill
      e.submit(3, prompt_of(77, 200), p);  // unrelated: the one free slot is request 4's, so it waits for a slot
      const bool ok = c.wait(3);
      e.stop();
      const auto st = e.stats();
      expect(ok && st.prefix_holds == 1 && fm.forks == 1 && c.toks[2] == ref[2] && c.toks[3] == ref[3] && c.toks[4] == ref[4] && fm.errors == 0 &&
                 st.prefix_hits == 600,
             "prefix sharing: a waiting request keeps a free slot (2 slots, an unrelated request behind it): it forks at 600, every output as without the cache");
    }
  }
  {  // the warm-up leaves nothing parked: no snapshot held, no page held (the pool may be re-sized after it)
    FakeModel fm(3, 1024, 16, kVocab);
    fm.snap_cap = 16;
    fm.pool_pages = 128;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.prefix_min_tokens = 16;
    core::BatchEngine e(fm, bc);
    std::vector<std::vector<core::WarmRequest>> waves(2);
    core::WarmRequest w;
    w.prompt = prompt_of(3, 64);
    w.params.temperature = 0;
    w.params.max_tokens = 8;
    w.params.ignore_eos = true;
    waves[0].push_back(w);
    waves[1].push_back(w);  // the same again: continues the first one's state
    e.warm_up(waves);
    int held = 0;
    for (const auto &f : fm.fsnaps) held += f.used;
    const auto st = e.stats();
    expect(fm.errors == 0 && fm.resumes + fm.restores > 0 && held == 0 && fm.kv_free_tokens() == 128 * FakeModel::kPage && st.prefix_snapshots == 0 &&
               st.prefix_hits == 0,
           "prefix cache: the warm-up's second wave continues the first; after it no snapshot or page is held and the stats are cleared");
  }
}

// The snapshot policy switches on an interleaved multi-slot chat trace with snap_align == prefill_chunk (16 here; the
// served 27B with library GEMMs: 2,048) and a store smaller than the slots' turns need. Sessions share no prefix and run
// one request at a time in a fixed order, so every turn's continuation point is deterministic: it is compared with the
// furthest one its own never-evicted history offers - aligned: the largest multiple of the chunk at or below the
// previous prompt's end that the prompt may continue from (pc_find's rule).
struct PolRun {
  std::vector<int64_t> hit, ideal_al;  // per continuing turn
  std::map<uint64_t, std::vector<int32_t>> toks;
  int errors = 0, restores = 0;
  bool ok = true;
};

PolRun pol_run(bool cache, const PcPolicy &pol, int snap_cap, int depth) {
  constexpr int kSessions = 3, kTurns = 7, kChunk = 16;
  PolRun res;
  FakeModel fm(kSessions, 1024, kChunk, kVocab);
  fm.align = kChunk;
  fm.depth = depth;
  fm.snap_cap = snap_cap;
  core::BatchConfig bc;
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  bc.prefix_cache = cache;
  bc.prefix_min_tokens = 16;
  bc.prefix_mark_min = 16;
  bc.prefix_share = false;  // one request at a time anyway
  bc.prefix_mark_last = pol.last;
  bc.prefix_slot_reserve = pol.reserve;
  core::BatchEngine e(fm, bc);
  Collect c;
  e.start(&c);
  const std::vector<int32_t> gen{5, 6};  // the "generation prompt" every prompt ends with (its start = the mark)
  std::vector<std::vector<int32_t>> prompt(kSessions);
  for (int s = 0; s < kSessions; ++s) {
    prompt[static_cast<size_t>(s)] = prompt_of(300 + 7 * s, 37 + 13 * s);
    prompt[static_cast<size_t>(s)].insert(prompt[static_cast<size_t>(s)].end(), gen.begin(), gen.end());
  }
  std::vector<std::vector<int32_t>> prev(kSessions), prev_out(kSessions);
  uint64_t id = 0;
  for (int t = 0; t < kTurns && res.ok; ++t)
    for (int s = 0; s < kSessions && res.ok; ++s) {
      auto &P = prompt[static_cast<size_t>(s)];
      const int64_t TN = static_cast<int64_t>(P.size());
      if (t > 0) {  // the continuation points this turn could have, from the session's own history
        const auto &Pp = prev[static_cast<size_t>(s)];
        std::vector<int32_t> h = Pp;
        h.insert(h.end(), prev_out[static_cast<size_t>(s)].begin(), prev_out[static_cast<size_t>(s)].end());
        int64_t L = 0;
        while (L < TN && L < static_cast<int64_t>(h.size()) && P[static_cast<size_t>(L)] == h[static_cast<size_t>(L)]) ++L;
        const int64_t lim = std::min({depth > 0 ? L - 1 : L, TN - 1, static_cast<int64_t>(Pp.size())});
        int64_t al = lim / kChunk * kChunk;
        while (al >= 16 && !(TN - al >= kChunk || al == (TN - 1) / kChunk * kChunk)) al -= kChunk;
        res.ideal_al.push_back(std::max<int64_t>(al, 0));
      }
      core::SamplingParams p;
      p.temperature = 0;
      p.ignore_eos = true;
      p.max_tokens = 4 + (s + t) % 3;
      p.prefix_mark = static_cast<int32_t>(TN - static_cast<int64_t>(gen.size()));
      const uint64_t hits0 = e.stats().prefix_hits;
      e.submit(++id, P, p);
      if (!c.wait(id, 30)) {
        res.ok = false;
        break;
      }
      if (t > 0) res.hit.push_back(static_cast<int64_t>(e.stats().prefix_hits - hits0));
      std::vector<int32_t> out;
      {
        std::lock_guard<std::mutex> lk(c.mu);
        out = c.toks[id];
      }
      // the next turn as a chat template renders it: the prompt (with its generation prompt), the reply rendered back
      // (other tokens than the generated ones: its reasoning dropped), new text, the generation prompt again
      prev[static_cast<size_t>(s)] = P;
      prev_out[static_cast<size_t>(s)] = out;
      const auto reply = prompt_of(500 + 13 * s + t, 5);
      const auto add = prompt_of(900 + 17 * s + 3 * t, 20 + 9 * ((s + t) % 3));
      P.insert(P.end(), reply.begin(), reply.end());
      P.insert(P.end(), add.begin(), add.end());
      P.insert(P.end(), gen.begin(), gen.end());
    }
  e.stop();
  res.toks = c.toks;
  res.errors = fm.errors;
  res.restores = fm.restores;
  return res;
}

void test_prefix_policy() {
  auto list = [](const std::vector<int64_t> &v) {
    std::string s;
    for (int64_t x : v) s += (s.empty() ? "" : " ") + std::to_string(x);
    return s;
  };
  auto sum = [](const std::vector<int64_t> &v) { return std::accumulate(v.begin(), v.end(), int64_t{0}); };
  for (const int depth : {0, 3}) {
    const std::string tag = std::string("prefix policy") + (depth ? " (drafter)" : "") + ": ";
    const PolRun ref = pol_run(false, {}, 4, depth);
    const PolRun off = pol_run(true, {}, 4, depth);
    const PolRun last = pol_run(true, {true, false}, 4, depth);
    const PolRun on = pol_run(true, {true, true}, 4, depth);
    for (const PolRun *r : {&ref, &off, &last, &on})
      expect(r->ok && r->errors == 0 && r->toks == ref.toks && r->toks.size() == 21, tag + "every reply == the engine without the cache, no model misuse");
    std::printf("%sideal aligned %s (sum %lld)\n  off %s (sum %lld)\n  mark at the last call start %s (sum %lld)\n  + slot reserve %s (sum %lld)\n",
                tag.c_str(), list(on.ideal_al).c_str(), static_cast<long long>(sum(on.ideal_al)), list(off.hit).c_str(), static_cast<long long>(sum(off.hit)),
                list(last.hit).c_str(), static_cast<long long>(sum(last.hit)), list(on.hit).c_str(), static_cast<long long>(sum(on.hit)));
    expect(sum(off.hit) < sum(off.ideal_al), tag + "today's policy re-prefills tokens a never-evicted history holds (" + std::to_string(sum(off.hit)) + " of " +
                                                  std::to_string(sum(off.ideal_al)) + " continued)");
    expect(on.hit == on.ideal_al, tag + "mark at the last call start + slot reserve: every turn continues from its furthest aligned snapshot");
  }
}

// The snapshot store at served sizes: eight parked agent sessions of 100K-400K tokens taking turns (a few hundred new
// tokens each), sub-agents that share a 30K prefix, 4,096-row calls and a store of 48. Finer alignment must continue
// further, take about one snapshot per turn and lose no prefix a coarser store kept.
struct StoreRun {
  uint64_t computed = 0, cold = 0, forks = 0, held = 0;
  int64_t worst = 0;  // the most rows one agent turn computed
  int saves = 0, errors = 0;
  bool ok = true;
  std::map<uint64_t, std::vector<int32_t>> toks;
};

StoreRun store_run(int align, int min_rows) {
  constexpr int kChunk = 4096, kAgents = 7, kTurns = 24;
  StoreRun res;
  FakeModel fm(8, 1 << 19, kChunk, kVocab);
  fm.rows_max = 8;  // (the engine takes no more slots than a step has rows)
  fm.align = align, fm.min_rows = min_rows, fm.inside = true;
  fm.depth = 3, fm.snap_cap = 48, fm.live_ok = false;
  core::BatchConfig bc;
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  bc.prefix_mark_last = bc.prefix_slot_reserve = true;
  core::BatchEngine e(fm, bc);
  Collect c;
  e.start(&c);
  const std::vector<int32_t> gen{5, 6, 7};
  std::vector<std::vector<int32_t>> agent;
  for (int s = 0; s < kAgents; ++s) agent.push_back(prompt_of(40 + s, 100000 + 50000 * s + 311 * s));
  const auto sub = prompt_of(77, 30000);
  uint64_t id = 0;
  auto ask = [&](std::vector<int32_t> p) {
    const auto mark = static_cast<int32_t>(p.size());
    p.insert(p.end(), gen.begin(), gen.end());
    core::SamplingParams sp;
    sp.temperature = 0, sp.ignore_eos = true, sp.max_tokens = 4, sp.prefix_mark = mark;
    const auto st = e.stats();
    e.submit(++id, p, sp);
    res.ok = res.ok && c.wait(id, 60);
    const auto s2 = e.stats();
    const auto rows = static_cast<int64_t>((s2.prefix_queries - st.prefix_queries) - (s2.prefix_hits - st.prefix_hits));
    res.computed += static_cast<uint64_t>(rows);
    res.cold += s2.prefix_hits == st.prefix_hits;
    return rows;
  };
  for (int t = 0; t < kTurns && res.ok; ++t) {
    for (int s = 0; s < kAgents && res.ok; ++s) {
      auto &p = agent[static_cast<size_t>(s)];
      const int64_t rows = ask(p);
      if (t > 0) res.worst = std::max(res.worst, rows);
      const auto add = prompt_of(3000 + 31 * s + t, 300 + (s * 577 + t * 331) % 1400);  // the reply rendered back + new input
      p.insert(p.end(), add.begin(), add.end());
    }
    auto q = sub;
    const auto own = prompt_of(9000 + t, 500 + 137 * (t % 9));
    q.insert(q.end(), own.begin(), own.end());
    ask(q);
  }
  e.stop();
  const auto st = e.stats();
  res.forks = st.prefix_forks, res.held = st.prefix_snapshots;
  res.saves = fm.saves, res.errors = fm.errors, res.toks = c.toks;
  return res;
}

void test_resume_align_store() {
  const StoreRun coarse = store_run(4096, 0);
  expect(coarse.ok && coarse.errors == 0, "snapshot store, snapshots at multiples of 4,096: no model misuse");
  std::printf("snapshot store (7 agents of 100K-400K, sub-agents on a 30K prefix, 24 rounds, store of 48):\n");
  auto row = [](int al, const StoreRun &r) {
    std::printf("  align %4d: %8llu rows computed, %2llu cold, an agent's worst turn %6lld rows, %4d snapshots taken (%.2f per request), %2llu held\n", al,
                static_cast<unsigned long long>(r.computed), static_cast<unsigned long long>(r.cold), static_cast<long long>(r.worst), r.saves, r.saves / 192.0,
                static_cast<unsigned long long>(r.held));
  };
  row(4096, coarse);
  for (const int al : {2048, 1024, 512, 256, 64}) {
    const StoreRun f = store_run(al, 128);
    row(al, f);
    expect(f.ok && f.errors == 0 && f.toks == coarse.toks, "snapshot store, multiples of " + std::to_string(al) + ": the same replies, no model misuse");
    expect(f.computed < coarse.computed && f.cold <= coarse.cold && f.worst <= coarse.worst && f.held <= 48,
           "snapshot store, multiples of " + std::to_string(al) + ": fewer rows, no more cold prefills, no worse turn than at 4,096");
  }
}

// The prefill cost fit (BatchEngine:record_prefill): one call far over its prediction (a first use) stays out of the fit,
// so the prompts after it are not cut into many more parts than their cost asks for.
void test_prefill_fit() {
  FakeModel fm(3, 8192, 256, kVocab);
  fm.split_layers = 32;
  fm.step_us = 1000;
  fm.pf_us_fixed = 20000;  // a call costs 20 ms + 0.1 ms per row: a 100-row prompt in 3-4 parts of 10 ms
  fm.pf_us_row = 100;
  core::BatchConfig bc;
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  bc.prefix_cache = false;
  bc.prefill_part_ms = 10;
  core::BatchEngine e(fm, bc);
  Collect c;
  e.start(&c);
  core::SamplingParams dp;
  dp.temperature = 0;
  dp.ignore_eos = true;
  dp.max_tokens = 1 << 20;
  e.submit(1, prompt_of(8, 5), dp);  // decodes all along
  for (int w = 0; w < 5000; ++w) {
    {
      std::lock_guard<std::mutex> lk(c.mu);
      if (!c.toks[1].empty()) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  core::SamplingParams p;
  p.temperature = 0;
  p.ignore_eos = true;
  p.max_tokens = 2;
  std::vector<int> parts;
  size_t done = 0;
  for (int i = 0; i < 9; ++i) {
    if (i == 4) fm.pf_us_once = 600000;  // this call: 0.6 s more (20x its cost)
    const int p0 = fm.split_parts;
    e.submit(static_cast<uint64_t>(10 + i), prompt_of(20 + i, 96 + i), p);
    c.wait(++done, 30);
    parts.push_back(fm.split_parts - p0);
  }
  e.cancel(1);
  c.wait(done + 1, 30);
  e.stop();
  std::string list;
  for (int v : parts) list += (list.empty() ? "" : " ") + std::to_string(v);
  const int before = *std::max_element(parts.begin() + 1, parts.begin() + 4);
  const int after = *std::max_element(parts.begin() + 5, parts.end());
  expect(fm.errors == 0 && before >= 2 && before <= 8 && after <= before + 2,
         "prefill fit: a call 20x over its prediction does not change the parts of the prompts after it (parts per ~100-row prompt: " + list + ")");
}

// Long prompts beside a decoding stream, read by a model whose calls cost far more than their rows. The stall budget
// cannot buy more than its fewest rows per call (the fixed cost alone is over it), and seeing only such calls its cost
// fit never learns that longer ones are cheaper per row. With StepModel::prefill_long_parts the calls stay whole chunks,
// run in parts of whole layers with a decode step between them, and the tokens are the same.
void test_long_prompt_parts() {
  constexpr int kChunk = 256, kPrompt = 1000, kFloorRows = 64;
  constexpr double kStallMs = 10;
  struct Reading {
    std::vector<int> calls{};  // the long prompts' rows per call
    std::vector<int32_t> first{}, second{};
    int begins = 0, parts = 0, steps_between = 0, errors = 0;
  };
  auto read = [&](bool long_parts) {
    FakeModel fm(3, 8192, kChunk, kVocab);
    fm.split_layers = 8;
    fm.step_us = 1000;
    fm.pf_us_fixed = 30000;  // three times the stall budget before the first row
    fm.pf_us_row = 20;
    fm.long_parts = long_parts;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.prefix_cache = false;
    bc.prefill_stall_ms = kStallMs;
    bc.prefill_part_ms = 10;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams dp;
    dp.temperature = 0;
    dp.ignore_eos = true;
    dp.max_tokens = 1 << 20;
    e.submit(1, prompt_of(8, 5), dp);  // decodes all along, on slot 0
    for (int w = 0; w < 5000; ++w) {
      {
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.toks[1].empty()) break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    core::SamplingParams p;
    p.temperature = 0;
    p.ignore_eos = true;
    p.max_tokens = 4;
    e.submit(2, prompt_of(21, kPrompt), p);
    e.submit(3, prompt_of(22, kPrompt), p);
    c.wait(2, 30);
    e.cancel(1);
    c.wait(3, 30);
    e.stop();
    Reading r{.first = c.toks[2], .second = c.toks[3], .begins = fm.split_begins, .parts = fm.split_parts, .steps_between = fm.steps_between_parts, .errors = fm.errors};
    for (const auto &call : fm.pf_log)
      if (call.slot != 0) r.calls.push_back(call.n);
    return r;
  };
  const Reading budget = read(false), whole = read(true);
  const auto most = [](const Reading &r) { return r.calls.empty() ? 0 : *std::max_element(r.calls.begin(), r.calls.end()); };
  const auto rows = [](const Reading &r) { return std::accumulate(r.calls.begin(), r.calls.end(), 0); };
  std::printf("  long prompts beside a stream: stall budget %zu calls of up to %d rows; in parts %zu calls of up to %d rows, %d parts, %d steps between\n", budget.calls.size(),
              most(budget), whole.calls.size(), most(whole), whole.parts, whole.steps_between);
  expect(budget.errors == 0 && whole.errors == 0 && rows(budget) == 2 * kPrompt && rows(whole) == 2 * kPrompt, "long prompts: every row is read once, no slot misuse");
  expect(most(budget) == kFloorRows && budget.begins == 0, "long prompts: a fixed cost over the stall budget keeps every call at its fewest rows");
  expect(most(whole) == kChunk && whole.calls.size() == 2 * ((kPrompt + kChunk - 1) / kChunk), "long prompts: with long parts every call is a whole chunk or the prompt's rest");
  expect(whole.parts >= 2 * whole.begins && whole.steps_between >= whole.parts - whole.begins, "long prompts: a decode step between the parts of every call");
  expect(budget.first.size() == 4 && whole.first == budget.first && whole.second == budget.second, "long prompts: the same tokens either way");
}

// A short prompt's call beside decoding streams: parts of prefill_part_ms while the steps are shorter, parts of about
// one decode step once the steps are longer (each part costs the new request a step; the decoders lose the call's
// time either way).
void test_part_follows_step() {
  constexpr int kCallUs = 20000 + 100 * 100;  // a ~100-row call: 20 ms + 0.1 ms per row
  auto most_parts = [&](int step_us) {
    FakeModel fm(3, 8192, 256, kVocab);
    fm.split_layers = 32;
    fm.step_us = step_us;
    fm.pf_us_fixed = 20000;
    fm.pf_us_row = 100;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.prefix_cache = false;
    bc.prefill_part_ms = 10;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams dp;
    dp.temperature = 0;
    dp.ignore_eos = true;
    dp.max_tokens = 1 << 20;
    e.submit(1, prompt_of(8, 5), dp);  // decodes all along
    for (int w = 0; w < 5000; ++w) {
      {
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.toks[1].empty()) break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    core::SamplingParams p;
    p.temperature = 0;
    p.ignore_eos = true;
    p.max_tokens = 2;
    int most = 0;
    size_t done = 0;
    for (int i = 0; i < 4; ++i) {
      const int p0 = fm.split_parts;
      e.submit(static_cast<uint64_t>(10 + i), prompt_of(20 + i, 96 + i), p);
      c.wait(++done, 30);
      if (i > 0) most = std::max(most, fm.split_parts - p0);  // the first call teaches the cost fit
    }
    e.cancel(1);
    c.wait(done + 1, 30);
    e.stop();
    expect(fm.errors == 0, "part length: no slot misuse at " + std::to_string(step_us) + " us steps");
    return most;
  };
  const int short_steps = most_parts(1000), long_steps = most_parts(kCallUs * 3 / 4);
  std::printf("  part length: most parts per ~30 ms call beside 1 ms steps %d, beside ~22 ms steps %d\n", short_steps, long_steps);
  expect(short_steps >= 3, "part length: beside short steps a call runs in parts of prefill_part_ms (" + std::to_string(short_steps) + " parts)");
  expect(long_steps >= 1 && long_steps <= 2,
         "part length: beside steps longer than prefill_part_ms a part takes about one step (" + std::to_string(long_steps) + " parts)");
}

// ---------------------------------------------------------------- the console's endpoints (/xenithium/v1/*),
// the cached tokens, the metrics additions and the model's identity, API keys, the generation trace

// One request on its own connection (Connection: close) to `addr` (host order): its status, head and body.
struct RawReply {
  int status = 0;
  std::string head, body;
};

int raw_connect_to(uint32_t addr, int port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<uint16_t>(port));
  a.sin_addr.s_addr = htonl(addr);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof a) != 0) {
    ::close(fd);
    return -1;
  }
  timeval tv{20, 0};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  return fd;
}

RawReply raw_call(int port, const std::string &method, const std::string &target, const std::string &headers = {}, const std::string &body = {},
                  uint32_t addr = INADDR_LOOPBACK) {
  RawReply r;
  const int fd = raw_connect_to(addr, port);
  if (fd < 0) return r;
  // A test that names its own Host sends that one instead of this machine's address.
  const bool own_host = headers.starts_with("Host:") || headers.find("\r\nHost:") != std::string::npos;
  raw_send(fd, method + " " + target + " HTTP/1.1\r\n" + (own_host ? "" : "Host: 127.0.0.1\r\n") + "Connection: close\r\n" + headers +
                   "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
  const std::string all = raw_read_all(fd);
  ::close(fd);
  const size_t sep = all.find("\r\n\r\n");
  r.head = all.substr(0, sep);
  r.body = sep == std::string::npos ? std::string() : all.substr(sep + 4);
  if (all.rfind("HTTP/1.1 ", 0) == 0) r.status = std::atoi(all.c_str() + 9);
  return r;
}

json::Value json_of(const RawReply &r) {
  json::Value v;
  json::parse(r.body, v);
  return v;
}

// The member at `path` (object keys; a decimal key indexes an array), nullptr when absent.
const json::Value *json_at(const json::Value &v, std::initializer_list<const char *> path) {
  const json::Value *p = &v;
  for (const char *k : path) {
    if (p->type == json::Type::array) {
      const size_t i = static_cast<size_t>(std::atoi(k));
      if (i >= p->arr.size()) return nullptr;
      p = &p->arr[i];
    } else if (!(p = p->get(k))) {
      return nullptr;
    }
  }
  return p;
}

double num_at(const json::Value &v, std::initializer_list<const char *> path, double missing = -1) {
  const json::Value *p = json_at(v, path);
  return p && p->is_number() ? p->num : missing;
}

std::string str_at(const json::Value &v, std::initializer_list<const char *> path) {
  const json::Value *p = json_at(v, path);
  return p && p->is_string() ? p->str : std::string();
}

bool bool_at(const json::Value &v, std::initializer_list<const char *> path) {
  const json::Value *p = json_at(v, path);
  return p && p->is_bool() && p->b;
}

// The events of an SSE stream read for `ms` from an open connection, and its heartbeat comment lines.
struct SseRead {
  std::vector<std::pair<std::string, json::Value>> events;
  int comments = 0;
};

SseRead read_sse(int fd, int ms) {
  std::string raw;
  const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
  while (std::chrono::steady_clock::now() < until) {
    pollfd p{fd, POLLIN, 0};
    const int left = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(until - std::chrono::steady_clock::now()).count());
    if (::poll(&p, 1, std::max(1, left)) <= 0) continue;
    char b[65536];
    const ssize_t n = ::recv(fd, b, sizeof b, 0);
    if (n <= 0) break;
    raw.append(b, static_cast<size_t>(n));
  }
  SseRead out;
  for (size_t at = 0; (at = raw.find("event: ", at)) != std::string::npos;) {
    const size_t name_end = raw.find('\n', at);
    const size_t data = raw.find("data: ", name_end);
    const size_t data_end = raw.find('\n', data);
    if (name_end == std::string::npos || data == std::string::npos || data_end == std::string::npos) break;
    json::Value v;
    json::parse(raw.substr(data + 6, data_end - data - 6), v);
    out.events.emplace_back(raw.substr(at + 7, name_end - at - 7), std::move(v));
    at = data_end;
  }
  for (size_t at = 0; (at = raw.find(": hb\n", at)) != std::string::npos; at += 5) ++out.comments;
  return out;
}

int open_events(int port, const std::string &query, const std::string &headers = {}, uint32_t addr = INADDR_LOOPBACK) {
  const int fd = raw_connect_to(addr, port);
  if (fd >= 0) raw_send(fd, "GET /xenithium/v1/events" + query + " HTTP/1.1\r\nHost: 127.0.0.1\r\n" + headers + "\r\n");
  return fd;
}

// Descriptors this process has open now.
int open_descriptors() {
  int n = 0;
  for ([[maybe_unused]] const auto &e : std::filesystem::directory_iterator("/proc/self/fd")) ++n;
  return n - 1;  // the iterator's own
}

// Connections: a cap (past it a client waits in the kernel's accept queue until one closes), half of the cap per address
// other than loopback, an accept that pauses instead of spinning when the process is out of descriptors, and a
// deadline for a request that trickles in.
void test_connection_limits(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode("Fine.");
  sc.step_ms = 1;
  sc.slots = 2;
  const std::string health = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
  {
    core::StubEngine stub(sc);
    Running r;
    start_server(r, stub, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [](xenithium::server::Config &c) { c.max_connections = 3; });
    std::vector<int> held;
    for (int i = 0; i < 3; ++i) held.push_back(raw_connect(r.srv->port()));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const int extra = raw_connect(r.srv->port());
    raw_send(extra, health);
    const std::string before = read_within(extra, 500);
    ::close(held[0]);
    const std::string after = before.empty() ? read_within(extra, 3000) : before;
    expect(before.empty() && after.starts_with("HTTP/1.1 200"),
           "server: past max_connections a client waits until a connection closes (before: '" + before.substr(0, 12) + "', after: '" + after.substr(0, 12) +
               "')");
    for (size_t i = 1; i < held.size(); ++i) ::close(held[i]);
    ::close(extra);
  }
  if (const uint32_t outside = outside_ipv4()) {
    core::StubEngine stub(sc);
    Running r;
    start_server(r, stub, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [](xenithium::server::Config &c) {
      c.max_connections = 4;
      c.host = "0.0.0.0";
    });
    const int a = raw_connect_to(outside, r.srv->port()), b = raw_connect_to(outside, r.srv->port()), third = raw_connect_to(outside, r.srv->port());
    const std::string refused = read_within(third, 1000);
    raw_send(a, health);
    const std::string kept = read_within(a, 2000);
    expect(refused == "closed" && kept.starts_with("HTTP/1.1 200"),
           "server: one address holds at most half of max_connections (third: '" + refused.substr(0, 12) + "', first: '" + kept.substr(0, 12) + "')");
    ::close(a), ::close(b), ::close(third);
  }
  {
    core::StubEngine stub(sc);
    Running r;
    start_server(r, stub, tok, chat.get(), 0, {}, 2);
    std::vector<int> clients;
    for (int i = 0; i < 3; ++i) clients.push_back(::socket(AF_INET, SOCK_STREAM, 0));
    rlimit old{};
    ::getrlimit(RLIMIT_NOFILE, &old);
    rlimit none = old;
    none.rlim_cur = static_cast<rlim_t>(open_descriptors());  // no descriptor left for accept
    ::setrlimit(RLIMIT_NOFILE, &none);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(r.srv->port()));
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    for (int fd : clients) ::connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof a);  // queued by the kernel, not yet accepted
    auto cpu_s = [] {
      rusage u{};
      ::getrusage(RUSAGE_SELF, &u);
      return static_cast<double>(u.ru_utime.tv_sec + u.ru_stime.tv_sec) + static_cast<double>(u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1e6;
    };
    const double cpu0 = cpu_s();
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    const double spent = cpu_s() - cpu0;
    ::setrlimit(RLIMIT_NOFILE, &old);
    raw_send(clients[0], health);
    const std::string answer = read_within(clients[0], 3000);
    expect(spent < 0.15 && answer.starts_with("HTTP/1.1 200"),
           "server: out of descriptors, accept waits instead of spinning (" + std::to_string(spent) + " s of CPU in 0.5 s; then '" + answer.substr(0, 12) +
               "')");
    for (int fd : clients) ::close(fd);
  }
  {
    core::StubEngine stub(sc);
    Running r;
    start_server(r, stub, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [](xenithium::server::Config &c) { c.request_receive_s = 1; });
    const int fd = raw_connect(r.srv->port());
    raw_send(fd, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n");
    std::string got;
    const auto t0 = std::chrono::steady_clock::now();
    while (got.empty() && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(4)) {
      raw_send(fd, "X-Slow: 1\r\n");
      got = read_within(fd, 250);
    }
    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    expect(got.starts_with("HTTP/1.1 408"), "server: a request head that trickles in gets 408 (" + got.substr(0, 12) + " after " + std::to_string(took) + " s)");
    ::close(fd);
  }
}

const std::string kChatBody = "{\"messages\":[{\"role\":\"user\",\"content\":\"Tell me about the console and its views.\"}],\"temperature\":0";

core::StubConfig console_stub(const text::Tokenizer &tok, double step_ms, int slots) {
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode("The answer is 4. ");
  sc.step_ms = step_ms;
  sc.slots = slots;
  sc.prefix_cache = true;
  return sc;
}

// The status, config, stats, metrics additions and the model's identity: shapes, HEAD and 405, secrets hidden, and the
// counters adding up after requests (prompt = computed + cached; the loop's phases = its time).
void test_console_status(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubConfig scfg = console_stub(tok, 1, 2);
  scfg.drafter_step_ms = 1;  // the drafted pass of every decode step
  scfg.graph_cache.of(core::GraphKind::decode) = {.recorded = 7, .evicted = 3, .rerecorded = 2, .resident = 4};
  scfg.graph_cache.of(core::GraphKind::drafter) = {.recorded = 5, .evicted = 0, .rerecorded = 0, .resident = 5};
  core::StubEngine stub(scfg);
  Running r;
  start_server(r, stub, tok, chat.get(), 8, {}, 2, nullptr, 0, nullptr, [](xenithium::server::Config &cfg) {
    cfg.build = "v0.2.0-5-gabc1234-dirty";
    cfg.arch = "qwen38";
    cfg.preset = "Balanced";
    cfg.settings_file = "/srv/x.env";
    cfg.inexact_settings = {"XEN_KV"};
    cfg.settings = {{.key = "XEN_SLOTS", .value = "2", .source = xenithium::server::SettingSource::file, .resolved = "2"},
                    {.key = "XEN_ADMIN_TOKEN", .value = std::nullopt, .source = xenithium::server::SettingSource::env, .resolved = std::nullopt}};
    cfg.admin_token = "admin-secret";
  });
  const int port = r.srv->port();
  for (int k = 0; k < 2; ++k) post(r.base + "/v1/chat/completions", kChatBody + ",\"max_tokens\":6}");
  {
    const RawReply s = raw_call(port, "GET", "/xenithium/v1/status");
    const json::Value v = json_of(s);
    const json::Value *inexact = v.get_array("inexact_settings");
    expect(s.status == 200 && str_at(v, {"schema"}) == "xenithium.status/1" && str_at(v, {"state"}) == "serving" && str_at(v, {"commit"}) == "abc1234" &&
               str_at(v, {"model", "arch"}) == "qwen38" && v.get_object("model")->get("weights_id")->is_null() && num_at(v, {"model", "max_context_tokens"}) == 4096 &&
               str_at(v, {"preset"}) == "Balanced" && str_at(v, {"settings_file"}) == "/srv/x.env" && num_at(v, {"slots"}) == 2 &&
               v.get("kv")->is_null() && num_at(v, {"queue", "limit"}) == 8 && v.get("exact")->is_bool() && !v.get("exact")->b && inexact &&
               inexact->arr.size() == 1 && str_at(v, {"api_keys"}) == "off" && num_at(v, {"started_at_ms"}) > 0,
           "console: GET /xenithium/v1/status reports state, build, model, slots, queue, preset and the inexact settings (" + s.body.substr(0, 160) + ")");
  }
  {
    const RawReply h = raw_call(port, "HEAD", "/xenithium/v1/status"), p = raw_call(port, "POST", "/xenithium/v1/stats", {}, "{}");
    const RawReply missing = raw_call(port, "GET", "/xenithium/v1/nothing");
    expect(h.status == 200 && h.body.empty() && h.head.find("Content-Length: 0") == std::string::npos && p.status == 405 &&
               str_at(json_of(p), {"error", "type"}) == "MethodNotAllowed" && missing.status == 404,
           "console: HEAD answers the head only, a wrong method gets 405, an unknown endpoint 404 (" + std::to_string(h.status) + ", " +
               std::to_string(p.status) + ", " + std::to_string(missing.status) + ")");
  }
  {
    const RawReply c = raw_call(port, "GET", "/xenithium/v1/config");
    const json::Value v = json_of(c);
    const json::Value *list = v.get_array("settings");
    bool secret_hidden = false, slots_ok = false;
    for (const json::Value &e : list ? list->arr : std::vector<json::Value>{}) {
      if (str_at(e, {"key"}) == "XEN_ADMIN_TOKEN") secret_hidden = e.get("value")->is_null() && e.get("resolved")->is_null() && str_at(e, {"source"}) == "env";
      if (str_at(e, {"key"}) == "XEN_SLOTS") slots_ok = str_at(e, {"value"}) == "2" && str_at(e, {"source"}) == "file" && str_at(e, {"resolved"}) == "2";
    }
    expect(c.status == 200 && str_at(v, {"schema"}) == "xenithium.config/1" && secret_hidden && slots_ok && c.body.find("admin-secret") == std::string::npos &&
               v.get("plan")->is_null(),
           "console: GET /xenithium/v1/config lists the settings with their source; a secret has no value (" + c.body.substr(0, 160) + ")");
  }
  {
    const RawReply s = raw_call(port, "GET", "/xenithium/v1/stats");
    const json::Value v = json_of(s);
    const double prompt = num_at(v, {"counters", "prompt_tokens_total"}), computed = num_at(v, {"counters", "prompt_tokens_computed_total"});
    const double cached = num_at(v, {"counters", "prefix_cache_hits_total"});
    const json::Value *loop = v.get_object("loop_seconds");
    double phases = 0;
    for (const char *k : {"prefill", "restore", "decode", "idle"}) phases += num_at(*loop, {k}, -100);
    const json::Value *counts = v.get_object("histograms") ? v.get_object("histograms")->get_object("step_seconds") : nullptr;
    expect(s.status == 200 && str_at(v, {"schema"}) == "xenithium.stats/1" && prompt > 0 && computed > 0 && cached > 0 && computed + cached == prompt &&
               phases > 0 && counts && num_at(*counts, {"count"}) > 0 && v.get("decode_floor_ms")->is_null() && v.get("decode_floor_source")->is_null() &&
               v.get_object("spec") != nullptr && v.get_object("prefix_cache") && v.get_object("prefix_cache")->get("host_gib")->is_null(),
           "console: GET /xenithium/v1/stats: prompt tokens = computed + cached (" + std::to_string(prompt) + " = " + std::to_string(computed) + " + " +
               std::to_string(cached) + "), loop phases " + std::to_string(phases) + " s, decode steps in the histogram; the floor and the snapshots' host RAM null (stub)");
  }
  {  // vLLM's prompt_tokens_by_source over the live /metrics: the three sources add up to vllm:prompt_tokens_total (and the stats' counters)
    const auto m = xenithium::http::request("GET", r.base + "/metrics", "", 30);
    const auto value_of = [&](const std::string &series) {
      const size_t at = m.body.find("\n" + series + " ");
      return at == std::string::npos ? -1.0 : std::stod(m.body.substr(at + series.size() + 2));
    };
    const std::string lab = "{model_name=\"test-model\"";
    const double compute = value_of("vllm:prompt_tokens_by_source_total" + lab + ",source=\"local_compute\"}"),
                 local = value_of("vllm:prompt_tokens_by_source_total" + lab + ",source=\"local_cache_hit\"}"),
                 ext = value_of("vllm:prompt_tokens_by_source_total" + lab + ",source=\"external_kv_transfer\"}"),
                 total = value_of("vllm:prompt_tokens_total" + lab + "}");
    const json::Value sv = json_of(raw_call(port, "GET", "/xenithium/v1/stats"));
    const double computed = value_of("xenithium:prompt_tokens_computed_total" + lab + "}");
    expect(compute >= 0 && local >= 0 && ext >= 0 && total > 0 && compute + local + ext == total && compute == computed,
           "console: vllm:prompt_tokens_by_source_total{source} sums to vllm:prompt_tokens_total (" + std::to_string(compute) + " + " + std::to_string(local) +
               " + " + std::to_string(ext) + " = " + std::to_string(total) + "), local_compute = xenithium:prompt_tokens_computed_total");
    const json::Value *by = sv.get_object("counters") ? sv.get_object("counters")->get_object("prompt_tokens_by_source_total") : nullptr;
    expect(by && num_at(*by, {"local_compute"}) + num_at(*by, {"local_cache_hit"}) + num_at(*by, {"external_kv_transfer"}) == num_at(sv, {"counters", "prompt_tokens_total"}),
           "console: GET /xenithium/v1/stats counters.prompt_tokens_by_source_total sums to prompt_tokens_total");
    expect(m.body.find("vllm:request_prompt_tokens_count" + lab + "} 2\n") != std::string::npos &&
               m.body.find("vllm:request_prefill_kv_computed_tokens_count" + lab + "} 2\n") != std::string::npos &&
               m.body.find("vllm:request_success_total" + lab + ",finished_reason=\"abort\"}") != std::string::npos &&
               m.body.find("# TYPE vllm:inter_token_latency_seconds histogram\n") != std::string::npos &&
               m.body.find("# TYPE vllm:iteration_tokens_total histogram\n") != std::string::npos &&
               m.body.find("vllm:num_requests_waiting_by_reason" + lab + ",reason=\"capacity\"}") != std::string::npos,
           "console: /metrics carries the request histograms (2 finished requests), request_success_total, inter-token latency, iteration tokens and waiting_by_reason");
  }
  {
    const auto m = xenithium::http::request("GET", r.base + "/metrics", "", 30);
    const bool phases = m.body.find("xenithium:loop_seconds_total{model_name=\"test-model\",phase=\"idle\"}") != std::string::npos &&
                        m.body.find("phase=\"restore\"") != std::string::npos;
    expect(phases && m.body.find("xenithium:step_seconds_bucket{model_name=\"test-model\",le=\"0.001\"}") != std::string::npos &&
               m.body.find("xenithium:prompt_tokens_computed_total{model_name=\"test-model\"}") != std::string::npos &&
               m.body.find("vllm:prompt_tokens_total{model_name=\"test-model\"}") != std::string::npos &&
               m.body.find("xenithium:decode_floor_seconds") == std::string::npos,
           "console: /metrics adds the loop phases, the step histogram and the computed prompt tokens; the floor stays absent; vllm:* names unchanged");
  }
  {  // the test kit's engine series (W6-6): every name, its type and its labels, zeros included; the stub's numbers flow through
    const auto m = xenithium::http::request("GET", r.base + "/metrics", "", 30);
    bool shape = true;
    for (const char *name : {"xenithium:graph_recorded_total", "xenithium:graph_evicted_total", "xenithium:graph_rerecorded_total"}) {
      shape = shape && m.body.find(std::string("# TYPE ") + name + " counter\n") != std::string::npos;
      for (const char *kind : {"decode", "drafter", "prefill", "verify"})
        shape = shape && m.body.find(std::string(name) + "{model_name=\"test-model\",kind=\"" + kind + "\"} ") != std::string::npos;
    }
    shape = shape && m.body.find("# TYPE xenithium:graphs_resident gauge\n") != std::string::npos;
    for (const char *kind : {"decode", "drafter", "prefill", "verify"})
      shape = shape && m.body.find(std::string("xenithium:graphs_resident{model_name=\"test-model\",kind=\"") + kind + "\"} ") != std::string::npos;
    const bool flows =
        m.body.find("xenithium:graph_recorded_total{model_name=\"test-model\",kind=\"decode\"} 7\n") != std::string::npos &&
        m.body.find("xenithium:graph_evicted_total{model_name=\"test-model\",kind=\"decode\"} 3\n") != std::string::npos &&
        m.body.find("xenithium:graph_rerecorded_total{model_name=\"test-model\",kind=\"decode\"} 2\n") != std::string::npos &&
        m.body.find("xenithium:graphs_resident{model_name=\"test-model\",kind=\"decode\"} 4\n") != std::string::npos &&
        m.body.find("xenithium:graph_recorded_total{model_name=\"test-model\",kind=\"drafter\"} 5\n") != std::string::npos &&
        m.body.find("xenithium:graph_recorded_total{model_name=\"test-model\",kind=\"verify\"} 0\n") != std::string::npos &&
        m.body.find("xenithium:graph_evicted_total{model_name=\"test-model\",kind=\"prefill\"} 0\n") != std::string::npos;
    const bool drafter =
        m.body.find("# TYPE xenithium:drafter_step_seconds histogram\n") != std::string::npos &&
        m.body.find("xenithium:drafter_step_seconds_bucket{model_name=\"test-model\",le=\"0.001\"}") != std::string::npos &&
        m.body.find("xenithium:drafter_step_seconds_bucket{model_name=\"test-model\",le=\"+Inf\"}") != std::string::npos &&
        m.body.find("xenithium:drafter_step_seconds_sum{model_name=\"test-model\"} ") != std::string::npos &&
        m.body.find("xenithium:drafter_step_seconds_count{model_name=\"test-model\"} 0\n") == std::string::npos &&
        m.body.find("xenithium:drafter_step_seconds_count{model_name=\"test-model\"} ") != std::string::npos;
    const json::Value sv = json_of(raw_call(port, "GET", "/xenithium/v1/stats"));
    const json::Value *gc = sv.get_object("graph_cache");
    const json::Value *gd = gc ? gc->get_object("decode") : nullptr;
    const json::Value *dh = sv.get_object("histograms") ? sv.get_object("histograms")->get_object("drafter_step_seconds") : nullptr;
    expect(shape && flows && drafter && gd && num_at(*gd, {"recorded"}) == 7 && num_at(*gd, {"rerecorded"}) == 2 && num_at(*gd, {"resident"}) == 4 &&
               dh && num_at(*dh, {"count"}) > 0,
           "console: /metrics carries xenithium:drafter_step_seconds and xenithium:graph_{recorded,evicted,rerecorded}_total / graphs_resident{kind}, zeros included, "
           "and the stub's counters flow through (/metrics and GET /xenithium/v1/stats)");
  }
  {
    const json::Value v = json_of(raw_call(port, "GET", "/v1/models/test-model"));
    expect(str_at(v, {"arch"}) == "qwen38" && v.get("weights_id") && v.get("weights_id")->is_null(),
           "console: GET /v1/models/{id} carries the arch and a null weights_id for the stub engine");
  }
}

// The start's memory plan (GET /xenithium/v1/config) and the decode floor (stats, the events' ticks, the
// /metrics gauge)
// as the server reports what the start computed: the plan passed through as given, the floor where the start knows it;
// the floor's arithmetic (bytes over the card's read bandwidth) on fixed figures.
void test_console_plan_floor(const std::string &tokdir) {
  namespace srv = xenithium::server;
  constexpr double kStepBytes = 1.208e9, kReadGbs = 604, kFloorMs = 2.0;  // 1.208 GB at 604 GB/s: 2 ms
  const std::optional<srv::DecodeFloor> floor = srv::decode_floor_of(kStepBytes, kReadGbs, srv::BandwidthSource::spec);
  expect(floor && std::fabs(floor->ms - kFloorMs) < 1e-12 && !srv::decode_floor_of(0, kReadGbs, srv::BandwidthSource::spec) &&
             !srv::decode_floor_of(kStepBytes, 0, srv::BandwidthSource::spec) && srv::bandwidth_source_name(srv::BandwidthSource::spec) == "spec",
         "console: the decode floor is the step's bytes over the read bandwidth (1.208 GB at 604 GB/s = 2 ms); unknown without either");
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubEngine stub(console_stub(tok, 5, 2));
  json::Value plan;
  json::parse("{\"cards\":[{\"index\":0,\"pci\":\"0000:03:00.0\",\"usable_gib\":31.85,\"parts_gib\":{\"weights\":12.5,\"kv_pool\":6.1}}],\"kv_tokens\":524288}", plan);
  Running r;
  start_server(r, stub, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [&](srv::Config &cfg) {
    cfg.plan = plan;
    cfg.decode_floor = floor;
  });
  const int port = r.srv->port();
  const json::Value config = json_of(raw_call(port, "GET", "/xenithium/v1/config"));
  expect(config.get("plan") && json::dump(*config.get("plan")) == json::dump(plan), "console: GET /xenithium/v1/config carries the start's memory plan as given");
  const json::Value stats = json_of(raw_call(port, "GET", "/xenithium/v1/stats"));
  expect(std::fabs(num_at(stats, {"decode_floor_ms"}) - kFloorMs) < 1e-9 && str_at(stats, {"decode_floor_source"}) == "spec",
         "console: GET /xenithium/v1/stats reports the decode floor and its bandwidth's source (" + std::to_string(num_at(stats, {"decode_floor_ms"})) + " ms)");
  const int fd = open_events(port, "?interval_ms=250");
  std::thread chat_th([&] { raw_call(port, "POST", "/v1/chat/completions", {}, kChatBody + ",\"max_tokens\":24}"); });
  const SseRead s = read_sse(fd, 700);
  chat_th.join();
  ::close(fd);
  int ticks = 0, floored = 0;
  for (const auto &[name, data] : s.events)
    if (name == "tick") ++ticks, floored += std::fabs(num_at(data, {"decode_floor_ms"}) - kFloorMs) < 1e-9;
  expect(ticks >= 1 && floored == ticks, "console: every tick carries the decode floor (" + std::to_string(floored) + " of " + std::to_string(ticks) + ")");
  const auto m = xenithium::http::request("GET", r.base + "/metrics", "", 30);
  const std::string series = "xenithium:decode_floor_seconds{model_name=\"test-model\"} ";
  const size_t at = m.body.find(series);
  const double gauge_s = at == std::string::npos ? -1 : std::strtod(m.body.c_str() + at + series.size(), nullptr);
  expect(m.body.find("# TYPE xenithium:decode_floor_seconds gauge") != std::string::npos && std::fabs(gauge_s - kFloorMs / 1e3) < 1e-12,
         "console: /metrics has the decode floor gauge in seconds when it is known (" + std::to_string(gauge_s) + ")");
}

// The request log's record: the record's fields, since_ms exclusive, the limit; the cached tokens
// equal the usage's; the client name from the admin token's X-Xenithium-Client only; a remote client without the token
// gets 401 (when this machine has an address that is not loopback).
void test_requests_log(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubEngine stub(console_stub(tok, 1, 2));
  Running r;
  const uint32_t outside = outside_ipv4();
  start_server(r, stub, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [outside](xenithium::server::Config &cfg) {
    cfg.admin_token = "admin-secret";
    if (outside) cfg.host = "0.0.0.0";
  });
  const int port = r.srv->port();
  const std::string body = kChatBody + ",\"max_tokens\":6}";
  const auto first = json_of(raw_call(port, "POST", "/v1/chat/completions", "Content-Type: application/json\r\n", body));
  raw_call(port, "POST", "/v1/chat/completions", "Authorization: Bearer admin-secret\r\nX-Xenithium-Client: chat@local\r\n", body);
  raw_call(port, "POST", "/v1/chat/completions", "X-Xenithium-Client: impostor\r\n", body);
  const RawReply all = raw_call(port, "GET", "/xenithium/v1/requests");
  const json::Value v = json_of(all);
  const json::Value *list = v.get_array("requests");
  const size_t n = list ? list->arr.size() : 0;
  expect(all.status == 200 && str_at(v, {"schema"}) == "xenithium.requests/1" && n == 3, "console: GET /xenithium/v1/requests lists the 3 finished requests (" +
                                                                                              std::to_string(n) + ")");
  if (n != 3) return;
  const json::Value &a = list->arr[0], &b = list->arr[1], &c = list->arr[2];
  const double usage_cached = num_at(first, {"usage", "prompt_tokens_details", "cached_tokens"});
  expect(str_at(a, {"id"}) == str_at(first, {"id"}) && str_at(a, {"client"}) == "127.0.0.1" && num_at(a, {"prompt_tokens"}) == num_at(first, {"usage", "prompt_tokens"}) &&
             num_at(a, {"cached_tokens"}) == usage_cached && num_at(a, {"completion_tokens"}) == 6 && num_at(a, {"steps"}) > 0 && num_at(a, {"queue_ms"}) >= 0 &&
             num_at(a, {"ttft_ms"}) >= num_at(a, {"queue_ms"}) && num_at(a, {"e2e_ms"}) >= num_at(a, {"ttft_ms"}) && str_at(a, {"finish"}) == "length" &&
             num_at(a, {"tokens_per_step"}) > 0,
         "console: a record carries the response id, the peer as client, the usage's tokens (cached " + std::to_string(usage_cached) + "), steps, times and finish");
  expect(str_at(b, {"client"}) == "chat@local" && str_at(c, {"client"}) == "127.0.0.1",
         "console: X-Xenithium-Client names the client with the admin token only (" + str_at(b, {"client"}) + ", " + str_at(c, {"client"}) + ")");
  const std::string since = std::to_string(static_cast<long long>(num_at(a, {"finished_at_ms"})));
  const json::Value after = json_of(raw_call(port, "GET", "/xenithium/v1/requests?since_ms=" + since));
  const json::Value last = json_of(raw_call(port, "GET", "/xenithium/v1/requests?limit=1"));
  const size_t after_n = after.get_array("requests") ? after.get_array("requests")->arr.size() : 0;
  const json::Value *last_list = last.get_array("requests");
  expect(after_n <= 2 && after_n >= 1 && last_list && last_list->arr.size() == 1 && str_at(last_list->arr[0], {"id"}) == str_at(c, {"id"}),
         "console: since_ms is exclusive and limit keeps the newest (" + std::to_string(after_n) + " after the first)");
  const RawReply bad = raw_call(port, "GET", "/xenithium/v1/requests?limit=0"), worse = raw_call(port, "GET", "/xenithium/v1/requests?limit=x");
  expect(bad.status == 400 && worse.status == 400 && str_at(json_of(bad), {"error", "param"}) == "limit", "console: a bad limit gets 400");
  if (!outside) {
    std::printf("[SKIP] console: no address other than loopback on this machine: the remote-client checks need one\n");
    return;
  }
  const RawReply remote = raw_call(port, "GET", "/xenithium/v1/requests", {}, {}, outside);
  const RawReply with_token = raw_call(port, "GET", "/xenithium/v1/requests", "Authorization: Bearer admin-secret\r\n", {}, outside);
  const RawReply wrong = raw_call(port, "GET", "/xenithium/v1/requests", "Authorization: Bearer admin-secreT\r\n", {}, outside);
  const RawReply drain = raw_call(port, "POST", "/xenithium/v1/drain", {}, "{}", outside);
  const RawReply status = raw_call(port, "GET", "/xenithium/v1/status", {}, {}, outside);
  expect(remote.status == 401 && str_at(json_of(remote), {"error", "type"}) == "AuthenticationError" && with_token.status == 200 && wrong.status == 401 &&
             drain.status == 401 && status.status == 200,
         "console: a remote client needs the admin token for the requests log and drain, not for status (" + std::to_string(remote.status) + ", " +
             std::to_string(with_token.status) + ", " + std::to_string(wrong.status) + ", " + std::to_string(drain.status) + ")");
  const RawReply remote_chat = raw_call(port, "POST", "/v1/chat/completions", {}, body, outside);
  const json::Value latest = json_of(raw_call(port, "GET", "/xenithium/v1/requests?limit=1"));
  const json::Value *ll = latest.get_array("requests");
  char text_addr[INET_ADDRSTRLEN] = {};
  const in_addr ia{htonl(outside)};
  inet_ntop(AF_INET, &ia, text_addr, sizeof text_addr);
  expect(remote_chat.status == 200 && ll && ll->arr.size() == 1 && str_at(ll->arr[0], {"client"}) == text_addr,
         "console: a remote client is known by its address (" + (ll && !ll->arr.empty() ? str_at(ll->arr[0], {"client"}) : std::string()) + ")");
  // the events stream of a remote client without the token: ticks with no request ids, no request events
  const int fd = open_events(port, "?interval_ms=250", {}, outside);
  std::thread chat_th([&] { raw_call(port, "POST", "/v1/chat/completions", {}, kChatBody + ",\"max_tokens\":12}"); });
  const SseRead s = read_sse(fd, 900);
  chat_th.join();
  ::close(fd);
  bool ids_hidden = true, saw_request = false;
  int ticks = 0;
  for (const auto &[name, data] : s.events) {
    saw_request |= name == "request";
    if (name != "tick") continue;
    ++ticks;
    if (const json::Value *slots = data.get_array("slots"))
      for (const json::Value &sl : slots->arr) ids_hidden &= sl.get("request_id")->is_null() && sl.get("client")->is_null();
  }
  expect(ticks >= 2 && ids_hidden && !saw_request, "console: a remote events client gets ticks without request ids or clients, and no request events");
}

// timings_of on clocks made by hand (no server, no sleeps): the prompt time leaves the slot wait out, the decode rate
// counts the tokens after each choice's first, a whole cached prompt or a single token gives a 0 rate, a slot wait
// longer than the time to first token never gives a negative prompt time, nothing before a first token, draft
// counts only when there were drafts.
void test_request_timings_math() {
  using xenithium::server::RequestClock;
  using xenithium::server::RequestTimings;
  using xenithium::server::timings_of;
  using std::chrono::milliseconds;
  const RequestClock::time_point t0{};
  const auto near = [](double a, double b) { return std::fabs(a - b) <= 1e-9 * std::max(1.0, std::fabs(b)); };
  const RequestClock base{.submitted = t0, .first_token = t0 + milliseconds(300), .last_token = t0 + milliseconds(1300), .queue_s = 0.1,
                          .prompt_tokens = 100, .cached_tokens = 20, .completion_tokens = 51, .choices_with_tokens = 1, .steps = 20,
                          .drafted_tokens = 30, .accepted_tokens = 20};
  const std::optional<RequestTimings> t = timings_of(base);
  expect(t && t->cached_tokens == 20 && t->computed_prompt_tokens == 80 && near(t->ttft_ms, 300) && near(t->prompt_ms, 200) &&
             near(t->prompt_tokens_per_s, 400) && t->generated_tokens == 51 && near(t->decode_ms, 1000) && near(t->decode_tokens_per_s, 50) &&
             t->drafts && t->drafts->drafted_tokens == 30 && t->drafts->accepted_tokens == 20,
         "timings: 80 computed prompt tokens in 200 ms after a 100 ms wait = 400/s; 50 tokens after the first in 1 s = 50/s");
  const json::Value v = t ? xenithium::server::to_json(*t) : json::Value();
  expect(num_at(v, {"cache_n"}) == 20 && num_at(v, {"prompt_n"}) == 80 && near(num_at(v, {"prompt_ms"}), 200) && near(num_at(v, {"prompt_per_second"}), 400) &&
             num_at(v, {"predicted_n"}) == 51 && near(num_at(v, {"predicted_ms"}), 1000) && near(num_at(v, {"predicted_per_second"}), 50) &&
             near(num_at(v, {"ttft_ms"}), 300) && num_at(v, {"draft_n"}) == 30 && num_at(v, {"draft_n_accepted"}) == 20,
         "timings: the JSON object carries the field names llama-swap reads: " + json::dump(v));
  RequestClock c = base;
  c.cached_tokens = 100;
  const auto cached = timings_of(c);
  expect(cached && cached->computed_prompt_tokens == 0 && cached->prompt_tokens_per_s == 0, "timings: a prompt wholly from the prefix cache has a 0 prompt rate");
  c = base;
  c.completion_tokens = 1;
  c.last_token = c.first_token;
  const auto one = timings_of(c);
  expect(one && one->decode_ms == 0 && one->decode_tokens_per_s == 0, "timings: a single token has no decode time and a 0 decode rate");
  c = base;
  c.queue_s = 0.5;
  const auto skew = timings_of(c);
  expect(skew && skew->prompt_ms == 0 && skew->prompt_tokens_per_s == 0 && near(skew->ttft_ms, 300),
         "timings: a slot wait past the first token's time gives prompt_ms 0, not a negative time");
  c = base;
  c.queue_s.reset();
  const auto unknown_wait = timings_of(c);
  expect(unknown_wait && near(unknown_wait->prompt_ms, 300), "timings: without a known slot wait prompt_ms is the time to first token");
  c = base;
  c.choices_with_tokens = 2;
  c.completion_tokens = 10;
  const auto two = timings_of(c);
  expect(two && near(two->decode_tokens_per_s, 8), "timings: two choices: the tokens after both first tokens (8) over the decode time");
  c = base;
  c.drafted_tokens = c.accepted_tokens = 0;
  const auto plain = timings_of(c);
  const json::Value pv = plain ? xenithium::server::to_json(*plain) : json::Value();
  expect(plain && !plain->drafts && !pv.get("draft_n") && !pv.get("draft_n_accepted"), "timings: no draft fields without drafts");
  c = base;
  c.first_token.reset();
  c.last_token.reset();
  expect(!timings_of(c), "timings: nothing before a first token");
}

// The `timings` object on every generation answer (a stub with a prefix cache and 3 drafts a step): its counts equal
// the usage's, a repeated prompt computes one prompt token, ttft_ms >= prompt_ms, the rates follow from its own counts
// and times, the drafts are summed; the requests log has the same first-token time. Streamed it comes once, on the
// last chunk before [DONE], with or without include_usage; Responses has it in the response and on response.completed.
void test_timings(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubEngine stub(console_stub(tok, 2, 2));
  Running r;
  start_server(r, stub, tok, chat.get());
  const int port = r.srv->port();
  const auto near = [](double a, double b) { return std::fabs(a - b) <= 1e-9 * std::max(1.0, std::fabs(b)); };
  // the object against the answer's usage numbers; `firsts`: choices, each with a first token outside the decode rate
  const auto timings_ok = [&](const json::Value &t, double prompt, double cached, double completion, double firsts = 1) {
    const double prompt_n = num_at(t, {"prompt_n"}), prompt_ms = num_at(t, {"prompt_ms"}), predicted_ms = num_at(t, {"predicted_ms"});
    const double draft_n = num_at(t, {"draft_n"}), accepted_n = num_at(t, {"draft_n_accepted"});
    return t.is_object() && num_at(t, {"cache_n"}) == cached && prompt_n + cached == prompt && num_at(t, {"predicted_n"}) == completion &&
           prompt_ms >= 0 && num_at(t, {"ttft_ms"}) >= prompt_ms && predicted_ms > 0 &&
           near(num_at(t, {"prompt_per_second"}), prompt_ms > 0 ? prompt_n * 1000 / prompt_ms : 0) &&
           near(num_at(t, {"predicted_per_second"}), (completion - firsts) * 1000 / predicted_ms) && draft_n > 0 && accepted_n >= 0 &&
           accepted_n <= draft_n;
  };
  const auto usage_ok = [&](const json::Value &answer, const json::Value &t, double firsts = 1) {
    return timings_ok(t, num_at(answer, {"usage", "prompt_tokens"}), num_at(answer, {"usage", "prompt_tokens_details", "cached_tokens"}),
                      num_at(answer, {"usage", "completion_tokens"}), firsts);
  };
  const json::Value none;
  const auto member = [&](const json::Value &v, const char *key) -> const json::Value & {
    const json::Value *m = v.get(key);
    return m ? *m : none;
  };
  const std::string body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Time the prompt and the decode of this request.\"}],\"temperature\":0,\"max_tokens\":9";
  const json::Value cold = post(r.base + "/v1/chat/completions", body + "}");
  const json::Value warm = post(r.base + "/v1/chat/completions", body + "}");
  const double prompt = num_at(cold, {"usage", "prompt_tokens"}), completion = num_at(cold, {"usage", "completion_tokens"});
  expect(usage_ok(cold, member(cold, "timings")) && usage_ok(warm, member(warm, "timings")) && num_at(warm, {"timings", "prompt_n"}) == 1,
         "timings: chat answers carry timings matching their usage; the repeat computes one prompt token (" + json::dump(member(warm, "timings")) + ")");
  const json::Value log = json_of(raw_call(port, "GET", "/xenithium/v1/requests?limit=1"));
  const json::Value *records = log.get_array("requests");
  const json::Value &last = records && records->arr.size() == 1 ? records->arr[0] : none;
  const double wait_ms = num_at(warm, {"timings", "ttft_ms"}) - num_at(warm, {"timings", "prompt_ms"});
  expect(str_at(last, {"id"}) == str_at(warm, {"id"}) &&
             num_at(last, {"ttft_ms"}) == static_cast<double>(std::llround(num_at(warm, {"timings", "ttft_ms"}))) &&
             std::fabs(num_at(last, {"queue_ms"}) - wait_ms) <= 1,
         "timings: the requests log's ttft_ms and queue_ms are the answer's ttft_ms and ttft_ms - prompt_ms");
  // a stream's timings: (the events that carry one, whether the last of them is the last event before [DONE])
  const auto streamed = [&](const std::string &path, const std::string &request) {
    const auto res = xenithium::http::request("POST", r.base + path, request, 30);
    bool done = false;
    const std::vector<json::Value> events = sse(res.body, done);
    std::vector<json::Value> with;
    for (const json::Value &e : events)
      if (e.get("timings")) with.push_back(e);
    return std::tuple{with, done && !events.empty() && events.back().get("timings")};
  };
  {
    const auto [with, at_end] = streamed("/v1/chat/completions", body + ",\"stream\":true}");
    const json::Value &e = with.empty() ? none : with[0];
    const json::Value *choices = e.get_array("choices");
    expect(with.size() == 1 && at_end && choices && choices->arr.size() == 1 && !str_at(choices->arr[0], {"finish_reason"}).empty() &&
               timings_ok(member(e, "timings"), prompt, prompt - 1, completion),
           "timings: a chat stream without include_usage has them once, on its finishing chunk");
  }
  {
    const auto [with, at_end] = streamed("/v1/chat/completions", body + ",\"stream\":true,\"stream_options\":{\"include_usage\":true}}");
    const json::Value &e = with.empty() ? none : with[0];
    const json::Value *choices = e.get_array("choices");
    expect(with.size() == 1 && at_end && choices && choices->arr.empty() && usage_ok(e, member(e, "timings")),
           "timings: a chat stream with include_usage has them once, on the usage chunk");
  }
  {
    const std::string cbody = "{\"prompt\":\"Time this completion as well.\",\"max_tokens\":9,\"temperature\":0";
    const json::Value answer = post(r.base + "/v1/completions", cbody + "}");
    const auto [with, at_end] = streamed("/v1/completions", cbody + ",\"stream\":true}");
    const json::Value &e = with.empty() ? none : with[0];
    expect(usage_ok(answer, member(answer, "timings")) && with.size() == 1 && at_end &&
               timings_ok(member(e, "timings"), num_at(answer, {"usage", "prompt_tokens"}), num_at(answer, {"usage", "prompt_tokens"}) - 1,
                          num_at(answer, {"usage", "completion_tokens"})),
           "timings: completions carry them, in the body and on the stream's finishing chunk");
  }
  {
    const json::Value two = post(r.base + "/v1/chat/completions", body + ",\"n\":2}");
    expect(num_at(two, {"usage", "completion_tokens"}) == 2 * completion && usage_ok(two, member(two, "timings"), 2),
           "timings: n = 2 answers once for both choices: their tokens summed, both first tokens outside the decode rate");
  }
  {
    const std::string rbody = "{\"input\":\"Time this response too.\",\"max_output_tokens\":9,\"temperature\":0";
    const json::Value answer = post(r.base + "/v1/responses", rbody + "}");
    const double in = num_at(answer, {"usage", "input_tokens"});
    const bool body_ok = timings_ok(member(answer, "timings"), in, num_at(answer, {"usage", "input_tokens_details", "cached_tokens"}),
                                    num_at(answer, {"usage", "output_tokens"}));
    const auto res = xenithium::http::request("POST", r.base + "/v1/responses", rbody + ",\"stream\":true}", 30);
    bool done = false;
    json::Value completed;
    int with = 0;
    for (const json::Value &e : sse(res.body, done)) {
      with += e.get("timings") != nullptr;
      if (str_at(e, {"type"}) == "response.completed") completed = e;
    }
    const json::Value &top = member(completed, "timings");
    expect(body_ok && with == 1 && timings_ok(top, in, in - 1, num_at(answer, {"usage", "output_tokens"})) &&
               json::dump(top) == json::dump(member(member(completed, "response"), "timings")),
           "timings: /v1/responses has them in the response, and streamed on response.completed and in its response");
  }
}

// The event stream: state first, ticks at the interval (clamped) with loop seconds adding up to it, slots with the
// request while it runs, a request event when it finishes; a bad interval gets 400.
void test_events_stream(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubEngine stub(console_stub(tok, 20, 2));
  Running r;
  start_server(r, stub, tok, chat.get());
  const int port = r.srv->port();
  const int fd = open_events(port, "?interval_ms=10");
  constexpr int kTokens = 160;  // ~40 steps of 20 ms at 4 tokens a step: over 3 ticks of 250 ms
  std::string rid;
  std::thread chat_th([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    rid = str_at(json_of(raw_call(port, "POST", "/v1/chat/completions", {}, kChatBody + ",\"max_tokens\":" + std::to_string(kTokens) + "}")), {"id"});
  });
  const SseRead s = read_sse(fd, 1900);
  chat_th.join();
  ::close(fd);
  int ticks = 0, loop_ok = 0, slot_seen = 0, request_events = 0;
  bool state_first = !s.events.empty() && s.events.front().first == "state" && str_at(s.events.front().second, {"state"}) == "serving";
  bool schema_ok = true, interval_ok = true;
  for (const auto &[name, data] : s.events) {
    if (name == "request") request_events += str_at(data, {"id"}) == rid && num_at(data, {"completion_tokens"}) == kTokens;
    if (name != "tick") continue;
    ++ticks;
    schema_ok &= str_at(data, {"schema"}) == "xenithium.tick/1" && data.get("decode_floor_ms")->is_null() && data.get("queue") != nullptr;
    interval_ok &= num_at(data, {"interval_ms"}) == 250;
    double phases = 0;
    for (const char *k : {"prefill", "restore", "decode", "idle"}) phases += num_at(data, {"loop_s", k}, -100);
    loop_ok += phases > 0.2 && phases < 0.3;
    if (const json::Value *slots = data.get_array("slots"))
      for (const json::Value &sl : slots->arr)
        slot_seen += str_at(sl, {"request_id"}) == rid && !rid.empty() && num_at(sl, {"context_tokens"}) > 0 && num_at(sl, {"tokens"}) > 0;
  }
  expect(state_first && ticks >= 5 && ticks <= 9 && schema_ok && interval_ok,
         "console: the events stream starts with the state, then ticks every 250 ms (an interval of 10 is clamped): " + std::to_string(ticks) + " in 1.9 s");
  expect(loop_ok >= ticks - 1, "console: each tick's loop seconds add up to its interval (" + std::to_string(loop_ok) + " of " + std::to_string(ticks) + ")");
  expect(slot_seen >= 1 && request_events == 1, "console: a running request shows in the ticks' slots (" + std::to_string(slot_seen) +
                                                    " ticks), and its record arrives as a request event (" + std::to_string(request_events) + ")");
  const RawReply bad = raw_call(port, "GET", "/xenithium/v1/events?interval_ms=fast");
  const RawReply head = raw_call(port, "HEAD", "/xenithium/v1/events");
  expect(bad.status == 400 && head.status == 200 && head.head.find("text/event-stream") != std::string::npos,
         "console: a bad interval gets 400; HEAD answers the stream's head");
  // A client that sends Connection: close (the console's relay does) keeps its stream: it ends when the client leaves.
  const int closing = open_events(port, "?interval_ms=250", "Connection: close\r\n");
  const SseRead kept = read_sse(closing, 900);
  ::close(closing);
  const auto kept_ticks = std::ranges::count_if(kept.events, [](const auto &e) { return e.first == "tick"; });
  expect(kept_ticks >= 2, "console: an events stream asked with Connection: close keeps ticking (" + std::to_string(kept_ticks) + " ticks in 0.9 s)");
}

// The bounded wait of a clean stop (SIGTERM): a drain that returns lets the server free, one that throws or that
// outlasts the limit does not, and the late one returns at the limit, not when the drain ends.
void test_stop_wait() {
  namespace sv = xenithium::serve;
  using ms = std::chrono::milliseconds;
  std::atomic<bool> ran{false};
  expect(sv::wait_idle([&] { ran = true; }, ms(2000)) == sv::StopWait::idle && ran, "stop wait: a drain that returns is idle");
  std::string why;
  expect(sv::wait_idle([] { throw std::runtime_error("queue wait failed"); }, ms(2000), &why) == sv::StopWait::failed && why == "queue wait failed",
         "stop wait: a drain that throws is failed, with its message");
  auto release = std::make_shared<std::promise<void>>();
  auto ended = std::make_shared<std::promise<void>>();
  std::future<void> ended_f = ended->get_future();
  const auto t0 = std::chrono::steady_clock::now();
  const sv::StopWait late = sv::wait_idle([gate = release->get_future().share(), ended] { gate.wait(); ended->set_value(); }, ms(100));
  const double took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  expect(late == sv::StopWait::late && took >= 100 && took < 1500, "stop wait: a drain that hangs is late at the limit (" + std::to_string(took) + " ms)");
  release->set_value();  // the hung drain's thread ends before the test does
  ended_f.wait();
}

// Who is an admin on a loopback connection: a program of this machine, not whatever a loopback peer relays. A proxy's
// forwarding header, a web page's Origin or a Host that is a DNS name takes the loopback right away; the admin token
// still works; XEN_LOOPBACK_ADMIN=0 leaves the token as the only way.
void test_loopback_admin(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  const std::string token = "Authorization: Bearer admin-secret\r\n";
  {
    core::StubEngine stub(console_stub(tok, 1, 2));  // one engine per server: a stopped server stops its engine
    Running r;
    start_server(r, stub, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [](xenithium::server::Config &cfg) { cfg.admin_token = "admin-secret"; });
    const int port = r.srv->port();
    const auto log_status = [&](const std::string &headers) { return raw_call(port, "GET", "/xenithium/v1/requests", headers).status; };
    expect(log_status({}) == 200 && log_status("Host: localhost:8000\r\n") == 200 && log_status("Host: [::1]:8000\r\n") == 200,
           "loopback admin: a local program by address or localhost is an admin");
    const RawReply proxied = raw_call(port, "GET", "/xenithium/v1/requests", "X-Forwarded-For: 192.168.0.7\r\n");
    expect(proxied.status == 401 && proxied.body.find("x-forwarded-for") != std::string::npos,
           "loopback admin: a request a proxy relayed is not (401 naming the header: " + std::to_string(proxied.status) + ")");
    expect(log_status("Forwarded: for=192.168.0.7\r\n") == 401 && log_status("Via: 1.1 proxy\r\n") == 401 && log_status("X-Real-IP: 192.168.0.7\r\n") == 401,
           "loopback admin: Forwarded, Via and X-Real-IP mark a proxy too");
    const RawReply page = raw_call(port, "POST", "/xenithium/v1/drain", "Origin: https://example.com\r\n", "{}");
    expect(page.status == 401 && page.body.find("Origin") != std::string::npos, "loopback admin: a web page (Origin) cannot drain (" + std::to_string(page.status) + ")");
    expect(log_status("Host: rebound.example:8000\r\n") == 401, "loopback admin: a Host that is a DNS name (a rebinding page) is not an admin");
    expect(log_status("Origin: https://example.com\r\n" + token) == 200 && log_status("X-Forwarded-For: 192.168.0.7\r\n" + token) == 200,
           "loopback admin: the admin token works through a proxy and from a page");
  }
  {
    core::StubEngine stub(console_stub(tok, 1, 2));
    Running r;
    start_server(r, stub, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [](xenithium::server::Config &cfg) {
      cfg.admin_token = "admin-secret";
      cfg.loopback_admin = false;
    });
    const int port = r.srv->port();
    const RawReply plain = raw_call(port, "GET", "/xenithium/v1/requests");
    expect(plain.status == 401 && plain.body.find("XEN_LOOPBACK_ADMIN") != std::string::npos &&
               raw_call(port, "GET", "/xenithium/v1/requests", token).status == 200 && raw_call(port, "POST", "/xenithium/v1/drain", {}, "{}").status == 401,
           "loopback admin: off, a local program needs the token too (" + std::to_string(plain.status) + ")");
  }
}

// Runtime controls in the engine: a change is taken between two steps, also by an idle engine; drafting off, short and on
// again beside running requests, with every token as without a drafter.
void test_controls_engine() {
  const auto until = [](const std::function<bool()> &ok) {
    for (int i = 0; i < 5000 && !ok(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return ok();
  };
  const auto taken = [&](const core::BatchEngine &e) { return until([&] { const auto c = e.controls(); return c->applied_revision == c->revision; }); };
  constexpr int kRequests = 3, kTokens = 1200;
  const auto requests = [&](core::BatchEngine &e) {
    for (int i = 0; i < kRequests; ++i) {
      core::SamplingParams p;
      p.temperature = i == 1 ? 0.8f : 0.0f;
      p.has_seed = true, p.seed = 5 + i;
      p.ignore_eos = true;
      p.max_tokens = kTokens;
      e.submit(static_cast<uint64_t>(1 + i), prompt_of(60 + i, 20 + 7 * i), p);
    }
  };
  std::map<uint64_t, std::vector<int32_t>> plain;
  {
    FakeModel fm(4, 4096, 64, kVocab);
    core::BatchConfig bc;
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    expect(e.controls()->draft_tokens_limit == 0, "controls: an engine without a drafter says so");
    requests(e);
    c.wait(kRequests, 60);
    e.stop();
    plain = c.toks;
  }
  for (const bool tree : {false, true}) {
    const std::string who = tree ? "controls (draft trees): " : "controls: ";
    FakeModel fm(4, 4096, 64, kVocab);
    fm.depth = 7;
    fm.rows_max = 32;
    fm.tree = tree;
    fm.copy_period = 0;
    fm.verify_us = 200;
    fm.exchange_missing.clear();
    core::BatchConfig bc;
    bc.log_interval_s = 0;
    bc.lookup = 4;
    bc.prefill_stall_ms = 100;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::ControlValues v = e.controls()->start;
    expect(e.controls()->draft_tokens_limit == 7 && v.max_draft_tokens == 7 && v.drafting && v.prefill_stall_ms == 100 && e.controls()->revision == 0,
           who + "the start's values are the configuration's");
    v.exchange_paused = true;
    const uint64_t first = e.control(v);
    expect(first == 1 && taken(e) && fm.exchange_paused == 1, who + "an idle engine takes a change at once");
    requests(e);
    const auto drafted = [&] { return e.stats().spec_draft_tokens; };
    const auto made = [&] { return e.stats().generation_tokens; };
    const bool before = until([&] { return drafted() > 50; });
    v.drafting = false;
    e.control(v);
    const bool off = taken(e);
    const uint64_t d0 = drafted(), g0 = made();
    until([&] { return made() > g0 + 60; });
    const uint64_t d1 = drafted(), g1 = made();
    v.drafting = true, v.max_draft_tokens = 2, v.exchange_paused = false;
    e.control(v);
    const bool shorter = taken(e);
    const core::Stats s0 = e.stats();
    until([&] { return drafted() > s0.spec_draft_tokens + 40; });
    const core::Stats s1 = e.stats();
    const double per_step = static_cast<double>(s1.spec_draft_tokens - s0.spec_draft_tokens) / static_cast<double>(std::max<uint64_t>(1, s1.spec_drafts - s0.spec_drafts));
    v.max_draft_tokens = 7;
    e.control(v);
    const bool full = taken(e);
    c.wait(kRequests, 60);
    const uint64_t d2 = drafted();
    e.stop();
    expect(before && off && d1 == d0 && g1 > g0 + 60, who + "off, no step verifies a draft while tokens go on (" + std::to_string(g1 - g0) + " tokens, " + std::to_string(d1 - d0) + " drafts)");
    expect(shorter && s1.spec_drafts > s0.spec_drafts && per_step <= 2, who + "at most 2 drafts a request and step (" + std::to_string(per_step) + ")");
    expect(full && d2 > s1.spec_draft_tokens && fm.exchange_paused == 0, who + "on again, the drafter drafts");
    expect(c.toks == plain, who + "every reply == the same request without a drafter");
    expect(fm.errors == 0, who + "no slot misuse");
  }
  {  // the prompt's share: a longer stall budget gives longer calls from the next call on
    FakeModel fm(2, 8192, 256, kVocab);
    fm.pf_us_fixed = 2000, fm.pf_us_row = 50;
    core::BatchConfig bc;
    bc.log_interval_s = 0;
    bc.prefix_cache = false;
    bc.prefill_stall_ms = 6;  // 64 rows
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.ignore_eos = true, p.temperature = 0, p.max_tokens = 1 << 20;
    e.submit(1, prompt_of(8, 5), p);
    until([&] { return e.stats().generation_tokens > 0; });
    p.max_tokens = 1;
    e.submit(2, prompt_of(9, 1000), p);
    c.wait(1, 30);
    core::ControlValues v = e.controls()->start;
    v.prefill_stall_ms = 0;  // whole chunks
    e.control(v);
    const bool ok = taken(e);
    e.submit(3, prompt_of(10, 1000), p);
    c.wait(2, 30);
    e.cancel(1);
    c.wait(3, 30);
    e.stop();
    int most_before = 0, most_after = 0, rows = 0;
    for (const auto &call : fm.pf_log) {
      if (call.slot == 0) continue;
      (rows < 1000 ? most_before : most_after) = std::max(rows < 1000 ? most_before : most_after, call.n);
      rows += call.n;
    }
    expect(ok && most_before < 256 && most_after == 256, "controls: prefill_stall_ms takes effect at the next prompt call (" + std::to_string(most_before) + " rows a call, then " + std::to_string(most_after) + ")");
  }
}

// A request paused in host memory keeps its drafts while it waits: drafting switched off meanwhile drops them too, so none
// of them is verified when it comes back.
void test_controls_paused_drafts() {
  const auto until = [](const std::function<bool()> &ok) {
    for (int i = 0; i < 20000 && !ok(); ++i) std::this_thread::sleep_for(std::chrono::microseconds(100));
    return ok();
  };
  constexpr int kRequests = 8, kSlots = 4, kPool = 40, kHost = 256;  // pages of FakeModel::kPage tokens
  constexpr int kPromptTokens[kRequests] = {5, 40, 17, 90, 3, 61, 120, 33};
  FakeModel fm(kSlots, 256, 16, kVocab);
  fm.pool_pages = kPool, fm.host_pages = kHost, fm.snap_cap = 64, fm.depth = 7, fm.rows_max = 32, fm.uneq = true, fm.verify_us = 500;
  core::BatchConfig bc;
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  core::BatchEngine e(fm, bc);
  Collect c;
  e.start(&c);
  for (int i = 0; i < kRequests; ++i) {
    core::SamplingParams p;
    p.temperature = 0, p.ignore_eos = true, p.max_tokens = 60 + 11 * i;
    e.submit(static_cast<uint64_t>(i + 1), prompt_of(i, kPromptTokens[i]), p);
  }
  const bool paused = until([&] { return e.stats().preemptions_paused > 0 && e.stats().waiting > 0; });
  core::ControlValues v = e.controls()->start;
  v.drafting = false;
  e.control(v);
  const bool off = until([&] { const auto s = e.controls(); return s->applied_revision == s->revision; });
  const uint64_t drafted = e.stats().spec_draft_tokens;
  const bool done = c.wait(kRequests, 60);
  e.stop();
  expect(paused && off && done && e.stats().spec_draft_tokens == drafted && fm.errors == 0,
         "controls: drafting off reaches a request paused in host memory (" + std::to_string(e.stats().spec_draft_tokens - drafted) + " drafts verified after it)");
}

// GET and POST /xenithium/v1/control: admins only, unknown while the setting is off; a change is whole or refused with the key
// and the reason.
void test_controls_route(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  const std::string path = "/xenithium/v1/control";
  const auto with = [](bool on) { return [on](xenithium::server::Config &cfg) { cfg.runtime_control = on; }; };
  {
    FakeModel fm(2, 1024, 64, kVocab);
    core::BatchConfig bc;
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Running r;
    start_server(r, e, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, with(false));
    const RawReply got = raw_call(r.srv->port(), "GET", path), unknown = raw_call(r.srv->port(), "GET", "/xenithium/v1/nothing");
    expect(got.status == 404 && got.body == unknown.body && raw_call(r.srv->port(), "POST", path, {}, "{}").status == 404, "control: an unknown path while the setting is off");
  }
  {
    core::StubEngine stub(console_stub(tok, 1, 2));
    Running r;
    start_server(r, stub, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, with(true));
    expect(raw_call(r.srv->port(), "GET", path).status == 409, "control: an engine without controls says so");
  }
  FakeModel fm(2, 1024, 64, kVocab);
  fm.depth = 3;
  core::BatchConfig bc;
  bc.log_interval_s = 0;
  bc.prefill_stall_ms = 100;
  bc.prefill_part_ms = 12;
  core::BatchEngine e(fm, bc);
  Running r;
  start_server(r, e, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, with(true));
  const int port = r.srv->port();
  const auto state = [&] {
    json::Value v;
    json::parse(raw_call(port, "GET", path).body, v);
    return v;
  };
  const auto number = [](const json::Value &v, const char *section, const char *key) {
    const json::Value *k = v.get(section) && v.get(section)->get(key) ? v.get(section)->get(key) : nullptr;
    return !k ? -1.0 : k->is_object() && k->get("value") ? k->get("value")->num : k->is_bool() ? (k->b ? 1.0 : 0.0) : k->num;
  };
  const json::Value first = state();
  expect(number(first, "schedule", "prefill_stall_ms") == 100 && number(first, "schedule", "prefill_part_ms") == 12 && number(first, "speculation", "enabled") == 1 &&
             number(first, "speculation", "limit") == 3 && first.get("expert_exchange")->is_null() && first.get("kv_pool")->is_null() &&
             first.get("unavailable")->get("expert_exchange")->str == "off in the test" && first.get("unavailable")->get("vision_tower"),
         "control: the state has the values, the limits and why a section is null");
  const RawReply set = raw_call(port, "POST", path, {}, R"({"schedule": {"prefill_stall_ms": 40}, "speculation": {"enabled": false, "max_draft_tokens": 2}})");
  json::Value now = state();
  for (int i = 0; i < 1000 && now.get("applied_revision")->num < 1; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1)), now = state();
  expect(set.status == 202 && now.get("applied_revision")->num == 1 && number(now, "schedule", "prefill_stall_ms") == 40 && number(now, "schedule", "prefill_part_ms") == 12 &&
             number(now, "speculation", "enabled") == 0 && number(now, "speculation", "max_draft_tokens") == 2,
         "control: a change is 202, taken by the engine, and leaves what it does not name");
  struct Bad {
    const char *body, *param;
    int status;
  };
  const Bad refused[] = {{"", "", 400},
                         {"[]", "", 400},
                         {"{}", "", 400},
                         {R"({"speed": {"x": 1}})", "speed", 400},
                         {R"({"schedule": {}})", "schedule", 400},
                         {R"({"schedule": {"prefill_rows": 1}})", "schedule.prefill_rows", 400},
                         {R"({"schedule": {"prefill_stall_ms": -1}})", "schedule.prefill_stall_ms", 400},
                         {R"({"schedule": {"prefill_part_ms": "12"}})", "schedule.prefill_part_ms", 400},
                         {R"({"speculation": {"enabled": 1}})", "speculation.enabled", 400},
                         {R"({"speculation": {"max_draft_tokens": 4}})", "speculation.max_draft_tokens", 400},
                         {R"({"speculation": {"max_draft_tokens": 0}})", "speculation.max_draft_tokens", 400},
                         {R"({"speculation": {"max_draft_tokens": 1.5}})", "speculation.max_draft_tokens", 400},
                         {R"({"expert_exchange": {"paused": true}})", "expert_exchange", 409},
                         {R"({"kv_pool": {"tokens": 1}})", "kv_pool", 409},
                         {R"({"schedule": {"prefill_stall_ms": 7}, "expert_exchange": {"paused": true}})", "expert_exchange", 409}};
  std::string wrong;
  for (const Bad &b : refused) {
    const RawReply got = raw_call(port, "POST", path, {}, b.body);
    json::Value v;
    const bool parsed = json::parse(got.body, v) && v.get("error");
    const json::Value *param = parsed ? v.get("error")->get("param") : nullptr;
    if (got.status != b.status || !parsed || (b.param[0] && (!param || param->str != b.param))) wrong += std::string(b.body) + " -> " + std::to_string(got.status) + " " + got.body + "; ";
  }
  const json::Value after = state();
  expect(wrong.empty(), "control: what is wrong gets 400, what this server lacks 409, both with the key " + wrong);
  expect(after.get("revision")->num == 1 && number(after, "schedule", "prefill_stall_ms") == 40, "control: a refused body changes nothing, the good half neither");
  raw_call(port, "POST", path, {}, R"({"schedule": {"prefill_stall_ms": null}, "speculation": {"enabled": true, "max_draft_tokens": null}})");
  const json::Value back = state();
  expect(number(back, "schedule", "prefill_stall_ms") == 100 && number(back, "speculation", "enabled") == 1 && number(back, "speculation", "max_draft_tokens") == 3,
         "control: null goes back to the start's values");
  expect(raw_call(port, "GET", path, "X-Forwarded-For: 192.168.0.7\r\n").status == 401 &&
             raw_call(port, "POST", path, "Origin: https://example.com\r\n", R"({"speculation": {"enabled": false}})").status == 401 && raw_call(port, "PUT", path, {}, "{}").status == 405 &&
             number(state(), "speculation", "enabled") == 1,
         "control: neither a relayed client nor a web page reads or changes it; another method is 405");
}

// Wrong bearer tokens: past five from one address, its next tries get 429 with Retry-After and are not judged (the
// right admin token or key included), so neither can be guessed at line rate; the wait ends with time and a right token
// starts the address over. A wrong token that costs nothing (a program of this machine, an admin anyway) is not
// counted. A request waiting out its address is refused from its head, before a body.
void test_bearer_backoff(const std::string &tokdir) {
  namespace util = xenithium::util;
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  const std::string admin_token = "admin-secret-for-the-backoff";
  const std::string right = "Authorization: Bearer " + admin_token + "\r\n", wrong = "Authorization: Bearer not-the-admin-token\r\n";
  constexpr int kFree = util::BackoffLimits{}.free_attempts;
  {
    core::StubEngine stub(console_stub(tok, 1, 2));
    Running r;
    start_server(r, stub, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [&](xenithium::server::Config &cfg) {
      cfg.admin_token = admin_token;
      cfg.loopback_admin = false;  // the loopback caller is a client like any other: only the token makes an admin
    });
    const int port = r.srv->port();
    std::string seen;
    for (int i = 0; i < kFree; ++i) seen += std::to_string(raw_call(port, "GET", "/xenithium/v1/requests", wrong).status) + " ";
    const RawReply held = raw_call(port, "GET", "/xenithium/v1/requests", right);
    expect(seen == "401 401 401 401 401 " && held.status == 429 && held.head.find("Retry-After: ") != std::string::npos,
           "bearer backoff: five wrong admin tokens are refused, then even the right one waits (" + seen + "then " + std::to_string(held.status) + ")");
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    const int after = raw_call(port, "GET", "/xenithium/v1/requests", right).status;
    const int fresh = raw_call(port, "GET", "/xenithium/v1/requests", wrong).status;
    expect(after == 200 && fresh == 401, "bearer backoff: the wait ends with time; a right token starts the address over (" + std::to_string(after) + ", " +
                                             std::to_string(fresh) + ")");
    // A proxy on this machine relays its clients from loopback: their wrong tokens wait apart from direct callers.
    const std::string via = "X-Forwarded-For: 192.0.2.7\r\n";
    for (int i = 0; i < kFree; ++i) raw_call(port, "GET", "/xenithium/v1/requests", wrong + via);
    const int relayed = raw_call(port, "GET", "/xenithium/v1/requests", right + via).status;
    const int direct = raw_call(port, "GET", "/xenithium/v1/requests", right).status;
    expect(relayed == 429 && direct == 200, "bearer backoff: wrong tokens a proxy on this machine relayed make its clients wait, not direct callers (" +
                                                std::to_string(relayed) + ", " + std::to_string(direct) + ")");
    // The events stream refuses a wrong token instead of serving it as a caller without one, so a client holding a
    // stale token learns it at once rather than adding wrong tokens against its address with every reconnect. Only
    // the head is read: a stream that is served keeps ticking.
    const auto events_status = [&](const std::string &headers) {
      const int fd = raw_connect(port);
      raw_send(fd, "GET /xenithium/v1/events HTTP/1.1\r\nHost: 127.0.0.1\r\n" + headers + "\r\n");
      const std::string head = read_within(fd, 2000);
      ::close(fd);
      return head.starts_with("HTTP/1.1 ") ? std::atoi(head.c_str() + 9) : 0;
    };
    const int events_wrong = events_status(wrong);
    const int events_none = events_status({});
    expect(events_wrong == 401 && events_none == 200, "bearer backoff: a wrong token on the events stream gets 401, no token the stream (" +
                                                          std::to_string(events_wrong) + ", " + std::to_string(events_none) + ")");
  }
  {
    const std::filesystem::path file = std::filesystem::path(tokdir) / "keys-backoff.json";
    std::ofstream(file) << "{\"format\":\"xenithium.keys/1\",\"require\":true,\"keys\":[{\"id\":\"key:1\",\"name\":\"runner\",\"sha256\":\""
                        << util::sha256_hex("xen-key-backoff-one") << "\",\"enabled\":true,\"created_at_ms\":0}]}";
    core::StubEngine stub(console_stub(tok, 1, 2));
    Running r;
    start_server(r, stub, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [&](xenithium::server::Config &cfg) { cfg.api_keys_file = file.string(); });
    const int port = r.srv->port();
    for (int i = 0; i < 2 * kFree; ++i) raw_call(port, "GET", "/xenithium/v1/requests", wrong);
    const int local_admin = raw_call(port, "GET", "/xenithium/v1/requests", wrong).status;
    expect(local_admin == 200, "bearer backoff: a program of this machine sending a stale token to an admin route is an admin anyway, not counted (" +
                                   std::to_string(local_admin) + ")");
    const std::string body = kChatBody + ",\"max_tokens\":3}";
    std::string seen;
    for (int i = 0; i < kFree; ++i) seen += std::to_string(raw_call(port, "POST", "/v1/chat/completions", wrong, body).status) + " ";
    const int fd = raw_connect(port);
    raw_send(fd, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer xen-key-backoff-one\r\nContent-Type: application/json\r\n"
                 "Content-Length: 10000000\r\n\r\n{\"messages\":");
    const std::string early = read_within(fd, 2000);
    ::close(fd);
    expect(seen == "401 401 401 401 401 " && early.starts_with("HTTP/1.1 429") && early.find("Retry-After: ") != std::string::npos,
           "bearer backoff: with keys required five wrong keys, then the right key waits, refused from its head (" + seen + "then '" +
               early.substr(0, 12) + "')");
  }
}

// A Messages stream's message_start reports the prompt's cache share, as its message_delta does.
void test_messages_cache_share(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode("ok");
  sc.script.push_back(tok.token_id("<|im_end|>"));
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.slots = 2;
  sc.prefix_cache = true;
  core::StubEngine stub(sc);
  Running r;
  start_server(r, stub, tok, chat.get());
  const std::string body = "{\"max_tokens\":8,\"stream\":true,\"system\":\"a long and stable system prompt for the cache\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}";
  xenithium::http::request("POST", r.base + "/v1/messages", body, 30);
  const auto res = xenithium::http::request("POST", r.base + "/v1/messages", body, 30);
  long long start_cached = -1, start_input = -1, end_cached = -2, end_input = -2;
  for (const auto &[type, e] : sse_events(res.body)) {
    const json::Value *u = nullptr;
    if (type == "message_start")
      if (const json::Value *m = e.get_object("message")) u = m->get_object("usage");
    if (type == "message_delta") u = e.get_object("usage");
    if (!u || !u->get("cache_read_input_tokens") || !u->get("input_tokens")) continue;
    (type == "message_start" ? start_cached : end_cached) = static_cast<long long>(u->get("cache_read_input_tokens")->num);
    (type == "message_start" ? start_input : end_input) = static_cast<long long>(u->get("input_tokens")->num);
  }
  expect(start_cached > 0 && start_cached == end_cached && start_input == end_input,
         "server: /v1/messages stream: message_start reports the cache share message_delta reports (" + std::to_string(start_input) + "+" +
             std::to_string(start_cached) + " / " + std::to_string(end_input) + "+" + std::to_string(end_cached) + ")");
}

// output_config.effort sets the reasoning level of a format that has levels (qwen4), only where thinking stays on.
void test_messages_effort(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen4");
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode("ok");
  sc.script.push_back(tok.token_id("<|im_end|>"));
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.slots = 2;
  core::StubEngine stub(sc);
  RecEngine rec(stub);
  Running r;
  start_server(r, rec, tok, chat.get());
  auto level = [&](const std::string &extra) {
    int st = 0;
    post(r.base + "/v1/messages", "{\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]" + extra + "}", &st);
    std::lock_guard<std::mutex> lk(rec.mu);
    std::string s;
    if (!rec.got.empty())
      for (int32_t t : rec.got.back().first) tok.decode_piece(t, s, false);
    const size_t at = s.find("Reasoning effort is set to ");
    return std::to_string(st) + " " + (at == std::string::npos ? std::string("?") : s.substr(at + 27, s.find('.', at) - at - 27));
  };
  const std::string none = level(""), low = level(",\"output_config\":{\"effort\":\"low\"}"), medium = level(",\"output_config\":{\"effort\":\"medium\"}"),
                    max = level(",\"output_config\":{\"effort\":\"max\"}"),
                    off = level(",\"thinking\":{\"type\":\"disabled\"},\"output_config\":{\"effort\":\"high\"}");
  expect(none == "200 high" && low == "200 low" && medium == "200 high" && max == "200 xhigh" && off == "200 off",
         "server: /v1/messages: output_config.effort sets qwen4's reasoning level, not over thinking turned off (" + none + ", " + low + ", " + medium + ", " +
             max + ", " + off + ")");
}

// The Messages routes answer the refusals made before a request is read in the API's envelope too: a missing key with
// keys required, a draining server. count_tokens still counts while the server drains.
void test_messages_errors(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  const std::filesystem::path file = std::filesystem::path(tokdir) / "keys-messages.json";
  std::ofstream(file) << "{\"format\":\"xenithium.keys/1\",\"require\":true,\"keys\":[{\"id\":\"key:1\",\"name\":\"claude\",\"sha256\":\""
                      << xenithium::util::sha256_hex("xen-key-messages") << "\",\"enabled\":true,\"created_at_ms\":0}]}";
  core::StubEngine stub(console_stub(tok, 1, 2));
  Running r;
  start_server(r, stub, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [&](xenithium::server::Config &cfg) { cfg.api_keys_file = file.string(); });
  const int port = r.srv->port();
  const std::string body = "{\"max_tokens\":3,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}", key = "x-api-key: xen-key-messages\r\n";
  auto envelope = [](const RawReply &x) {
    json::Value v;
    if (!json::parse(x.body, v) || !v.is_object()) return std::to_string(x.status) + " not json";
    const json::Value *e = v.get_object("error");
    const std::string *t = v.get_string("type"), *et = e ? e->get_string("type") : nullptr;
    return std::to_string(x.status) + " " + (t ? *t : std::string("-")) + "/" + (et ? *et : std::string("-"));
  };
  const std::string missing = envelope(raw_call(port, "POST", "/v1/messages", {}, body));
  const int served = raw_call(port, "POST", "/v1/messages", key, body).status;
  const int drain = raw_call(port, "POST", "/xenithium/v1/drain", {}, "{}").status;
  const std::string draining = envelope(raw_call(port, "POST", "/v1/messages", key, body));
  const int counted = raw_call(port, "POST", "/v1/messages/count_tokens", key, body).status;
  expect(missing == "401 error/authentication_error" && served == 200 && drain == 202 && draining == "503 error/overloaded_error" && counted == 200,
         "server: /v1/messages: a missing key and a draining server answer in the API's envelope; count_tokens counts while draining (" + missing + ", " +
             std::to_string(served) + ", " + std::to_string(drain) + ", " + draining + ", " + std::to_string(counted) + ")");
}

// XEN_MAX_QUEUE=auto (the shipped default): the server sets the limit at listen to 8 waiting requests per slot of its
// engine, at least 32; 0 stays unlimited and a number stays itself.
void test_queue_auto(const std::string &tokdir) {
  namespace srv = xenithium::server;
  static_assert(srv::queue_limit_of(srv::kMaxQueueAuto, 16) == 128 && srv::queue_limit_of(srv::kMaxQueueAuto, 2) == 32 &&
                srv::queue_limit_of(srv::kMaxQueueAuto, 0) == 0 && srv::queue_limit_of(0, 4) == 0 && srv::queue_limit_of(5, 4) == 5);
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubEngine stub(console_stub(tok, 1, 8));
  Running r;
  start_server(r, stub, tok, chat.get(), srv::kMaxQueueAuto);
  const json::Value v = json_of(raw_call(r.srv->port(), "GET", "/xenithium/v1/status"));
  expect(num_at(v, {"slots"}) == 8 && num_at(v, {"queue", "limit"}) == 8 * srv::kQueuedPerSlot,
         "queue: auto on 8 slots is 64 waiting requests (" + std::to_string(num_at(v, {"queue", "limit"})) + ")");
}

// The drain endpoint: 202 with the deadline, new generation requests 503 + Retry-After, the running one finishes, a
// second call keeps the deadline, the events stream says draining and then idle; bad bodies 400.
void test_drain(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubEngine stub(console_stub(tok, 20, 2));
  Running r;
  start_server(r, stub, tok, chat.get());
  const int port = r.srv->port();
  const RawReply bad = raw_call(port, "POST", "/xenithium/v1/drain", {}, "{\"timeout_s\":0}");
  const RawReply bad_json = raw_call(port, "POST", "/xenithium/v1/drain", {}, "[1]");
  const RawReply get = raw_call(port, "GET", "/xenithium/v1/drain");
  expect(bad.status == 400 && str_at(json_of(bad), {"error", "param"}) == "timeout_s" && bad_json.status == 400 && get.status == 405,
         "console: drain refuses a timeout outside [1, 3600], a body that is not an object, and GET");
  const int fd = open_events(port, "?interval_ms=250");
  int running_status = 0;
  std::thread running([&] { running_status = raw_call(port, "POST", "/v1/chat/completions", {}, kChatBody + ",\"max_tokens\":120}").status; });
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  const RawReply d1 = raw_call(port, "POST", "/xenithium/v1/drain", {}, "{\"timeout_s\":5}");
  const RawReply refused = raw_call(port, "POST", "/v1/chat/completions", {}, kChatBody + ",\"max_tokens\":3}");
  const RawReply d2 = raw_call(port, "POST", "/xenithium/v1/drain", {}, "{\"timeout_s\":60}");
  running.join();
  const SseRead s = read_sse(fd, 1500);
  ::close(fd);
  const json::Value v1 = json_of(d1), v2 = json_of(d2);
  expect(d1.status == 202 && str_at(v1, {"schema"}) == "xenithium.drain/1" && str_at(v1, {"state"}) == "draining" && num_at(v1, {"running"}) >= 0 &&
             d2.status == 202 && num_at(v2, {"deadline_at_ms"}) == num_at(v1, {"deadline_at_ms"}),
         "console: drain answers 202 with its deadline; a second call keeps the first deadline");
  expect(refused.status == 503 && refused.head.find("Retry-After: ") != std::string::npos && running_status == 200,
         "console: while draining a new request gets 503 with Retry-After, the running one finishes (" + std::to_string(refused.status) + ", " +
             std::to_string(running_status) + ")");
  std::vector<std::string> states;
  for (const auto &[name, data] : s.events)
    if (name == "state") states.push_back(str_at(data, {"state"}) + (data.get("idle") && data.get("idle")->b ? "+idle" : ""));
  std::string list;
  for (const auto &x : states) list += x + " ";
  expect(states.size() == 3 && states[0] == "serving" && states[1] == "draining" && states[2] == "draining+idle",
         "console: the events stream says serving, draining, then idle once the last request finished (" + list + ")");
  const json::Value st = json_of(raw_call(port, "GET", "/xenithium/v1/status"));
  expect(str_at(st, {"state"}) == "draining", "console: status says draining");
}

// vLLM's runtime control (--enable-runtime-control): off, the routes are 404; on, GET /runtime_control reads the pool, POST
// /runtime_control/kv.resize and kv.fit hand the ask to the engine and answer what it did (409 with the reason on a refusal),
// a bad body is 400, and /metrics carries vllm:num_gpu_blocks of the live pool.
struct ResizeEngine final : core::Engine {
  explicit ResizeEngine(core::StubEngine &s) : stub(s) {}
  core::StubEngine &stub;
  std::mutex mu;
  std::vector<xenithium::memory::KvResizeAsk> asks;
  xenithium::memory::KvResizeResult next;
  // the drafter (spec.set): drafter = false is an engine started without one (the base class refuses); else its asks are kept
  // and it answers spec_next
  bool drafter = true;
  std::vector<core::Engine::SpecAsk> spec_asks;
  core::Engine::SpecResult spec_next;
  // the other verbs (runtime_set): the asks are kept, every one is answered ctl_next; ctl_params are what the engine lists (none: it has no such verbs)
  std::vector<std::pair<std::string, core::CtlArgs>> ctl_asks;
  core::CtlResult ctl_next;
  std::vector<core::CtlParam> ctl_params;
  core::CtlResult runtime_set(const std::string &verb, const core::CtlArgs &a) override {
    if (ctl_params.empty()) return core::Engine::runtime_set(verb, a);
    std::lock_guard<std::mutex> lk(mu);
    ctl_asks.emplace_back(verb, a);
    return ctl_next;
  }
  std::vector<core::CtlParam> runtime_params() const override { return ctl_params; }
  // the vision tower (tower.set / promote / demote): tower = false is an engine without a dynamic one (the base class refuses); else its asks
  // are kept and it answers tower_next
  bool tower = false;
  std::vector<core::Engine::TowerAsk> tower_asks;
  core::Engine::TowerResult tower_next;
  void start(core::EventSink *sink) override { stub.start(sink); }
  void stop() override { stub.stop(); }
  void submit(uint64_t id, std::vector<int32_t> prompt, const core::SamplingParams &p) override { stub.submit(id, std::move(prompt), p); }
  void cancel(uint64_t id) override { stub.cancel(id); }
  core::Stats stats() const override {
    core::Stats st = stub.stats();
    st.kv_pool_tokens = 1024 * 64, st.kv_used_tokens = 100 * 64, st.kv_cached_free_tokens = 20 * 64, st.kv_committed_bytes = 12345;
    st.kv_resize_grows = 2, st.kv_resize_shrinks = 1, st.kv_resize_refusals = 3;
    if (tower) {
      st.tower.present = true, st.tower.place = "host", st.tower.policy = "dynamic", st.tower.demote_idle_s = 1800, st.tower.card_reserve_mib = 128;
      st.tower.bytes_per_card = 1000ull << 20, st.tower.host_bytes = 900ull << 20, st.tower.promotions = 3, st.tower.demotions = 2, st.tower.failed_promotions = 1;
      st.tower.encode = "host", st.tower.host_threads = 4, st.tower.host_weight_bytes = 1800ull << 20;
    }
    if (drafter) {
      st.spec_depth_max = 4, st.spec_tokens_now = 4;
      st.spec_drafts = 10, st.spec_draft_tokens = 30, st.spec_accepted_tokens = 15;
      for (int i = 0; i < 3; ++i) st.spec_drafted_at[i] = 10;
      st.spec_accepted_at[0] = 9, st.spec_accepted_at[1] = 5, st.spec_accepted_at[2] = 1;
    }
    return st;
  }
  core::Engine::SpecResult spec_set(const core::Engine::SpecAsk &a) override {
    if (!drafter) return core::Engine::spec_set(a);
    std::lock_guard<std::mutex> lk(mu);
    spec_asks.push_back(a);
    return spec_next;
  }
  core::Engine::TowerResult tower_op(const core::Engine::TowerAsk &a) override {
    if (!tower) return core::Engine::tower_op(a);
    std::lock_guard<std::mutex> lk(mu);
    tower_asks.push_back(a);
    return tower_next;
  }
  const core::ModelInfo &model() const override { return stub.model(); }
  bool ready() const override { return stub.ready(); }
  xenithium::memory::KvResizeResult kv_resize(const xenithium::memory::KvResizeAsk &a) override {
    std::lock_guard<std::mutex> lk(mu);
    asks.push_back(a);
    return next;
  }
};

void test_runtime_control(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  {
    core::StubEngine stub(console_stub(tok, 1, 2));
    ResizeEngine eng(stub);
    Running r;
    start_server(r, eng, tok, chat.get());
    const int port = r.srv->port();
    expect(raw_call(port, "GET", "/runtime_control").status == 404 && raw_call(port, "POST", "/runtime_control/kv.resize", {}, "{\"blocks\":64}").status == 404 && eng.asks.empty(),
           "runtime control: without --enable-runtime-control the routes are 404 and the engine is never asked");
  }
  core::StubEngine stub(console_stub(tok, 1, 2));
  ResizeEngine eng(stub);
  Running r;
  start_server(r, eng, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [](xenithium::server::Config &cfg) { cfg.enable_runtime_control = true; });
  const int port = r.srv->port();
  const json::Value g = json_of(raw_call(port, "GET", "/runtime_control"));
  expect(str_at(g, {"schema"}) == "xenithium.runtime_control/1" && num_at(g, {"kv", "blocks"}) == 1024 && num_at(g, {"kv", "blocks_used"}) == 80 && num_at(g, {"kv", "blocks_cached_free"}) == 20 &&
             num_at(g, {"kv", "blocks_free"}) == 924 && num_at(g, {"kv", "committed_bytes_per_card"}) == 12345 && num_at(g, {"kv", "resizes_refused"}) == 3,
         "runtime control: GET reads the pool (blocks 1024, 80 held by requests, 20 parked, 924 free)");
  expect(raw_call(port, "POST", "/runtime_control").status == 405 && raw_call(port, "GET", "/runtime_control/kv.resize").status == 405 && raw_call(port, "GET", "/runtime_control/nope").status == 404,
         "runtime control: wrong methods are 405, an unknown verb 404");
  expect(raw_call(port, "POST", "/runtime_control/kv.resize", {}, "{}").status == 400 && raw_call(port, "POST", "/runtime_control/kv.resize", {}, "{\"blocks\":0}").status == 400 &&
             raw_call(port, "POST", "/runtime_control/kv.resize", {}, "{\"blocks\":1.5}").status == 400 && raw_call(port, "POST", "/runtime_control/kv.resize", {}, "{\"blocks\":8,\"partial\":\"yes\"}").status == 400 &&
             raw_call(port, "POST", "/runtime_control/kv.resize", {}, "[1]").status == 400 && eng.asks.empty(),
         "runtime control: kv.resize needs blocks >= 1 as an integer, booleans as booleans, an object body: else 400, the engine not asked");
  eng.next.ok = true, eng.next.verdict = "shrink", eng.next.blocks_before = 1024, eng.next.blocks_after = 768, eng.next.released_bytes = 1 << 30, eng.next.evicted_parked = 2;
  RawReply ok = raw_call(port, "POST", "/runtime_control/kv.resize", {}, "{\"blocks\":768,\"partial\":true,\"evict_parked\":true}");
  json::Value v = json_of(ok);
  expect(ok.status == 200 && eng.asks.size() == 1 && eng.asks[0].kind == xenithium::memory::KvResizeAsk::Kind::blocks && eng.asks[0].blocks == 768 && eng.asks[0].partial && eng.asks[0].evict_parked &&
             str_at(v, {"verdict"}) == "shrink" && num_at(v, {"blocks_after"}) == 768 && num_at(v, {"released_bytes_per_card"}) == (1 << 30) && num_at(v, {"parked_dropped"}) == 2,
         "runtime control: kv.resize hands blocks, partial and evict_parked to the engine and answers what it did (200)");
  eng.next = {};
  eng.next.reason = "pages up to block 900 are held";
  eng.next.blocks_before = eng.next.blocks_after = 1024;
  RawReply no = raw_call(port, "POST", "/runtime_control/kv.resize", {}, "{\"blocks\":256}");
  v = json_of(no);
  expect(no.status == 409 && str_at(v, {"verdict"}) == "refused" && str_at(v, {"reason"}).find("held") != std::string::npos && !v.get("ok")->b, "runtime control: a refusal is 409 with the reason");
  eng.next = {};
  eng.next.ok = true, eng.next.verdict = "grow", eng.next.blocks_before = 768, eng.next.blocks_after = 1500;
  RawReply fit = raw_call(port, "POST", "/runtime_control/kv.fit");
  expect(fit.status == 200 && eng.asks.size() == 3 && eng.asks[2].kind == xenithium::memory::KvResizeAsk::Kind::fit && num_at(json_of(fit), {"blocks_after"}) == 1500,
         "runtime control: kv.fit with no body asks the engine for a fit");
  const auto m = xenithium::http::request("GET", "http://127.0.0.1:" + std::to_string(port) + "/metrics", "", 10);
  expect(m.body.find("vllm:num_gpu_blocks{model_name=") != std::string::npos && m.body.find("} 1024\n") != std::string::npos &&
             m.body.find("xenithium:kv_pool_committed_bytes") != std::string::npos && m.body.find("xenithium:kv_pool_grows_total") != std::string::npos &&
             m.body.find("xenithium:kv_pool_shrinks_total") != std::string::npos && m.body.find("xenithium:kv_resize_refusals_total") != std::string::npos,
         "runtime control: /metrics has vllm:num_gpu_blocks (the live pool, 1024) and the pool's resize counters");
}

// 4 slots over the fake drafter model (depth 3, 8 rows): requests run through spec_set's state; the ones in `opt_out` do not take drafts.
struct SpecRig {
  static constexpr int kLens[4] = {5, 11, 23, 40};
  FakeModel fm;
  core::BatchConfig bc;
  std::unique_ptr<core::BatchEngine> e;
  Collect c;
  explicit SpecRig(bool uneq) : fm(4, 4096, 16, kVocab) {
    fm.depth = 3;
    fm.rows_max = 8;
    fm.uneq = uneq;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    e = std::make_unique<core::BatchEngine>(fm, bc);
    e->start(&c);
  }
  ~SpecRig() { e->stop(); }
  // 4 requests, ids base..base+3; waits until `total` have finished in all
  void run(uint64_t base, const std::vector<int> &opt_out, size_t total) {
    for (int i = 0; i < 4; ++i) {
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 90;
      p.ignore_eos = true;
      p.speculative = std::find(opt_out.begin(), opt_out.end(), i) == opt_out.end();
      e->submit(base + static_cast<uint64_t>(i), prompt_of(i, kLens[i]), p);
    }
    c.wait(total);
  }
  bool same(uint64_t base, const std::vector<std::vector<int32_t>> &solo) {
    bool eq = true;
    for (int i = 0; i < 4; ++i) eq &= c.toks[base + static_cast<uint64_t>(i)] == solo[static_cast<size_t>(i)];
    return eq;
  }
};

// The drafter's runtime state (BatchEngine::spec_set, the step thread's per-step read) over the fake drafter model: off = no drafts
// and the same tokens, on again drafts at once, a lower depth drafts shallower, a number above the start one is refused, a request
// that opted out is not drafted for (in a batch where the others draft, with unequal segments), and a switch mid-run changes nothing
// but the speed. Every output equals the request alone on a plain engine, token for token.
void test_spec_control() {
  const int V = kVocab;
  auto plain = [&](int seed, int len, int max_tokens) {
    FakeModel fm(1, 4096, 16, V);
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams p;
    p.temperature = 0;
    p.max_tokens = max_tokens;
    p.ignore_eos = true;
    e.submit(1, prompt_of(seed, len), p);
    c.wait(1);
    e.stop();
    return c.toks[1];
  };
  const int lens[4] = {5, 11, 23, 40};  // (SpecRig's requests)
  std::vector<std::vector<int32_t>> solo;
  for (int i = 0; i < 4; ++i) solo.push_back(plain(i, lens[i], 90));
  {
    SpecRig r(false);
    expect(r.e->stats().spec_tokens_now == 3 && r.e->stats().spec_depth_max == 3, "spec control: a drafter of 3 starts at 3 tokens a step");
    r.run(100, {}, 4);
    const uint64_t drafts_on = r.e->stats().spec_drafts;
    expect(r.same(100, solo) && drafts_on > 0 && r.fm.errors == 0, "spec control: drafting on: the requests == each alone, " + std::to_string(drafts_on) + " drafting steps");
    core::Engine::SpecAsk off;
    off.enabled = false;
    const auto o = r.e->spec_set(off);
    expect(o.ok && o.tokens_before == 3 && o.tokens_after == 0 && o.tokens_max == 3 && r.e->stats().spec_tokens_now == 0, "spec control: off answers 3 -> 0 tokens");
    const int one_row = r.fm.one_row_verifies, verifies = r.fm.verifies;
    r.run(200, {}, 8);
    expect(r.same(200, solo) && r.e->stats().spec_drafts == drafts_on && r.fm.errors == 0 && r.fm.verifies > verifies && r.fm.one_row_verifies - one_row == r.fm.verifies - verifies,
           "spec control: off: the same tokens, no draft verified (" + std::to_string(r.fm.verifies - verifies) + " steps, all one row), the drafter stays loaded");
    core::Engine::SpecAsk on;
    on.enabled = true;
    const auto n = r.e->spec_set(on);
    expect(n.ok && n.tokens_before == 0 && n.tokens_after == 3, "spec control: on restores the 3 tokens");
    r.run(300, {}, 12);
    expect(r.same(300, solo) && r.e->stats().spec_drafts > drafts_on && r.fm.errors == 0, "spec control: on again drafts at once, the same tokens");
    core::Engine::SpecAsk two;
    two.tokens = 1;
    const auto t1 = r.e->spec_set(two);
    const uint64_t d0 = r.e->stats().spec_drafts, dt0 = r.e->stats().spec_draft_tokens;
    r.run(400, {}, 16);
    const uint64_t dd = r.e->stats().spec_drafts - d0, dtt = r.e->stats().spec_draft_tokens - dt0;
    expect(t1.ok && t1.tokens_after == 1 && r.same(400, solo) && dd > 0 && dtt <= dd && r.fm.errors == 0,
           "spec control: 1 token a step: drafts one token at most (" + std::to_string(dtt) + " tokens over " + std::to_string(dd) + " drafting steps), the same tokens");
    core::Engine::SpecAsk above;
    above.tokens = 4;
    const auto ab = r.e->spec_set(above);
    core::Engine::SpecAsk neg;
    neg.tokens = -1;
    const auto ng = r.e->spec_set(neg);
    expect(!ab.ok && ab.restart_required && ab.reason.find("above 3") != std::string::npos && !ng.ok && r.e->stats().spec_tokens_now == 1,
           "spec control: a number above the start one is refused (restart), a negative one too, the state stays");
    core::Engine::SpecAsk reset;
    reset.reset_stats = true;
    const uint64_t before_reset = r.e->stats().spec_drafts;
    const auto rs = r.e->spec_set(reset);
    const core::Stats st = r.e->stats();
    expect(rs.ok && rs.stats_reset && st.spec_mark.drafts == before_reset && st.spec_drafts == before_reset && st.spec_tokens_now == 1,
           "spec control: reset_stats marks the readout and leaves the monotonic counters");
  }
  {  // a request that opts out: not drafted for, beside drafting ones in the same steps (unequal segments)
    SpecRig r(true);
    r.run(100, {0, 1, 2, 3}, 4);
    expect(r.same(100, solo) && r.e->stats().spec_drafts == 0 && r.fm.errors == 0, "spec control: every request opted out: the same tokens, nothing drafted");
    const uint64_t d0 = r.e->stats().spec_drafts;
    const int het0 = r.fm.het_verifies;
    r.run(200, {1, 3}, 8);
    expect(r.same(200, solo) && r.e->stats().spec_drafts > d0 && r.fm.het_verifies > het0 && r.fm.errors == 0,
           "spec control: two of four opt out: the others draft in the same steps (" + std::to_string(r.fm.het_verifies - het0) + " unequal verifies), every request == alone");
  }
  {  // equal segments: an opted-out request holds the batch to one row while it is in it; still the same tokens
    SpecRig r(false);
    r.run(100, {2}, 4);
    expect(r.same(100, solo) && r.fm.errors == 0, "spec control: one request opted out on equal segments: the same tokens");
  }
  {  // a switch while requests run: off, then on, then a lower depth, between steps; output unchanged
    FakeModel fm(4, 4096, 16, V);
    fm.depth = 3;
    fm.rows_max = 8;
    fm.verify_us = 400;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    for (int i = 0; i < 4; ++i) {
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 90;
      p.ignore_eos = true;
      e.submit(static_cast<uint64_t>(100 + i), prompt_of(i, lens[i]), p);
    }
    bool ok = true;
    for (int step = 0; step < 6; ++step) {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      core::Engine::SpecAsk a;
      if (step % 3 == 0) a.enabled = false;
      else if (step % 3 == 1) a.enabled = true;
      else a.tokens = 2;
      ok &= e.spec_set(a).ok;
    }
    core::Engine::SpecAsk back;
    back.enabled = true;
    back.tokens = 3;
    e.spec_set(back);
    ok &= c.wait(4);
    e.stop();
    bool eq = true;
    for (int i = 0; i < 4; ++i) eq &= c.toks[static_cast<uint64_t>(100 + i)] == solo[static_cast<size_t>(i)];
    expect(ok && eq && fm.errors == 0, "spec control: off, on and a lower depth while requests run: every request == alone, token for token");
  }
  {  // no drafter: refused with the restart reason
    FakeModel fm(1, 4096, 16, V);
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    core::Engine::SpecAsk a;
    a.enabled = false;
    const auto r = e.spec_set(a);
    expect(!r.ok && r.restart_required && r.reason.find("no drafter") != std::string::npos, "spec control: an engine without a drafter refuses spec.set");
  }
}

// The routes of the drafter: POST /runtime_control/spec.set hands the body to the engine, GET /runtime_control reads the drafter
// (state and the acceptance since the last reset), GET /runtime_control/schema lists verbs and parameters; and the request field
// `xen_speculative` reaches the engine as SamplingParams::speculative.
void test_tower_routes(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  {
    core::StubEngine stub(console_stub(tok, 1, 2));
    ResizeEngine eng(stub);
    eng.tower = true;
    Running r;
    start_server(r, eng, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [](xenithium::server::Config &cfg) { cfg.enable_runtime_control = true; });
    const int port = r.srv->port();
    json::Value g = json_of(raw_call(port, "GET", "/runtime_control"));
    expect(bool_at(g, {"tower", "dynamic"}) && str_at(g, {"tower", "policy"}) == "dynamic" && str_at(g, {"tower", "place"}) == "host" && num_at(g, {"tower", "demote_idle_s"}) == 1800 &&
               num_at(g, {"tower", "bytes_per_card"}) == 1000.0 * 1048576 && num_at(g, {"tower", "promotions"}) == 3 && num_at(g, {"tower", "failed_promotions"}) == 1,
           "tower routes: GET /runtime_control reads the tower (dynamic, in host memory, 1000 MiB a card, 3 promotions)");
    expect(str_at(g, {"tower", "encode"}) == "host" && num_at(g, {"tower", "host_threads"}) == 4 && num_at(g, {"tower", "host_weight_bytes"}) == 1800.0 * 1048576,
           "tower routes: GET /runtime_control reads where the images are encoded (host, 4 threads, the fp32 weights' bytes)");
    eng.tower_next.ok = true;
    eng.tower_next.changes["policy"] = {"dynamic", "card"};
    eng.tower_next.changes["demote_idle_s"] = {"1800", "60"};
    RawReply ok = raw_call(port, "POST", "/runtime_control/tower.set", {}, "{\"policy\":\"card\",\"demote_idle_s\":60,\"card_reserve_mib\":256}");
    json::Value v = json_of(ok);
    expect(ok.status == 200 && eng.tower_asks.size() == 1 && eng.tower_asks[0].op == core::Engine::TowerAsk::Op::set && eng.tower_asks[0].policy == "card" &&
               eng.tower_asks[0].demote_idle_s == 60.0 && eng.tower_asks[0].card_reserve_mib == 256 && bool_at(v, {"ok"}) && str_at(v, {"changes", "policy", "1"}) == "card" &&
               bool_at(v, {"tower", "dynamic"}),
           "tower routes: tower.set hands policy, demote_idle_s and card_reserve_mib to the engine and answers the changes (200)");
    expect(raw_call(port, "POST", "/runtime_control/tower.promote").status == 200 && eng.tower_asks.size() == 2 && eng.tower_asks[1].op == core::Engine::TowerAsk::Op::promote &&
               raw_call(port, "POST", "/runtime_control/tower.demote", {}, "{}").status == 200 && eng.tower_asks.size() == 3 && eng.tower_asks[2].op == core::Engine::TowerAsk::Op::demote,
           "tower routes: tower.promote and tower.demote ask the engine (no body needed)");
    const size_t asked = eng.tower_asks.size();
    bool all400 = true;
    for (const char *bad : {"{\"policy\":3}", "{\"host_threads\":0}", "{\"host_threads\":\"4\"}", "{\"host_threads\":1.5}", "{\"demote_idle_s\":-1}", "{\"demote_idle_s\":\"5\"}", "{\"card_reserve_mib\":-2}", "{\"card_reserve_mib\":1.5}", "{\"bogus\":1}", "[1]"})
      all400 &= raw_call(port, "POST", "/runtime_control/tower.set", {}, bad).status == 400;
    all400 &= raw_call(port, "POST", "/runtime_control/tower.promote", {}, "{\"policy\":\"card\"}").status == 400;
    expect(all400 && eng.tower_asks.size() == asked, "tower routes: a wrong type, a negative number, an unknown key or a body on promote / demote is 400, the engine not asked");
    eng.tower_next = {};
    eng.tower_next.ok = true;
    eng.tower_next.changes["policy"] = {"card", "host"};
    eng.tower_next.changes["host_threads"] = {"1", "6"};
    RawReply hostok = raw_call(port, "POST", "/runtime_control/tower.set", {}, "{\"policy\":\"host\",\"host_threads\":6}");
    expect(hostok.status == 200 && eng.tower_asks.back().policy == "host" && eng.tower_asks.back().host_threads == 6 &&
               json_of(hostok).get("changes") && json_of(hostok).get("changes")->get("host_threads"),
           "tower routes: tower.set policy host with host_threads 6 is handed to the engine and answers the changes (200)");
    eng.tower_next = {};
    eng.tower_next.reason = "policy host refused: oneDNN has no CPU engine in this process";
    RawReply no = raw_call(port, "POST", "/runtime_control/tower.set", {}, "{\"policy\":\"host\"}");
    v = json_of(no);
    expect(no.status == 409 && !bool_at(v, {"ok"}) && str_at(v, {"reason"}).find("policy host refused") != std::string::npos, "tower routes: a refusal is 409 with the reason");
    expect(raw_call(port, "GET", "/runtime_control/tower.set").status == 405 && raw_call(port, "GET", "/runtime_control/tower.promote").status == 405, "tower routes: the verbs are POST only");
    const json::Value sc = json_of(raw_call(port, "GET", "/runtime_control/schema"));
    int verbs = 0;
    bool param = false, live = false;
    if (const json::Value *vs = sc.get("verbs"))
      for (const json::Value &x : vs->arr) verbs += str_at(x, {"name"}).rfind("tower.", 0) == 0;
    if (const json::Value *ps = sc.get("params"))
      for (const json::Value &x : ps->arr)
        if (str_at(x, {"name"}) == "tower.policy") param = true, live = bool_at(x, {"live"}) && str_at(x, {"value"}) == "dynamic" && x.get("choices") && x.get("choices")->arr.size() == 3;
    expect(verbs == 3 && param && live, "tower routes: the schema lists tower.set, tower.promote and tower.demote, with tower.policy live (dynamic, choices dynamic / card / host)");
    const auto mt = xenithium::http::request("GET", "http://127.0.0.1:" + std::to_string(port) + "/metrics", "", 10);
    auto val = [&](const std::string &name) {
      const size_t at = mt.body.find("\n" + name + "{");
      if (at == std::string::npos) return -1.0;
      const size_t q = mt.body.find("} ", at);
      return q == std::string::npos ? -1.0 : std::stod(mt.body.substr(q + 2));
    };
    expect(val("xenithium:vision_tower_resident") == 0 && val("xenithium:vision_tower_promotions_total") == 3 && val("xenithium:vision_tower_demotions_total") == 2 &&
               val("xenithium:vision_tower_failed_promotions_total") == 1 && val("xenithium:vision_tower_bytes_per_card") == 1000.0 * 1048576,
           "tower routes: /metrics carries the tower's place and its counters");
    expect(val("xenithium:vision_tower_host_encode") == 1 && val("xenithium:vision_tower_host_threads") == 4 && val("xenithium:vision_tower_host_weight_bytes") == 1800.0 * 1048576,
           "tower routes: /metrics carries the CPU encode's switch, threads and weight bytes");
  }
  {  // an engine without a dynamic tower: the state says so, the verbs are refused (409, restart_required), the schema marks them not live
    core::StubEngine stub(console_stub(tok, 1, 2));
    ResizeEngine eng(stub);
    Running r;
    start_server(r, eng, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [](xenithium::server::Config &cfg) { cfg.enable_runtime_control = true; });
    const int port = r.srv->port();
    expect(!bool_at(json_of(raw_call(port, "GET", "/runtime_control")), {"tower", "dynamic"}), "tower routes: without a dynamic tower GET reports dynamic false");
    RawReply no = raw_call(port, "POST", "/runtime_control/tower.promote");
    const json::Value v = json_of(no);
    expect(no.status == 409 && bool_at(v, {"restart_required"}) && str_at(v, {"reason"}).find("no movable vision tower") != std::string::npos && eng.tower_asks.empty(),
           "tower routes: without a movable tower tower.promote is 409, 'no movable vision tower in this engine'");
    const json::Value sc = json_of(raw_call(port, "GET", "/runtime_control/schema"));
    bool dead = false;
    if (const json::Value *ps = sc.get("params"))
      for (const json::Value &x : ps->arr) dead |= str_at(x, {"name"}) == "tower.policy" && !bool_at(x, {"live"}) && !str_at(x, {"unavailable"}).empty();
    expect(dead, "tower routes: without a dynamic tower the schema marks tower.* not live, with the reason");
  }
  {  // routes off: 404
    core::StubEngine stub(console_stub(tok, 1, 2));
    ResizeEngine eng(stub);
    eng.tower = true;
    Running r;
    start_server(r, eng, tok, chat.get());
    expect(raw_call(r.srv->port(), "POST", "/runtime_control/tower.promote").status == 404 && eng.tower_asks.empty(), "tower routes: without --enable-runtime-control tower.promote is 404");
  }
}

void test_runtime_control_spec(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  {
    core::StubEngine stub(console_stub(tok, 1, 2));
    ResizeEngine eng(stub);
    Running r;
    start_server(r, eng, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [](xenithium::server::Config &cfg) { cfg.enable_runtime_control = true; });
    const int port = r.srv->port();
    json::Value g = json_of(raw_call(port, "GET", "/runtime_control"));
    expect(bool_at(g, {"spec", "drafter"}) && bool_at(g, {"spec", "enabled"}) && num_at(g, {"spec", "num_speculative_tokens"}) == 4 && num_at(g, {"spec", "num_speculative_tokens_max"}) == 4 &&
               num_at(g, {"spec", "acceptance", "drafts"}) == 10 && num_at(g, {"spec", "acceptance", "draft_tokens"}) == 30 && num_at(g, {"spec", "acceptance", "accepted_tokens"}) == 15 &&
               num_at(g, {"spec", "acceptance", "acceptance_rate"}) == 0.5 && num_at(g, {"spec", "acceptance", "mean_acceptance_length"}) == 2.5 &&
               num_at(g, {"spec", "acceptance", "per_position", "0"}) == 0.9,
           "spec routes: GET /runtime_control reads the drafter (4 of 4 tokens, acceptance 15 / 30 over 10 drafts)");
    eng.spec_next.ok = true, eng.spec_next.tokens_before = 4, eng.spec_next.tokens_after = 2, eng.spec_next.tokens_max = 4, eng.spec_next.stats_reset = true;
    RawReply ok = raw_call(port, "POST", "/runtime_control/spec.set", {}, "{\"num_speculative_tokens\":2,\"enabled\":true,\"reset_stats\":true}");
    json::Value v = json_of(ok);
    expect(ok.status == 200 && eng.spec_asks.size() == 1 && eng.spec_asks[0].tokens == 2 && eng.spec_asks[0].enabled == true && eng.spec_asks[0].reset_stats &&
               bool_at(v, {"ok"}) && num_at(v, {"changes", "num_speculative_tokens", "0"}) == 4 && num_at(v, {"changes", "num_speculative_tokens", "1"}) == 2 &&
               str_at(v, {"changes", "acceptance", "1"}) == "reset" && bool_at(v, {"spec", "drafter"}),
           "spec routes: spec.set hands tokens, enabled and reset_stats to the engine and answers the change (200)");
    RawReply off = raw_call(port, "POST", "/runtime_control/spec.set", {}, "{\"enabled\":false}");
    expect(off.status == 200 && eng.spec_asks.size() == 2 && !eng.spec_asks[1].tokens && eng.spec_asks[1].enabled == false && !eng.spec_asks[1].reset_stats, "spec routes: {enabled:false} asks for off only");
    RawReply nobody = raw_call(port, "POST", "/runtime_control/spec.set");
    expect(nobody.status == 200 && eng.spec_asks.size() == 3 && !eng.spec_asks[2].tokens && !eng.spec_asks[2].enabled, "spec routes: no body is an empty ask");
    const size_t asked = eng.spec_asks.size();
    bool all400 = true;
    for (const char *bad : {"{\"num_speculative_tokens\":-1}", "{\"num_speculative_tokens\":1.5}", "{\"num_speculative_tokens\":\"2\"}", "{\"enabled\":\"yes\"}", "{\"reset_stats\":1}",
                            "{\"bogus\":1}", "[1]", "{\"num_speculative_tokens\":99999}"})
      all400 &= raw_call(port, "POST", "/runtime_control/spec.set", {}, bad).status == 400;
    expect(all400 && eng.spec_asks.size() == asked, "spec routes: a malformed body, a negative or fractional number, a wrong type or an unknown key is 400, the engine not asked");
    eng.spec_next = {};
    eng.spec_next.restart_required = true;
    eng.spec_next.reason = "tokens 9 is above 4, the number the drafter's buffers were sized for at start";
    RawReply no = raw_call(port, "POST", "/runtime_control/spec.set", {}, "{\"num_speculative_tokens\":9}");
    v = json_of(no);
    expect(no.status == 409 && !bool_at(v, {"ok"}) && bool_at(v, {"restart_required"}) && str_at(v, {"reason"}).find("above 4") != std::string::npos, "spec routes: a refusal is 409 with the reason and restart_required");
    expect(raw_call(port, "GET", "/runtime_control/spec.set").status == 405 && raw_call(port, "POST", "/runtime_control/schema").status == 405, "spec routes: spec.set is POST only, schema GET only");
    const json::Value sc = json_of(raw_call(port, "GET", "/runtime_control/schema"));
    bool has_verb = false, has_param = false;
    if (const json::Value *vs = sc.get("verbs"))
      for (const json::Value &x : vs->arr) has_verb |= str_at(x, {"name"}) == "spec.set" && x.get("params") && x.get("params")->arr.size() == 3;
    if (const json::Value *ps = sc.get("params"))
      for (const json::Value &x : ps->arr)
        has_param |= str_at(x, {"name"}) == "spec.num_speculative_tokens" && str_at(x, {"verb"}) == "spec.set" && str_at(x, {"key"}) == "num_speculative_tokens" && bool_at(x, {"live"}) &&
                     num_at(x, {"value"}) == 4 && num_at(x, {"max"}) == 4 && num_at(x, {"min"}) == 0;
    bool field = false;
    if (const json::Value *fs = sc.get("request_fields"))
      for (const json::Value &x : fs->arr) field |= str_at(x, {"name"}) == "xen_speculative";
    expect(str_at(sc, {"schema"}) == "xenithium.runtime_control_schema/1" && has_verb && has_param && field && sc.get("profile_sections"),
           "spec routes: GET /runtime_control/schema lists spec.set with its parameters (value now 4, max 4, live) and the xen_speculative request field");
    bool kv = false;
    if (const json::Value *vs = sc.get("verbs"))
      for (const json::Value &x : vs->arr) kv |= str_at(x, {"name"}) == "kv.resize";
    expect(kv, "spec routes: the schema lists the KV verbs too");
  }
  {  // an engine started without a drafter: the state says so, spec.set is refused (409), the schema marks the parameters not live
    core::StubEngine stub(console_stub(tok, 1, 2));
    ResizeEngine eng(stub);
    eng.drafter = false;
    Running r;
    start_server(r, eng, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [](xenithium::server::Config &cfg) { cfg.enable_runtime_control = true; });
    const int port = r.srv->port();
    expect(!bool_at(json_of(raw_call(port, "GET", "/runtime_control")), {"spec", "drafter"}), "spec routes: without a drafter GET reports drafter false");
    RawReply no = raw_call(port, "POST", "/runtime_control/spec.set", {}, "{\"enabled\":false}");
    const json::Value v = json_of(no);
    expect(no.status == 409 && bool_at(v, {"restart_required"}) && str_at(v, {"reason"}).find("no drafter") != std::string::npos && eng.spec_asks.empty(),
           "spec routes: without a drafter spec.set is 409, 'no drafter in this engine'");
    const json::Value sc = json_of(raw_call(port, "GET", "/runtime_control/schema"));
    bool dead = false;
    if (const json::Value *ps = sc.get("params"))
      for (const json::Value &x : ps->arr) dead |= str_at(x, {"name"}) == "spec.enabled" && !bool_at(x, {"live"}) && !str_at(x, {"unavailable"}).empty();
    expect(dead, "spec routes: without a drafter the schema marks spec.* not live, with the reason");
  }
  {  // routes off: 404
    core::StubEngine stub(console_stub(tok, 1, 2));
    ResizeEngine eng(stub);
    Running r;
    start_server(r, eng, tok, chat.get());
    expect(raw_call(r.srv->port(), "POST", "/runtime_control/spec.set", {}, "{}").status == 404 && raw_call(r.srv->port(), "GET", "/runtime_control/schema").status == 404 && eng.spec_asks.empty(),
           "spec routes: without --enable-runtime-control spec.set and the schema are 404");
  }
  // the request's own field
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode("The answer is 4.");
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.slots = 2;
  core::StubEngine stub(sc);
  RecEngine rec(stub);
  Running r;
  start_server(r, rec, tok, chat.get());
  auto ask = [&](const std::string &path, const std::string &body, int &status) {
    size_t before;
    {
      std::lock_guard<std::mutex> lk(rec.mu);
      before = rec.spec.size();
    }
    post(r.base + path, body, &status);
    std::lock_guard<std::mutex> lk(rec.mu);
    return rec.spec.size() == before + 1 ? static_cast<int>(rec.spec.back()) : -1;
  };
  auto chat_body = [](const std::string &extra) { return "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4" + (extra.empty() ? "" : "," + extra) + "}"; };
  int st = 0;
  expect(ask("/v1/chat/completions", chat_body(""), st) == 1 && st == 200, "xen_speculative: absent = the request may be drafted for");
  expect(ask("/v1/chat/completions", chat_body("\"xen_speculative\":false"), st) == 0 && st == 200, "xen_speculative: false opts the request out");
  expect(ask("/v1/chat/completions", chat_body("\"xen_speculative\":true"), st) == 1, "xen_speculative: true");
  expect(ask("/v1/chat/completions", chat_body("\"xen_speculative\":null"), st) == 1, "xen_speculative: null = absent");
  expect(ask("/v1/chat/completions", chat_body("\"vllm_xargs\":{\"xen_speculative\":false}"), st) == 0, "xen_speculative: also inside vllm_xargs");
  expect(ask("/v1/chat/completions", chat_body("\"vllm_xargs\":{\"xen_speculative\":false},\"xen_speculative\":true"), st) == -1 && st == 400, "xen_speculative: both spellings are 400");
  for (const char *bad : {"\"xen_speculative\":\"no\"", "\"xen_speculative\":0", "\"xen_speculative\":[false]", "\"vllm_xargs\":{\"xen_speculative\":1}"})
    expect(ask("/v1/chat/completions", chat_body(bad), st) == -1 && st == 400, std::string("xen_speculative: 400 for ") + bad);
  expect(ask("/v1/completions", "{\"prompt\":\"hello\",\"max_tokens\":4,\"xen_speculative\":false}", st) == 0, "xen_speculative: on /v1/completions");
  {
    int s2 = 0;
    const json::Value v = post(r.base + "/v1/chat/completions", chat_body("\"xen_speculative\":\"no\""), &s2);
    const json::Value *e = v.get_object("error");
    const std::string *param = e ? e->get_string("param") : nullptr;
    expect(s2 == 400 && param && *param == "xen_speculative", "xen_speculative: the 400 names param xen_speculative");
  }
}

// ---- the runtime control's other verbs: the routes (a fake engine that answers what the test sets), then the engine (BatchEngine over FakeModel)

core::CtlParam ctl_test_param(const char *name, const char *verb, core::CtlValue v, double lo = 0, double hi = 1000, const char *type = "int") {
  return core::ctl_param(name, type, verb, "test", std::move(v), "", lo, hi);
}

std::vector<core::CtlParam> ctl_test_params() {
  using core::CtlValue;
  std::vector<core::CtlParam> ps = {
      ctl_test_param("sched.max_num_active_seqs", "sched.set", CtlValue::integer(4), 1, 4),
      ctl_test_param("sched.prefill_stall_ms", "sched.set", CtlValue::real(100), 0, 60000, "float"),
      ctl_test_param("kv.lend_park_s", "kv.set", CtlValue::real(3600), 0, 1e6, "float"),
      ctl_test_param("kv.release_chunk_mib", "kv.set", CtlValue::none(), 0, 1e6, "float"),
      ctl_test_param("eplb.step_interval", "eplb.set", CtlValue::integer(4), 1, 1000),
      ctl_test_param("eplb.paused", "eplb.pause", CtlValue::boolean(false), 0, 0, "bool"),
      ctl_test_param("debug.part", "debug.set", CtlValue::none(), 0, 0, "str"),
      ctl_test_param("defaults.thinking_token_budget", "defaults.set", CtlValue::integer(0), 0, 1 << 20),
  };
  ps[3].live = false, ps[3].restart_reason = "the driver's granule";
  ps.back().start = CtlValue::integer(100);
  return ps;
}

void test_runtime_control_verbs(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  auto on = [](xenithium::server::Config &cfg) { cfg.enable_runtime_control = true; };
  {  // the verbs reach the engine as typed arguments; refusals keep their kind
    core::StubEngine stub(console_stub(tok, 1, 2));
    ResizeEngine eng(stub);
    eng.ctl_params = ctl_test_params();
    eng.ctl_next.ok = true;
    eng.ctl_next.changes.push_back({"max_num_active_seqs", core::CtlValue::integer(4), core::CtlValue::integer(2)});
    Running r;
    start_server(r, eng, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, on);
    const int port = r.srv->port();
    json::Value g = json_of(raw_call(port, "GET", "/runtime_control"));
    expect(num_at(g, {"sched", "max_num_active_seqs"}) == 4 && num_at(g, {"kv", "settings", "lend_park_s"}) == 3600 && g.get("eplb") && !bool_at(g, {"eplb", "enabled"}) &&
               g.get("debug") && g.get("debug")->get("parts") && g.get("defaults") && num_at(g, {"defaults", "now", "thinking_token_budget"}) == 0,
           "verbs: GET /runtime_control reads sched, the kv settings, eplb (off here), debug and the defaults");
    g = json_of(raw_call(port, "GET", "/runtime_control?only=sched,debug"));
    expect(g.get("sched") && g.get("debug") && !g.get("kv") && !g.get("spec") && !g.get("eplb"), "verbs: ?only= keeps the named parts");
    RawReply ok = raw_call(port, "POST", "/runtime_control/sched.set", {}, "{\"max_num_active_seqs\":2,\"prefill_stall_ms\":50.5}");
    json::Value v = json_of(ok);
    bool typed = false;
    {
      std::lock_guard<std::mutex> lk(eng.mu);
      typed = eng.ctl_asks.size() == 1 && eng.ctl_asks[0].first == "sched.set" && eng.ctl_asks[0].second.size() == 2 && eng.ctl_asks[0].second[0].second.is_integer() &&
              eng.ctl_asks[0].second[0].second.i == 2 && eng.ctl_asks[0].second[1].second.kind == core::CtlValue::Kind::real && eng.ctl_asks[0].second[1].second.d == 50.5;
    }
    expect(ok.status == 200 && typed && bool_at(v, {"ok"}) && str_at(v, {"op"}) == "sched.set" && num_at(v, {"changes", "max_num_active_seqs", "1"}) == 2 && v.get("sched"),
           "verbs: sched.set hands integers and fractions to the engine as such, answers the changes and the part (200)");
    expect(raw_call(port, "POST", "/runtime_control/sched.set", {}, "[1]").status == 400 && raw_call(port, "POST", "/runtime_control/sched.set", {}, "{\"a\":{\"b\":1}}").status == 400 &&
               raw_call(port, "POST", "/runtime_control/sched.set", {}, "{\"a\":[1]}").status == 400 && raw_call(port, "GET", "/runtime_control/sched.set").status == 405 &&
               raw_call(port, "POST", "/runtime_control/eplb.nope").status == 404,
           "verbs: a body that is no object or holds an object or array is 400, GET on a set verb 405, an unknown verb 404");
    {
      std::lock_guard<std::mutex> lk(eng.mu);
      expect(eng.ctl_asks.size() == 1, "verbs: a malformed body never reaches the engine");
    }
    eng.ctl_next = core::CtlResult::bad("max_num_active_seqs must be in [1, 4], got 9");
    RawReply bad = raw_call(port, "POST", "/runtime_control/sched.set", {}, "{\"max_num_active_seqs\":9}");
    expect(bad.status == 400 && bad.body.find("[1, 4]") != std::string::npos, "verbs: an ask the engine calls invalid is 400 with its words");
    eng.ctl_next = core::CtlResult::refuse("max_num_active_seqs 9 is above the 4 request slots (--slots)", true);
    v = json_of(raw_call(port, "POST", "/runtime_control/sched.set", {}, "{\"max_num_active_seqs\":9}"));
    RawReply no = raw_call(port, "POST", "/runtime_control/sched.set", {}, "{\"max_num_active_seqs\":9}");
    expect(no.status == 409 && !bool_at(v, {"ok"}) && bool_at(v, {"restart_required"}) && str_at(v, {"reason"}).find("--slots") != std::string::npos,
           "verbs: a refusal is 409 with the reason and restart_required");
    eng.ctl_next = {};
    eng.ctl_next.reason = "an EPLB round is in flight";
    v = json_of(raw_call(port, "POST", "/runtime_control/eplb.pause"));
    expect(!bool_at(v, {"ok"}) && !v.get("restart_required") && str_at(v, {"reason"}).find("in flight") != std::string::npos, "verbs: a busy refusal carries no restart_required");
    eng.ctl_next = {};
    eng.ctl_next.ok = true;
    for (const char *verb : {"kv.set", "debug.set", "eplb.set", "eplb.pause", "eplb.resume", "eplb.rearrange", "eplb.save", "eplb.load"}) {
      RawReply a = raw_call(port, "POST", std::string("/runtime_control/") + verb, {}, verb == std::string("debug.set") ? "{\"part\":\"pf_log\",\"duration_s\":5,\"count\":3}" : "{}");
      bool seen = false;
      {
        std::lock_guard<std::mutex> lk(eng.mu);
        seen = !eng.ctl_asks.empty() && eng.ctl_asks.back().first == verb;
      }
      expect(a.status == 200 && seen, std::string("verbs: ") + verb + " reaches the engine (200)");
    }
    {
      std::lock_guard<std::mutex> lk(eng.mu);
      const auto &a = eng.ctl_asks.back();
      expect(a.first == "eplb.load" && a.second.empty(), "verbs: an empty body is an empty ask");
    }
    // every verb the schema lists answers: set and action verbs to a POST, read verbs to a GET
    const json::Value sc = json_of(raw_call(port, "GET", "/runtime_control/schema"));
    std::set<std::string> listed;
    bool all_ok = true;
    if (const json::Value *vs = sc.get("verbs"))
      for (const json::Value &x : vs->arr) {
        const std::string name = str_at(x, {"name"}), kind = str_at(x, {"kind"});
        listed.insert(name);
        if (name == "kv.resize" || name == "kv.fit" || name == "spec.set") continue;  // (their own tests)
        if (name.rfind("tower.", 0) == 0) continue;  // (the vision tower's own tests: this engine has none, the verbs answer 409)
        const bool read = kind == "read";
        const RawReply a = raw_call(port, read ? "GET" : "POST", "/runtime_control/" + name, {}, read ? "" : "{}");
        const bool fine = a.status == 200 || (name == "defaults.set" && a.status == 400 /* names at least one */);
        if (!fine) all_ok = false;
      }
    for (const char *want : {"sched.set", "kv.set", "defaults.set", "defaults.state", "debug.set", "debug.state", "eplb.set", "eplb.pause", "eplb.resume", "eplb.rearrange", "eplb.save", "eplb.load", "eplb.state", "spec.set", "kv.resize", "kv.fit"})
      all_ok &= listed.count(want) == 1;
    expect(all_ok, "verbs: the schema lists sched.set, kv.set, defaults.*, debug.*, eplb.* and the earlier verbs, and each answers");
    bool dead = false, live = false, thinking = false;
    if (const json::Value *ps = sc.get("params"))
      for (const json::Value &x : ps->arr) {
        dead |= str_at(x, {"name"}) == "kv.release_chunk_mib" && !bool_at(x, {"live"}) && !str_at(x, {"restart_reason"}).empty();
        live |= str_at(x, {"name"}) == "sched.max_num_active_seqs" && bool_at(x, {"live"}) && num_at(x, {"value"}) == 4 && num_at(x, {"max"}) == 4 && str_at(x, {"verb"}) == "sched.set" &&
                str_at(x, {"key"}) == "max_num_active_seqs";
        thinking |= str_at(x, {"name"}) == "defaults.thinking_token_budget" && num_at(x, {"start"}) == 100;
      }
    bool defaults_listed = false;
    if (const json::Value *ps = sc.get("params"))
      for (const json::Value &x : ps->arr) defaults_listed |= str_at(x, {"name"}) == "defaults.temperature" && str_at(x, {"verb"}) == "defaults.set";
    expect(dead && live && thinking && defaults_listed, "verbs: the schema carries each setting's value, range, restart reason, start value, and the defaults' own");
    // thinking_token_budget is the engine's: a number goes to it, null goes back to its start value
    {
      std::lock_guard<std::mutex> lk(eng.mu);
      eng.ctl_asks.clear();
    }
    eng.ctl_next = {};
    eng.ctl_next.ok = true;
    RawReply tb = raw_call(port, "POST", "/runtime_control/defaults.set", {}, "{\"thinking_token_budget\":200}");
    RawReply tn = raw_call(port, "POST", "/runtime_control/defaults.set", {}, "{\"thinking_token_budget\":null}");
    {
      std::lock_guard<std::mutex> lk(eng.mu);
      expect(tb.status == 200 && tn.status == 200 && eng.ctl_asks.size() == 2 && eng.ctl_asks[0].first == "defaults.set" && eng.ctl_asks[0].second[0].second.i == 200 &&
                 eng.ctl_asks[1].second[0].second.i == 100,
             "verbs: defaults.set hands the thinking budget to the engine; null asks for its start value (100)");
    }
  }
  {  // the engine has none of them: the verbs are not listed and answer 409 / 404
    core::StubEngine stub(console_stub(tok, 1, 2));
    ResizeEngine eng(stub);
    Running r;
    start_server(r, eng, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, on);
    const int port = r.srv->port();
    const json::Value sc = json_of(raw_call(port, "GET", "/runtime_control/schema"));
    std::set<std::string> listed;
    if (const json::Value *vs = sc.get("verbs"))
      for (const json::Value &x : vs->arr) listed.insert(str_at(x, {"name"}));
    expect(!listed.count("sched.set") && !listed.count("eplb.set") && !listed.count("debug.set") && !listed.count("kv.set") && listed.count("defaults.set") && listed.count("spec.set"),
           "verbs: an engine without them lists only spec.set, kv.resize, kv.fit and the server's own defaults.*");
    RawReply s = raw_call(port, "POST", "/runtime_control/sched.set", {}, "{}");
    expect(s.status == 409 && raw_call(port, "GET", "/runtime_control/eplb.state").status == 404, "verbs: sched.set is 409 'no runtime', eplb.state 404");
    const json::Value g = json_of(raw_call(port, "GET", "/runtime_control"));
    expect(!g.get("sched") && !g.get("eplb") && !g.get("debug") && g.get("defaults") && g.get("kv") && g.get("spec"), "verbs: GET /runtime_control leaves the absent parts out");
    expect(raw_call(r.srv->port(), "POST", "/runtime_control/defaults.set", {}, "{\"thinking_token_budget\":5}").status == 409, "verbs: the thinking budget of an engine without one is 409");
  }
  {  // the sampling defaults are the server's: the next request reads them, null puts the start value back
    core::StubConfig sc;
    sc.model.name = "test-model";
    sc.model.max_model_len = 4096;
    sc.model.default_sampling.temperature = 0.7f;
    sc.model.default_sampling.top_p = 0.9f;
    sc.script = tok.encode("ok");
    sc.eos_ids = {tok.token_id("<|im_end|>")};
    sc.step_ms = 1;
    sc.slots = 2;
    core::StubEngine stub(sc);
    RecEngine rec(stub);
    Running r;
    start_server(r, rec, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, on);
    const int port = r.srv->port();
    auto sampling = [&] {
      int st = 0;
      post(r.base + "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":2}", &st);
      std::lock_guard<std::mutex> lk(rec.mu);
      return rec.sampling.back();
    };
    core::SamplingParams a = sampling();
    expect(a.temperature == 0.7f && a.top_p == 0.9f && a.top_k == 0, "defaults: the start values are the model's");
    json::Value st = json_of(raw_call(port, "GET", "/runtime_control/defaults.state"));
    expect(num_at(st, {"defaults", "now", "temperature"}) > 0.69 && num_at(st, {"defaults", "start", "top_p"}) > 0.89, "defaults: defaults.state reads now and start");
    RawReply ok = raw_call(port, "POST", "/runtime_control/defaults.set", {}, "{\"temperature\":0.2,\"top_k\":40,\"presence_penalty\":0.5,\"min_p\":0.05,\"repetition_penalty\":1.1,\"frequency_penalty\":-0.5}");
    json::Value v = json_of(ok);
    a = sampling();
    expect(ok.status == 200 && bool_at(v, {"ok"}) && num_at(v, {"changes", "top_k", "1"}) == 40 && a.temperature == 0.2f && a.top_k == 40 && a.presence_penalty == 0.5f && a.min_p == 0.05f &&
               a.repetition_penalty == 1.1f && a.frequency_penalty == -0.5f && a.top_p == 0.9f,
           "defaults: set changes what the next request without its own values gets, the rest stays");
    int s2 = 0;
    post(r.base + "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":2,\"temperature\":1.5}", &s2);
    {
      std::lock_guard<std::mutex> lk(rec.mu);
      expect(s2 == 200 && rec.sampling.back().temperature == 1.5f && rec.sampling.back().top_k == 40, "defaults: a request's own value still wins");
    }
    RawReply none = raw_call(port, "POST", "/runtime_control/defaults.set", {}, "{\"temperature\":null,\"top_k\":null,\"presence_penalty\":null,\"min_p\":null,\"repetition_penalty\":null,\"frequency_penalty\":null}");
    a = sampling();
    expect(none.status == 200 && a.temperature == 0.7f && a.top_k == 0 && a.presence_penalty == 0.0f && a.min_p == 0.0f && a.repetition_penalty == 1.0f, "defaults: null returns each to its start value");
    bool all400 = true;
    for (const char *bad : {"{}", "{\"temperature\":-1}", "{\"temperature\":\"hot\"}", "{\"top_p\":0}", "{\"top_p\":1.5}", "{\"top_k\":1.5}", "{\"top_k\":-2}", "{\"min_p\":2}",
                            "{\"repetition_penalty\":0}", "{\"presence_penalty\":3}", "{\"frequency_penalty\":-3}", "{\"nope\":1}", "{\"thinking_token_budget\":1.5}", "{\"cjk_mask_default\":\"maybe\"}", "[1]"})
      all400 &= raw_call(port, "POST", "/runtime_control/defaults.set", {}, bad).status == 400;
    expect(all400, "defaults: an empty body, a value out of range or of the wrong type, an unknown key and a non-object are 400");
    a = sampling();
    expect(a.temperature == 0.7f, "defaults: a refused set changes nothing");
    RawReply han = raw_call(port, "POST", "/runtime_control/defaults.set", {}, "{\"cjk_mask_default\":\"off\"}");
    expect(han.status == 409 && bool_at(json_of(han), {"restart_required"}), "defaults: the Han mask default of a server without the mask is 409, restart_required");
    expect(raw_call(port, "POST", "/runtime_control/defaults.set", {}, "{\"temperature\":0.1,\"top_p\":0}").status == 400 && sampling().temperature == 0.7f,
           "defaults: a set with one bad value changes none of them");
  }
}

// ---- the engine's part: BatchEngine over FakeModel

// The two runtime controls write one state: what runtime_set and spec_set change shows in controls(), and a later control(),
// which asks for the whole set, keeps it; what control() changes shows in runtime_params() and the stats.
void test_controls_one_state() {
  using core::CtlValue;
  FakeModel fm(4, 4096, 16, kVocab);
  fm.depth = 7;
  core::BatchConfig bc;
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  bc.prefill_stall_ms = 100;
  core::BatchEngine e(fm, bc);
  Collect c;
  e.start(&c);
  core::CtlArgs stall;
  stall.emplace_back("prefill_stall_ms", CtlValue::real(40));
  const bool set = e.runtime_set("sched.set", stall).ok;
  core::Engine::SpecAsk three;
  three.tokens = 3;
  const bool capped = e.spec_set(three).ok;
  core::Controls now = *e.controls();
  expect(set && capped && now.asked.prefill_stall_ms == 40 && now.asked.max_draft_tokens == 3 && now.asked.drafting && now.revision == 2 && now.applied_revision == now.revision,
         "one state: sched.set and spec.set show in controls(), as taken");
  core::ControlValues v = now.asked;
  v.exchange_paused = true;
  e.control(v);
  for (int ms = 0; ms < 5000 && e.controls()->applied_revision != e.controls()->revision; ++ms) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  core::SamplingParams p;
  p.temperature = 0;
  p.ignore_eos = true;
  p.max_tokens = 60;
  e.submit(1, prompt_of(1, 20), p);
  const bool ran = c.wait(1);
  const core::Stats st = e.stats();
  double stall_now = -1;
  for (const core::CtlParam &x : e.runtime_params())
    if (x.name == "sched.prefill_stall_ms") stall_now = x.value.num();
  expect(ran && fm.exchange_paused && stall_now == 40 && st.spec_drafts > 0 && st.spec_draft_tokens <= 3 * st.spec_drafts,
         "one state: a later control() for the exchange keeps the stall and the drafting cap (" + std::to_string(st.spec_draft_tokens) + " drafts in " + std::to_string(st.spec_drafts) + " steps)");
  v.drafting = false;
  e.control(v);
  for (int ms = 0; ms < 5000 && e.controls()->applied_revision != e.controls()->revision; ++ms) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  core::Engine::SpecAsk on;
  on.enabled = true;
  const core::Engine::SpecResult back = e.spec_set(on);
  now = *e.controls();
  e.stop();
  expect(back.ok && back.tokens_before == 0 && back.tokens_after == 7 && now.asked.drafting && now.asked.max_draft_tokens == 7 && now.asked.exchange_paused,
         "one state: drafting switched off by control() is on again through spec.set, and both say so");
}

void test_ctl_engine() {
  namespace dbg = ::xenithium::util::dbg;
  using core::CtlValue;
  auto args = [](std::initializer_list<std::pair<const char *, CtlValue>> l) {
    core::CtlArgs a;
    for (const auto &kv : l) a.emplace_back(kv.first, kv.second);
    return a;
  };
  auto param = [](const core::BatchEngine &e, const std::string &name) {
    for (const core::CtlParam &p : e.runtime_params())
      if (p.name == name) return p;
    return core::CtlParam{};
  };
  {  // sched.set: the cap on running requests, read in each loop
    FakeModel fm(4, 4096, 16, kVocab);
    fm.step_us = 300;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    expect(param(e, "sched.max_num_active_seqs").value.i == 4 && param(e, "sched.max_num_active_seqs").hi == 4.0 && param(e, "sched.prefill_stall_ms").value.num() == 0 &&
               param(e, "defaults.thinking_token_budget").value.i == 0 && param(e, "kv.lend_pressure").value.s == "kv" && !param(e, "kv.release_chunk_mib").live && !param(e, "kv.lend_keep").restart_reason.empty(),
           "sched control: the settings are listed with their values now (4 sequences, stall off), the release chunk and the lend keep are not live");
    core::CtlResult r = e.runtime_set("sched.set", args({{"max_num_active_seqs", CtlValue::integer(2)}}));
    expect(r.ok && r.changes.size() == 1 && r.changes[0].name == "max_num_active_seqs" && r.changes[0].before.i == 4 && r.changes[0].after.i == 2 && param(e, "sched.max_num_active_seqs").value.i == 2,
           "sched control: max_num_active_seqs 4 -> 2 answers the change and the cached value follows");
    auto run4 = [&](uint64_t base) {
      for (int i = 0; i < 4; ++i) {
        core::SamplingParams p;
        p.temperature = 0;
        p.max_tokens = 60;
        p.ignore_eos = true;
        e.submit(base + static_cast<uint64_t>(i), prompt_of(i, 9 + 3 * i), p);
      }
    };
    run4(100);
    uint32_t max_running = 0;
    while (c.fin.size() < 4) {
      max_running = std::max(max_running, e.stats().running);
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    expect(fm.max_batch <= 2 && max_running <= 2 && fm.errors == 0, "sched control: with the cap at 2 no step carries more than 2 sequences (max batch " + std::to_string(fm.max_batch) + ")");
    r = e.runtime_set("sched.set", args({{"max_num_active_seqs", CtlValue::integer(4)}}));
    run4(200);
    c.wait(8);
    expect(r.ok && fm.max_batch == 4 && c.toks[100] == c.toks[200] && c.toks[103] == c.toks[203], "sched control: back at 4 all four run together, the same tokens as under the cap");
    // the numbers
    r = e.runtime_set("sched.set", args({{"max_num_scheduled_tokens", CtlValue::integer(256)}, {"long_prefill_token_threshold", CtlValue::integer(64)}, {"max_num_partial_prefills", CtlValue::integer(2)},
                                         {"prefill_stall_ms", CtlValue::real(40.5)}, {"prefill_part_ms", CtlValue::integer(20)}, {"max_decode_gap_ms", CtlValue::real(15)}}));
    expect(r.ok && r.changes.size() == 6 && param(e, "sched.max_num_scheduled_tokens").value.i == 256 && param(e, "sched.long_prefill_token_threshold").value.i == 64 &&
               param(e, "sched.max_num_partial_prefills").value.i == 2 && param(e, "sched.prefill_stall_ms").value.d == 40.5 && param(e, "sched.prefill_part_ms").value.d == 20 &&
               param(e, "sched.max_decode_gap_ms").value.d == 15,
           "sched control: the scheduled tokens, the long-prompt threshold, the partial prefills and the stall, part and gap budgets change live");
    r = e.runtime_set("sched.set", args({{"max_num_batched_tokens", CtlValue::integer(512)}}));
    expect(r.ok && param(e, "sched.max_num_scheduled_tokens").value.i == 512, "sched control: max_num_batched_tokens is the same setting as max_num_scheduled_tokens");
    expect(e.runtime_set("sched.set", args({{"max_num_batched_tokens", CtlValue::integer(512)}, {"max_num_scheduled_tokens", CtlValue::integer(256)}})).invalid, "sched control: the two names with two numbers are invalid");
    const core::CtlResult nochange = e.runtime_set("sched.set", args({{"max_num_active_seqs", CtlValue::integer(4)}, {"prefill_stall_ms", CtlValue::real(40.5)}}));
    expect(nochange.ok && nochange.changes.empty(), "sched control: the same values change nothing (200, no changes)");
    // refusals
    const core::CtlResult above = e.runtime_set("sched.set", args({{"max_num_active_seqs", CtlValue::integer(9)}}));
    expect(!above.ok && above.restart_required && !above.invalid && above.reason.find("--slots") != std::string::npos, "sched control: above the loaded slots is a restart, naming --slots");
    const core::CtlResult merge = e.runtime_set("sched.set", args({{"prefill_merge", CtlValue::integer(8)}}));
    expect(!merge.ok && !merge.restart_required && !merge.invalid && merge.reason.find("carries") != std::string::npos, "sched control: a prefill_merge past the model's is refused, nothing changed");
    bool all_bad = true;
    for (const auto &bad : {args({{"max_num_active_seqs", CtlValue::integer(0)}}), args({{"max_num_active_seqs", CtlValue::real(1.5)}}), args({{"prefill_stall_ms", CtlValue::real(-1)}}),
                            args({{"prefill_stall_ms", CtlValue::text("fast")}}), args({{"max_num_partial_prefills", CtlValue::integer(0)}}), args({{"long_prefill_token_threshold", CtlValue::integer(999999)}}),
                            args({{"bogus", CtlValue::integer(1)}}), args({{"max_decode_gap_ms", CtlValue::none()}})})
      all_bad &= e.runtime_set("sched.set", bad).invalid;
    expect(all_bad && param(e, "sched.max_num_scheduled_tokens").value.i == 512, "sched control: zero, a fraction for an integer, a negative, a string, an unknown key, a null are invalid, nothing changed");
    // the prefill budget acts: a prompt call beside decoding takes at most the budget less the decode rows
    e.stop();
  }
  {  // the cap at 1 with requests waiting, raised while they wait; an idle engine takes the verb
    FakeModel fm(4, 4096, 16, kVocab);
    fm.step_us = 200;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    const auto t0 = std::chrono::steady_clock::now();
    expect(e.runtime_set("sched.set", args({{"max_num_active_seqs", CtlValue::integer(1)}})).ok && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5), "sched control: an idle engine answers a verb at once");
    for (int i = 0; i < 3; ++i) {
      core::SamplingParams p;
      p.temperature = 0;
      p.max_tokens = 400;
      p.ignore_eos = true;
      e.submit(10 + static_cast<uint64_t>(i), prompt_of(i, 10), p);
    }
    for (int k = 0; k < 4000 && e.stats().running == 0; ++k) std::this_thread::sleep_for(std::chrono::microseconds(250));
    const core::Stats s = e.stats();
    expect(s.running == 1 && s.waiting == 2, "sched control: at a cap of 1 one request runs, two wait");
    e.runtime_set("sched.set", args({{"max_num_active_seqs", CtlValue::integer(4)}}));
    c.wait(3);
    expect(c.fin.size() == 3 && fm.errors == 0 && fm.max_batch >= 2, "sched control: raising the cap lets the waiting requests in");
    e.stop();
  }
  {  // kv.set: the lend policy is the engine's, the grow floor the model's; the release chunk and the lend keep are refused
    FakeModel fm(2, 4096, 16, kVocab);
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    fm.ctl_model_params.push_back(ctl_test_param("kv.grow_floor_mib", "kv.set", CtlValue::real(96), 0, 1e6, "float"));
    core::CtlResult r = e.runtime_set("kv.set", args({{"lend_park_s", CtlValue::integer(60)}, {"lend_pressure", CtlValue::text("idle")}, {"lend_grace_s", CtlValue::real(2.5)}}));
    expect(r.ok && r.changes.size() == 3 && param(e, "kv.lend_park_s").value.num() == 60 && param(e, "kv.lend_pressure").value.s == "idle" && param(e, "kv.lend_grace_s").value.d == 2.5 && fm.ctl_log.empty(),
           "kv control: the lend policy (park time, pressure, grace) changes live, the model is not asked");
    fm.ctl_reply = {};
    fm.ctl_reply.ok = true;
    fm.ctl_reply.changes.push_back({"grow_floor_mib", CtlValue::real(96), CtlValue::real(200)});
    r = e.runtime_set("kv.set", args({{"grow_floor_mib", CtlValue::integer(200)}, {"lend_park_s", CtlValue::integer(30)}}));
    expect(r.ok && fm.ctl_log.size() == 1 && fm.ctl_log[0].first == "kv.set" && fm.ctl_log[0].second.size() == 1 && fm.ctl_log[0].second[0].first == "grow_floor_mib" && r.changes.size() == 2 &&
               param(e, "kv.lend_park_s").value.num() == 30,
           "kv control: the grow floor goes to the model alone, the answer holds both changes");
    fm.ctl_reply = core::CtlResult::refuse("the KV pool is not extensible");
    r = e.runtime_set("kv.set", args({{"grow_floor_mib", CtlValue::integer(300)}, {"lend_park_s", CtlValue::integer(10)}}));
    expect(!r.ok && param(e, "kv.lend_park_s").value.num() == 30, "kv control: a model refusal changes the engine's fields not at all");
    const core::CtlResult chunk = e.runtime_set("kv.set", args({{"release_chunk_mib", CtlValue::integer(64)}}));
    const core::CtlResult keep = e.runtime_set("kv.set", args({{"lend_keep", CtlValue::integer(1024)}}));
    expect(!chunk.ok && chunk.restart_required && !keep.ok && keep.restart_required && keep.reason.find("lend_keep") != std::string::npos, "kv control: the release chunk and the lend keep are 'restart', with the reason");
    expect(e.runtime_set("kv.set", args({{"lend_pressure", CtlValue::text("always")}})).invalid && e.runtime_set("kv.set", args({{"lend_park_s", CtlValue::real(-1)}})).invalid, "kv control: an unknown pressure or a negative time is invalid");
    e.stop();
  }
  {  // defaults.set (the thinking budget), debug.set and the eplb verbs (the model's)
    FakeModel fm(2, 4096, 16, kVocab);
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.thinking_budget = 50;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    expect(param(e, "defaults.thinking_token_budget").value.i == 50 && param(e, "defaults.thinking_token_budget").start.i == 50, "defaults control: the thinking budget starts at 50 and remembers it");
    core::CtlResult r = e.runtime_set("defaults.set", args({{"thinking_token_budget", CtlValue::integer(120)}}));
    expect(r.ok && r.changes.size() == 1 && param(e, "defaults.thinking_token_budget").value.i == 120 && param(e, "defaults.thinking_token_budget").start.i == 50, "defaults control: the budget changes live, the start value stays");
    expect(e.runtime_set("defaults.set", args({{"thinking_token_budget", CtlValue::integer(-1)}})).invalid && e.runtime_set("defaults.set", args({{"temperature", CtlValue::real(0.3)}})).invalid,
           "defaults control: a negative budget and a key that is the server's are invalid");
    // debug.set: bounded lines, off by itself
    r = e.runtime_set("debug.set", args({{"part", CtlValue::text("pf_log")}, {"count", CtlValue::integer(3)}, {"duration_s", CtlValue::integer(60)}}));
    bool on = false;
    for (const auto &p : dbg::state()) on |= std::string(p.name) == "pf_log" && p.on && p.lines_left == 3;
    expect(r.ok && on && dbg::take(dbg::pf_log) && dbg::take(dbg::pf_log), "debug control: pf_log armed for 3 lines: two taken");
    expect(dbg::take(dbg::pf_log) && !dbg::take(dbg::pf_log) && !dbg::armed(dbg::pf_log), "debug control: the third line switches the part off by itself, the fourth is not printed");
    r = e.runtime_set("debug.set", args({{"part", CtlValue::text("req_log")}, {"duration_s", CtlValue::real(0.05)}, {"count", CtlValue::integer(1000)}}));
    const bool took = dbg::take(dbg::req_log);
    std::this_thread::sleep_for(std::chrono::milliseconds(120));
    expect(r.ok && took && !dbg::take(dbg::req_log) && !dbg::armed(dbg::req_log), "debug control: a part armed for 50 ms is off after it, with lines left");
    r = e.runtime_set("debug.set", args({{"part", CtlValue::text("spill_log")}}));
    const bool armed_default = dbg::armed(dbg::spill_log);
    r = e.runtime_set("debug.set", args({{"part", CtlValue::text("spill_log")}, {"on", CtlValue::boolean(false)}}));
    expect(armed_default && r.ok && !dbg::armed(dbg::spill_log), "debug control: without a duration or count the defaults bound it; on false switches it off");
    bool bad = e.runtime_set("debug.set", args({{"part", CtlValue::text("bogus")}})).invalid && e.runtime_set("debug.set", args({{"on", CtlValue::boolean(true)}})).invalid &&
               e.runtime_set("debug.set", args({{"part", CtlValue::text("pf_log")}, {"count", CtlValue::integer(0)}})).invalid && e.runtime_set("debug.set", args({{"part", CtlValue::text("pf_log")}, {"duration_s", CtlValue::real(0)}})).invalid &&
               e.runtime_set("debug.set", args({{"part", CtlValue::text("pf_log")}, {"count", CtlValue::real(2.5)}})).invalid && e.runtime_set("debug.set", args({{"part", CtlValue::text("pf_log")}, {"mode", CtlValue::integer(2)}})).invalid &&
               e.runtime_set("debug.set", args({{"part", CtlValue::text("pf_log")}, {"on", CtlValue::text("yes")}})).invalid;
    expect(bad && !dbg::armed(dbg::pf_log), "debug control: an unknown part, no part, a count of 0, a duration of 0, a fractional count, mode on another part, a non-boolean 'on' are invalid");
    // the prefill profile: the model checks what its queues can do; the mode is latched per call
    fm.ctl_reply = {};
    fm.ctl_reply.ok = true;
    r = e.runtime_set("debug.set", args({{"part", CtlValue::text("pf_profile")}, {"mode", CtlValue::integer(3)}, {"count", CtlValue::integer(2)}, {"duration_s", CtlValue::integer(30)}}));
    expect(r.ok && fm.ctl_log.size() == 1 && fm.ctl_log[0].first == "debug.set" && fm.ctl_log[0].second[0].first == "mode" && fm.ctl_log[0].second[0].second.i == 3 && dbg::armed(dbg::pf_profile),
           "debug control: pf_profile mode 3 is checked by the model, then armed for 2 calls");
    expect(dbg::pf_profile_acquire() == 3 && dbg::pf_profile_acquire() == 3 && dbg::pf_profile_acquire() == 0 && !dbg::armed(dbg::pf_profile), "debug control: the mode is latched at the start of 2 calls, then it is off");
    fm.ctl_reply = core::CtlResult::refuse("pf_profile mode 2 reads the events of profiling queues, which are made at start", true);
    r = e.runtime_set("debug.set", args({{"part", CtlValue::text("pf_profile")}, {"mode", CtlValue::integer(2)}}));
    expect(!r.ok && r.restart_required && !dbg::armed(dbg::pf_profile), "debug control: a model that cannot profile that way refuses, restart_required, nothing armed");
    // the eplb verbs go to the model; its parameters come back through runtime_params after each verb
    fm.ctl_log.clear();
    fm.ctl_model_params.push_back(ctl_test_param("eplb.step_interval", "eplb.set", CtlValue::integer(4), 1, 1000));
    fm.ctl_reply = {};
    fm.ctl_reply.ok = true;
    fm.ctl_reply.changes.push_back({"step_interval", CtlValue::integer(4), CtlValue::integer(8)});
    r = e.runtime_set("eplb.set", args({{"step_interval", CtlValue::integer(8)}}));
    expect(r.ok && fm.ctl_log.size() == 1 && fm.ctl_log[0].first == "eplb.set" && r.changes.size() == 1 && param(e, "eplb.step_interval").value.i == 4, "eplb control: eplb.set reaches the model with its typed arguments and answers its changes");
    fm.ctl_model_params.back().value = CtlValue::integer(8);
    for (const char *v : {"eplb.pause", "eplb.resume", "eplb.rearrange", "eplb.save", "eplb.load"}) e.runtime_set(v, {});
    expect(fm.ctl_log.size() == 6 && fm.ctl_log[5].first == "eplb.load" && param(e, "eplb.step_interval").value.i == 8, "eplb control: pause, resume, rearrange, save and load reach the model, the cached parameters are refreshed after a verb");
    fm.ctl_reply = core::CtlResult::refuse("a round is in flight (stage 1): ask after it completes");
    r = e.runtime_set("eplb.rearrange", {});
    expect(!r.ok && !r.restart_required && r.reason.find("in flight") != std::string::npos, "eplb control: a model's busy refusal comes back as it is");
    expect(e.runtime_set("eplb.bogus", {}).ok == false && e.runtime_set("nope.set", {}).invalid && e.runtime_set("eplb.set", {}).ok == false, "eplb control: an unknown verb is invalid (nothing reached the model: 7 asks)");
    e.stop();
  }
  {  // a verb before start() runs on the caller; the planner's view is there before the first step
    FakeModel fm(2, 4096, 16, kVocab);
    fm.xchg_on = true;
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    expect(e.runtime_set("sched.set", args({{"prefill_stall_ms", CtlValue::integer(10)}})).ok, "ctl: a verb before start() is applied by the caller");
    Collect c;
    e.start(&c);
    const core::Stats s = e.stats();
    expect(s.steps == 0 && s.expert_exchange.on && s.expert_exchange.plan && s.expert_exchange.hot_experts == 10 && s.expert_exchange.experts == 16,
           "expert exchange: an engine that has not run a step yet already reports the exchange and the planner's view (not 'off', not 'not measured')");
    e.stop();
  }
}

// defaults.set cjk_mask_default: the Han mask default of a request that names no flag, changed live, null back to the launch value.
void test_cjk_default_control(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubConfig sc;
  sc.model.name = "test-model";
  sc.model.max_model_len = 4096;
  sc.script = tok.encode("The answer is 4.");
  sc.eos_ids = {tok.token_id("<|im_end|>")};
  sc.step_ms = 1;
  sc.slots = 2;
  core::StubEngine stub(sc);
  RecEngine rec(stub);
  Running r;
  start_server(r, rec, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [&](xenithium::server::Config &c) {
    c.cjk_mask = xenithium::server::Config::CjkMask::automatic;
    c.enable_runtime_control = true;
  });
  auto turn = [&](const std::string &user, const std::string &extra = "") {
    json::Value m = json::Value::object();
    m.set("role", json::Value::string("user"));
    m.set("content", json::Value::string(user));
    size_t before;
    {
      std::lock_guard<std::mutex> lk(rec.mu);
      before = rec.sampling.size();
    }
    int st = 0;
    post(r.base + "/v1/chat/completions", "{\"messages\":[" + json::dump(m) + "],\"max_tokens\":4" + (extra.empty() ? "" : "," + extra) + "}", &st);
    std::lock_guard<std::mutex> lk(rec.mu);
    return rec.sampling.size() == before + 1 ? static_cast<int>(rec.sampling.back().deny_tokens) : -1;
  };
  auto rc = [&](const std::string &verb, const std::string &body, int *st) { return post(r.base + "/runtime_control/" + verb, body, st); };
  const std::string bg = "Здравей, как си?", zh = "用中文解释";
  int st = 0;
  expect(turn(bg) == 1 && turn(zh) == 0, "cjk default: auto at launch (Bulgarian masked, Han not)");
  json::Value v = rc("defaults.set", "{\"cjk_mask_default\":\"off\"}", &st);
  expect(st == 200 && str_at(v, {"changes", "cjk_mask_default", "1"}) == "off" && turn(bg) == 0, "cjk default: defaults.set off: a Bulgarian turn is not masked");
  expect(turn(bg, "\"cjk_mask\":true") == 1, "cjk default: a request's own flag still wins");
  v = rc("defaults.set", "{\"cjk_mask_default\":\"on\"}", &st);
  expect(st == 200 && turn(zh) == 1, "cjk default: defaults.set on: a turn with Han is masked too");
  v = rc("defaults.set", "{\"cjk_mask_default\":null}", &st);
  expect(st == 200 && str_at(v, {"changes", "cjk_mask_default", "1"}) == "auto" && turn(zh) == 0 && turn(bg) == 1, "cjk default: null returns to auto, the launch value");
  rc("defaults.set", "{\"cjk_mask_default\":\"maybe\"}", &st);
  const int bad1 = st;
  rc("defaults.set", "{\"cjk_mask_default\":3}", &st);
  const int bad2 = st;
  v = rc("defaults.state", "", &st);
  expect(bad1 == 400 && bad2 == 400 && str_at(v, {"defaults", "now", "cjk_mask_default"}) == "auto", "cjk default: an unknown mode and a number are 400, the state still reads auto");
}

// The runtime control routes are admin routes: a loopback peer whose request a proxy relayed, a web page sent or a DNS name
// addressed is not an admin, and the engine is never asked; the admin token and a program of this machine are.
void test_runtime_control_admin(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubEngine stub(console_stub(tok, 1, 2));
  ResizeEngine eng(stub);
  Running r;
  start_server(r, eng, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [](xenithium::server::Config &cfg) {
    cfg.enable_runtime_control = true;
    cfg.admin_token = "admin-secret";
  });
  const int port = r.srv->port();
  const std::string token = "Authorization: Bearer admin-secret\r\n";
  const std::string body = "{\"blocks\":768}";
  expect(raw_call(port, "GET", "/runtime_control").status == 200, "runtime control admin: a program of this machine reads the pool");
  const RawReply proxied = raw_call(port, "GET", "/runtime_control", "X-Forwarded-For: 192.168.0.7\r\n");
  expect(proxied.status == 401 && proxied.body.find("x-forwarded-for") != std::string::npos,
         "runtime control admin: a request a proxy relayed over loopback is not an admin (401 naming the header: " + std::to_string(proxied.status) + ")");
  expect(raw_call(port, "POST", "/runtime_control/kv.resize", "Origin: https://example.com\r\n", body).status == 401 &&
             raw_call(port, "POST", "/runtime_control/kv.fit", "Host: rebound.example:8000\r\n", "{}").status == 401 &&
             raw_call(port, "POST", "/runtime_control/kv.resize", "X-Real-IP: 192.168.0.7\r\n", body).status == 401 && eng.asks.empty(),
         "runtime control admin: a web page (Origin), a rebinding page (Host) or a proxy cannot resize the pool, the engine is never asked");
  eng.next.ok = true, eng.next.verdict = "shrink", eng.next.blocks_before = 1024, eng.next.blocks_after = 768;
  expect(raw_call(port, "POST", "/runtime_control/kv.resize", "X-Forwarded-For: 192.168.0.7\r\n" + token, body).status == 200 && eng.asks.size() == 1,
         "runtime control admin: the admin token still resizes through a proxy");
  bool slowed = false;
  for (int i = 0; i < 30 && !slowed; ++i) slowed = raw_call(port, "GET", "/runtime_control", "X-Forwarded-For: 192.168.0.7\r\nAuthorization: Bearer wrong\r\n").status == 429;
  expect(slowed, "runtime control admin: wrong tokens are slowed down (429), as on the other admin routes");
}

// XEN_API_KEYS_FILE: a key names its client; with require, no key (or a disabled one) gets 401 and the admin token
// passes; the file is re-read when it changes; a broken rewrite keeps the keys; a broken file stops the start.
void test_api_keys(const std::string &tokdir) {
  namespace util = xenithium::util;
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  const std::filesystem::path file = std::filesystem::path(tokdir) / "keys.json";
  auto write_keys = [&](bool require) {
    std::ofstream(file) << "{\"format\":\"xenithium.keys/1\",\"require\":" << (require ? "true" : "false")
                        << ",\"keys\":[{\"id\":\"key:1\",\"name\":\"agent-runner\",\"sha256\":\"" << util::sha256_hex("xen-key-one")
                        << "\",\"hint\":\"xen-k\",\"enabled\":true,\"created_at_ms\":0},{\"id\":\"key:2\",\"name\":\"old\",\"sha256\":\""
                        << util::sha256_hex("xen-key-two") << "\",\"enabled\":false}]}";
  };
  {  // a file that does not parse stops the start, naming the file
    std::ofstream(file) << "{\"format\":\"xenithium.keys/2\",\"keys\":[]}";
    core::StubEngine stub(console_stub(tok, 1, 1));
    xenithium::server::Config cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.api_keys_file = file.string();
    xenithium::server::Server srv(cfg, stub, tok, chat.get());
    std::string why;
    expect(!srv.listen(why) && why.find(file.string()) != std::string::npos && why.find("xenithium.keys/1") != std::string::npos,
           "keys: a keys file in another format stops the start (" + why + ")");
  }
  write_keys(true);
  core::StubEngine stub(console_stub(tok, 1, 2));
  Running r;
  start_server(r, stub, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [&](xenithium::server::Config &cfg) {
    cfg.api_keys_file = file.string();
    cfg.admin_token = "admin-secret";
  });
  const int port = r.srv->port();
  const std::string body = kChatBody + ",\"max_tokens\":3}";
  const RawReply none = raw_call(port, "POST", "/v1/chat/completions", {}, body);
  const RawReply key = raw_call(port, "POST", "/v1/chat/completions", "Authorization: Bearer xen-key-one\r\n", body);
  const RawReply disabled = raw_call(port, "POST", "/v1/chat/completions", "Authorization: Bearer xen-key-two\r\n", body);
  const RawReply admin = raw_call(port, "POST", "/v1/chat/completions", "Authorization: Bearer admin-secret\r\n", body);
  const RawReply models = raw_call(port, "GET", "/v1/models");
  const RawReply health = raw_call(port, "GET", "/health");
  expect(none.status == 401 && str_at(json_of(none), {"error", "type"}) == "AuthenticationError" && key.status == 200 && disabled.status == 401 &&
             admin.status == 200 && models.status == 401 && health.status == 200,
         "keys: required: no key and a disabled key get 401, an enabled key and the admin token pass; /health needs none (" + std::to_string(none.status) + " " +
             std::to_string(key.status) + " " + std::to_string(disabled.status) + " " + std::to_string(admin.status) + ")");
  const json::Value log = json_of(raw_call(port, "GET", "/xenithium/v1/requests"));
  const json::Value *list = log.get_array("requests");
  expect(list && list->arr.size() == 2 && str_at(list->arr[0], {"client"}) == "agent-runner" && str_at(json_of(raw_call(port, "GET", "/xenithium/v1/status")), {"api_keys"}) == "required",
         "keys: a key's name is its request's client; status says keys are required");
  write_keys(false);
  std::this_thread::sleep_for(std::chrono::milliseconds(1100));  // the next look at the file (at most once a second)
  const RawReply open_now = raw_call(port, "POST", "/v1/chat/completions", {}, body);
  expect(open_now.status == 200 && str_at(json_of(raw_call(port, "GET", "/xenithium/v1/status")), {"api_keys"}) == "optional",
         "keys: the file is read again when it changes: without require a request needs no key (" + std::to_string(open_now.status) + ")");
  std::ofstream(file) << "{not json";
  std::this_thread::sleep_for(std::chrono::milliseconds(1100));
  const RawReply still = raw_call(port, "POST", "/v1/chat/completions", "Authorization: Bearer xen-key-one\r\n", body);
  const json::Value latest = json_of(raw_call(port, "GET", "/xenithium/v1/requests?limit=1"));
  const json::Value *ll = latest.get_array("requests");
  expect(still.status == 200 && ll && ll->arr.size() == 1 && str_at(ll->arr[0], {"client"}) == "agent-runner",
         "keys: a rewrite that does not parse keeps the keys read before");
}

// Refusals that come before the work: with keys required, an OpenAI request without a valid key is answered 401 from
// its head, before its body is read (a keyless client cannot make the server buffer 64 MiB); a server without media
// input takes bodies of 16 MiB at most; events streams keep some of their places for admins, so idle streams of anyone
// cannot take the console's live view.
void test_early_refusals(const std::string &tokdir) {
  namespace util = xenithium::util;
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  const std::string admin_token = "admin-secret-for-early-refusals";
  {
    const std::filesystem::path file = std::filesystem::path(tokdir) / "keys-early.json";
    std::ofstream(file) << "{\"format\":\"xenithium.keys/1\",\"require\":true,\"keys\":[{\"id\":\"key:1\",\"name\":\"runner\",\"sha256\":\""
                        << util::sha256_hex("xen-key-early-one") << "\",\"enabled\":true,\"created_at_ms\":0}]}";
    core::StubEngine stub(console_stub(tok, 1, 2));
    Running r;
    start_server(r, stub, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [&](xenithium::server::Config &cfg) { cfg.api_keys_file = file.string(); });
    const std::string head = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 10000000\r\n";
    const int keyless = raw_connect(r.srv->port());
    raw_send(keyless, head + "\r\n{\"messages\":");
    const std::string early = read_within(keyless, 2000);
    const int keyed = raw_connect(r.srv->port());
    raw_send(keyed, head + "Authorization: Bearer xen-key-early-one\r\n\r\n{\"messages\":");
    const std::string waiting = read_within(keyed, 300);
    expect(early.starts_with("HTTP/1.1 401") && waiting.empty(),
           "server: with keys required a keyless request is refused from its head, a keyed one waits for its body ('" + early.substr(0, 12) + "', '" +
               waiting.substr(0, 12) + "')");
    ::close(keyless), ::close(keyed);
  }
  if (const uint32_t outside = outside_ipv4()) {
    // With keys required, /metrics and the status endpoints take a key, the admin token or a program on this machine;
    // /health stays open for probes.
    const std::filesystem::path file = std::filesystem::path(tokdir) / "keys-status.json";
    std::ofstream(file) << "{\"format\":\"xenithium.keys/1\",\"require\":true,\"keys\":[{\"id\":\"key:1\",\"name\":\"runner\",\"sha256\":\""
                        << util::sha256_hex("xen-key-status-one") << "\",\"enabled\":true,\"created_at_ms\":0}]}";
    core::StubEngine stub(console_stub(tok, 1, 2));
    Running r;
    start_server(r, stub, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [&](xenithium::server::Config &cfg) {
      cfg.api_keys_file = file.string();
      cfg.host = "0.0.0.0";
    });
    auto status_of = [&](uint32_t from, const std::string &path, const std::string &auth) {
      const int fd = raw_connect_to(from, r.srv->port());
      raw_send(fd, "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n" + auth + "Connection: close\r\n\r\n");
      const std::string got = read_within(fd, 2000);
      ::close(fd);
      return got.substr(0, 12);
    };
    const std::string key = "Authorization: Bearer xen-key-status-one\r\n";
    std::string seen;
    bool keyless_refused = true, keyed_ok = true;
    for (const char *path : {"/metrics", "/xenithium/v1/status", "/xenithium/v1/config", "/xenithium/v1/stats"}) {
      const std::string keyless = status_of(outside, path, ""), keyed = status_of(outside, path, key);
      keyless_refused = keyless_refused && keyless == "HTTP/1.1 401";
      keyed_ok = keyed_ok && keyed == "HTTP/1.1 200";
      seen += std::string(path) + " " + keyless + " / " + keyed + "; ";
    }
    const std::string local = status_of(INADDR_LOOPBACK, "/xenithium/v1/config", ""), health = status_of(outside, "/health", "");
    expect(keyless_refused && keyed_ok && local == "HTTP/1.1 200" && health == "HTTP/1.1 200",
           "server: with keys required the status endpoints need a key, the token or this machine; /health stays open (" + seen + "local " + local +
               ", health " + health + ")");
  }
  {
    core::StubEngine stub(console_stub(tok, 1, 2));
    Running r;
    start_server(r, stub, tok, chat.get(), 0, {}, 2);  // no media input
    const int fd = raw_connect(r.srv->port());
    raw_send(fd, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 20000000\r\n\r\n{");
    const std::string answer = read_within(fd, 2000);
    expect(answer.starts_with("HTTP/1.1 413"), "server: without media input a body past 16 MiB is refused from its head (" + answer.substr(0, 12) + ")");
    ::close(fd);
  }
  {
    core::StubEngine stub(console_stub(tok, 1, 2));
    Running r;
    start_server(r, stub, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr, [&](xenithium::server::Config &cfg) {
      cfg.loopback_admin = false;
      cfg.admin_token = admin_token;
    });
    constexpr int kAnyoneStreams = 28;  // 32 in all, 4 kept for admins
    std::vector<int> streams;
    int answered = 0;
    for (int i = 0; i < kAnyoneStreams; ++i) {
      streams.push_back(open_events(r.srv->port(), ""));
      answered += read_within(streams.back(), 2000).starts_with("HTTP/1.1 200");
    }
    const int over = open_events(r.srv->port(), "");
    const std::string refused = read_within(over, 2000);
    const int admin = open_events(r.srv->port(), "", "Authorization: Bearer " + admin_token + "\r\n");
    const std::string admitted = read_within(admin, 2000);
    expect(answered == kAnyoneStreams && refused.starts_with("HTTP/1.1 503") && admitted.starts_with("HTTP/1.1 200"),
           "server: events streams keep places for admins (" + std::to_string(answered) + " streams, then '" + refused.substr(0, 12) + "', admin '" +
               admitted.substr(0, 12) + "')");
    for (int fd : streams) ::close(fd);
    ::close(over), ::close(admin);
  }
}

// --model-alias: extra names the server answers to. The served name and every alias are listed in /v1/models, retrievable
// at /v1/models/{id} and accepted as a request's "model"; any other name gets 404; without aliases nothing changes.
void test_model_alias(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubEngine stub(console_stub(tok, 1, 2));
  Running r;
  start_server(r, stub, tok, chat.get(), 0, {}, 2, nullptr, 0, nullptr,
               [](xenithium::server::Config &cfg) { cfg.model_aliases = {"alias-a", "alias-b"}; });
  const int port = r.srv->port();
  auto chat_with = [&](const std::string &model) {
    return raw_call(port, "POST", "/v1/chat/completions", {}, "{\"model\":\"" + model + "\"," + kChatBody.substr(1) + ",\"max_tokens\":3}");
  };
  const json::Value list = json_of(raw_call(port, "GET", "/v1/models"));
  const json::Value *d = list.get_array("data");
  expect(d && d->arr.size() == 3 && str_at(d->arr[0], {"id"}) == "test-model" && str_at(d->arr[1], {"id"}) == "alias-a" &&
             str_at(d->arr[2], {"id"}) == "alias-b" && str_at(d->arr[2], {"root"}) == "test-model",
         "alias: /v1/models lists the served name, then each alias with the served name as its root");
  expect(raw_call(port, "GET", "/v1/models/alias-b").status == 200 && raw_call(port, "GET", "/v1/models/test-model").status == 200 &&
             raw_call(port, "GET", "/v1/models/nope").status == 404,
         "alias: /v1/models/{id} answers to the served name and each alias, 404 otherwise");
  expect(chat_with("alias-a").status == 200 && chat_with("test-model").status == 200 && chat_with("nope").status == 404,
         "alias: a request's model may be the served name or an alias, any other name gets 404");
  core::StubEngine stub2(console_stub(tok, 1, 2));
  Running r2;
  start_server(r2, stub2, tok, chat.get());
  const json::Value plain = json_of(raw_call(r2.srv->port(), "GET", "/v1/models"));
  expect(plain.get_array("data") && plain.get_array("data")->arr.size() == 1 &&
             raw_call(r2.srv->port(), "GET", "/v1/models/alias-a").status == 404,
         "alias: without aliases only the served name is listed and accepted");
}

// vLLM's names over HTTP (decision D4), on the stub engine: a request field in both of its spellings gets 400 naming both, on
// each endpoint; either spelling alone is served.
void test_vllm_compat(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubEngine stub(console_stub(tok, 1, 2));
  Running r;
  start_server(r, stub, tok, chat.get());
  const int port = r.srv->port();
  const auto ask = [&](const std::string &extra, const std::string &path = "/v1/chat/completions") {
    const std::string body = path == "/v1/completions" ? "{\"prompt\":\"Hello\",\"max_tokens\":3" + (extra.empty() ? "" : "," + extra) + "}"
                                                         : kChatBody + ",\"max_tokens\":3" + (extra.empty() ? "" : "," + extra) + "}";
    return raw_call(r.srv->port(), "POST", path, {}, body);
  };
  const auto message = [](const RawReply &x) { return str_at(json_of(x), {"error", "message"}); };
  const auto param = [](const RawReply &x) { return str_at(json_of(x), {"error", "param"}); };
  const auto names = [&](const RawReply &x, std::initializer_list<const char *> words) {
    const std::string m = message(x);
    return std::all_of(words.begin(), words.end(), [&](const char *w) { return m.find(w) != std::string::npos; });
  };

  // a field in both spellings
  const RawReply d1 = ask("\"cjk_mask\":true,\"vllm_xargs\":{\"cjk_mask\":true}");
  expect(d1.status == 400 && names(d1, {"cjk_mask", "vllm_xargs.cjk_mask"}) && param(d1) == "cjk_mask",
         "vllm names: cjk_mask and vllm_xargs.cjk_mask together get 400 naming both, even with equal values");
  const RawReply d2 = ask("\"guided_json\":{\"type\":\"object\"},\"structured_outputs\":{\"json\":{\"type\":\"object\"}}");
  expect(d2.status == 400 && names(d2, {"guided_json", "structured_outputs.json"}), "vllm names: guided_json and structured_outputs.json together get 400 naming both");
  const RawReply d3 = ask("\"guided_choice\":[\"a\",\"b\"],\"structured_outputs\":{\"choice\":[\"a\",\"b\"]}");
  expect(d3.status == 400 && names(d3, {"guided_choice", "structured_outputs.choice"}), "vllm names: guided_choice and structured_outputs.choice together get 400 naming both");
  expect(ask("\"vllm_xargs\":{\"cjk_mask\":true}").status == 200 && ask("\"cjk_mask\":true").status == 200 &&
             ask("\"structured_outputs\":{\"choice\":[\"a\",\"b\"]}").status == 200 && ask("\"guided_choice\":[\"a\",\"b\"]").status == 200,
         "vllm names: either spelling alone is served");
  expect(ask("\"cjk_mask\":null,\"vllm_xargs\":{\"cjk_mask\":true}").status == 200, "vllm names: a null spelling is not given");
  expect(ask("\"cjk_mask\":true,\"vllm_xargs\":{\"cjk_mask\":true}", "/v1/completions").status == 400, "vllm names: the same refusal on /v1/completions");
  const RawReply d4 = raw_call(port, "POST", "/v1/responses", {}, "{\"input\":\"hi\",\"max_output_tokens\":4,\"cjk_mask\":true,\"vllm_xargs\":{\"cjk_mask\":true}}");
  expect(d4.status == 400 && names(d4, {"cjk_mask", "vllm_xargs.cjk_mask"}), "vllm names: the same refusal on /v1/responses");
}

// The generation trace: "xenithium": {"trace": true} on a chat stream: the drafts and the model's own token of each
// step in chunks of their own, each with {step, drafted, accepted, source, logprob, t_ms}; the text and usage are the
// same as without it; a level string or a non-object gets 400; off by default adds nothing.
void test_trace(const std::string &tokdir) {
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) return;
  const auto chat = text::open_chat_format("qwen38");
  core::StubConfig sc = console_stub(tok, 1, 1);
  sc.prefix_cache = false;
  core::StubEngine stub(sc);  // 4 tokens per step after the first: 3 accepted drafts and the model's own
  Running r;
  start_server(r, stub, tok, chat.get());
  const std::string body = kChatBody + ",\"max_tokens\":13,\"chat_template_kwargs\":{\"enable_thinking\":false},\"stream\":true,\"stream_options\":{\"include_usage\":true}";
  struct Seen {
    std::string text;
    int completion = -1, annotated = 0, draft_chunks = 0, model_chunks = 0, last_step = 0;
    bool steps_ordered = true, counts_ok = true;
    int logprobs_null = 0, logprobs_summed = 0;  // chunks without a logprob, with the part's sum (the stub's -1 per token)
    double last_t_ms = 0;
    bool times_ordered = true;
  };
  auto run = [&](const std::string &extra) {
    Seen s;
    const auto res = xenithium::http::request("POST", r.base + "/v1/chat/completions", body + extra + "}", 30);
    bool done = false;
    for (const json::Value &c : sse(res.body, done)) {
      if (const json::Value *u = c.get_object("usage")) s.completion = static_cast<int>(num_at(*u, {"completion_tokens"}));
      const json::Value *choices = c.get_array("choices");
      if (!choices || choices->arr.empty()) continue;
      const json::Value *delta = choices->arr[0].get_object("delta");
      for (const char *k : {"content", "reasoning"})
        if (delta && delta->get_string(k)) s.text += *delta->get_string(k);
      const json::Value *x = c.get_object("xenithium");
      if (!x) continue;
      ++s.annotated;
      const int step = static_cast<int>(num_at(*x, {"step"}));
      s.steps_ordered &= step >= s.last_step;
      s.last_step = step;
      const std::string source = str_at(*x, {"source"});
      s.draft_chunks += source == "draft";
      s.model_chunks += source == "model";
      s.counts_ok &= step == 1 ? num_at(*x, {"drafted"}) == 0 : num_at(*x, {"drafted"}) == 3 && num_at(*x, {"accepted"}) == 3;
      const double t_ms = num_at(*x, {"t_ms"});
      s.times_ordered &= t_ms >= s.last_t_ms;
      s.last_t_ms = t_ms;
      const double part_tokens = source == "draft" ? 3 : 1;  // the stub accepts 3 drafts beside the model's own token
      if (x->get("logprob") && x->get("logprob")->is_null()) ++s.logprobs_null;
      else s.logprobs_summed += num_at(*x, {"logprob"}, 1) == -part_tokens;
    }
    return s;
  };
  const Seen plain = run(""), traced = run(",\"xenithium\":{\"trace\":true}");
  const Seen with_lp = run(",\"logprobs\":true,\"xenithium\":{\"trace\":true}");
  expect(traced.logprobs_null == traced.annotated && traced.times_ordered && with_lp.annotated > 0 && with_lp.logprobs_summed == with_lp.annotated &&
             with_lp.times_ordered && with_lp.last_t_ms > 0,
         "trace: logprob is null without logprobs, the sum of the part's tokens' with them (" + std::to_string(with_lp.logprobs_summed) + " of " +
             std::to_string(with_lp.annotated) + "); t_ms grows from the first token (" + std::to_string(with_lp.last_t_ms) + " ms at the last)");
  expect(plain.annotated == 0 && !plain.text.empty() && traced.text == plain.text && traced.completion == plain.completion && plain.completion == 13,
         "trace: the traced stream's text and usage equal the untraced one's (\"" + traced.text + "\", " + std::to_string(traced.completion) + " tokens)");
  expect(traced.annotated > 0 && traced.steps_ordered && traced.last_step == 4 && traced.draft_chunks >= 1 && traced.model_chunks >= 1 && traced.counts_ok,
         "trace: chunks carry their step (1 to 4), drafted 3 / accepted 3, and the drafts and the model's token come as their own chunks (" +
             std::to_string(traced.draft_chunks) + " draft, " + std::to_string(traced.model_chunks) + " model)");
  int st = 0;
  post(r.base + "/v1/chat/completions", kChatBody + ",\"max_tokens\":3,\"xenithium\":{\"trace\":\"light\"}}", &st);
  int st2 = 0;
  post(r.base + "/v1/chat/completions", kChatBody + ",\"max_tokens\":3,\"xenithium\":true}", &st2);
  int st3 = 0;
  const json::Value whole = post(r.base + "/v1/chat/completions", kChatBody + ",\"max_tokens\":3,\"xenithium\":{\"trace\":true,\"other\":1}}", &st3);
  expect(st == 400 && st2 == 400 && st3 == 200 && !whole.get("xenithium"),
         "trace: a level string and a non-object get 400; unknown fields are ignored; a body without streaming carries no trace");
}

// A prompt naming images (ids >= the vocabulary) has them encoded before its prefill calls
// (StepModel::prefill_inputs_*): in parts between decode steps while another request decodes, whole when nothing does,
// dropped on a cancel; outputs as the same prompt alone on a model without the work ahead.
void test_prefill_inputs() {
  constexpr int32_t kImageA = kVocab + 1, kImageB = kVocab + 2, kImageC = kVocab + 3;
  auto with_images = [](int i, int32_t first, int32_t second) {
    std::vector<int32_t> p = prompt_of(i, 20);
    p.insert(p.end(), 8, first);
    const auto mid = prompt_of(i + 1, 10);
    p.insert(p.end(), mid.begin(), mid.end());
    p.insert(p.end(), 8, second);
    p.push_back(5);
    return p;
  };
  const auto img_p = with_images(30, kImageA, kImageB), img_q = with_images(40, kImageC, kImageC);
  core::SamplingParams p;
  p.temperature = 0;
  p.max_tokens = 10;
  core::SamplingParams dp = p;
  dp.max_tokens = 1 << 20;
  auto solo_of = [&](const std::vector<int32_t> &prompt) {
    FakeModel fm(1, 8192, 256, kVocab);  // no work ahead: the call encodes its images itself
    core::BatchConfig bc;
    bc.log_interval_s = 0;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    e.submit(1, prompt, p);
    c.wait(1);
    e.stop();
    return c.toks[1];
  };
  const auto solo_p = solo_of(img_p), solo_q = solo_of(img_q);
  auto first_token = [](Collect &c, uint64_t id) {
    while (true) {
      {
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.toks[id].empty()) return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  };
  {  // beside a decoding request: parts of about prefill_part_ms, decode steps between them
    FakeModel fm(4, 8192, 256, kVocab);
    fm.img_units = 10, fm.img_unit_us = 3000;  // 30 ms per image: parts of 3 units at a 10 ms budget
    fm.step_us = 2000;
    core::BatchConfig bc;
    bc.log_interval_s = 0;
    bc.prefill_part_ms = 10;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    e.submit(1, prompt_of(8, 5), dp);
    first_token(c, 1);
    e.submit(2, img_p, p);
    c.wait(1);
    const int begins = fm.inputs_begins;
    e.submit(3, img_p, p);  // the same images again: encoded already, nothing ahead
    c.wait(2);
    // a cancel while the work is in parts
    e.submit(4, with_images(50, kVocab + 9, kVocab + 10), p);
    while (fm.inputs_begins == begins) std::this_thread::sleep_for(std::chrono::microseconds(100));
    e.cancel(4);
    c.wait(3);
    e.cancel(1);
    c.wait(4);
    e.stop();
    std::printf("  inputs ahead: %d jobs, %d parts, %d decode steps between parts, %d aborts, %d encoded inside a call\n", fm.inputs_begins, fm.inputs_parts,
                fm.steps_between_inputs, fm.inputs_aborts, fm.inline_encodes);
    expect(begins == 1 && fm.inputs_parts > 2 && fm.steps_between_inputs > 0,
           "batch engine: while a request decodes, a prompt's images are encoded in parts with decode steps between them");
    expect(fm.inputs_begins == 2 && fm.inline_encodes == 0, "batch engine: images already encoded need no work ahead; no call encodes inside");
    expect(c.toks[2] == solo_p && c.toks[3] == solo_p, "batch engine: a prompt whose images were encoded ahead == the prompt alone");
    expect(fm.inputs_aborts == 1 && c.fin.count(4) == 1, "batch engine: a cancel while its images are encoded drops the work");
    expect(fm.errors == 0, "batch engine: no prefill call while a prompt's images are encoded");
  }
  {  // nothing decoding: the work runs whole before the call; the call's time (the cost fit's sample) leaves it out
    FakeModel fm(2, 8192, 256, kVocab);
    fm.img_units = 10, fm.img_unit_us = 20000;  // 200 ms per image, a call ~1 ms
    fm.pf_us_fixed = 1000;
    core::BatchConfig bc;
    bc.log_interval_s = 0;
    bc.prefill_part_ms = 10;
    bc.prefix_cache = false;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    e.submit(1, img_p, p);
    c.wait(1);
    e.submit(2, img_q, p);  // a second image prompt: the fit takes its sample (it skips one far off its prediction)
    c.wait(2);
    e.stop();
    const auto [a, b] = e.pf_fit();
    const double predicted_ms = a + b * static_cast<double>(img_q.size());
    std::printf("  inputs whole: %d jobs, %d parts; the fit predicts %.1f ms for a %zu-row call\n", fm.inputs_begins, fm.inputs_parts, predicted_ms, img_q.size());
    expect(fm.inputs_begins == 2 && fm.inputs_parts == 2 && fm.inline_encodes == 0, "batch engine: with nothing decoding a prompt's images are encoded in one part");
    expect(c.toks[1] == solo_p && c.toks[2] == solo_q, "batch engine: images encoded whole ahead == the prompt alone");
    expect(predicted_ms < 100, "batch engine: the prefill cost fit leaves the images' encode out");
    expect(fm.errors == 0, "batch engine: no slot misuse with images encoded ahead");
  }
}

// The vision stall (Niluthon/Xenithium #67): an image's encode ran inside its prompt's first prefill call, so every
// decoding stream stopped for all of it. Modelled with a fake image of 20 units of 10 ms (two images: ~400 ms) and a
// stream decoding all along (2 ms steps); the longest gap between two of its steps while an image prompt arrives:
//   no hook (a model without work ahead: the encode inside the call): the gap is the whole encode;
//   the hook, the time budget (--max-num-batched-tokens 0): parts of about prefill_part_ms, a decode step between;
//   the hook under the token budget: a part is the time of the call the budget gives the prompt (the same share as text).
void test_vision_stall() {
  constexpr int32_t kImgA = kVocab + 21, kImgB = kVocab + 22;
  struct Out {
    double gap_ms = 0;
    int parts = 0, inline_encodes = 0, steps_between = 0, errors = 0;
    std::vector<int32_t> toks;
  };
  auto run = [&](bool hook, int tokens, int salt) {
    FakeModel fm(3, 8192, 256, kVocab);
    fm.img_units = 20, fm.img_unit_us = 10000;
    fm.step_us = 2000;
    fm.inputs_hook = hook;
    core::BatchConfig bc;
    bc.log_interval_s = 0;
    bc.prefill_part_ms = 20;
    bc.max_num_batched_tokens = tokens;
    bc.prefix_cache = false;
    core::BatchEngine e(fm, bc);
    Collect c;
    e.start(&c);
    core::SamplingParams dp;
    dp.temperature = 0;
    dp.max_tokens = 1 << 20;
    core::SamplingParams p = dp;
    p.max_tokens = 8;
    e.submit(1, prompt_of(8 + salt, 5), dp);
    while (true) {
      {
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.toks[1].empty()) break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    fm.last_step_t_ = std::chrono::steady_clock::now();  // the gap is counted from the arming: the stall may come before the next step
    fm.gap_track = true;
    std::vector<int32_t> pr = prompt_of(60 + salt, 20);
    pr.insert(pr.end(), 8, kImgA);
    pr.push_back(5);
    pr.insert(pr.end(), 8, kImgB);
    e.submit(2, pr, p);
    c.wait(1);
    fm.gap_track = false;
    e.cancel(1);
    c.wait(2);
    e.stop();
    return Out{fm.max_gap_ms, fm.inputs_parts, fm.inline_encodes, fm.steps_between_inputs, fm.errors, c.toks[2]};
  };
  // distinct image ids per run: a fake model's encoded set is per run already, the salt only varies the prompts
  const Out inside = run(false, 0, 0), timed = run(true, 0, 1), budget = run(true, 1024, 2);
  std::printf("  vision stall: encode inside the call: gap %.0f ms (%d encodes inside); parts of the time budget: gap %.0f ms, %d parts;\n"
              "                token budget: gap %.0f ms, %d parts\n",
              inside.gap_ms, inside.inline_encodes, timed.gap_ms, timed.parts, budget.gap_ms, budget.parts);
  expect(inside.inline_encodes == 2 && inside.gap_ms >= 300, "batch engine: with the encode inside the prompt's call, every decoding stream stops for all of it (the defect)");
  expect(timed.inline_encodes == 0 && timed.gap_ms <= 150 && timed.gap_ms * 2 < inside.gap_ms,
         "batch engine: the encode in parts keeps a decoding stream's gap to a part and a step, not the encode");
  expect(timed.parts > 5 && timed.steps_between > 0, "batch engine: a decode step runs between the encode's parts");
  expect(budget.inline_encodes == 0 && budget.gap_ms <= 300 && budget.gap_ms * 2 < inside.gap_ms,
         "batch engine: under the token budget the encode still leaves the decoding stream a step between its parts");
  expect(budget.parts < timed.parts, "batch engine: under the token budget a part is the time of the call the budget gives (longer than prefill_part_ms)");
  expect(inside.errors == 0 && timed.errors == 0 && budget.errors == 0, "batch engine: no slot misuse while images encode beside a decoding stream");
}

int main() {
  const std::string dir = write_tokenizer_dir();
  test_env_flags();
  test_sampler();
  test_sampler_fast();
  test_batch_engine();
  test_cands();
  test_unenforced_schema_rule();
  test_masked_cands();
  test_masked_trees();
  test_constraint_failure();
  test_match_budget();
  test_probe_match();
  test_match_budget_engine();
  test_jump_forward();
  test_grammar_checker();
  test_spec_cache();
  test_lane_workers();
  test_structured_fields_pass();
  test_foreign_draft_cands();
  test_denied_tokens();
  test_waiting_constraint_not_copied();
  test_grammar_draft_pick();
  test_constraint_note();
  test_framed_constraint();
  test_cand_fallback();
  test_cand_fallback_logprobs();
  g_mask_sel = true;  // again, candidates selected under the masks
  test_masked_cands();
  test_masked_trees();
  test_constraint_failure();
  test_jump_forward();
  test_grammar_draft_pick();
  test_cand_fallback();
  test_cand_fallback_logprobs();
  g_mask_sel = false;
  test_tree_spec();
  test_early_events();
  test_join_step();
  test_prefill_merge();
  test_prefill_interleave();
  test_wire_timeouts();
  test_kv_pool();
  test_kv_lend_park();
  test_kv_cached_free();
  test_kv_host_pool();
  test_prefix_disk_tier();
  test_kv_preempt_to_host();
  test_kv_preempt_to_host_cancel();
  test_yarn_tiers();
  test_prefix_cache();
  test_prefix_policy();
  test_resume_align_store();
  test_prefix_head();
  test_prefix_head_two_chats();
  test_prefill_fit();
  test_part_follows_step();
  test_long_prompt_parts();
  test_controls_engine();
  test_controls_paused_drafts();
  test_prefill_inputs();
  test_vision_stall();
  test_warm_up();
  test_constraint(dir);
  test_schema_unions(dir);
  test_server(dir);
  test_health_readiness(dir);
  test_cjk_mask_route(dir);
  test_prefix_mark(dir);
  test_cjk_mask(dir);
  test_schema_lengths(dir);
  test_prefix_mark(dir, "qwen4");
  test_context_error(dir);
  test_schema_objects(dir);
  test_image_refusal_status();
  test_images(dir);
  test_media_lane(dir);
  test_grammar_lanes(dir);
  test_responses(dir);
  test_responses_tools(dir);
  test_responses_codex_translation();
  test_responses_codex_calls(dir);
  test_required_defs(dir);
  test_messages_translation();
  test_messages(dir);
  test_seed_per_choice(dir);
  test_messages_tools(dir);
  test_messages_errors(dir);
  test_messages_effort(dir);
  test_messages_cache_share(dir);
  test_chat_tool_recovery(dir);
  test_chat_special_markup();
  test_thinking_default();
  test_muse_effort_thinking_off();
  test_steering(dir);
  test_cached_usage(dir);
  test_prepare(dir);
  test_console_status(dir);
  test_console_plan_floor(dir);
  test_requests_log(dir);
  test_request_timings_math();
  test_timings(dir);
  test_events_stream(dir);
  test_drain(dir);
  test_runtime_control(dir);
  test_runtime_control_spec(dir);
  test_tower_routes(dir);
  test_spec_control();
  test_runtime_control_verbs(dir);
  test_cjk_default_control(dir);
  test_ctl_engine();
  test_controls_one_state();
  test_stop_wait();
  test_loopback_admin(dir);
  test_runtime_control_admin(dir);
  test_controls_route(dir);
  test_bearer_backoff(dir);
  test_queue_auto(dir);
  test_media_client_left(dir);
  test_media_deadline(dir);
  test_api_keys(dir);
  test_model_alias(dir);
  test_vllm_compat(dir);
  test_trace(dir);
  test_sse_keepalive(dir);
  test_connection_limits(dir);
  test_early_refusals(dir);
  std::filesystem::remove_all(dir);
  std::printf("server: %d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
