// Xenithium · the live expert exchange engine (arch/common/exchange.hpp) on the cards, with the store shape of glm53 or
// deepseek41. Recorded decode routes (the format of tools/probe/xchg_replay.cpp) take the place of the model:
//   each step: on each card a kernel reads the table entry of every pick of the step and, for a hot pick, a checksum of
//   the whole card blob; on card 0 the same kernel counts the picks into the read counters (as the route launch does).
//   Then the host pads the step to --step-ms and calls tick(1).
// Checks:
//   - every hot pick's blob has the checksum of gather() for that expert: a table entry points to a blob only after the
//     blob's copy is complete; every cold pick's entry is handle(m, e) with flag 2;
//   - check_tables() == 0 at the end, the engine stays on, and it made exchanges;
//   - the engine's hit rate equals the one of the tables that the kernels read;
//   - tick() never waits for the worker: its longest call is under --tick-max-ms;
//   - without --slow: the hit rate is within 0.02 of a replay of the same routes through model::Placement, with the same
//     start placement and a delay of 3 (tools/probe/xchg_replay.cpp --delay 3);
//   - --slow 1 (a run in a scope with IOReadBandwidthMax on the GGUF drive): skipped_cold + late_worker > 0
//     (moves whose pages were not in the cache within read_ms, or boundaries where the copy stage waited).
// The start hot set's pages are dropped after their checksums, so an expert that leaves VRAM needs a drive read (the
// case when the page cache cannot hold the cold experts). The rank (and so the start hot set) is the decode picks of
// the other prompts of --routes.
// xenithium-test-exchange --model DIR --routes ROUTES_DIR [--prompt ID] [--ds41 1] [--cards 0] [--hot-gib 2] [--limit 2]
//                         [--steps 256] [--step-ms 30] [--cache-gib 4] [--slow 0] [--tick-max-ms 20] [--min-avail-gib 30]
// Without --model (ctest): skip. It needs a GPU slot.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/arch/common/exchange.hpp"
#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/model/placement.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/util/json.hpp"

namespace {

namespace c = xenithium::arch::common;
using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

double mem_available_gib() {
  std::ifstream f("/proc/meminfo");
  for (std::string line; std::getline(f, line);)
    if (line.rfind("MemAvailable:", 0) == 0) return std::stod(line.substr(13)) / 1048576.0;  // kB
  return 0;
}

std::string read_file(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

struct Routes {
  std::string id;
  std::vector<int16_t> decode;  // [tokens][layers][topk]
};

// meta.json and <id>.routes.i16 (as tools/probe/xchg_replay.cpp reads them); top-k follows from the file size
std::vector<Routes> load_routes(const std::string &dir, int L, int E, int &K) {
  xenithium::json::Value meta;
  std::string err;
  if (!xenithium::json::parse(read_file(dir + "/meta.json"), meta, &err)) throw std::runtime_error("meta.json: " + err);
  std::vector<Routes> out;
  K = 0;
  for (const auto &p : meta.get_array("prompts")->arr) {
    Routes r;
    r.id = *p.get_string("id");
    const size_t np = static_cast<size_t>(p.get("n_prompt")->num), ng = static_cast<size_t>(p.get("n_gen")->num);
    const std::string raw = read_file(dir + "/" + r.id + ".routes.i16");
    const size_t per = raw.size() / sizeof(int16_t) / (np + ng);
    if (per * (np + ng) * sizeof(int16_t) != raw.size() || per % static_cast<size_t>(L)) throw std::runtime_error(r.id + ": size");
    const int k = static_cast<int>(per / static_cast<size_t>(L));
    if (K && k != K) throw std::runtime_error(r.id + ": another top-k");
    K = k;
    r.decode.resize(ng * per);
    std::memcpy(r.decode.data(), raw.data() + np * per * sizeof(int16_t), r.decode.size() * sizeof(int16_t));
    for (int16_t e : r.decode)
      if (e < 0 || e >= E) throw std::runtime_error(r.id + ": expert id out of range");
    out.push_back(std::move(r));
  }
  return out;
}

// the checksum that the step kernel takes of a card blob: sum of word x (2 i + 1) over the 64-bit words of the stride
uint64_t checksum(const uint8_t *p, size_t stride) {
  uint64_t acc = 0;
  for (size_t i = 0; i < stride / 8; ++i) {
    uint64_t w;
    std::memcpy(&w, p + i * 8, 8);
    acc += w * (2 * i + 1);
  }
  return acc;
}

struct PickOut {
  uint64_t sum, ptr;
  uint32_t flag, pad;
};

// The same routes through model::Placement with the store's start placement, a delay of 3 (the engine's pipeline:
// score, choose, copy, finish).
double replay(const std::vector<int16_t> &dec, int L, int E, int K, int steps, const std::vector<uint8_t> &start,
              const std::vector<double> &rank, int limit, double half_life, double prior_tokens) {
  using xenithium::model::Placement;
  Placement pl(L, E, start, &rank, xenithium::model::PlacementOptions::per_step(limit, half_life), prior_tokens * K);
  struct Pending {
    int ready, m, out, in;
  };
  std::vector<Pending> flight;
  std::vector<uint8_t> tables = start, ne(start.size()), nl(start.size());
  double hits = 0, picks = 0;
  for (int t = 0; t < steps; ++t) {
    for (const auto &f : flight)
      if (f.ready <= t) tables[static_cast<size_t>(f.m) * E + f.out] = 0, tables[static_cast<size_t>(f.m) * E + f.in] = 1;
    flight.erase(std::remove_if(flight.begin(), flight.end(), [&](const Pending &f) { return f.ready <= t; }), flight.end());
    for (int m = 0; m < L; ++m) {
      std::vector<int32_t> ids(static_cast<size_t>(K));
      for (int k = 0; k < K; ++k) {
        ids[static_cast<size_t>(k)] = dec[(static_cast<size_t>(t) * L + m) * K + k];
        hits += tables[static_cast<size_t>(m) * E + ids[static_cast<size_t>(k)]];
        picks += 1;
      }
      pl.add(m, ids.data(), K);
    }
    std::fill(ne.begin(), ne.end(), uint8_t{0});
    std::fill(nl.begin(), nl.end(), uint8_t{0});
    for (const auto &f : flight) ne[static_cast<size_t>(f.m) * E + f.out] = 1, nl[static_cast<size_t>(f.m) * E + f.in] = 1;
    for (const auto &w : pl.round(&ne, &nl)) flight.push_back({t + 4, w.layer, w.hot, w.cold});
  }
  return hits / picks;
}

}  // namespace

int main(int argc, char **argv) {
  std::string model, routes_dir, prompt, cards = "0";
  bool ds41 = false, slow = false;
  double hot_gib = 2, step_ms = 30, cache_gib = 4, tick_max_ms = 20, min_avail = 30;
  int limit = 2, steps = 256;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--model") model = v;
    else if (k == "--routes") routes_dir = v;
    else if (k == "--prompt") prompt = v;
    else if (k == "--ds41") ds41 = v != "0";
    else if (k == "--cards") cards = v;
    else if (k == "--hot-gib") hot_gib = std::stod(v);
    else if (k == "--limit") limit = std::stoi(v);
    else if (k == "--steps") steps = std::stoi(v);
    else if (k == "--step-ms") step_ms = std::stod(v);
    else if (k == "--cache-gib") cache_gib = std::stod(v);
    else if (k == "--slow") slow = v != "0";
    else if (k == "--tick-max-ms") tick_max_ms = std::stod(v);
    else if (k == "--min-avail-gib") min_avail = std::stod(v);
    else {
      std::fprintf(stderr, "unknown option %s\n", k.c_str());
      return 2;
    }
  }
  if (model.empty() || routes_dir.empty()) {
    std::printf("exchange: skip (no --model / --routes; this test needs a GPU slot)\n");
    return 0;
  }
  if (mem_available_gib() < min_avail) {
    std::fprintf(stderr, "exchange: MemAvailable %.1f GiB < %.1f GiB: not started\n", mem_available_gib(), min_avail);
    return 1;
  }
  try {
    std::vector<size_t> ranks;
    std::stringstream ss(cards);
    for (std::string t; std::getline(ss, t, ',');) ranks.push_back(std::stoul(t));
    c::IqStoreConfig cfg;
    if (ds41) cfg = c::IqStoreConfig{0, 40, 384, 5120, 2304, 2};
    cfg.cards = static_cast<int>(ranks.size());
    const int L = cfg.layers, E = cfg.experts, C = cfg.cards;
    const size_t LE = static_cast<size_t>(L) * static_cast<size_t>(E);

    int K = 0;
    const std::vector<Routes> rs = load_routes(routes_dir, L, E, K);
    if (rs.size() < 2) throw std::runtime_error("--routes: 2 or more prompts (the rank comes from the others)");
    size_t me = 0;
    while (me < rs.size() && !prompt.empty() && rs[me].id != prompt) ++me;
    if (me == rs.size()) throw std::runtime_error("--prompt " + prompt + ": not in meta.json");
    std::vector<double> rank(LE, 0.0);
    for (size_t j = 0; j < rs.size(); ++j)
      if (j != me)
        for (size_t i = 0; i < rs[j].decode.size(); ++i) rank[(i / static_cast<size_t>(K)) % static_cast<size_t>(L) * E + static_cast<size_t>(rs[j].decode[i])] += 1;
    const std::vector<int16_t> &dec = rs[me].decode;
    steps = std::min(steps, static_cast<int>(dec.size() / (static_cast<size_t>(L) * K)));

    const auto loader = xenithium::l0::Loader::open();
    xenithium::Fabric fab(loader, ranks, false);
    c::IqExpertStore store(fab, cfg);
    c::IqStoreOptions so;
    so.model_dir = model;
    so.hot_bytes_per_card = static_cast<int64_t>(hot_gib * 1073741824.0);
    so.rank = &rank;
    so.populate = false;
    so.spares = c::ExpertExchange::spares_for(limit);
    store.load(so);
    std::vector<uint8_t> start(LE);
    int nhot = 0;
    for (int m = 0; m < L; ++m)
      for (int e = 0; e < E; ++e) nhot += start[static_cast<size_t>(m) * E + e] = store.hot(m, e) ? 1 : 0;
    std::printf("exchange: %s, prompt %s, %d steps, %d slots x %d experts, top-%d, %d card(s); %d hot experts (%.2f GiB per card), "
                "%d spare blobs\n", ds41 ? "deepseek41" : "glm53", rs[me].id.c_str(), steps, L, E, K, C, nhot,
                static_cast<double>(store.hot_bytes(0)) / 1073741824.0, store.spares_free());

    // the checksums of the start hot set, then its pages leave the page cache (an expert that leaves needs a drive read)
    size_t max_stride = 0;
    for (int m = 0; m < L; ++m) max_stride = std::max(max_stride, store.layout(m).stride);
    std::vector<uint8_t> buf(max_stride);
    std::unordered_map<uint64_t, uint64_t> want;  // (m, e, card) -> checksum of gather()
    auto key = [&](int m, int e, int k) { return (static_cast<uint64_t>(m) * E + e) * 8 + k; };
    auto want_sum = [&](int m, int e, int k) {
      const auto it = want.find(key(m, e, k));
      if (it != want.end()) return it->second;
      store.gather(m, e, k, buf.data());
      return want[key(m, e, k)] = checksum(buf.data(), store.layout(m).stride);
    };
    const auto tw = clk::now();
    for (int m = 0; m < L; ++m)
      for (int e = 0; e < E; ++e)
        if (start[static_cast<size_t>(m) * E + e]) {
          for (int k = 0; k < C; ++k) want_sum(m, e, k);
          store.drop(m, e);
        }
    std::printf("exchange: start checksums %.1f s\n", ms_since(tw) / 1e3);

    // the tables on each card (hot: the card blob, flag 0; cold: the handle, flag 2) and the read counters on card 0
    c::ExchangeTables t;
    t.slots = L, t.experts = E, t.topk = K, t.rank = &rank;
    for (int k = 0; k < C; ++k) {
      std::vector<const uint8_t *> tab(LE);
      std::vector<uint8_t> cold(LE);
      for (int m = 0; m < L; ++m)
        for (int e = 0; e < E; ++e) {
          const size_t i = static_cast<size_t>(m) * E + e;
          tab[i] = store.hot(m, e) ? store.card_blob(m, e, k) : reinterpret_cast<const uint8_t *>(c::IqExpertStore::handle(m, e));
          cold[i] = store.hot(m, e) ? 0 : 2;
        }
      auto *dt = static_cast<const uint8_t **>(fab.alloc(static_cast<size_t>(k), LE * sizeof(void *)));
      auto *dc = static_cast<uint8_t *>(fab.alloc(static_cast<size_t>(k), LE));
      fab.compute(static_cast<size_t>(k)).memcpy(dt, tab.data(), LE * sizeof(void *));
      fab.compute(static_cast<size_t>(k)).memcpy(dc, cold.data(), LE).wait();
      t.tab.push_back(dt), t.cold.push_back(dc);
    }
    t.hits = static_cast<uint32_t *>(fab.alloc(0, LE * 4));
    fab.compute(0).memset(t.hits, 0, LE * 4).wait();

    c::ExchangeOptions xo;
    xo.on = true;
    xo.limit = limit;
    xo.cache_gib = cache_gib;
    if (const char *v = std::getenv("XEN_XCHG_ASYNC_TICK"); v == nullptr || std::strcmp(v, "0") != 0) xo.async_tick = true;  // as glm53 sets it
    c::ExpertExchange xchg(fab, store, t, xo);
    std::printf("exchange: %s\n", xchg.setup_line().c_str());

    const int P = L * K;
    auto *picks = static_cast<uint32_t *>(fab.alloc_host(static_cast<size_t>(P) * 4));
    auto *strides = static_cast<uint64_t *>(fab.alloc_host(static_cast<size_t>(L) * 8));
    for (int m = 0; m < L; ++m) strides[m] = store.layout(m).stride;
    std::vector<PickOut *> out(static_cast<size_t>(C));
    for (int k = 0; k < C; ++k) out[static_cast<size_t>(k)] = static_cast<PickOut *>(fab.alloc_host(static_cast<size_t>(P) * sizeof(PickOut)));

    int64_t blob_bad = 0, ptr_bad = 0, hot_seen = 0, table_hits = 0, table_picks = 0;
    double tick_max = 0, tick_sum = 0, step_sum = 0;
    for (int s = 0; s < steps; ++s) {
      const auto t0 = clk::now();
      for (int p = 0; p < P; ++p) picks[p] = static_cast<uint32_t>((p / K) * E + dec[static_cast<size_t>(s) * P + p]);
      for (int k = 0; k < C; ++k) {
        const uint8_t *const *tab = t.tab[static_cast<size_t>(k)];
        const uint8_t *cold = t.cold[static_cast<size_t>(k)];
        uint32_t *hits = k == 0 ? t.hits : nullptr;
        PickOut *o = out[static_cast<size_t>(k)];
        const uint32_t *pk = picks;
        const uint64_t *st = strides;
        const uint32_t Eu = static_cast<uint32_t>(E);
        constexpr size_t WG = 256;
        fab.compute(static_cast<size_t>(k)).parallel_for(sycl::nd_range<1>(static_cast<size_t>(P) * WG, WG), [=](sycl::nd_item<1> it) {
          const size_t p = it.get_group(0), lid = it.get_local_id(0);
          const uint32_t i = pk[p];
          const uint32_t flag = cold[i];
          const uint8_t *ptr = tab[i];
          uint64_t acc = 0;
          if (flag == 0) {
            const uint64_t *w = reinterpret_cast<const uint64_t *>(ptr);
            const size_t n = st[i / Eu] / 8;
            for (size_t j = lid; j < n; j += WG) acc += w[j] * (2 * j + 1);
          }
          acc = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<uint64_t>());
          if (lid == 0) {
            o[p] = {acc, reinterpret_cast<uint64_t>(ptr), flag, 0u};
            if (hits) hits[i] += 1;  // the ids of one step are distinct: no two groups add to one counter
          }
        });
      }
      for (int k = 0; k < C; ++k) fab.compute(static_cast<size_t>(k)).wait();
      for (int k = 0; k < C; ++k)
        for (int p = 0; p < P; ++p) {
          const PickOut &o = out[static_cast<size_t>(k)][p];
          const int m = p / K, e = dec[static_cast<size_t>(s) * P + p];
          if (o.flag == 0) {
            ++hot_seen;
            if (o.sum != want_sum(m, e, k)) ++blob_bad;
          } else if (o.flag != 2 || o.ptr != c::IqExpertStore::handle(m, e)) {
            ++ptr_bad;
          }
          if (k == 0) table_hits += o.flag == 0 ? 1 : 0, ++table_picks;
        }
      step_sum += ms_since(t0);
      const double left = step_ms - ms_since(t0);
      if (left > 0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(left));
      const auto tt = clk::now();
      xchg.tick(1);
      const double tk = ms_since(tt);
      tick_max = std::max(tick_max, tk), tick_sum += tk;
    }
    for (int k = 0; k < C; ++k) fab.compute(static_cast<size_t>(k)).wait();
    const int64_t tab_bad = xchg.check_tables();
    xchg.settle();  // the last step's reads are still with the scorer
    const auto &x = xchg.stats();
    const double table_rate = static_cast<double>(table_hits) / static_cast<double>(table_picks);
    const double pred = replay(dec, L, E, K, steps, start, rank, limit, xo.half_life, xo.prior_tokens);
    std::printf("exchange: %s\n", xchg.stats_line().c_str());
    std::printf("exchange: step work %.2f ms mean (padded to %.0f ms), tick %.3f ms mean, %.3f ms max; %lld hot picks checked, %lld blobs "
                "wrong, %lld cold entries wrong; check_tables %lld wrong; hit rate engine %.4f, tables %.4f, replay (delay 3) %.4f\n",
                step_sum / steps, step_ms, tick_sum / steps, tick_max, static_cast<long long>(hot_seen), static_cast<long long>(blob_bad),
                static_cast<long long>(ptr_bad), static_cast<long long>(tab_bad), x.hit_rate(), table_rate, pred);
    bool ok = blob_bad == 0 && ptr_bad == 0 && tab_bad == 0 && xchg.on() && x.exchanges > 0 && tick_max < tick_max_ms &&
              std::fabs(x.hit_rate() - table_rate) < 1e-9;
    if (slow) ok = ok && x.skipped_cold + x.late_worker > 0;  // the page-read bound (or a late worker) took the slow reads
    else ok = ok && std::fabs(x.hit_rate() - pred) <= 0.02;
    for (int k = 0; k < C; ++k) fab.release(out[static_cast<size_t>(k)]);
    fab.release(picks), fab.release(strides);
    std::printf("exchange: %s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "exchange: %s\n", e.what());
    return 1;
  }
}
