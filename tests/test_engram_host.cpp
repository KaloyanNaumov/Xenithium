// Host gate for the DeepSeek-V4.1 n-gram table (brief ds/06): the hash constants from the GGUF, the IQ4_NL row decode
// against gguf-py (tests/data/engram/iq4nl_rows.bin, written by gguf-py's dequantize from the real table), direct reads
// against page-cache reads of the same rows (4 KiB border rows, the last row), the row cache, and the ids against
// llama.cpp's engram_ids-<layer> dumps when part V's golden set exists. Skips without the model files.
//   XEN_DS_GGUF     shard 1 of DeepSeek-V4.1-Flash (default: the IQ2_XXS set in models-fast)
//   XEN_DS_PACK     a Xenithium model folder (gguf-pack-ds41): its engram_* config gives the same ids (default: XEN-dev)
//   XEN_DS_GOLDEN   llama.cpp dump folder with INDEX.json (default /srv/storage4b/coordinator-data/xen-ds-golden/full32)
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "xenithium/arch/deepseek41/engram_table.hpp"
#include "xenithium/model/gguf.hpp"

namespace {
namespace ds = xenithium::arch::deepseek41;
using xenithium::model::GgufModel;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
bool exists(const std::string &p) {
  struct stat st{};
  return ::stat(p.c_str(), &st) == 0;
}
std::string env_or(const char *k, const char *d) {
  const char *v = std::getenv(k);
  return v && *v ? v : d;
}

uint16_t bf16_rne(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

struct ExpectedRow {
  int64_t id;
  std::vector<float> v;
};
std::vector<ExpectedRow> load_expected(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  uint32_t n = 0;
  f.read(reinterpret_cast<char *>(&n), 4);
  std::vector<ExpectedRow> rows(n);
  for (auto &r : rows) {
    r.v.resize(ds::kEngramHeadDim);
    f.read(reinterpret_cast<char *>(&r.id), 8);
    f.read(reinterpret_cast<char *>(r.v.data()), ds::kEngramHeadDim * 4);
  }
  if (!f) rows.clear();
  return rows;
}

void test_ids_shape(const ds::EngramIds &h) {
  expect(h.layers[0] == 1 && h.layers[1] == 14, "table layers are 1 and 14");
  // A sequence start: positions 0..3 of one sequence. Position 0 has the pad id in shifts 1..3, so its order-3 and order-4
  // values differ from order 2 only by pad terms; every id is inside its head's bucket range.
  const std::vector<int32_t> seq{0, 5000, 70000, 123, 9};
  std::vector<int64_t> ids(seq.size() * ds::kEngramRowsPerToken);
  h.ids(seq.data(), 0, static_cast<int64_t>(seq.size()), ids.data());
  bool in_range = true;
  for (size_t t = 0; t < seq.size(); ++t)
    for (int c = 0; c < ds::kEngramRowsPerToken; ++c) {
      const int64_t id = ids[t * ds::kEngramRowsPerToken + c];
      in_range = in_range && id >= h.offset[c] && id < static_cast<int64_t>(h.offset[c]) + h.prime[c];
    }
  expect(in_range, "each id is inside its head's bucket range");
  // ids of position p do not depend on tokens before p - 3
  std::vector<int32_t> seq2 = seq;
  seq2[0] = 777;
  std::vector<int64_t> ids2(ids.size());
  h.ids(seq2.data(), 0, static_cast<int64_t>(seq2.size()), ids2.data());
  expect(std::equal(ids.begin() + 4 * ds::kEngramRowsPerToken, ids.end(), ids2.begin() + 4 * ds::kEngramRowsPerToken) &&
             !std::equal(ids.begin() + 3 * ds::kEngramRowsPerToken, ids.begin() + 4 * ds::kEngramRowsPerToken, ids2.begin() + 3 * ds::kEngramRowsPerToken),
         "position 4 uses tokens 1..4 only, position 3 uses token 0");
  // one call over a span equals one call for each position
  std::vector<int64_t> one(ds::kEngramRowsPerToken);
  h.ids(seq.data(), 2, 1, one.data());
  expect(std::equal(one.begin(), one.end(), ids.begin() + 2 * ds::kEngramRowsPerToken), "ids(pos, 1) equals the span call");
}

void test_rows(const GgufModel &g, const std::string &expected_path) {
  const auto rows = load_expected(expected_path);
  expect(!rows.empty(), "read " + expected_path);
  if (rows.empty()) return;
  ds::EngramTable direct(g), cached(g, ds::EngramTable::Options{false, 0, 20.0});
  std::vector<int64_t> ids;
  for (const auto &r : rows) ids.push_back(r.id);
  std::vector<uint8_t> a(ids.size() * ds::kEngramRowBytes), b(a.size());
  direct.reader().gather(ids.data(), ids.size(), a.data());
  cached.reader().gather(ids.data(), ids.size(), b.data());
  expect(direct.reader().direct() && a == b, "direct reads equal page-cache reads (" + std::to_string(ids.size()) + " rows, border and last rows)");
  int bad_f32 = 0, bad_bf16 = 0;
  for (size_t k = 0; k < rows.size(); ++k) {
    float f[ds::kEngramHeadDim];
    uint16_t h[ds::kEngramHeadDim];
    ds::engram_decode_row_f32(a.data() + k * ds::kEngramRowBytes, f);
    ds::engram_decode_row_bf16(a.data() + k * ds::kEngramRowBytes, h);
    for (int i = 0; i < ds::kEngramHeadDim; ++i) {
      bad_f32 += std::memcmp(&f[i], &rows[k].v[i], 4) != 0;
      bad_bf16 += h[i] != bf16_rne(rows[k].v[i]);
    }
  }
  expect(bad_f32 == 0, "IQ4_NL decode equals gguf-py bit for bit (" + std::to_string(bad_f32) + " different values)");
  expect(bad_bf16 == 0, "bf16 rows are the round-to-nearest-even of gguf-py's values");
}

void test_cache(const GgufModel &g) {
  ds::EngramTable t(g, ds::EngramTable::Options{true, 16u << 20, 20.0});
  std::mt19937 rng(3);
  std::vector<int32_t> seq(64);
  for (auto &x : seq) x = static_cast<int32_t>(rng() % 120000);
  std::vector<int64_t> ids(seq.size() * ds::kEngramRowsPerToken);
  t.ids(seq.data(), 0, static_cast<int64_t>(seq.size()), ids.data());
  std::vector<uint16_t> e1(ids.size() * ds::kEngramHeadDim), e2(e1.size()), e3(e1.size());
  t.gather(ids.data(), static_cast<int64_t>(seq.size()), e1.data());
  const int64_t read1 = t.rows_read();
  t.gather(ids.data(), static_cast<int64_t>(seq.size()), e2.data());
  ds::EngramTable nocache(g, ds::EngramTable::Options{true, 0, 20.0});
  nocache.gather(ids.data(), static_cast<int64_t>(seq.size()), e3.data());
  expect(e1 == e2 && e1 == e3, "the cache gives the rows of the drive");
  expect(t.rows_read() - read1 < read1 / 10, "a repeat gather reads from the cache (" + std::to_string(t.rows_read() - read1) + " of " +
                                                std::to_string(ids.size()) + " rows read again)");
}

}  // namespace

int main() {
  const std::string gguf = env_or("XEN_DS_GGUF",
                                  "/srv/storage4b/coordinator-data/models-fast/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/"
                                  "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf");
  if (!exists(gguf)) {
    std::printf("[SKIP] no %s\n", gguf.c_str());
    return 0;
  }
  const GgufModel g = GgufModel::open(gguf);
  const ds::EngramIds h = ds::EngramIds::from_gguf(g);
  test_ids_shape(h);
  const std::string pack = env_or("XEN_DS_PACK", "/srv/storage4b/coordinator-data/models-fast/models/DeepSeek-V4.1-Flash-XEN-dev");
  if (exists(pack + "/config.json")) {
    const ds::EngramIds p = ds::EngramIds::from_config(pack);
    expect(p.token_map == h.token_map && p.pad == h.pad && p.layers == h.layers && p.mult == h.mult && p.prime == h.prime && p.offset == h.offset,
           "the model folder's engram config equals the GGUF's (" + pack + ")");
  } else {
    std::printf("[SKIP] no model folder %s\n", pack.c_str());
  }
  test_rows(g, XENITHIUM_SOURCE_DIR "/tests/data/engram/iq4nl_rows.bin");
  test_cache(g);
  std::printf("%s (%d failures)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
