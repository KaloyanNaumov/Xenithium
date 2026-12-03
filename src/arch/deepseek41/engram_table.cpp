// Xenithium · deepseek41 n-gram table: row ids, IQ4_NL row decode, gathers by direct reads.
// The row ids follow llama.cpp's engram_hash (deepseek41.cpp) and the row decode its dequantize_row_iq4_nl.
// Derived from ggml (llama.cpp), MIT License, Copyright (c) 2023-2024 The ggml authors.
#include "xenithium/arch/deepseek41/engram_table.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/tile/iq_tile.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::arch::deepseek41 {

namespace {

constexpr const char *kTable = "per_layer_token_embd.weight";

int64_t now_ns() { return std::chrono::steady_clock::now().time_since_epoch().count(); }

uint16_t bf16_rne(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

}  // namespace

EngramIds EngramIds::from_gguf(const model::GgufModel &g) {
  EngramIds e;
  const auto &layers = g.get_ints("deepseek41.ple.layers");
  const auto &mult = g.get_ints("deepseek41.ple.layer_multipliers");
  const auto &offs = g.get_ints("deepseek41.ple.head_offsets");
  const auto &primes = g.get_ints("deepseek41.ple.head_vocab_sizes");
  const auto &map = g.get_ints("deepseek41.engram.token_map");
  const int64_t pad_id = g.get_int("deepseek41.engram.pad_token_id");
  if (layers.size() != kEngramLayers || g.get_int("deepseek41.ple.ngram_size") != kEngramNgram ||
      g.get_int("deepseek41.ple.heads_per_ngram") != kEngramHeads ||
      g.get_int("deepseek41.embedding_length_per_layer_input") != kEngramHeadDim || mult.size() != e.mult.size() ||
      offs.size() != e.offset.size() || primes.size() != e.prime.size() || pad_id < 0 ||
      pad_id >= static_cast<int64_t>(map.size()))
    throw std::runtime_error("engram: the GGUF's ple / engram metadata does not match the DeepSeek-V4.1 layout");
  for (int i = 0; i < kEngramLayers; ++i) e.layers[i] = static_cast<int>(layers[i]);
  for (size_t i = 0; i < mult.size(); ++i) e.mult[i] = static_cast<uint64_t>(mult[i]);
  for (size_t i = 0; i < primes.size(); ++i) {
    if (primes[i] < 2 || offs[i] < 0 || offs[i] + primes[i] > INT32_MAX) throw std::runtime_error("engram: head bucket range out of range");
    e.prime[i] = static_cast<uint32_t>(primes[i]);
    e.offset[i] = static_cast<uint32_t>(offs[i]);
  }
  e.token_map.assign(map.begin(), map.end());
  e.pad = e.token_map[pad_id];
  return e;
}

EngramIds EngramIds::from_config(const std::string &model_dir) {
  std::ifstream f(model_dir + "/config.json");
  std::stringstream ss;
  ss << f.rdbuf();
  json::Value c;
  std::string err;
  if (!f || !json::parse(ss.str(), c, &err)) throw std::runtime_error("engram: " + model_dir + "/config.json: " + err);
  auto ints = [&](const char *k) {
    const json::Value *a = c.get_array(k);
    if (!a) throw std::runtime_error(std::string("engram: config.json has no ") + k);
    std::vector<int64_t> v;
    for (const auto &x : a->arr) v.push_back(static_cast<int64_t>(x.num));
    return v;
  };
  auto num = [&](const char *k) {
    const json::Value *x = c.get(k);
    if (!x || !x->is_number()) throw std::runtime_error(std::string("engram: config.json has no ") + k);
    return static_cast<int64_t>(x->num);
  };
  const auto layers = ints("engram_layers"), mult = ints("engram_multipliers"), offs = ints("engram_head_offsets"),
             sizes = ints("engram_head_sizes");
  const int64_t pad_id = num("engram_pad_id");
  if (layers.size() != kEngramLayers || num("engram_ngram") != kEngramNgram || num("engram_heads") != kEngramHeads ||
      num("engram_dim") != kEngramHeadDim || mult.size() != std::tuple_size<decltype(EngramIds::mult)>::value ||
      offs.size() != std::tuple_size<decltype(EngramIds::offset)>::value || sizes.size() != offs.size())
    throw std::runtime_error("engram: config.json engram_* does not match the DeepSeek-V4.1 layout");
  EngramIds e;
  for (int i = 0; i < kEngramLayers; ++i) e.layers[i] = static_cast<int>(layers[i]);
  for (size_t i = 0; i < mult.size(); ++i) e.mult[i] = static_cast<uint64_t>(mult[i]);
  for (size_t i = 0; i < offs.size(); ++i) {
    if (sizes[i] < 2 || offs[i] < 0 || offs[i] + sizes[i] > INT32_MAX) throw std::runtime_error("engram: head bucket range out of range");
    e.prime[i] = static_cast<uint32_t>(sizes[i]);
    e.offset[i] = static_cast<uint32_t>(offs[i]);
  }
  const json::Value *tm = c.get("engram_token_map");
  const std::string tm_path = model_dir + "/" + (tm && tm->is_string() ? tm->str : std::string("engram_token_map.bin"));
  std::ifstream t(tm_path, std::ios::binary | std::ios::ate);
  const auto bytes = static_cast<size_t>(t.tellg());
  if (!t || bytes % 4) throw std::runtime_error("engram: cannot read " + tm_path);
  e.token_map.resize(bytes / 4);
  t.seekg(0);
  t.read(reinterpret_cast<char *>(e.token_map.data()), static_cast<std::streamsize>(bytes));
  if (pad_id < 0 || pad_id >= static_cast<int64_t>(e.token_map.size())) throw std::runtime_error("engram: pad id out of the token map");
  e.pad = e.token_map[pad_id];
  return e;
}

// llama.cpp deepseek41.cpp engram_hash: shift 0 is the token itself. Once a shift is blocked (sequence start or a dead
// token), it and every longer shift take the pad id.
void EngramIds::ids(const int32_t *seq, int64_t pos, int64_t n, int64_t *out) const {
  const auto cid = [&](int32_t t) -> int64_t { return t < 0 || t >= static_cast<int32_t>(token_map.size()) ? -1 : token_map[t]; };
  for (int64_t i = 0; i < n; ++i) {
    const int64_t p = pos + i;
    uint64_t toks[kEngramNgram];
    bool blocked = false;
    for (int s = 0; s < kEngramNgram; ++s) {
      const int64_t c = p - s < 0 ? -1 : cid(seq[p - s]);
      blocked = blocked || c == -1;
      toks[s] = static_cast<uint64_t>(blocked ? pad : c);
    }
    for (int e = 0; e < kEngramLayers; ++e) {
      const uint64_t *m = mult.data() + e * kEngramNgram;
      const uint32_t *pr = prime.data() + e * kEngramCols;
      const uint32_t *of = offset.data() + e * kEngramCols;
      int64_t *o = out + i * kEngramRowsPerToken + e * kEngramCols;
      uint64_t rolling = toks[0] * m[0];
      for (int k = 1; k < kEngramNgram; ++k) {
        rolling ^= toks[k] * m[k];
        for (int h = 0; h < kEngramHeads; ++h) {
          const int col = (k - 1) * kEngramHeads + h;
          o[col] = static_cast<int64_t>(rolling % pr[col] + of[col]);
        }
      }
    }
  }
}

void engram_decode_row_f32(const uint8_t *row, float *out) {
  for (int b = 0; b < kEngramHeadDim / 32; ++b) {
    const uint8_t *blk = row + 18 * b;
    _Float16 dh;
    std::memcpy(&dh, blk, 2);
    const float d = static_cast<float>(dh);
    const uint8_t *qs = blk + 2;
    for (int j = 0; j < 16; ++j) {
      out[32 * b + j] = d * static_cast<float>(kernels::iq::kvalues_iq4nl[qs[j] & 0xf]);
      out[32 * b + j + 16] = d * static_cast<float>(kernels::iq::kvalues_iq4nl[qs[j] >> 4]);
    }
  }
}

void engram_decode_row_bf16(const uint8_t *row, uint16_t *out) {
  float f[kEngramHeadDim];
  engram_decode_row_f32(row, f);
  for (int i = 0; i < kEngramHeadDim; ++i) out[i] = bf16_rne(f[i]);
}

namespace {
const model::GgufTensor &table_tensor(const model::GgufModel &g) {
  const model::GgufTensor &t = g.at(kTable);
  if (t.type != model::GgmlType::iq4_nl || t.row_elems() != kEngramHeadDim || t.row_bytes() != kEngramRowBytes)
    throw std::runtime_error("engram: per_layer_token_embd.weight is not IQ4_NL rows of 256");
  return t;
}
}  // namespace

EngramTable::EngramTable(const model::GgufModel &g, Options opt)
    : EngramTable(EngramIds::from_gguf(g), g.shards().at(table_tensor(g).shard).path, table_tensor(g).offset, table_tensor(g).rows(), opt) {}

EngramTable::EngramTable(EngramIds ids, const std::string &table_path, uint64_t offset, int64_t rows, Options opt)
    : ids_(std::move(ids)), opt_(opt) {
  const int64_t last = static_cast<int64_t>(ids_.offset.back()) + ids_.prime.back();
  if (last > rows) throw std::runtime_error("engram: the head offsets reach past the table's rows");
  reader_ = std::make_unique<model::RowReader>(std::vector<model::RowReader::Segment>{{table_path, offset, rows}}, kEngramRowBytes, 1, opt.direct);
  if (opt.cache_bytes >= 2 * sizeof(Slot)) {  // at least 2 slots: bits >= 1 keeps shift_ below 64
    int bits = 0;
    while ((sizeof(Slot) << (bits + 1)) <= opt.cache_bytes) ++bits;
    cache_.resize(size_t{1} << bits);
    shift_ = 64 - bits;
  }
}

void EngramTable::start(const int64_t *ids, int64_t n) {
  t0_ns_ = now_ns();
  job_ids_ = ids;
  job_n_ = n;
  miss_ids_.clear();
  miss_pos_.clear();
  const int64_t rows = n * kEngramRowsPerToken;
  for (int64_t i = 0; i < rows; ++i) {
    const Slot *s = cache_slot(ids[i]);
    if (s && s->id == ids[i]) continue;
    miss_ids_.push_back(ids[i]);
    miss_pos_.push_back(i);
  }
  hits_ += rows - static_cast<int64_t>(miss_ids_.size());
  reads_ += static_cast<int64_t>(miss_ids_.size());
  miss_rows_.resize(miss_ids_.size() * kEngramRowBytes);
  reader_->start(miss_ids_.data(), miss_ids_.size(), miss_rows_.data());
}

void EngramTable::finish(uint16_t *e) {
  reader_->finish();
  const double ms = static_cast<double>(now_ns() - t0_ns_) * 1e-6;
  if (ms > opt_.slow_ms) {
    ++slow_;
    std::fprintf(stderr, "engram: %lld rows (%zu from the drive) took %.1f ms (slow gather %lld)\n",
                 static_cast<long long>(job_n_ * kEngramRowsPerToken), miss_ids_.size(), ms, static_cast<long long>(slow_));
  }
  // Hits first: a miss's cache insert below can take the slot of a hit of this job.
  const int64_t rows = job_n_ * kEngramRowsPerToken;
  std::vector<uint8_t> hit(static_cast<size_t>(rows), 1);
  for (const int64_t i : miss_pos_) hit[i] = 0;
  for (int64_t i = 0; i < rows; ++i)
    if (hit[i]) engram_decode_row_bf16(cache_slot(job_ids_[i])->row, e + i * kEngramHeadDim);
  for (size_t k = 0; k < miss_ids_.size(); ++k) {
    const uint8_t *row = miss_rows_.data() + k * kEngramRowBytes;
    engram_decode_row_bf16(row, e + miss_pos_[k] * kEngramHeadDim);
    if (Slot *s = cache_slot(miss_ids_[k])) {
      s->id = miss_ids_[k];
      std::memcpy(s->row, row, kEngramRowBytes);
    }
  }
}

}  // namespace xenithium::arch::deepseek41
