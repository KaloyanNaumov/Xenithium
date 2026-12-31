#include "xenithium/kernels/attention/kv_block_copy.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

namespace xenithium::kernels {

class KvBlockFillK;
class KvBlockMoveK;

KvBlockLayout kv_block_layout(const QsaShape &s) {
  const bool scaled = qsa_kv_scaled(s.kv);
  KvBlockLayout y;
  y.row_bytes = {static_cast<int>(kQsaDim) * s.kv_elem(), s.v_row_bytes(), scaled ? static_cast<int>(sizeof(float)) : 0, scaled ? s.v_scale_bytes() : 0};
  y.hkv = s.hkv();
  y.page_rows = s.page_tokens();
  y.block_rows = kQsaCompress / s.kv_ways();
  return y;
}

KvBlockBufs kv_block_bufs(const QsaCache &c) {
  return {{c.k, c.v, reinterpret_cast<uint8_t *>(c.ks), reinterpret_cast<uint8_t *>(c.vs)}};
}

void kv_block_gather(const KvBlockLayout &y, const KvBlockBufs &host, int32_t entry, uint8_t *staged) {
  for (int b = 0; b < kKvBlockBufs; ++b) {
    const size_t bytes = static_cast<size_t>(y.block_rows) * y.row_bytes[static_cast<size_t>(b)];
    if (bytes == 0) continue;
    for (int h = 0; h < y.hkv; ++h, staged += bytes) std::memcpy(staged, host.base[static_cast<size_t>(b)] + y.offset(b, entry, h), bytes);
  }
}

namespace {
using word = uint32_t;

// where a word of a block (KvBlockLayout's order) lies in a layer's buffers
struct WordAt {
  int buf = 0, head = 0;
  size_t byte = 0;  // of the head's rows
};
WordAt word_at(const KvBlockLayout &y, size_t w) {
  WordAt x{.byte = w * sizeof(word)};
  while (x.byte >= y.buf_bytes(x.buf)) x.byte -= y.buf_bytes(x.buf++);
  const size_t head_bytes = static_cast<size_t>(y.block_rows) * y.row_bytes[static_cast<size_t>(x.buf)];
  x.head = static_cast<int>(x.byte / head_bytes);
  x.byte %= head_bytes;
  return x;
}
word &pool_word(const KvBlockLayout &y, const KvBlockLayer &layer, int32_t place, const WordAt &x) {
  return *reinterpret_cast<word *>(layer.pool.base[static_cast<size_t>(x.buf)] + y.offset(x.buf, place, x.head) + x.byte);
}
void point_entries(const KvBlockLayer &layer, const KvBlockFill &f) {
  layer.blocks[f.entry] = f.place;
  if (f.evicted >= 0) layer.blocks[f.evicted] = ~f.evicted;
}

size_t block_words(const KvBlockLayout &y, const char *caller) {
  for (const int bytes : y.row_bytes)
    if (bytes % static_cast<int>(sizeof(word)) != 0)
      throw std::invalid_argument(std::string(caller) + ": rows are copied by 4-byte words, got a row of " + std::to_string(bytes) + " bytes");
  return y.block_bytes() / sizeof(word);
}
}  // namespace

sycl::event kv_block_fill(sycl::queue &q, const KvBlockLayout &y, const KvBlockLayer *layers, const KvBlockFill *fills, int n, const uint8_t *staged) {
  if (n <= 0) return {};
  const size_t words = block_words(y, "kv_block_fill");
  return q.parallel_for<KvBlockFillK>(sycl::range<2>(static_cast<size_t>(n), words), [=](sycl::item<2> it) {
    const KvBlockFill &f = fills[it[0]];
    pool_word(y, layers[f.layer], f.place, word_at(y, it[1])) = reinterpret_cast<const word *>(staged)[it[0] * words + it[1]];
    if (it[1] == 0) point_entries(layers[f.layer], f);
  });
}

sycl::event kv_block_move(sycl::queue &q, const KvBlockLayout &y, const KvBlockLayer *layers, const KvBlockMove *moves, int n) {
  if (n <= 0) return {};
  const size_t words = block_words(y, "kv_block_move");
  return q.parallel_for<KvBlockMoveK>(sycl::range<2>(static_cast<size_t>(n), words), [=](sycl::item<2> it) {
    const KvBlockMove &m = moves[it[0]];
    const KvBlockLayer &layer = layers[m.to.layer];
    const WordAt at = word_at(y, it[1]);
    pool_word(y, layer, m.to.place, at) = pool_word(y, layer, m.from, at);
    if (it[1] == 0) point_entries(layer, m.to);
  });
}

}  // namespace xenithium::kernels
