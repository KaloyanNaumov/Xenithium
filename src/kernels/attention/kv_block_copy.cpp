#include "xenithium/kernels/attention/kv_block_copy.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

namespace xenithium::kernels {

class KvBlockFillK;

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

sycl::event kv_block_fill(sycl::queue &q, const KvBlockLayout &y, const KvBlockLayer *layers, const KvBlockFill *fills, int n, const uint8_t *staged) {
  if (n <= 0) return {};
  using word = uint32_t;
  for (const int bytes : y.row_bytes)
    if (bytes % static_cast<int>(sizeof(word)) != 0)
      throw std::invalid_argument("kv_block_fill: rows are copied by 4-byte words, got a row of " + std::to_string(bytes) + " bytes");
  const size_t block_words = y.block_bytes() / sizeof(word);
  return q.parallel_for<KvBlockFillK>(sycl::range<2>(static_cast<size_t>(n), block_words), [=](sycl::item<2> it) {
    const KvBlockFill &f = fills[it[0]];
    const KvBlockLayer &layer = layers[f.layer];
    const word value = reinterpret_cast<const word *>(staged)[it[0] * block_words + it[1]];
    size_t at = it[1] * sizeof(word);  // the word's byte in the block, then in its buffer's part of it
    int buf = 0;
    while (at >= y.buf_bytes(buf)) at -= y.buf_bytes(buf++);
    const size_t head_bytes = static_cast<size_t>(y.block_rows) * y.row_bytes[static_cast<size_t>(buf)];
    const int h = static_cast<int>(at / head_bytes);
    *reinterpret_cast<word *>(layer.pool.base[static_cast<size_t>(buf)] + y.offset(buf, f.place, h) + at % head_bytes) = value;
    if (it[1] == 0) {
      layer.blocks[f.entry] = f.place;
      if (f.evicted >= 0) layer.blocks[f.evicted] = ~f.evicted;
    }
  });
}

}  // namespace xenithium::kernels
