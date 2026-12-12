// Xenithium · a compressed-tensors int8 Linear's rows as the dense store keeps them (DenseSpec::ct_i8): the checkpoint's
// codes byte for byte and each output row's scale widened to fp32. Host only, header only (the dense store and its test
// share it, so the loader's conversion is the one the test reads).
//
// compressed-tensors `int-quantized`, weights `strategy channel`, symmetric: w[r][c] = code[r][c] x scale[r], one scale
// per output row, codes in [-128, 127] (its symmetric range is [-128, 127], the scale amax / 127.5: a row's largest value
// lands on +127 or -128). The engine's own int8 matrices clamp to +-127 with scale amax / 127: the two grids differ by
// 127.5 / 127, so re-quantising this file's weights through the engine's rule re-rounds them (on the QFN export 0.06-1.7 %
// of the codes, by one, in a quarter to two thirds of the rows; every row holding a -128 moves); the codes are taken as written.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "xenithium/load/dense_layout.hpp"
#include "xenithium/model/dtype.hpp"

namespace xenithium::load {

// Scale element `i` of a tensor of dtype `dt` (bf16, f16 or f32) as fp32; exact for all three.
inline float ct_scale_at(const uint8_t *base, model::DType dt, int64_t i) {
  if (dt == model::DType::f32) {
    float f;
    std::memcpy(&f, base + static_cast<size_t>(i) * 4, 4);
    return f;
  }
  uint16_t u;
  std::memcpy(&u, base + static_cast<size_t>(i) * 2, 2);
  if (dt == model::DType::bf16) {
    const uint32_t b = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
  }
  _Float16 h;
  std::memcpy(&h, &u, 2);
  return static_cast<float>(h);
}

// One output row: `cols` codes copied unchanged to `dst`, the row's scale returned as fp32.
inline float ct_i8_row(const uint8_t *codes, int64_t cols, int8_t *dst, const uint8_t *scales, model::DType scale_dtype, int64_t row) {
  std::memcpy(dst, codes, static_cast<size_t>(cols));
  return ct_scale_at(scales, scale_dtype, row);
}

// Row `r` of a card's slice (DenseSlice, ct_i8): its codes, this card's columns of them, into `dst` (it.cols bytes) and the
// scale of its source row. `data(tensor)` gives a tensor's bytes (the dense store's read buffer; a test's file bytes).
// Source rows follow the slice's ranges in order (the first tensor's, then each appended tensor's own).
template <class Data>
inline float ct_i8_slice_row(const DenseSlice &it, int64_t r, Data &&data, int8_t *dst) {
  size_t i = 0;
  while (r >= it.src_rows[i].second - it.src_rows[i].first) {
    r -= it.src_rows[i].second - it.src_rows[i].first;
    ++i;
  }
  const int64_t sr = it.src_rows[i].first + r;
  const model::TensorInfo &t = *it.src_t[i];
  const int64_t src_cols = t.numel() / std::max<int64_t>(1, t.dim(0));
  const uint8_t *codes = data(t) + static_cast<size_t>(sr * src_cols + it.col0);
  return ct_i8_row(codes, it.cols, dst, data(*it.src_s[i]), it.src_s[i]->dtype, sr);
}

}  // namespace xenithium::load
