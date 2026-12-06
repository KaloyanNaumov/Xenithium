// Xenithium · how an arch module's dense plan lies on the cards: each tensor's slice per card (which source rows, the
// columns, the packed format) and the VRAM it takes, from the checkpoint's tensor headers alone (no tensor data, no
// device). The dense store (load/dense_store.hpp) loads exactly these slices; the memory plan sums the same bytes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::load {

// Every slice starts on this boundary within its card's block.
inline constexpr size_t kDenseAlign = 4096;
[[nodiscard]] constexpr size_t dense_align_up(size_t v) { return (v + kDenseAlign - 1) / kDenseAlign * kDenseAlign; }

// The rows of a [d0][...] tensor that card `card` of `cards` holds under a rows split with
// these sections (empty = one section): each section's contiguous 1/cards, in section order.
std::vector<std::pair<int64_t, int64_t>> slice_rows(int64_t d0, const std::vector<int64_t> &sections, int card, int cards);

// The logical k (input columns) of a packed int4 tensor in its layout.
[[nodiscard]] int64_t w4_k(const model::TensorInfo &t, model::DenseSpec::W4Layout layout);

// One tensor's slice on one card: where its rows come from and what it takes there.
struct DenseSlice {
  size_t spec = 0;  // index in the plan
  int card = 0;
  const model::TensorInfo *t = nullptr;
  std::vector<std::pair<int64_t, int64_t>> src_rows{};  // source row ranges, in slice order
  std::vector<const model::TensorInfo *> src_t{};  // the tensor of each range (appends)
  std::vector<const model::TensorInfo *> src_s{};  // w4: the scale tensor of each range
  std::vector<const model::TensorInfo *> src_z{};  // w4 gptq: the qzeros tensor of each range; ct_zp: weight_zero_point
  int64_t G = 128;  // w4: k per scale (ct_zp: 32)
  // w4 ct_zp: the zero-point nibbles [k/64][rows_pad] within the slice; affine: the bf16 biases [k/64][rows_pad]
  size_t zero_off = 0;
  int64_t col0 = 0;  // first source column (cols split; w4: in k elements)
  int64_t rows = 0, cols = 0, rows_pad = 0;  // slice; rows padded to 16 for matrices (w4: cols = k)
  size_t esize = 0;  // source element size
  size_t bytes = 0, scale_off = 0;  // its VRAM (aligned) and its scales' offset within it
  size_t payload = 0;  // the bytes of the data and scales themselves
};

// Every (spec, card) slice of a plan, in plan order then card order; a host-split tensor once (card 0). Throws on a
// tensor the plan cannot store as declared (its name and the reason).
[[nodiscard]] std::vector<DenseSlice> dense_slices(const model::Checkpoint &ck, const std::vector<model::DenseSpec> &plan, int cards);

// The VRAM a plan's slices take on each card (host-split tensors apart).
[[nodiscard]] std::vector<size_t> dense_card_bytes(const model::Checkpoint &ck, const std::vector<model::DenseSpec> &plan, int cards);

}  // namespace xenithium::load
