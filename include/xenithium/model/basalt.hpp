// Xenithium · the .basalt model container (BASALTMF version 2), read-only: sections, the `meta` JSON's tensor table and
// the routed experts' layout. The Inkling 2 pack is the one file of this kind the engine reads.
//
// Layout (little-endian):
//   [0, 64)          header: magic "BASALTMF", u32 version (2), u32 section count, u64 file bytes, 40 reserved
//   [64, 64 KiB)     the directory: one 128 B entry per section (64 B NUL-padded name, u64 offset from the file's start,
//                    u64 bytes, 32 B SHA-256, 16 reserved)
//   sections         each starts at a multiple of 2 MiB
//
// Sections this reader interprets:
//   meta             JSON: arch ("inkling2"), gguf_kv, hf_config, dspark, tensors {name: {type_id, shape, bytes, offset
//                    [, section]}}. A tensor's bytes are raw GGUF tensor data at section.offset + offset (section "gguf"
//                    unless named), shape innermost dimension first, offset a multiple of 4 KiB.
//   experts.layout   text, first line "# experts v6 ...", then one line per layer: layer gu_type d_type offset blob_bytes
//                    (offset relative to `experts`). Expert e of a layer is blob_bytes at offset + e x blob_bytes: the
//                    gate, up (each [inter][hidden]) and down ([hidden][inter]) matrices, row-major, in this order.
//                      type 40 (NVFP4): 36 B per 64 values (4 E4M3 group scales, 32 bytes of E2M1 nibble pairs), then a
//                                       16 B tail: fp32 {s_gate, s_up, s_down, 0}
//                      type 8 (Q8_0):   34 B per 32 values (fp16 scale, 32 int8), no tail
//   tokenizer/<file> the tokenizer directory's files, read through section_text()
// The other sections (gguf, experts, vision/mmproj) are raw bytes that the tables above point into.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/util/json.hpp"

namespace xenithium::model {

inline constexpr uint64_t kBasaltHeaderBytes = 64ull << 10;   // the header and the directory fit in it
inline constexpr uint64_t kBasaltSectionAlign = 2ull << 20;
inline constexpr uint64_t kBasaltTensorAlign = 4096;           // of a tensor's offset in its section
inline constexpr int kBasaltTypeF32 = 0, kBasaltTypeQ8 = 8, kBasaltTypeBf16 = 30;  // tensor types (GGUF ids)
inline constexpr int kBasaltExpertNvfp4 = 40, kBasaltExpertQ8 = 8;                  // experts.layout types

struct BasaltSection {
  std::string name;
  uint64_t offset = 0, bytes = 0;  // offset from the file's start
  std::array<uint8_t, 32> sha256{};  // as stored; open() does not hash the sections
};

struct BasaltTensor {
  std::string name;
  int type = 0;               // kBasaltTypeF32 / kBasaltTypeBf16 / kBasaltTypeQ8
  std::vector<int64_t> dims;  // innermost first (GGUF order): a matrix [out][in] has dims {in, out}
  uint64_t offset = 0;        // ABSOLUTE file offset
  uint64_t bytes = 0;
  std::string section;

  int64_t elems() const;
  int64_t row_elems() const { return dims.front(); }      // the innermost dimension
  int64_t rows() const { return elems() / row_elems(); }  // every outer dimension multiplied
};

struct BasaltExpertLayer {
  int layer = 0;
  int gate_up_type = 0, down_type = 0;  // kBasaltExpertNvfp4 or kBasaltExpertQ8, equal in a layer
  uint64_t offset = 0;                  // ABSOLUTE file offset of expert 0
  uint64_t blob_bytes = 0;              // bytes per expert
};

// Bytes of one expert (gate + up + down, and the NVFP4 tail) of the layout type; 0 for a type or shape the layout
// cannot hold (NVFP4: hidden and inter multiples of 64; Q8_0: of 32).
uint64_t basalt_expert_blob_bytes(int type, int64_t hidden, int64_t inter);

// One mapped .basalt file. open() throws std::runtime_error naming the file and the broken rule.
class BasaltFile {
 public:
  static BasaltFile open(const std::string &path);

  BasaltFile() = default;
  BasaltFile(BasaltFile &&o) noexcept;
  BasaltFile &operator=(BasaltFile &&o) noexcept;
  BasaltFile(const BasaltFile &) = delete;
  BasaltFile &operator=(const BasaltFile &) = delete;
  ~BasaltFile();

  const std::string &path() const { return path_; }
  const uint8_t *data() const { return map_; }
  uint64_t size() const { return size_; }

  // ---- sections ----
  const std::vector<BasaltSection> &sections() const { return sections_; }  // directory order
  const BasaltSection *section(std::string_view name) const;                // nullptr when absent
  std::span<const uint8_t> section_bytes(std::string_view name) const;      // throws when absent
  std::string_view section_text(std::string_view name) const;               // throws when absent

  // ---- meta ----
  const json::Value &meta() const { return meta_; }
  const json::Value &hf_config() const { return *hf_config_; }  // an empty object when meta has none
  const json::Value &gguf_kv() const { return *gguf_kv_; }
  // gguf_kv numbers; kv_int throws when the key is absent or not a number, kv_int_or does not.
  int64_t kv_int(std::string_view key) const;
  int64_t kv_int_or(std::string_view key, int64_t fallback) const;
  double kv_num_or(std::string_view key, double fallback) const;

  // ---- tensors (meta.tensors) ----
  const std::vector<BasaltTensor> &tensors() const { return tensors_; }  // by name, ascending
  const BasaltTensor *tensor(std::string_view name) const;               // nullptr when absent
  const BasaltTensor &need(std::string_view name) const;                 // throws when absent
  std::vector<const BasaltTensor *> tensors_with_prefix(std::string_view prefix) const;  // e.g. "dspark."
  const uint8_t *tensor_data(const BasaltTensor &t) const { return map_ + t.offset; }

  // ---- DSpark (the drafter's tensors are `dspark.*` entries of the tensor table) ----
  bool has_dspark() const;                                   // at least one `dspark.` tensor
  const json::Value &dspark_meta() const { return *dspark_; }  // meta.dspark; a null value when absent

  // ---- routed experts ----
  int layers() const { return layers_; }              // inkling2.block_count
  int hidden() const { return hidden_; }              // inkling2.embedding_length
  int expert_count() const { return expert_count_; }  // inkling2.expert_count
  int expert_inter() const { return expert_inter_; }  // inkling2.expert_feed_forward_length
  const std::vector<BasaltExpertLayer> &expert_layers() const { return expert_layers_; }  // index = layer
  const uint8_t *expert(int layer, int e) const;  // blob_bytes of the layer; throws outside the table

  // ---- vocabulary ----
  int64_t vocab() const { return vocab_; }  // rows of token_embd.weight: the working vocabulary (padded ids are not in it)
  int64_t eos() const { return eos_; }      // tokenizer.ggml.eos_token_id, -1 when absent
  int64_t pad() const { return pad_; }      // tokenizer.ggml.padding_token_id, -1 when absent

 private:
  void close() noexcept;
  void parse_directory();
  void parse_meta();
  void parse_experts();

  std::string path_;
  const uint8_t *map_ = nullptr;
  uint64_t size_ = 0;
  std::vector<BasaltSection> sections_;
  json::Value meta_;
  const json::Value *hf_config_ = nullptr, *gguf_kv_ = nullptr, *dspark_ = nullptr;  // into meta_ or the statics
  std::vector<BasaltTensor> tensors_;
  std::vector<BasaltExpertLayer> expert_layers_;
  int layers_ = 0, hidden_ = 0, expert_count_ = 0, expert_inter_ = 0;
  int64_t vocab_ = 0, eos_ = -1, pad_ = -1;
};

}  // namespace xenithium::model
