// Xenithium · Inkling 2 host gate: the .basalt container reader and the full-vocabulary KLD reference.
// 1. A synthetic pack (2 MiB-aligned sections, tensors of each type, a dspark tensor, one NVFP4 and one Q8_0 expert
//    layer of 64 x 64) read back through every accessor, then one broken copy per rule the reader refuses.
// 2. A synthetic `_logits_` base (odd vocabulary: padded rows) read back; the row score against values worked out
//    here for a 4-entry vocabulary (the -16 cut, the first-argmax ties), the summary's percentile rule.
#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/eval/kld_file.hpp"
#include "xenithium/model/basalt.hpp"

using namespace xenithium;

static int failures = 0;
#define CHECK(c)                                                       \
  do {                                                                 \
    if (!(c)) {                                                        \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
      ++failures;                                                      \
    }                                                                  \
  } while (0)

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr int kHidden = 64, kInter = 64, kExperts = 2, kVocab = 5;
constexpr uint64_t kNvfp4Blob = 2 * 64 * 36 + 64 * 36 + 16;      // 6,928: 36 B per 64 values, three matrices, the tail
constexpr uint64_t kQ8Blob = 2 * 64 * (2 * 34) + 64 * (2 * 34);  // 13,056: 34 B per 32 values

uint8_t pool_byte(uint64_t i) { return static_cast<uint8_t>(i * 7 + 3); }

// What a broken copy changes.
struct Break {
  bool magic = false, size_field = false, overlap = false, misaligned = false, tensor_span = false, blob_bytes = false, pool_short = false;
  bool arch = false, tensor_bytes = false;
};

struct Sec {
  std::string name;
  uint64_t offset;
  std::string bytes;
};

void put(std::string &s, uint64_t at, const void *p, size_t n) {
  if (s.size() < at + n) s.resize(at + n, '\0');
  std::memcpy(s.data() + at, p, n);
}

void write_pack(const std::string &path, const Break &br) {
  std::string experts(kExperts * (kNvfp4Blob + kQ8Blob), '\0');
  for (uint64_t i = 0; i < experts.size(); ++i) experts[i] = static_cast<char>(pool_byte(i));
  if (br.pool_short) experts.resize(experts.size() - 1);
  const std::string layout = "# experts v6: layer gu_type d_type offset blob_bytes (n_expert 2, total 39968)\n0 40 40 0 " +
                             std::to_string(br.blob_bytes ? kNvfp4Blob - 36 : kNvfp4Blob) + "\n1 8 8 " + std::to_string(kExperts * kNvfp4Blob) + " " +
                             std::to_string(kQ8Blob) + "\n";

  // gguf: token_embd.weight bf16 [5][64] at 0, blk.0.attn_q.weight q8_0 [3][64] at 4096, output_norm.weight f32 [64]
  // at 8192, dspark.markov.w1 bf16 [5][8] at 12288
  std::string gguf;
  std::vector<float> norm(kHidden);
  for (int i = 0; i < kHidden; ++i) norm[static_cast<size_t>(i)] = static_cast<float>(i) + 0.5f;
  put(gguf, 8192, norm.data(), norm.size() * 4);
  const uint16_t w1 = 0x3f80;  // bf16 1.0
  put(gguf, 12288 + 78, &w1, 2);
  const std::string meta =
      std::string("{\"format\":\"basalt\",\"version\":2,\"arch\":\"") + (br.arch ? "glm53" : "inkling2") +
      "\",\"gguf_kv\":{\"inkling2.block_count\":2,\"inkling2.embedding_length\":64,\"inkling2.expert_count\":2,"
      "\"inkling2.expert_feed_forward_length\":64,\"tokenizer.ggml.eos_token_id\":4,\"tokenizer.ggml.padding_token_id\":3},"
      "\"hf_config\":{\"model_type\":\"inkling2_loop\"},\"dspark\":{\"source\":\"mtp.safetensors\"},\"tensors\":{"
      "\"token_embd.weight\":{\"type\":\"BF16\",\"type_id\":30,\"shape\":[64,5],\"bytes\":640,\"offset\":0},"
      "\"blk.0.attn_q.weight\":{\"type\":\"Q8_0\",\"type_id\":8,\"shape\":[64,3],\"bytes\":" + (br.tensor_bytes ? "192" : "204") + ",\"offset\":4096},"
      "\"output_norm.weight\":{\"type\":\"F32\",\"type_id\":0,\"shape\":[64],\"bytes\":256,\"offset\":" + (br.tensor_span ? "16384" : "8192") + ",\"section\":\"gguf\"},"
      "\"dspark.markov.w1\":{\"type\":\"BF16\",\"type_id\":30,\"shape\":[8,5],\"bytes\":80,\"offset\":12288}}}";

  std::vector<Sec> secs = {
      {"tokenizer/chat_template.jinja", 2 * kMiB, "{{ messages }}"},
      {"experts", 4 * kMiB, experts},
      {"experts.layout", 6 * kMiB, layout},
      {"gguf", 8 * kMiB, gguf},
      {"meta", 10 * kMiB, meta},
  };
  if (br.overlap) secs[2].offset = 4 * kMiB;       // experts.layout on top of experts
  if (br.misaligned) secs[3].offset += 4096;       // gguf off its 2 MiB boundary
  const uint64_t file_bytes = 10 * kMiB + meta.size();

  std::string head(64 + secs.size() * 128, '\0');
  std::memcpy(head.data(), br.magic ? "BASALTMX" : "BASALTMF", 8);
  const uint32_t version = 2, count = static_cast<uint32_t>(secs.size());
  const uint64_t size_field = br.size_field ? file_bytes + 1 : file_bytes;
  std::memcpy(head.data() + 8, &version, 4);
  std::memcpy(head.data() + 12, &count, 4);
  std::memcpy(head.data() + 16, &size_field, 8);
  for (size_t i = 0; i < secs.size(); ++i) {
    char *e = head.data() + 64 + i * 128;
    std::memcpy(e, secs[i].name.data(), secs[i].name.size());
    const uint64_t bytes = secs[i].bytes.size();
    std::memcpy(e + 64, &secs[i].offset, 8);
    std::memcpy(e + 72, &bytes, 8);
  }
  const int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
  if (fd < 0) throw std::runtime_error("cannot write " + path);
  bool ok = ::pwrite(fd, head.data(), head.size(), 0) == static_cast<ssize_t>(head.size());
  for (const Sec &s : secs) ok = ok && ::pwrite(fd, s.bytes.data(), s.bytes.size(), static_cast<off_t>(s.offset)) == static_cast<ssize_t>(s.bytes.size());
  ok = ok && ::ftruncate(fd, static_cast<off_t>(file_bytes)) == 0;  // the holes between the sections stay sparse
  ::close(fd);
  if (!ok) throw std::runtime_error("short write to " + path);
}

// The reader refuses the file and its message holds `needle`.
template <typename Open>
bool refused(Open open, const char *needle) {
  try {
    open();
  } catch (const std::runtime_error &e) {
    if (std::strstr(e.what(), needle)) return true;
    std::fprintf(stderr, "refused with another message: %s (wanted '%s')\n", e.what(), needle);
    return false;
  }
  std::fprintf(stderr, "accepted (wanted the refusal '%s')\n", needle);
  return false;
}

void test_basalt(const std::string &dir) {
  const std::string good = dir + "/good.basalt";
  write_pack(good, {});
  model::BasaltFile opened = model::BasaltFile::open(good);
  model::BasaltFile f = std::move(opened);  // the accessors below read the moved-to object
  CHECK(opened.data() == nullptr);
  CHECK(f.path() == good && f.size() == 10 * kMiB + f.section("meta")->bytes);

  CHECK(f.sections().size() == 5 && f.sections()[1].name == "experts");
  CHECK(f.section("gguf") && f.section("gguf")->offset == 8 * kMiB && f.section("gguf")->bytes == 12288 + 80);
  CHECK(f.section("dense") == nullptr);
  CHECK(f.section_text("tokenizer/chat_template.jinja") == "{{ messages }}");
  CHECK(f.section_bytes("experts").size() == kExperts * (kNvfp4Blob + kQ8Blob) && f.section_bytes("experts").data() == f.data() + 4 * kMiB);
  CHECK(refused([&] { (void)f.section_bytes("vision/mmproj"); }, "no section vision/mmproj"));

  CHECK(*f.meta().get_string("arch") == "inkling2");
  CHECK(f.hf_config().get_string("model_type") && *f.hf_config().get_string("model_type") == "inkling2_loop");
  CHECK(f.gguf_kv().get("inkling2.block_count") != nullptr);
  CHECK(f.kv_int("inkling2.embedding_length") == 64 && f.kv_int_or("inkling2.loop.count", 3) == 3 && f.kv_num_or("inkling2.absent", 0.5) == 0.5);
  CHECK(refused([&] { (void)f.kv_int("inkling2.absent"); }, "no number inkling2.absent"));
  CHECK(f.layers() == 2 && f.hidden() == kHidden && f.expert_count() == kExperts && f.expert_inter() == kInter);
  CHECK(f.vocab() == kVocab && f.eos() == 4 && f.pad() == 3);

  CHECK(f.tensors().size() == 4 && f.tensors()[0].name == "blk.0.attn_q.weight");  // by name
  const model::BasaltTensor *q = f.tensor("blk.0.attn_q.weight");
  CHECK(q && q->type == model::kBasaltTypeQ8 && q->dims == std::vector<int64_t>({64, 3}) && q->bytes == 204 && q->offset == 8 * kMiB + 4096);
  CHECK(q && q->section == "gguf" && q->rows() == 3 && q->row_elems() == 64 && q->elems() == 192);
  CHECK(f.tensor("blk.0.attn_k.weight") == nullptr);
  CHECK(refused([&] { (void)f.need("blk.0.attn_k.weight"); }, "no tensor blk.0.attn_k.weight"));
  const model::BasaltTensor &norm = f.need("output_norm.weight");
  CHECK(norm.type == model::kBasaltTypeF32 && norm.offset == 8 * kMiB + 8192 && f.tensor_data(norm) == f.data() + norm.offset);
  float n7 = 0;
  std::memcpy(&n7, f.tensor_data(norm) + 7 * 4, 4);
  CHECK(n7 == 7.5f);
  const model::BasaltTensor &embd = f.need("token_embd.weight");
  CHECK(embd.type == model::kBasaltTypeBf16 && embd.rows() == kVocab && embd.bytes == 640);

  CHECK(f.has_dspark() && f.dspark_meta().get_string("source") && *f.dspark_meta().get_string("source") == "mtp.safetensors");
  const std::vector<const model::BasaltTensor *> ds = f.tensors_with_prefix("dspark.");
  CHECK(ds.size() == 1 && ds[0]->name == "dspark.markov.w1" && ds[0]->dims == std::vector<int64_t>({8, 5}));
  uint16_t last = 0;
  if (ds.size() == 1) std::memcpy(&last, f.tensor_data(*ds[0]) + 78, 2);
  CHECK(last == 0x3f80);
  CHECK(f.tensors_with_prefix("blk.").size() == 1 && f.tensors_with_prefix("zz").empty());

  CHECK(model::basalt_expert_blob_bytes(model::kBasaltExpertNvfp4, 2304, 1152) == 4478992);
  CHECK(model::basalt_expert_blob_bytes(model::kBasaltExpertQ8, 2304, 1152) == 8460288);
  CHECK(model::basalt_expert_blob_bytes(model::kBasaltExpertNvfp4, 96, 64) == 0 && model::basalt_expert_blob_bytes(12, 64, 64) == 0);
  CHECK(f.expert_layers().size() == 2);
  const model::BasaltExpertLayer &l0 = f.expert_layers()[0], &l1 = f.expert_layers()[1];
  CHECK(l0.layer == 0 && l0.gate_up_type == 40 && l0.down_type == 40 && l0.offset == 4 * kMiB && l0.blob_bytes == kNvfp4Blob);
  CHECK(l1.layer == 1 && l1.gate_up_type == 8 && l1.down_type == 8 && l1.offset == 4 * kMiB + kExperts * kNvfp4Blob && l1.blob_bytes == kQ8Blob);
  CHECK(f.expert(0, 1) == f.data() + 4 * kMiB + kNvfp4Blob && f.expert(0, 1)[5] == pool_byte(kNvfp4Blob + 5));
  const uint64_t e11 = kExperts * kNvfp4Blob + kQ8Blob;  // layer 1, expert 1, in the pool
  CHECK(f.expert(1, 1)[0] == pool_byte(e11) && f.expert(1, 1)[kQ8Blob - 1] == pool_byte(e11 + kQ8Blob - 1));
  CHECK(refused([&] { (void)f.expert(1, 2); }, "no expert 2 of layer 1"));
  CHECK(refused([&] { (void)f.expert(2, 0); }, "no expert 0 of layer 2"));

  const std::string bad = dir + "/bad.basalt";
  const auto broken = [&](const Break &br, const char *needle) {
    write_pack(bad, br);
    return refused([&] { (void)model::BasaltFile::open(bad); }, needle);
  };
  CHECK(broken({.magic = true}, "magic is not BASALTMF"));
  CHECK(broken({.size_field = true}, "the header gives"));
  CHECK(broken({.overlap = true}, "sections experts and experts.layout overlap"));
  CHECK(broken({.misaligned = true}, "section gguf at offset 8392704 is not on a 2 MiB boundary"));
  CHECK(broken({.tensor_span = true}, "tensor output_norm.weight: [16384, +256) is outside section gguf"));
  CHECK(broken({.blob_bytes = true}, "6892 bytes per expert, type 40 experts of 64 x 64 take 6928"));
  CHECK(broken({.pool_short = true}, "its 2 experts end past the experts section"));
  CHECK(broken({.arch = true}, "not an inkling2 pack"));
  CHECK(broken({.tensor_bytes = true}, "tensor blk.0.attn_q.weight: 192 bytes, its type and shape give 204"));
  CHECK(refused([&] { (void)model::BasaltFile::open(dir + "/absent.basalt"); }, "cannot open"));
}

// A base with n_ctx 8, vocabulary 5 (odd: one u16 of padding per row), 2 chunks: 3 rows per chunk of 20 bytes.
std::string kld_bytes() {
  std::string s;
  const uint32_t n_ctx = 8;
  const int32_t nv[2] = {5, 2};
  put(s, 0, "_logits_", 8);
  put(s, 8, &n_ctx, 4);
  put(s, 12, nv, 8);
  for (int32_t i = 0; i < 16; ++i) {
    const int32_t tok = 100 + i;  // chunk c, position p: 100 + 8 c + p
    put(s, 20 + static_cast<uint64_t>(i) * 4, &tok, 4);
  }
  for (int c = 0; c < 2; ++c)
    for (int r = 0; r < 3; ++r) {
      const uint64_t at = 20 + 64 + static_cast<uint64_t>(c * 3 + r) * 20;
      const float scale = 0.25f * static_cast<float>(c * 3 + r + 1), min_lp = -10.0f - static_cast<float>(c * 3 + r);
      put(s, at, &scale, 4);
      put(s, at + 4, &min_lp, 4);
      for (int i = 0; i < 6; ++i) {  // 5 codes and the padding
        const uint16_t code = static_cast<uint16_t>(1000 * (c * 3 + r) + i);
        put(s, at + 8 + static_cast<uint64_t>(i) * 2, &code, 2);
      }
    }
  return s;
}

void write_file(const std::string &path, const std::string &bytes) {
  std::FILE *f = std::fopen(path.c_str(), "wb");
  if (!f || std::fwrite(bytes.data(), 1, bytes.size(), f) != bytes.size()) throw std::runtime_error("cannot write " + path);
  std::fclose(f);
}

bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

void test_kld(const std::string &dir) {
  const std::string path = dir + "/base.kld";
  const std::string bytes = kld_bytes();
  CHECK(bytes.size() == 20 + 2 * 8 * 4 + 2 * 3 * 20);
  write_file(path, bytes);
  eval::KldFile opened = eval::KldFile::open(path);
  eval::KldFile f = std::move(opened);
  CHECK(f.n_ctx() == 8 && f.vocab() == 5 && f.chunks() == 2 && f.first_position() == 4 && f.rows_per_chunk() == 3 && f.row_stride() == 20);
  CHECK(f.tokens(1).size() == 8 && f.tokens(1)[0] == 108 && f.tokens(1)[7] == 115 && f.tokens(0)[5] == 105);
  const eval::KldFile::Row r = f.row(1, 2);  // the last row of the file
  CHECK(r.scale == 1.5f && r.min_logprob == -15.0f && r.codes[0] == 5000 && r.codes[4] == 5004);
  const eval::KldFile::Row r0 = f.row(0, 1);
  CHECK(r0.scale == 0.5f && r0.min_logprob == -11.0f && r0.codes[3] == 1003);
  CHECK(refused([&] { (void)f.row(1, 3); }, "no row 3 of chunk 1"));
  CHECK(refused([&] { (void)f.tokens(2); }, "no chunk 2"));

  // the real file's geometry gives the measured stride and size
  CHECK(2 * (2 * ((200058ull + 1) / 2) + 4) == 400124);
  CHECK(20 + 20ull * 512 * 4 + 20ull * 255 * 400124 == 2040673380ull);

  write_file(dir + "/short.kld", bytes.substr(0, bytes.size() - 2));
  CHECK(refused([&] { (void)eval::KldFile::open(dir + "/short.kld"); }, "truncated"));
  std::string wrong = bytes;
  wrong[0] = 'X';
  write_file(dir + "/magic.kld", wrong);
  CHECK(refused([&] { (void)eval::KldFile::open(dir + "/magic.kld"); }, "magic is not _logits_"));

  // Reference log-probs -2, -1, -16, -20 (scale 0.5, min -20, codes 36, 38, 8, 0); candidate logits 0, ln 2, -1e6,
  // ln 4, so logsumexp = ln 7. Only ids 0 and 1 pass the cut logp > -16: id 2 sits exactly on it, and with the
  // candidate's -1e6 there it would add e^-16 x 1e6 = 0.11 if it were taken.
  const uint16_t codes[4] = {36, 38, 8, 0};
  const float lg[4] = {0.0f, std::log(2.0f), -1e6f, std::log(4.0f)};
  const eval::KldRowScore s = eval::kld_score_row({0.5f, -20.0f, codes}, lg, 4, 1);
  const double ln7 = std::log(7.0), ln2 = std::log(2.0);
  CHECK(near(s.kld, std::exp(-2.0) * (-2.0 + ln7) + std::exp(-1.0) * (-1.0 - ln2 + ln7), 1e-6));
  CHECK(near(s.nll_ref, 1.0, 0) && near(s.nll_cand, ln7 - ln2, 1e-6));
  CHECK(s.top_ref == 1 && s.top_cand == 3);
  CHECK(near(s.dlogp_top, std::fabs((ln2 - ln7) + 1.0), 1e-6));
  // ties: the first id of the maximum, in both
  const uint16_t tie_codes[4] = {5, 5, 0, 0};
  const float tie_lg[4] = {1.0f, 1.0f, 0.0f, 0.0f};
  const eval::KldRowScore t = eval::kld_score_row({1.0f, -5.0f, tie_codes}, tie_lg, 4, 0);
  CHECK(t.top_ref == 0 && t.top_cand == 0);
  // equal distributions: p = q = {1/2, 1/4, 1/8, 1/8} as ln p = -ln 2 x {1, 2, 3, 3} gives zero
  const uint16_t eq_codes[4] = {2, 1, 0, 0};
  const float l2 = static_cast<float>(ln2), eq_lg[4] = {5.0f - l2, 5.0f - 2 * l2, 5.0f - 3 * l2, 5.0f - 3 * l2};
  const eval::KldRowScore e = eval::kld_score_row({l2, -3 * l2, eq_codes}, eq_lg, 4, 2);
  CHECK(near(e.kld, 0.0, 5e-6) && near(e.nll_ref, 3 * ln2, 1e-6) && near(e.nll_cand, 3 * ln2, 1e-5) && near(e.dlogp_top, 0.0, 1e-5));
  CHECK(refused([&] { (void)eval::kld_score_row({0.5f, -20.0f, codes}, lg, 4, 4); }, "outside the vocabulary"));

  // four rows: the median is sorted[llround(0.5 x 3)] = the third value (0.3), not the midpoint 0.25
  std::vector<eval::KldRowScore> rows(4);
  const double k[4] = {0.4, 0.1, 0.3, 0.2};
  for (int i = 0; i < 4; ++i) {
    rows[static_cast<size_t>(i)].kld = k[i];
    rows[static_cast<size_t>(i)].nll_cand = 1.0 + i;  // mean 2.5
    rows[static_cast<size_t>(i)].nll_ref = 0.5 * i;   // mean 0.75
    rows[static_cast<size_t>(i)].dlogp_top = 0.5;
    rows[static_cast<size_t>(i)].top_ref = 7;
    rows[static_cast<size_t>(i)].top_cand = i == 0 ? 8 : 7;
  }
  const eval::KldSummary q = eval::kld_summarize(rows);
  CHECK(q.rows == 4 && near(q.mean, 0.25, 1e-12) && q.median == 0.3 && q.p99 == 0.4 && q.max == 0.4);
  CHECK(near(q.top1_pct, 75.0, 1e-12) && near(q.ppl, std::exp(2.5), 1e-12) && near(q.ref_ppl, std::exp(0.75), 1e-12) && near(q.dlogp_top, 0.5, 1e-12));
  CHECK(eval::kld_summarize({}).rows == 0);
}

}  // namespace

int main() {
  const std::string dir = (std::filesystem::temp_directory_path() / ("xen-inkling2-host-" + std::to_string(::getpid()))).string();
  std::filesystem::create_directories(dir);
  try {
    test_basalt(dir);
    test_kld(dir);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    ++failures;
  }
  std::filesystem::remove_all(dir);
  if (failures) {
    std::fprintf(stderr, "inkling2-host: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("inkling2-host: ok\n");
  return 0;
}
