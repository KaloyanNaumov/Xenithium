// Xenithium · the full-vocabulary quality reference: llama.cpp's KL-divergence base (`llama-perplexity
// --kl-divergence-base`) and the row score of the Basalt quality gate (its ppl_gate arithmetic).
//
// The file (little-endian):
//   "_logits_"                   8 B
//   u32 n_ctx, i32 vocab, i32 chunks
//   i32 tokens[chunks][n_ctx]
//   rows[chunks][n_ctx - 1 - n_ctx / 2]   chunk-major, position order: the rows of positions n_ctx/2 .. n_ctx-2
// One row: fp32 scale, fp32 min_logprob, u16 codes[vocab], padded to an even count of u16. The reference log-prob of
// id i is scale x codes[i] + min_logprob. The row of position p predicts tokens[p + 1].
#pragma once

#include <cstdint>
#include <span>
#include <string>

namespace xenithium::eval {

class KldFile {
 public:
  struct Row {
    float scale = 0, min_logprob = 0;
    const uint16_t *codes = nullptr;  // [vocab]
  };

  // Maps the file. Throws std::runtime_error naming the file when the magic, a count or the file size (which must be
  // exactly the header, the tokens and chunks x rows x stride) is wrong.
  static KldFile open(const std::string &path);

  KldFile() = default;
  KldFile(KldFile &&o) noexcept;
  KldFile &operator=(KldFile &&o) noexcept;
  KldFile(const KldFile &) = delete;
  KldFile &operator=(const KldFile &) = delete;
  ~KldFile();

  const std::string &path() const { return path_; }
  int n_ctx() const { return n_ctx_; }
  int vocab() const { return vocab_; }
  int chunks() const { return chunks_; }
  int first_position() const { return n_ctx_ / 2; }               // the first scored position
  int rows_per_chunk() const { return n_ctx_ - 1 - n_ctx_ / 2; }  // 255 at n_ctx 512
  uint64_t row_stride() const { return row_stride_; }             // bytes of one row (400,124 at vocab 200,058)

  std::span<const int32_t> tokens(int chunk) const;  // [n_ctx]
  // Row r of the chunk: position first_position() + r, whose target is tokens(chunk)[first_position() + r + 1].
  Row row(int chunk, int r) const;

 private:
  void close() noexcept;

  std::string path_;
  const uint8_t *map_ = nullptr;
  uint64_t size_ = 0, row_stride_ = 0;
  int n_ctx_ = 0, vocab_ = 0, chunks_ = 0;
};

struct KldRowScore {
  double kld = 0;        // sum over ids with ref log-prob > -16 of exp(logp) x (logp - logq), not renormalised
  double nll_ref = 0;    // -logp[true_id]
  double nll_cand = 0;   // -logq[true_id]
  double dlogp_top = 0;  // |logq - logp| at the reference's top id
  int32_t top_ref = 0, top_cand = 0;  // first argmax of each
};

// `logits`: the candidate's [vocab] fp32 logits of the row's position (softcapped, as the model emits them);
// logq = logits - logsumexp(logits). `true_id`: the next token of the chunk.
KldRowScore kld_score_row(const KldFile::Row &row, const float *logits, int vocab, int32_t true_id);

struct KldSummary {
  size_t rows = 0;
  double mean = 0, median = 0, p99 = 0, max = 0;  // of kld; percentile p = sorted[llround(p x (rows - 1))]
  double top1_pct = 0;                             // rows with top_cand == top_ref
  double ppl = 0, ref_ppl = 0;                     // exp(mean nll_cand), exp(mean nll_ref)
  double dlogp_top = 0;                            // mean
};
KldSummary kld_summarize(std::span<const KldRowScore> rows);

}  // namespace xenithium::eval
