// Xenithium · the Qwen3-TTS talker and code predictor on one card (semantics in model.hpp). Weights from the arch's
// dense plan (load::DenseStore); the layers are the shared kernels (dense_gemm, rms_norm, swiglu, slot_attn) and the
// arch's own ops (device_ops.hpp).
#include "xenithium/arch/qwen3_tts/model.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <variant>

#include "xenithium/arch/qwen3_tts/code_pick.hpp"
#include "xenithium/arch/qwen3_tts/device_ops.hpp"
#include "xenithium/kernels/attention/slot_attn.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/mlp.hpp"
#include "xenithium/kernels/residual/rmsnorm.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"

namespace xenithium::arch::qwen3_tts {

namespace {

namespace k = kernels;
using bf16 = tts_bf16;

constexpr int kQwen3Norm = 1;  // rms_norm's plain form: Qwen3RMSNorm's two roundings, bf16(w x bf16(y))

std::string talker_name(const std::string &rest) { return std::string(kTalker) + rest; }
std::string predictor_name(const std::string &rest) { return std::string(kPredictor) + rest; }
std::string layer_name(const std::string &prefix, int l, const std::string &rest) { return prefix + "model.layers." + std::to_string(l) + "." + rest; }

struct DeviceLayer {
  k::DenseWeights qkv, o, gate_up, down;  // q | k | v one matrix, gate | up one matrix
  const bf16 *in_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
  bf16 *k_cache = nullptr, *v_cache = nullptr;  // [slots][kv_heads][positions][head_dim]
};

// The working buffers of one call (the talker's and the predictor's calls share them: they run in queue order).
struct Scratch {
  bf16 *res = nullptr;      // [kMaxCallRows][hidden] the residual stream
  bf16 *xn = nullptr;       // [kMaxCallRows][hidden] a norm's output (the final norm's too)
  float *qkv = nullptr;     // [kMaxCallRows][q | k | v]
  bf16 *qn = nullptr;       // [kMaxCallRows][q heads x head_dim] q after its norm and rope
  bf16 *attn = nullptr;     // [kMaxCallRows][q heads x head_dim]
  float *y = nullptr;       // [kMaxCallRows][hidden] o's and down's outputs (the residual's pending add)
  float *gate_up = nullptr; // [kMaxCallRows][2 x inter]
  bf16 *h = nullptr;        // [kMaxCallRows][inter]
  float *attn_scratch = nullptr;
};

// A Qwen3 decoder stack on the card: pre-norm GQA (slot_attn) and SwiGLU, the final norm.
struct DeviceStack {
  DecoderConfig d;
  std::vector<DeviceLayer> layers;
  const bf16 *norm = nullptr;
  k::SlotAttnShape shape;
  float *rope = nullptr;  // [positions][head_dim]

  // res [rows][hidden] (the call's inputs) -> xn [rows][hidden] (the final norm's output); res ends as the residual.
  void forward(sycl::queue &q, int rows, k::SlotRows at, const Scratch &s) const {
    const int H = d.hidden;
    const float eps = static_cast<float>(d.rms_eps);
    for (size_t l = 0; l < layers.size(); ++l) {
      const DeviceLayer &w = layers[l];
      k::rms_norm(q, rows, H, s.res, nullptr, l == 0 ? nullptr : s.y, w.in_norm, eps, s.xn, kQwen3Norm);
      k::dense_gemm(q, rows, s.xn, w.qkv, s.qkv);
      k::slot_attn_prep(q, rows, shape, s.qkv, w.q_norm, w.k_norm, rope, at, k::SlotKv{.k = w.k_cache, .v = w.v_cache}, s.qn);
      k::slot_attn(q, rows, shape, s.qn, at, w.k_cache, w.v_cache, s.attn_scratch, s.attn);
      k::dense_gemm(q, rows, s.attn, w.o, s.y);
      k::rms_norm(q, rows, H, s.res, nullptr, s.y, w.post_norm, eps, s.xn, kQwen3Norm);
      k::dense_gemm(q, rows, s.xn, w.gate_up, s.gate_up);
      k::swiglu(q, rows, d.inter, s.gate_up, s.h);
      k::dense_gemm(q, rows, s.h, w.down, s.y);
    }
    k::rms_norm(q, rows, H, s.res, nullptr, s.y, norm, eps, s.xn, kQwen3Norm);
  }
};

}  // namespace

struct SpeechModel::Impl {
  Fabric &fab;
  sycl::queue &q;
  ModelOptions opt;
  Config c;
  std::unique_ptr<load::DenseStore> store;
  DeviceStack talker, predictor;
  k::DenseWeights codec_head, fc1, fc2, to_predictor;
  std::vector<k::DenseWeights> predictor_head;  // [code_groups - 1]
  const bf16 *text_embedding = nullptr, *codec_embedding = nullptr, *fc1_bias = nullptr, *fc2_bias = nullptr, *to_predictor_bias = nullptr;
  FrameTables frame_tables;
  float *silu_tab = nullptr;
  bf16 *pad_row = nullptr;       // text_projection(text_embedding[tts_pad]) [hidden]
  bf16 *last_hidden = nullptr;   // [slots][hidden] each slot's last normed talker hidden
  bf16 *text_rows = nullptr;     // [context][hidden] a prompt's text-track rows
  bf16 *gathered = nullptr;      // [kMaxCallRows][hidden] embeddings / hiddens gathered for a GEMM
  float *logits_dev = nullptr;   // [kMaxCallRows][talker vocab]
  float *pred_logits = nullptr;  // [kMaxCallRows][codebook size]
  int32_t *ids_dev = nullptr, *slot_dev = nullptr, *pos_dev = nullptr, *ids2_dev = nullptr;  // [kMaxCallRows] each
  int32_t *codes_dev = nullptr;  // [kMaxCallRows][code_groups] a call's frames: code 0, then the passes' picks
  // the code predictor's row tables: a step's slot pairs (pass 0 runs two rows a sequence) [kMaxCallRows]; the passes'
  // positions [code_groups][kMaxCallRows] (pass 0: 0, 1 a sequence; pass g: g + 1) and pass 0's second rows
  // (1, 3, ..) [kMaxCallRows / 2], both written at load
  int32_t *pair_slot_dev = nullptr, *pass_pos_dev = nullptr, *second_rows_dev = nullptr;
  CodeDraw *draws_dev = nullptr;  // [slots] a step's draws, row by row
  Scratch s;
  std::vector<int64_t> positions;  // per slot
  int logit_rows = 0;
  // host copies the calls upload from (alive until the call's wait)
  std::vector<int32_t> ids_host, ids2_host, slot_host, pos_host, codes_host, pair_slot_host;
  std::vector<CodeDraw> draws_host;
  std::vector<float> pred_logits_host;

  template <class T>
  T *alloc(size_t count) {
    return static_cast<T *>(fab.alloc(0, std::max<size_t>(count * sizeof(T), 64)));
  }
  const bf16 *raw(const std::string &name) const { return reinterpret_cast<const bf16 *>(store->at(0, name).ptr); }
  k::DenseWeights mat(const std::string &name) const { return store->at(0, name).dense(); }

  Impl(Fabric &f, const std::string &dir, const ModelOptions &o) : fab(f), q(f.compute(0)), opt(o) {
    if (fab.size() != 1) throw std::invalid_argument("qwen3_tts model: one card (" + std::to_string(fab.size()) + " given)");
    if (opt.slots < 1 || 2 * opt.slots > kMaxCallRows)
      throw std::invalid_argument("qwen3_tts model: slots " + std::to_string(opt.slots) + " outside 1.." + std::to_string(kMaxCallRows / 2) +
                                  " (the code predictor's first pass runs 2 rows a slot in one call)");
    const auto mc = model::ModelConfig::load(dir);
    const auto arch = model::open_arch(mc);
    if (arch->id() != "qwen3_tts") throw std::runtime_error("qwen3_tts model: " + dir + " is arch " + std::string(arch->id()));
    c = Config::parse(mc);
    if (opt.context < 2 || opt.context > c.talker.max_positions)
      throw std::invalid_argument("qwen3_tts model: context " + std::to_string(opt.context) + " outside 2.." + std::to_string(c.talker.max_positions));
    if (c.code_groups > kMaxCodeGroups) throw std::runtime_error("qwen3_tts model: " + std::to_string(c.code_groups) + " code groups (at most " + std::to_string(kMaxCodeGroups) + ")");
    const model::Checkpoint ck = model::Checkpoint::open(dir);
    model::DeployParams p;
    p.cards = 1;
    p.dense_bytes = opt.dense_bytes;
    p.embed_on_host = opt.embed_on_host;
    p.seqs = opt.slots;
    p.context = opt.context;
    store = std::make_unique<load::DenseStore>(fab);
    store->load(ck, arch->dense_plan(ck, p), opt.threads);
    talker = stack(kTalker, c.talker, opt.context);
    predictor = stack(kPredictor, c.predictor, c.code_groups);
    codec_head = mat(talker_name("codec_head.weight"));
    fc1 = mat(talker_name("text_projection.linear_fc1.weight"));
    fc2 = mat(talker_name("text_projection.linear_fc2.weight"));
    to_predictor = mat(predictor_name("small_to_mtp_projection.weight"));
    text_embedding = raw(talker_name("model.text_embedding.weight"));
    codec_embedding = raw(talker_name("model.codec_embedding.weight"));
    fc1_bias = raw(talker_name("text_projection.linear_fc1.bias"));
    fc2_bias = raw(talker_name("text_projection.linear_fc2.bias"));
    to_predictor_bias = raw(predictor_name("small_to_mtp_projection.bias"));
    frame_tables.groups = c.code_groups;
    frame_tables.table[0] = codec_embedding;
    for (int g = 0; g + 1 < c.code_groups; ++g) {
      predictor_head.push_back(mat(predictor_name("lm_head." + std::to_string(g) + ".weight")));
      frame_tables.table[g + 1] = raw(predictor_name("model.codec_embedding." + std::to_string(g) + ".weight"));
    }
    allocate();
    write_pass_tables();
    k::swiglu_table(q, silu_tab);
    const std::vector<int32_t> pad = {static_cast<int32_t>(c.tts_pad)};
    project_text(pad, pad_row);
    positions.assign(static_cast<size_t>(opt.slots), 0);
    q.wait();
  }

  DeviceStack stack(const std::string &prefix, const DecoderConfig &d, int64_t capacity) {
    DeviceStack st;
    st.d = d;
    st.shape = k::SlotAttnShape{.q_heads = d.q_heads, .kv_heads = d.kv_heads, .head_dim = d.head_dim, .capacity = static_cast<int>(capacity),
                                .eps = static_cast<float>(d.rms_eps)};
    if (!st.shape.valid())
      throw std::runtime_error("qwen3_tts model: " + prefix + " attention shape " + std::to_string(d.q_heads) + " q / " + std::to_string(d.kv_heads) + " kv heads x " +
                               std::to_string(d.head_dim) + " is outside slot_attn's limits");
    const size_t cache = static_cast<size_t>(opt.slots) * d.kv_heads * static_cast<size_t>(capacity) * d.head_dim;
    for (int l = 0; l < d.layers; ++l) {
      auto L = [&](const std::string &rest) { return layer_name(prefix, l, rest); };
      st.layers.push_back({.qkv = mat(L("self_attn.q_proj.weight")), .o = mat(L("self_attn.o_proj.weight")), .gate_up = mat(L("mlp.gate_proj.weight")),
                           .down = mat(L("mlp.down_proj.weight")), .in_norm = raw(L("input_layernorm.weight")),
                           .post_norm = raw(L("post_attention_layernorm.weight")), .q_norm = raw(L("self_attn.q_norm.weight")),
                           .k_norm = raw(L("self_attn.k_norm.weight")), .k_cache = alloc<bf16>(cache), .v_cache = alloc<bf16>(cache)});
    }
    st.norm = raw(prefix + "model.norm.weight");
    const std::vector<float> rope = k::slot_attn_rope_table(static_cast<int>(capacity), d.head_dim, d.rope_theta);
    st.rope = alloc<float>(rope.size());
    q.memcpy(st.rope, rope.data(), rope.size() * sizeof(float)).wait();
    return st;
  }

  void allocate() {
    constexpr size_t R = kMaxCallRows;
    const DecoderConfig &t = c.talker, &pr = c.predictor;
    const size_t H = static_cast<size_t>(std::max(t.hidden, pr.hidden));
    const size_t inter = static_cast<size_t>(std::max(t.inter, pr.inter));
    const size_t qkv = static_cast<size_t>(std::max(t.q_rows() + 2 * t.kv_rows(), pr.q_rows() + 2 * pr.kv_rows()));
    const size_t qrows = static_cast<size_t>(std::max(t.q_rows(), pr.q_rows()));
    const size_t text = static_cast<size_t>(std::max(c.text_hidden, t.hidden));
    s.res = alloc<bf16>(R * H);
    s.xn = alloc<bf16>(R * H);
    s.qkv = alloc<float>(R * qkv);
    s.qn = alloc<bf16>(R * qrows);
    s.attn = alloc<bf16>(R * qrows);
    s.y = alloc<float>(R * std::max(H, text));
    s.gate_up = alloc<float>(R * 2 * inter);
    s.h = alloc<bf16>(R * std::max(inter, text));
    s.attn_scratch = alloc<float>(std::max(k::slot_attn_scratch_floats(kMaxCallRows, talker.shape), k::slot_attn_scratch_floats(kMaxCallRows, predictor.shape)));
    silu_tab = alloc<float>(k::kSiluTabSize);
    pad_row = alloc<bf16>(static_cast<size_t>(t.hidden));
    last_hidden = alloc<bf16>(static_cast<size_t>(opt.slots) * t.hidden);
    text_rows = alloc<bf16>(static_cast<size_t>(opt.context) * t.hidden);
    gathered = alloc<bf16>(R * std::max(H, text));
    logits_dev = alloc<float>(R * static_cast<size_t>(t.vocab));
    pred_logits = alloc<float>(R * static_cast<size_t>(pr.vocab));
    ids_dev = alloc<int32_t>(R);
    ids2_dev = alloc<int32_t>(R);
    slot_dev = alloc<int32_t>(R);
    pos_dev = alloc<int32_t>(R);
    codes_dev = alloc<int32_t>(R * static_cast<size_t>(c.code_groups));
    pair_slot_dev = alloc<int32_t>(R);
    pass_pos_dev = alloc<int32_t>(R * static_cast<size_t>(c.code_groups));
    second_rows_dev = alloc<int32_t>(R / 2);
    draws_dev = alloc<CodeDraw>(static_cast<size_t>(opt.slots));
  }

  // The code predictor's constant row tables (pass_pos_dev, second_rows_dev).
  void write_pass_tables() {
    constexpr size_t R = kMaxCallRows;
    std::vector<int32_t> pos(R * static_cast<size_t>(c.code_groups)), second(R / 2);
    for (size_t r = 0; r < R; ++r) pos[r] = static_cast<int32_t>(r % 2);
    for (int g = 1; g < c.code_groups; ++g) std::fill_n(pos.begin() + static_cast<long>(g * R), R, g + 1);
    for (size_t r = 0; r < R / 2; ++r) second[r] = static_cast<int32_t>(2 * r + 1);
    q.memcpy(pass_pos_dev, pos.data(), pos.size() * sizeof(int32_t));
    q.memcpy(second_rows_dev, second.data(), second.size() * sizeof(int32_t)).wait();
  }

  // Uploads `v` (kept alive in `host` until the queue's next wait) to `dev`.
  void upload(std::vector<int32_t> &host, std::vector<int32_t> v, int32_t *dev) {
    host = std::move(v);
    q.memcpy(dev, host.data(), host.size() * sizeof(int32_t));
  }

  // text_projection(text_embedding[ids]) -> out [ids][hidden]: fc2(silu(fc1(x))), each with its bias.
  void project_text(std::span<const int32_t> ids, bf16 *out) {
    for (size_t first = 0; first < ids.size(); first += kMaxCallRows) {
      const int rows = static_cast<int>(std::min<size_t>(kMaxCallRows, ids.size() - first));
      upload(ids_host, std::vector<int32_t>(ids.begin() + static_cast<long>(first), ids.begin() + static_cast<long>(first) + rows), ids_dev);
      gather_rows(q, rows, c.text_hidden, text_embedding, ids_dev, {}, gathered);
      k::dense_gemm(q, rows, gathered, fc1, s.y);
      bias_round(q, rows, c.text_hidden, s.y, fc1_bias, silu_tab, s.h);
      k::dense_gemm(q, rows, s.h, fc2, s.y);
      bias_round(q, rows, c.talker.hidden, s.y, fc2_bias, nullptr, out + first * static_cast<size_t>(c.talker.hidden));
      q.wait();  // ids_host is reused by the next chunk
    }
  }

  void check_slot(int slot) const {
    if (slot < 0 || slot >= opt.slots) throw std::invalid_argument("qwen3_tts model: slot " + std::to_string(slot) + " outside 0.." + std::to_string(opt.slots - 1));
  }

  // The talker's head over `rows` normed hiddens in `hidden` -> logits_dev.
  void head(int rows, const bf16 *hidden) {
    k::dense_gemm(q, rows, hidden, codec_head, logits_dev);
    logit_rows = rows;
  }

  void begin(int slot) {
    check_slot(slot);
    positions[static_cast<size_t>(slot)] = 0;
  }

  void prefill(int slot, std::span<const PromptRow> prompt) {
    check_slot(slot);
    if (prompt.empty()) throw std::invalid_argument("qwen3_tts model: an empty prompt");
    const int64_t start = positions[static_cast<size_t>(slot)];
    if (start + static_cast<int64_t>(prompt.size()) >= opt.context)
      throw std::invalid_argument("qwen3_tts model: " + std::to_string(prompt.size()) + " prompt rows after " + std::to_string(start) +
                                  " do not fit the context of " + std::to_string(opt.context) + " (they must leave room for a frame)");
    std::vector<int32_t> text_ids, text_row, codec_id;
    for (const PromptRow &r : prompt) {
      if (!r.text && !r.codec) throw std::invalid_argument("qwen3_tts model: a prompt row with neither a text nor a codec id");
      if (r.codec && (*r.codec < 0 || *r.codec >= c.talker.vocab)) throw std::invalid_argument("qwen3_tts model: codec id " + std::to_string(*r.codec) + " outside the vocabulary");
      if (r.text && (*r.text < 0 || *r.text >= c.text_vocab)) throw std::invalid_argument("qwen3_tts model: text id " + std::to_string(*r.text) + " outside the vocabulary");
      text_row.push_back(r.text ? static_cast<int32_t>(text_ids.size()) : -1);
      if (r.text) text_ids.push_back(*r.text);
      codec_id.push_back(r.codec ? *r.codec : -1);
    }
    project_text(text_ids, text_rows);
    const int H = c.talker.hidden;
    int rows = 0;
    for (size_t first = 0; first < prompt.size(); first += static_cast<size_t>(rows)) {
      rows = static_cast<int>(std::min<size_t>(kMaxCallRows, prompt.size() - first));
      const auto part = [&](const std::vector<int32_t> &v) { return std::vector<int32_t>(v.begin() + static_cast<long>(first), v.begin() + static_cast<long>(first) + rows); };
      upload(ids_host, part(text_row), ids_dev);
      upload(ids2_host, part(codec_id), ids2_dev);
      std::vector<int32_t> pos(static_cast<size_t>(rows));
      for (int r = 0; r < rows; ++r) pos[static_cast<size_t>(r)] = static_cast<int32_t>(start + static_cast<int64_t>(first)) + r;
      upload(pos_host, std::move(pos), pos_dev);
      upload(slot_host, std::vector<int32_t>(static_cast<size_t>(rows), slot), slot_dev);
      prompt_input(q, rows, H, text_rows, ids_dev, codec_embedding, ids2_dev, s.res);
      talker.forward(q, rows, k::SlotRows{.slot = slot_dev, .pos = pos_dev}, s);
      q.wait();  // the next chunk reuses the host copies
    }
    positions[static_cast<size_t>(slot)] = start + static_cast<int64_t>(prompt.size());
    bf16 *last = last_hidden + static_cast<size_t>(slot) * H;
    q.memcpy(last, s.xn + static_cast<size_t>(rows - 1) * H, static_cast<size_t>(H) * sizeof(bf16));
    upload(ids_host, {slot}, ids_dev);
    gather_rows(q, 1, H, last_hidden, ids_dev, {}, gathered);
    head(1, gathered);
    q.wait();
  }

  // How a step's codes 1 .. are chosen: on the card by each row's draw, or on the host by the caller's pick.
  using CodeChoice = std::variant<std::span<const CodeDraw>, const CodePick *>;

  // The code predictor's passes for the step's `rows` sequences (slot_dev and pair_slot_dev hold their slots):
  // codes_dev [rows][code_groups] holds each row's code 0 and gets codes 1 .. from the passes' picks. Pass 0 runs
  // [talker hidden, codec_embedding(code 0)] at positions 0, 1; pass g > 0 runs predictor_embedding_{g - 1}(code g)
  // at position g + 1, its id read from codes_dev where the previous pass's pick put it.
  void predict(int rows, const CodeChoice &choice, std::span<int32_t> frames) {
    const int H = c.talker.hidden, G = c.code_groups;
    for (int g = 0; g + 1 < G; ++g) {
      const int32_t *pos = pass_pos_dev + static_cast<size_t>(g) * kMaxCallRows;
      const bf16 *last = s.xn;
      if (g == 0) {
        gather_rows(q, rows, H, last_hidden, slot_dev, {.out_stride = 2}, gathered);
        gather_rows(q, rows, H, codec_embedding, codes_dev, {.id_stride = G, .out_stride = 2, .out_offset = 1}, gathered);
        predictor_call(2 * rows, pair_slot_dev, pos);
        gather_rows(q, rows, c.predictor.hidden, s.xn, second_rows_dev, {}, gathered);  // the head reads each sequence's second row
        last = gathered;
      } else {
        gather_rows(q, rows, H, frame_tables.table[g], codes_dev + g, {.id_stride = G}, gathered);
        predictor_call(rows, slot_dev, pos);
      }
      k::dense_gemm(q, rows, last, predictor_head[static_cast<size_t>(g)], pred_logits);
      if (const auto *pick = std::get_if<const CodePick *>(&choice))
        pick_on_host(rows, g + 1, **pick, frames);
      else
        pick_codes(q, rows, static_cast<int>(c.predictor.vocab), pred_logits, draws_dev, g + 1, codes_dev, G);
    }
  }

  // One code predictor call over the inputs in `gathered`: the projection to its width, its layers, its final norm.
  void predictor_call(int rows, const int32_t *slots, const int32_t *pos) {
    k::dense_gemm(q, rows, gathered, to_predictor, s.y);
    bias_round(q, rows, c.predictor.hidden, s.y, to_predictor_bias, nullptr, s.res);
    predictor.forward(q, rows, k::SlotRows{.slot = slots, .pos = pos}, s);
  }

  // Code `group` of every row chosen by `pick` from the pass's logits (the call waits for them), into frames and
  // codes_dev (frames is the caller's and stays alive through the step's wait).
  void pick_on_host(int rows, int group, const CodePick &pick, std::span<int32_t> frames) {
    const int G = c.code_groups;
    const int64_t codebook = c.predictor.vocab;
    pred_logits_host.resize(static_cast<size_t>(rows) * codebook);
    q.memcpy(pred_logits_host.data(), pred_logits, pred_logits_host.size() * sizeof(float)).wait();
    std::vector<int32_t> codes(static_cast<size_t>(rows));
    pick(group, rows, pred_logits_host, codes);
    for (int r = 0; r < rows; ++r) {
      const int32_t code = codes[static_cast<size_t>(r)];
      if (code < 0 || code >= codebook)
        throw std::invalid_argument("qwen3_tts model: code " + std::to_string(code) + " of group " + std::to_string(group) + " outside the codebook");
      frames[static_cast<size_t>(r) * G + group] = code;
    }
    q.memcpy(codes_dev, frames.data(), frames.size() * sizeof(int32_t));
  }

  void step(std::span<const int> slots, std::span<const int32_t> code0, const CodeChoice &choice, std::span<int32_t> frames) {
    const int rows = static_cast<int>(slots.size());
    const int H = c.talker.hidden, G = c.code_groups;
    if (rows < 1 || rows > opt.slots) throw std::invalid_argument("qwen3_tts model: a step of " + std::to_string(rows) + " rows (1.." + std::to_string(opt.slots) + ")");
    if (code0.size() != slots.size() || frames.size() != slots.size() * static_cast<size_t>(G))
      throw std::invalid_argument("qwen3_tts model: step: " + std::to_string(code0.size()) + " codes and " + std::to_string(frames.size()) + " frame codes for " +
                                  std::to_string(rows) + " rows");
    const auto *draws = std::get_if<std::span<const CodeDraw>>(&choice);
    if (draws && draws->size() != slots.size())
      throw std::invalid_argument("qwen3_tts model: step: " + std::to_string(draws->size()) + " draws for " + std::to_string(rows) + " rows");
    std::vector<int32_t> slot(slots.begin(), slots.end()), pair_slot, pos;
    for (int r = 0; r < rows; ++r) {
      const int sl = slot[static_cast<size_t>(r)];
      check_slot(sl);
      if (std::count(slot.begin(), slot.end(), sl) != 1) throw std::invalid_argument("qwen3_tts model: slot " + std::to_string(sl) + " twice in one step");
      if (positions[static_cast<size_t>(sl)] == 0) throw std::logic_error("qwen3_tts model: step on slot " + std::to_string(sl) + " before its prefill");
      if (positions[static_cast<size_t>(sl)] >= opt.context)
        throw std::invalid_argument("qwen3_tts model: slot " + std::to_string(sl) + " holds " + std::to_string(opt.context) + " positions, the context");
      if (code0[static_cast<size_t>(r)] < 0 || code0[static_cast<size_t>(r)] >= c.predictor.vocab)
        throw std::invalid_argument("qwen3_tts model: code 0 " + std::to_string(code0[static_cast<size_t>(r)]) + " is not a codebook entry");
      frames[static_cast<size_t>(r) * G] = code0[static_cast<size_t>(r)];
      pair_slot.insert(pair_slot.end(), {sl, sl});
      pos.push_back(static_cast<int32_t>(positions[static_cast<size_t>(sl)]));
    }
    // every upload once, before the passes: the host copies stay untouched until the step's wait
    upload(slot_host, std::move(slot), slot_dev);
    upload(pair_slot_host, std::move(pair_slot), pair_slot_dev);
    upload(codes_host, std::vector<int32_t>(frames.begin(), frames.end()), codes_dev);
    upload(pos_host, std::move(pos), pos_dev);
    if (draws) {
      draws_host.assign(draws->begin(), draws->end());
      q.memcpy(draws_dev, draws_host.data(), draws_host.size() * sizeof(CodeDraw));
    }
    predict(rows, choice, frames);
    // the talker on the frames' inputs
    frame_input(q, rows, H, frame_tables, codes_dev, pad_row, s.res);
    talker.forward(q, rows, k::SlotRows{.slot = slot_dev, .pos = pos_dev}, s);
    for (int r = 0; r < rows; ++r) {
      const int sl = slot_host[static_cast<size_t>(r)];
      q.memcpy(last_hidden + static_cast<size_t>(sl) * H, s.xn + static_cast<size_t>(r) * H, static_cast<size_t>(H) * sizeof(bf16));
      positions[static_cast<size_t>(sl)] += 1;
    }
    head(rows, s.xn);
    if (draws) q.memcpy(frames.data(), codes_dev, frames.size() * sizeof(int32_t));  // the codes the card picked
    q.wait();
  }
};

SpeechModel::SpeechModel(Fabric &fab, const std::string &dir, const ModelOptions &opt) : impl_(std::make_unique<Impl>(fab, dir, opt)) {}
SpeechModel::~SpeechModel() = default;
const Config &SpeechModel::config() const { return impl_->c; }
const ModelOptions &SpeechModel::options() const { return impl_->opt; }
void SpeechModel::begin(int slot) { impl_->begin(slot); }
void SpeechModel::prefill(int slot, std::span<const PromptRow> prompt) { impl_->prefill(slot, prompt); }
void SpeechModel::step(std::span<const int> slots, std::span<const int32_t> code0, std::span<const CodeDraw> draws, std::span<int32_t> frames) {
  impl_->step(slots, code0, draws, frames);
}
void SpeechModel::step(std::span<const int> slots, std::span<const int32_t> code0, const CodePick &pick, std::span<int32_t> frames) {
  impl_->step(slots, code0, &pick, frames);
}
void SpeechModel::logits(std::vector<float> &out) {
  out.resize(static_cast<size_t>(impl_->logit_rows) * static_cast<size_t>(impl_->c.talker.vocab));
  impl_->q.memcpy(out.data(), impl_->logits_dev, out.size() * sizeof(float)).wait();
}
int SpeechModel::logit_rows() const { return impl_->logit_rows; }
int64_t SpeechModel::positions(int slot) const {
  impl_->check_slot(slot);
  return impl_->positions[static_cast<size_t>(slot)];
}

}  // namespace xenithium::arch::qwen3_tts
