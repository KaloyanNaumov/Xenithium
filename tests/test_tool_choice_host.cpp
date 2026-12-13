// xenithium-test-tool-choice-host: the decoding path of tool_choice "required" (and a named function), on the host.
//
// The server turns the request's tools into a JSON-schema constraint (an array of {name, parameters}); the engine masks every pick with it,
// verifies speculative drafts row by row against it, and the chat parser hands the text back as content that the server reads as calls.
// A defect in any layer would show as characters missing from a call's arguments. This gate pins each layer:
//   0. a request with many tools: every tool is callable, or the request is refused at compile (never a silent cut of alternatives);
//   1. the mask of a state equals the set of tokens whose bytes the grammar takes, on a real vocabulary (XEN_TEST_TOKENIZER_DIR names a
//      model folder with a tokenizer.json; skipped without it), at states inside a long write_file call;
//   2. the output parser releases the call's JSON unchanged for every chunking (whole, byte by byte, random cuts), thinking or not;
//   3. the real BatchEngine over a scripted model whose logits depend on the last token: a constrained request's tokens under speculative
//      steps of depth 1 to 5 are the plain decode's tokens (greedy, sampled, sampled with top_k; alone and beside a greedy request),
//      with drafts that the mask refuses part of the time.
// No GPU, no checkpoint.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <unistd.h>
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/text/chat_formats.hpp"
#include "xenithium/text/json_constraint.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/json.hpp"

using namespace xenithium;

namespace {
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
bool bit(const uint64_t *m, int64_t i) { return m && ((m[i >> 6] >> (i & 63)) & 1); }
}  // namespace


// The output side of a forced call: the model's text after </think> is the call as JSON, released by the format's parser as content;
// whatever the chunking, the content must be the text unchanged.
std::string parse_content(const text::ChatFormat &fmt, bool thinking, const std::string &out, const std::vector<size_t> &cuts) {
  auto p = fmt.parser(thinking, nullptr);
  std::vector<text::Delta> d;
  size_t at = 0;
  for (size_t c : cuts) {
    if (c > at && c <= out.size()) p->feed(std::string_view(out).substr(at, c - at), d), at = c;
  }
  p->feed(std::string_view(out).substr(at), d);
  p->finish(d);
  std::string content;
  for (const auto &x : d)
    if (x.kind == text::Delta::content) content += x.text;
  return content;
}

void parser_cases(const std::string &doc) {
  for (const char *name : {"qwen38", "qwen4"}) {
    auto fmt = text::open_chat_format(name);
    if (!fmt) continue;
    const std::string pre = "I should write the file.\n</think>";
    for (bool thinking : {true, false}) {
      const std::string out = (thinking ? pre : std::string()) + doc;
      std::vector<size_t> bytes;
      for (size_t i = 1; i < out.size(); ++i) bytes.push_back(i);
      const std::string whole = parse_content(*fmt, thinking, out, {});
      const std::string by_byte = parse_content(*fmt, thinking, out, bytes);
      std::mt19937 rng(7);
      bool split_ok = true;
      for (int n = 0; n < 200 && split_ok; ++n) {
        std::vector<size_t> cuts;
        for (size_t at = 0; at < out.size();) cuts.push_back(at += 1 + rng() % 9);
        split_ok = parse_content(*fmt, thinking, out, cuts) == doc;
      }
      expect(whole == doc, std::string(name) + (thinking ? " thinking" : " plain") + ": the forced call's content is released unchanged (whole)");
      expect(by_byte == doc, std::string(name) + (thinking ? " thinking" : " plain") + ": ... byte by byte");
      expect(split_ok, std::string(name) + (thinking ? " thinking" : " plain") + ": ... in random chunks");
    }
  }
}

// ---------------------------------------------------------------- the engine: a constrained request under speculative steps

// The GPT-2 byte-level tokenizer.json of tests/test_server.cpp: 256 byte tokens and the specials, no merges.
std::string byte_char(int b) {
  static std::vector<int> map;
  if (map.empty()) {
    map.assign(256, 0);
    int n = 0;
    for (int c = 0; c < 256; ++c) {
      const bool direct = (c >= 33 && c <= 126) || (c >= 161 && c <= 172) || (c >= 174 && c <= 255);
      map[c] = direct ? c : 256 + n++;
    }
  }
  const int cp = map[b];
  std::string s;
  if (cp < 0x80) s += static_cast<char>(cp);
  else {
    s += static_cast<char>(0xC0 | (cp >> 6));
    s += static_cast<char>(0x80 | (cp & 0x3F));
  }
  return s;
}
const char *kAdded[] = {"<|im_end|>", "<|endoftext|>", "<think>", "</think>"};
constexpr int kEos = 256, kVocab = 256 + 4;

std::string write_tokenizer_dir() {
  const auto dir = std::filesystem::temp_directory_path() / ("xen-test-tool-choice-" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  std::string v = "{";
  for (int b = 0; b < 256; ++b) {
    if (b) v += ",";
    json::write_string(byte_char(b), v);
    v += ":" + std::to_string(b);
  }
  v += "}";
  std::string added = "[";
  for (int i = 0; i < 4; ++i) {
    if (i) added += ",";
    added += "{\"id\":" + std::to_string(256 + i) + ",\"content\":";
    json::write_string(kAdded[i], added);
    added += std::string(",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":") + (i < 2 ? "true" : "false") + "}";
  }
  added += "]";
  const std::string re =
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+";
  const std::string j = "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":" + added +
                        ",\"normalizer\":{\"type\":\"NFC\"},\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":\"" + re +
                        "\"},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]}"
                        ",\"post_processor\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false}"
                        ",\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":true,\"use_regex\":true}"
                        ",\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":\"\",\"end_of_word_suffix\":\"\","
                        "\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":false,\"vocab\":" + v + ",\"merges\":[]}}";
  std::ofstream(dir / "tokenizer.json") << j;
  return dir.string();
}

// A StepModel whose logits are a fixed function of the last token fed: row j of a verify segment (fed t[j]) and a plain step fed t[j]
// give the same row. Its drafts are the unconstrained argmax chain, so a constrained request accepts some drafts and refuses others.
class MarkovModel final : public core::StepModel {
 public:
  explicit MarkovModel(int depth) : depth_(depth), hist_(4), last_(4, 0) {}
  static float L(int32_t c, int32_t v) {
    uint32_t h = static_cast<uint32_t>(c) * 2654435761u ^ (static_cast<uint32_t>(v) + 0x9e3779b9u) * 40503u;
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    return static_cast<float>(h % 1009) / 100.0f;
  }
  static int32_t argmax(int32_t c) {
    int32_t best = 0;
    for (int32_t v = 1; v < kVocab; ++v)
      if (L(c, v) > L(c, best)) best = v;
    return best;
  }
  int slots() const override { return 4; }
  int64_t capacity() const override { return 4096; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return 12; }
  int prefill_chunk() const override { return 512; }
  void begin(int s) override { hist_.at(static_cast<size_t>(s)).clear(); }
  void prefill(int s, const int32_t *t, int n, int32_t) override {
    auto &h = hist_.at(static_cast<size_t>(s));
    h.insert(h.end(), t, t + n);
    last_.at(static_cast<size_t>(s)) = t[n - 1];
    pf_ = s;
  }
  int32_t prefill_pick() override { return argmax(last_.at(static_cast<size_t>(pf_))); }
  void prefill_logits(std::vector<float> &row) override {
    row.resize(kVocab);
    for (int v = 0; v < kVocab; ++v) row[static_cast<size_t>(v)] = L(last_.at(static_cast<size_t>(pf_)), v);
  }
  void step(const std::vector<int> &sl, const int32_t *t) override {
    rows_.clear();
    for (size_t i = 0; i < sl.size(); ++i) {
      hist_.at(static_cast<size_t>(sl[i])).push_back(t[i]);
      rows_.push_back(t[i]);
    }
  }
  void picks(int rows, int32_t *out) override {
    for (int i = 0; i < rows; ++i) out[i] = argmax(rows_.at(static_cast<size_t>(i)));
  }
  void logits(int rows, std::vector<float> &out) override {
    out.resize(static_cast<size_t>(rows) * kVocab);
    for (int i = 0; i < rows; ++i)
      for (int v = 0; v < kVocab; ++v) out[static_cast<size_t>(i) * kVocab + static_cast<size_t>(v)] = L(rows_.at(static_cast<size_t>(i)), v);
  }
  int depth_;
  int draft_depth(int n) const override { return depth_ <= 0 ? 0 : std::min(depth_, max_rows() / n - 1); }
  std::vector<int32_t> chain(int32_t last, int d) const {
    std::vector<int32_t> out;
    for (int i = 0; i < d; ++i) out.push_back(last = argmax(last));
    return out;
  }
  std::vector<int32_t> first_drafts(int, int32_t first, int d, int) override { return chain(first, d); }
  void verify(const std::vector<core::StepModel::SpecSeg> &segs) override {
    rows_.clear();
    pending_.clear();
    for (const auto &g : segs) {
      for (int k = 0; k < g.rows; ++k) rows_.push_back(g.tokens[k]);
      pending_.push_back({g.slot, std::vector<int32_t>(g.tokens, g.tokens + g.rows)});
    }
  }
  std::vector<std::vector<int32_t>> accept(const std::vector<core::StepModel::SpecAccept> &a) override {
    std::vector<std::vector<int32_t>> out;
    for (size_t k = 0; k < a.size(); ++k) {
      auto &h = hist_.at(static_cast<size_t>(pending_[k].first));
      for (int r = 0; r < a[k].n; ++r) h.push_back(pending_[k].second[static_cast<size_t>(r)]);
      out.push_back(a[k].depth > 0 ? chain(a[k].next[a[k].n - 1], a[k].depth) : std::vector<int32_t>{});
    }
    return out;
  }
  const std::vector<int32_t> &hist(int s) const { return hist_.at(static_cast<size_t>(s)); }

 private:
  std::vector<std::vector<int32_t>> hist_;
  std::vector<int32_t> last_;
  std::vector<int32_t> rows_;
  std::vector<std::pair<int, std::vector<int32_t>>> pending_;
  int pf_ = 0;
};

struct Collect final : core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::map<uint64_t, std::vector<int32_t>> toks;
  std::map<uint64_t, core::Finish> fin;
  void on_events(const core::Event *e, size_t n) override {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      auto &t = toks[e[i].id];
      t.insert(t.end(), e[i].tokens, e[i].tokens + e[i].n);
      if (e[i].finish != core::Finish::none) fin[e[i].id] = e[i].finish;
    }
    cv.notify_all();
  }
  bool wait(size_t n, double s = 60) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::duration<double>(s), [&] { return fin.size() >= n; });
  }
};

// Request 1 is constrained by `spec`; request 2 (when `two`) is a plain greedy one beside it. The constrained stream is returned.
std::vector<int32_t> run_constrained(const std::shared_ptr<const core::ConstraintSpec> &spec, int depth, bool two, int temperature_mode, bool &ok) {
  MarkovModel m(depth);
  core::BatchConfig bc;
  bc.eos_ids = {kEos};
  bc.log_interval_s = 0;
  bc.adaptive_depth = false;
  core::BatchEngine e(m, bc);
  Collect sink;
  e.start(&sink);
  core::SamplingParams p;
  p.temperature = temperature_mode == 0 ? 0.0f : 0.7f;
  p.top_k = temperature_mode == 2 ? 20 : 0;
  p.has_seed = true;
  p.seed = 11;
  p.max_tokens = 700;
  p.constraint = spec;
  std::vector<int32_t> prompt;
  for (int i = 0; i < 9; ++i) prompt.push_back(40 + i);
  e.submit(1, prompt, p);
  if (two) {
    core::SamplingParams q;
    q.temperature = 0.0f;
    q.max_tokens = 300;
    std::vector<int32_t> pr2;
    for (int i = 0; i < 7; ++i) pr2.push_back(90 + i);
    e.submit(2, pr2, q);
  }
  ok = sink.wait(two ? 2 : 1);
  e.stop();
  std::vector<int32_t> out = sink.toks[1];
  return out;
}

void engine_cases() {
  const std::string dir = write_tokenizer_dir();
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(dir, err)) {
    expect(false, "the byte tokenizer loads: " + err);
    return;
  }
  const auto cv = text::ConstraintVocab::build(tok, kVocab, {kEos});
  json::Value schema;
  json::parse(R"({"type":"array","minItems":1,"maxItems":1,"items":{"type":"object","anyOf":[
    {"properties":{"name":{"type":"string","enum":["write_file"]},"parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}},"required":["name","parameters"]}]}})", schema);
  const auto spec = text::compile_json_constraint(schema, false, cv, -1, err);
  expect(spec != nullptr, "engine: the required schema compiles over the byte vocabulary: " + err);
  if (!spec) return;
  for (int mode = 0; mode < 3; ++mode) {
    for (bool two : {false, true}) {
      bool ok0 = false;
      const auto plain = run_constrained(spec, 0, two, mode, ok0);
      const auto w = text::walk_constraint(*spec, plain);
      const char *mname = mode == 0 ? "greedy" : mode == 1 ? "sampled" : "sampled top_k";
      expect(ok0 && w.first_rejected < 0, std::string("engine: the plain decode of a constrained request stays inside the grammar (") + mname + (two ? ", two requests" : "") + ", " + std::to_string(plain.size()) + " tokens)");
      for (int depth : {1, 2, 3, 5}) {
        bool ok = false;
        const auto spc = run_constrained(spec, depth, two, mode, ok);
        std::string at;
        if (spc != plain) {
          size_t i = 0;
          while (i < spc.size() && i < plain.size() && spc[i] == plain[i]) ++i;
          at = ": the streams differ at token " + std::to_string(i) + " of " + std::to_string(plain.size()) + "/" + std::to_string(spc.size());
        }
        expect(ok && spc == plain, std::string("engine: depth ") + std::to_string(depth) + " speculative steps give the plain decode's tokens, constrained (" + mname + (two ? ", two requests" : "") + ")" + at);
      }
    }
  }

  {  // a request with many tools: every tool is callable (the grammar forks one configuration per tool at the call's opening)
    for (int tools : {8, 32, 33, 64, 200, 256, 300}) {
      std::string items;
      for (int i = 0; i < tools; ++i) {
        if (i) items += ",";
        items += "{\"properties\":{\"name\":{\"type\":\"string\",\"enum\":[\"tool_" + std::to_string(i) +
                 "\"]},\"parameters\":{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"}},\"required\":[\"q\"]}},\"required\":[\"name\",\"parameters\"]}";
      }
      json::Value many;
      json::parse("{\"type\":\"array\",\"minItems\":1,\"items\":{\"type\":\"object\",\"anyOf\":[" + items + "]}}", many);
      std::string e2;
      const auto ms = text::compile_json_constraint(many, false, cv, -1, e2);
      int rejected = 0, first = -1;
      if (ms)
        for (int i = 0; i < tools; ++i) {
          const auto r = text::walk_constraint(*ms, tok.encode("[{\"name\": \"tool_" + std::to_string(i) + "\", \"parameters\": {\"q\": \"x\"}}]"));
          if (r.first_rejected >= 0 || !r.complete) ++rejected, first = first < 0 ? i : first;
        }
      expect((tools <= 256 ? ms != nullptr : ms == nullptr) && rejected == 0, std::to_string(tools) + " tools: every tool's call is offered (" + std::to_string(rejected) + " refused" +
                                       (first >= 0 ? ", the first is tool_" + std::to_string(first) : "") + (ms ? "" : ", refused at compile: " + e2) + ")");
    }
  }
  std::filesystem::remove_all(dir);
}

int main() {
  engine_cases();
  const char *dir = std::getenv("XEN_TEST_TOKENIZER_DIR");
  if (!dir || !*dir) {
    std::printf("tool-choice-host: XEN_TEST_TOKENIZER_DIR not set, the real-vocabulary cases skipped\n");
    return g_failures ? 1 : 0;
  }
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(dir, err)) {
    std::printf("tool-choice-host: tokenizer load failed: %s\n", err.c_str());
    return 1;
  }
  const int64_t vocab = tok.vocab_size() + 64;
  const int32_t eos = tok.token_id("<|im_end|>");
  const int32_t think_end = tok.token_id("</think>");
  const auto cv = text::ConstraintVocab::build(tok, vocab, {eos});
  // the schema server.cpp builds for tool_choice "required" over two tools
  const char *schema_text = R"({"type":"array","minItems":1,"items":{"type":"object","anyOf":[
    {"properties":{"name":{"type":"string","enum":["write_file"]},"parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}},"required":["name","parameters"]},
    {"properties":{"name":{"type":"string","enum":["run_shell"]},"parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}},"required":["name","parameters"]}]}})";
  json::Value schema;
  json::parse(schema_text, schema);
  const auto spec = text::compile_json_constraint(schema, false, cv, think_end, err);
  expect(spec != nullptr, "the required schema compiles: " + err);
  if (!spec) return 1;

  const std::string doc =
      "[{\"name\": \"write_file\", \"parameters\": {\"path\": \"sa.py\", \"content\": \"\\\"\\\"\\\"Small statistic helper.\\\"\\\"\\\"\\n\\nimport math\\n\\n\\n"
      "def mean(xs):\\n    return sum(xs) / len(xs)\\n\\n\\ndef stdev(xs):\\n    m = mean(xs)\\n    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))\\n\"}}]";
  std::vector<int32_t> ids = tok.encode("let me think");
  ids.push_back(think_end);
  for (int32_t t : tok.encode(doc)) ids.push_back(t);
  const auto r = text::walk_constraint(*spec, ids);
  expect(r.first_rejected < 0 && r.complete, "a long write_file call is offered token by token (first rejected " + std::to_string(r.first_rejected) + ")");

  // oracle: at chosen states, the mask equals the set of tokens whose bytes the grammar takes (replay prefix + token, not failed)
  const char *marks[] = {"Small", "statistic", "\\n", "import"};
  size_t from = 0;
  int bad_states = 0;
  for (const char *mk : marks) {
    // prefix = everything up to and including the first occurrence of mk after `from` in the doc
    const size_t at = doc.find(mk, from);
    if (at == std::string::npos) continue;
    from = at + 1;
    std::vector<int32_t> pre = tok.encode("let me think");
    pre.push_back(think_end);
    for (int32_t t : tok.encode(doc.substr(0, at + std::string(mk).size()))) pre.push_back(t);
    auto base = spec->start();
    for (int32_t t : pre) base->accept(t);
    const uint64_t *mask = base->allowed();
    int diff_allowed_not_valid = 0, diff_valid_not_allowed = 0;
    std::string first_miss;
    for (int32_t t = 0; t < tok.vocab_size(); ++t) {
      if (tok.is_special(t)) continue;
      std::string s;
      tok.decode_piece(t, s, false);
      if (s.empty()) continue;
      auto k = spec->start();
      for (int32_t p : pre) k->accept(p);
      k->accept(t);
      const bool valid = k->allowed() != nullptr;
      const bool offered = bit(mask, t);
      if (valid && !offered) {
        ++diff_valid_not_allowed;
        if (first_miss.empty()) first_miss = "[" + s + "]";
      }
      if (!valid && offered) ++diff_allowed_not_valid;
    }
    std::printf("state after '%s' (%zu tokens): valid-but-masked %d %s, offered-but-invalid %d\n", mk, pre.size(), diff_valid_not_allowed, first_miss.c_str(), diff_allowed_not_valid);
    if (diff_valid_not_allowed || diff_allowed_not_valid) ++bad_states;
  }
  expect(bad_states == 0, "the mask of each probed state equals the tokens the grammar takes");
  parser_cases(doc);
  std::printf("%s\n", g_failures ? "FAILED" : "ok");
  return g_failures ? 1 : 0;
}
