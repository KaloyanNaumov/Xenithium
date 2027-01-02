// Xenithium · a Qwen2Tokenizer checkpoint's slow files as the tokenizer.json they describe (see bpe_files.hpp). The
// semantics are the slow tokenizer's and the fast converter's for this class: NFC on the text outside the added tokens,
// the Qwen split, byte-level BPE whose merge rank is its line in merges.txt (an optional "#version" first line and empty
// lines skipped), every added token matched whole and never normalised.
#include "bpe_files.hpp"

#include <fstream>
#include <sstream>
#include <utility>

namespace xenithium::text {

namespace {

bool read_whole(const std::string &path, std::string &out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  out = std::move(ss).str();
  return true;
}

// A parsed JSON file, or false + err naming it.
bool read_json(const std::string &path, json::Value &out, std::string &err) {
  std::string text, perr;
  if (!read_whole(path, text)) {
    err = "cannot read " + path;
    return false;
  }
  if (!json::parse(text, out, &perr)) {
    err = path + ": " + perr;
    return false;
  }
  return true;
}

json::Value typed(std::string_view type) {
  json::Value v = json::Value::object();
  v.set("type", json::Value::string(type));
  return v;
}

json::Value pre_tokenizer(std::string_view split_pattern) {
  json::Value pattern = json::Value::object();
  pattern.set("Regex", json::Value::string(split_pattern));
  json::Value split = typed("Split");
  split.set("pattern", std::move(pattern));
  split.set("behavior", json::Value::string("Isolated"));
  split.set("invert", json::Value::boolean(false));
  json::Value byte_level = typed("ByteLevel");
  byte_level.set("add_prefix_space", json::Value::boolean(false));
  byte_level.set("trim_offsets", json::Value::boolean(false));
  byte_level.set("use_regex", json::Value::boolean(false));
  json::Value seq = json::Value::array();
  seq.push(std::move(split));
  seq.push(std::move(byte_level));
  json::Value pre = typed("Sequence");
  pre.set("pretokenizers", std::move(seq));
  return pre;
}

// merges.txt: one "a b" pair per line in rank order.
bool read_merges(const std::string &path, json::Value &merges, std::string &err) {
  std::string text;
  if (!read_whole(path, text)) {
    err = "cannot read " + path;
    return false;
  }
  merges = json::Value::array();
  size_t line_no = 0;
  for (size_t at = 0; at < text.size(); ++line_no) {
    size_t end = text.find('\n', at);
    if (end == std::string::npos) end = text.size();
    std::string_view line(text.data() + at, end - at);
    at = end + 1;
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (line.empty() || (line_no == 0 && line.starts_with("#version"))) continue;
    const size_t space = line.find(' ');
    if (space == std::string_view::npos || space == 0 || space + 1 == line.size() || line.find(' ', space + 1) != std::string_view::npos) {
      err = path + ":" + std::to_string(line_no + 1) + ": not a pair of tokens separated by one space";
      return false;
    }
    merges.push(json::Value::string(line));
  }
  return true;
}

// tokenizer_config.json's added_tokens_decoder ({"id": {content, lstrip, rstrip, normalized, single_word, special}})
// as tokenizer.json's added_tokens array.
bool added_tokens_of(const json::Value &cfg, const std::string &path, json::Value &out, std::string &err) {
  out = json::Value::array();
  const json::Value *decoder = cfg.get_object("added_tokens_decoder");
  if (!decoder) return true;
  for (const json::Member &m : decoder->obj) {
    if (!m.second.is_object() || m.first.empty() || m.first.find_first_not_of("0123456789") != std::string::npos) {
      err = path + ": added_tokens_decoder entry '" + m.first + "' is not an id with an object";
      return false;
    }
    json::Value t = m.second;
    t.set("id", json::Value::integer(std::stoll(m.first)));
    out.push(std::move(t));
  }
  return true;
}

}  // namespace

bool qwen2_files_as_tokenizer_json(const std::string &dir, std::string_view split_pattern, json::Value &root, std::string &err) {
  const std::string cfg_path = dir + "/tokenizer_config.json";
  json::Value cfg, vocab, merges, added;
  if (!read_json(cfg_path, cfg, err)) return false;
  const std::string *cls = cfg.get_string("tokenizer_class");
  if (!cls || (*cls != "Qwen2Tokenizer" && *cls != "Qwen2TokenizerFast")) {
    err = cfg_path + ": tokenizer_class '" + (cls ? *cls : std::string("(none)")) + "' (vocab.json + merges.txt are read for Qwen2Tokenizer only)";
    return false;
  }
  if (!read_json(dir + "/vocab.json", vocab, err)) return false;
  if (!vocab.is_object()) {
    err = dir + "/vocab.json: not an object of token -> id";
    return false;
  }
  if (!read_merges(dir + "/merges.txt", merges, err) || !added_tokens_of(cfg, cfg_path, added, err)) return false;

  json::Value model = typed("BPE");
  model.set("vocab", std::move(vocab));
  model.set("merges", std::move(merges));
  model.set("byte_fallback", json::Value::boolean(false));
  root = json::Value::object();
  root.set("added_tokens", std::move(added));
  root.set("normalizer", typed("NFC"));
  root.set("pre_tokenizer", pre_tokenizer(split_pattern));
  root.set("decoder", typed("ByteLevel"));
  root.set("model", std::move(model));
  return true;
}

}  // namespace xenithium::text
