// xenithium-bake expert-stripe: the stripes of a GGUF pack's routed experts on several drives (arch/common/iq_stripe.hpp).
// xenithium-bake expert-stripe --model PACK_DIR --dirs /a,/b,/c [--weights 1,1,0.8] [--max-gib 0,0,400] [--hot-rank FILE]
//                              [--threads 8] [--verify]
// PACK_DIR is a gguf-pack / gguf-pack-ds41 folder (native/XIQ.json). Each of the dirs gets one file with the experts placed
// on it (bit for bit from the GGUF shards that XIQ.json names) and the manifest xiqs-<id>.json; the server then reads them
// with --expert-store-config '{"dirs":["/a","/b","/c"]}' (also builds them itself at load unless "build" is "never").
// --weights: each drive's share of the read bandwidth (default 1 each). --max-gib: the most a drive may hold (0 = its file
// system's free space less 2 %). --hot-rank: route counts (XRC1), so the hottest experts spread over the drives first.
// --verify reads every record back from its drive and compares it with the GGUF.
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

#include "bake.hpp"
#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/model/route_counts.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::bake {

namespace {

std::vector<std::string> split(const std::string &s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, ',');)
    if (!t.empty()) out.push_back(t);
  return out;
}

std::string text_of(const std::string &path) {
  std::FILE *f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) throw std::runtime_error("cannot read " + path);
  std::string s;
  char b[1 << 16];
  for (size_t n; (n = std::fread(b, 1, sizeof b, f)) > 0;) s.append(b, n);
  std::fclose(f);
  return s;
}

}  // namespace

int cmd_expert_stripe(const Args &a) {
  const std::string model = a.str("model");
  if (model.empty() || !a.has("dirs")) {
    std::fprintf(stderr, "usage: xenithium-bake expert-stripe --model PACK_DIR --dirs /a,/b,... [--weights 1,1,...] [--max-gib 0,0,...] [--hot-rank FILE] [--threads N] [--verify]\n");
    return 2;
  }
  arch::common::IqStripeSpec spec;
  std::string cfg = "{\"dirs\":[";
  const std::vector<std::string> dirs = split(a.str("dirs"));
  for (size_t i = 0; i < dirs.size(); ++i) cfg += std::string(i ? "," : "") + "\"" + dirs[i] + "\"";
  cfg += "]";
  if (a.has("weights")) cfg += ",\"xen_weights\":[" + a.str("weights") + "]";
  if (a.has("max-gib")) cfg += ",\"xen_max_gib\":[" + a.str("max-gib") + "]";
  if (a.has("threads")) cfg += ",\"xen_build_threads\":" + a.str("threads");
  cfg += "}";
  std::string err;
  if (!arch::common::parse_expert_store_config(cfg, spec, err)) {
    std::fprintf(stderr, "bake expert-stripe: %s\n", err.c_str());
    return 2;
  }
  std::vector<double> rank;
  if (a.has("hot-rank")) {
    json::Value v;
    if (!json::parse(text_of(model + "/native/XIQ.json"), v) || !v.is_object() || v.get("experts") == nullptr || v.get_array("layers") == nullptr) throw std::runtime_error("bad " + model + "/native/XIQ.json");
    rank = model::read_route_counts(a.str("hot-rank"), static_cast<int>(v.get_array("layers")->arr.size()), static_cast<int>(v.get("experts")->num));
  }
  const std::string id = arch::common::IqExpertStore::build_stripe(model, spec, rank.empty() ? nullptr : &rank, a.has("verify"),
                                                                  [](const std::string &l) { std::fprintf(stderr, "expert-stripe: %s\n", l.c_str()); });
  std::printf("%s\n", id.c_str());
  return 0;
}

}  // namespace xenithium::bake
