// Xenithium · the expert store's stripes: see include/xenithium/arch/common/iq_stripe.hpp.
#include "xenithium/arch/common/iq_stripe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <set>

#include "xenithium/util/json.hpp"

namespace xenithium::arch::common {

namespace {

constexpr const char *kKeys = "dirs io_threads direct build xen_weights xen_max_gib xen_build_threads";

bool bad(std::string &err, const std::string &why) {
  err = "--expert-store-config: " + why;
  return false;
}

bool number_list(const json::Value &v, const char *key, size_t n, bool positive, std::vector<double> &out, std::string &err) {
  if (!v.is_array() || v.arr.size() != n)
    return bad(err, std::string(key) + " must be an array with one number for each of the " + std::to_string(n) + " dirs");
  out.clear();
  for (const json::Value &x : v.arr) {
    if (!x.is_number() || !std::isfinite(x.num) || (positive ? !(x.num > 0) : x.num < 0))
      return bad(err, std::string(key) + " takes numbers " + (positive ? "above 0" : "of 0 or more"));
    out.push_back(x.num);
  }
  return true;
}

// '/a//b/' and '/a/b' are one directory.
std::string normal(std::string p) {
  std::string o;
  for (const char c : p)
    if (!(c == '/' && !o.empty() && o.back() == '/')) o += c;
  while (o.size() > 1 && o.back() == '/') o.pop_back();
  return o;
}

}  // namespace

bool parse_expert_store_config(std::string_view text, IqStripeSpec &out, std::string &err) {
  out = IqStripeSpec{};
  err.clear();
  if (text.empty()) return true;
  json::Value cfg;
  std::string perr;
  if (!json::parse(text, cfg, &perr) || !cfg.is_object()) return bad(err, "not a JSON object" + (perr.empty() ? std::string() : ": " + perr));
  const json::Value *dirs = cfg.get("dirs");
  for (const auto &kv : cfg.obj) {
    const std::string &k = kv.first;
    const json::Value &v = kv.second;
    if (k == "dirs") {
      if (!v.is_array()) return bad(err, "dirs must be an array of directories, one for each drive");
      std::set<std::string> seen;
      for (const json::Value &d : v.arr) {
        if (!d.is_string() || d.str.empty() || d.str[0] != '/') return bad(err, "dirs takes absolute paths");
        const std::string p = normal(d.str);
        if (!seen.insert(p).second) return bad(err, "dirs must be distinct (" + p + " twice)");
        out.dirs.push_back(p);
      }
    } else if (k == "io_threads") {
      if (!v.is_number() || v.num != std::floor(v.num) || v.num < 1 || v.num > 256) return bad(err, "io_threads must be an integer from 1 to 256");
      out.io_threads = static_cast<int>(v.num);
    } else if (k == "direct") {
      if (!v.is_bool()) return bad(err, "direct must be true or false");
      out.direct = v.b;
    } else if (k == "build") {
      if (!v.is_string() || (v.str != "auto" && v.str != "never" && v.str != "rebuild")) return bad(err, "build must be \"auto\", \"never\" or \"rebuild\"");
      out.build = v.str == "auto" ? IqStripeSpec::Build::automatic : v.str == "never" ? IqStripeSpec::Build::never : IqStripeSpec::Build::rebuild;
    } else if (k == "xen_weights" || k == "xen_max_gib") {
      // checked after the loop: they need the dir count
    } else if (k == "xen_build_threads") {
      if (!v.is_number() || v.num != std::floor(v.num) || v.num < 1 || v.num > 64) return bad(err, "xen_build_threads must be an integer from 1 to 64");
      out.build_threads = static_cast<int>(v.num);
    } else {
      return bad(err, "the key \"" + k + "\" is not applied by this build (it takes: " + kKeys + ")");
    }
  }
  if (dirs == nullptr || out.dirs.empty()) {
    if (cfg.obj.empty()) return true;
    return bad(err, "dirs is empty: the stripes need one directory for each drive (without dirs the experts are read from the GGUF in place)");
  }
  if (const json::Value *w = cfg.get("xen_weights"); w != nullptr && !number_list(*w, "xen_weights", out.dirs.size(), true, out.weights, err)) return false;
  if (const json::Value *m = cfg.get("xen_max_gib"); m != nullptr && !number_list(*m, "xen_max_gib", out.dirs.size(), false, out.max_gib, err)) return false;
  return true;
}

bool iq_stripe_plan(const std::vector<uint64_t> &record_bytes, const std::vector<double> *rank, const std::vector<double> &weights,
                    const std::vector<uint64_t> &capacity, IqStripePlan &out, std::string &err) {
  out = IqStripePlan{};
  err.clear();
  const size_t D = weights.size(), n = record_bytes.size();
  if (D == 0 || capacity.size() != D) {
    err = "stripe plan: no dirs, or the capacities are not one for each dir";
    return false;
  }
  for (const double w : weights)
    if (!(w > 0) || !std::isfinite(w)) {
      err = "stripe plan: a weight is not above 0";
      return false;
    }
  if (rank != nullptr && rank->size() != n) {
    err = "stripe plan: the rank is not one number for each expert";
    return false;
  }
  std::vector<size_t> order(n);
  std::iota(order.begin(), order.end(), size_t(0));
  if (rank != nullptr) std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return (*rank)[a] > (*rank)[b]; });
  out.dir.assign(n, -1);
  out.off.assign(n, 0);
  out.dir_bytes.assign(D, 0);
  out.dir_experts.assign(D, 0);
  uint64_t total = 0;
  for (const size_t k : order) {
    const uint64_t z = record_bytes[k];
    total += z;
    int best = -1;
    double best_load = 0;
    for (size_t d = 0; d < D; ++d) {
      if (out.dir_bytes[d] + z > capacity[d]) continue;
      const double load = static_cast<double>(out.dir_bytes[d] + z) / weights[d];
      if (best < 0 || load < best_load) best = static_cast<int>(d), best_load = load;
    }
    if (best < 0) {
      uint64_t cap = 0;
      for (const uint64_t c : capacity) cap += c;
      char b[200];
      std::snprintf(b, sizeof b, "stripe plan: the experts need %.2f GiB and the dirs hold %.2f GiB (an expert of %.2f MiB found no room)",
                    static_cast<double>(std::accumulate(record_bytes.begin(), record_bytes.end(), uint64_t(0))) / 1073741824.0, static_cast<double>(cap) / 1073741824.0,
                    static_cast<double>(z) / 1048576.0);
      err = b;
      return false;
    }
    out.dir[k] = best;
    out.dir_bytes[static_cast<size_t>(best)] += z;
    ++out.dir_experts[static_cast<size_t>(best)];
  }
  (void)total;
  std::vector<uint64_t> fill(D, 0);  // offsets in key order: the experts of a layer sit next to each other on a drive
  for (size_t k = 0; k < n; ++k) {
    const size_t d = static_cast<size_t>(out.dir[k]);
    out.off[k] = fill[d];
    fill[d] += record_bytes[k];
  }
  return true;
}

std::string iq_stripe_manifest_name(const std::string &id) { return "xiqs-" + id + ".json"; }
std::string iq_stripe_file_name(const std::string &id, int dir) { return "xiqs-" + id + "-" + std::to_string(dir) + ".bin"; }

namespace {

std::string quoted(const std::string &s) {
  std::string o = "\"";
  for (const char c : s) {
    if (c == '"' || c == '\\') o += '\\', o += c;
    else if (static_cast<unsigned char>(c) < 0x20) o += ' ';
    else o += c;
  }
  return o + "\"";
}

}  // namespace

std::string iq_stripe_manifest_json(const IqStripeManifest &m) {
  std::string s = "{\"format\":\"XIQS1\",\"build_id\":" + quoted(m.build_id) + ",\"created\":" + std::to_string(m.created) + ",\"hidden\":" + std::to_string(m.hidden) +
                  ",\"inter\":" + std::to_string(m.inter) + ",\"experts\":" + std::to_string(m.experts) + ",\"first_layer\":" + std::to_string(m.first_layer) +
                  ",\"layers\":" + std::to_string(m.layers) + ",\"source\":[";
  for (size_t i = 0; i < m.source.size(); ++i)
    s += std::string(i ? "," : "") + "{\"file\":" + quoted(m.source[i].file) + ",\"size\":" + std::to_string(m.source[i].size) + ",\"mtime\":" + std::to_string(m.source[i].mtime) + "}";
  s += "],\"files\":[";
  for (size_t i = 0; i < m.files.size(); ++i) {
    char w[40];
    std::snprintf(w, sizeof w, "%.17g", m.files[i].weight);
    s += std::string(i ? "," : "") + "{\"name\":" + quoted(m.files[i].name) + ",\"size\":" + std::to_string(m.files[i].size) + ",\"mtime\":" + std::to_string(m.files[i].mtime) +
         ",\"weight\":" + w + ",\"experts\":" + std::to_string(m.files[i].experts) + "}";
  }
  s += "],\"place\":{\"dir\":[";
  for (size_t i = 0; i < m.dir.size(); ++i) s += (i ? "," : "") + std::to_string(m.dir[i]);
  s += "],\"off\":[";
  for (size_t i = 0; i < m.off.size(); ++i) s += (i ? "," : "") + std::to_string(m.off[i]);
  return s + "]}}\n";
}

bool iq_stripe_manifest_parse(std::string_view text, IqStripeManifest &out, std::string &err) {
  out = IqStripeManifest{};
  json::Value v;
  std::string perr;
  if (!json::parse(text, v, &perr) || !v.is_object()) {
    err = "not a JSON object" + (perr.empty() ? std::string() : ": " + perr);
    return false;
  }
  const std::string *fmt = v.get_string("format");
  if (fmt == nullptr || *fmt != "XIQS1") {
    err = "format is not XIQS1";
    return false;
  }
  auto num = [&](const json::Value &o, const char *k, double &x) {
    const json::Value *p = o.get(k);
    if (p == nullptr || !p->is_number()) {
      err = std::string("missing number ") + k;
      return false;
    }
    x = p->num;
    return true;
  };
  double x = 0;
  const std::string *id = v.get_string("build_id");
  if (id == nullptr || id->empty()) {
    err = "no build_id";
    return false;
  }
  out.build_id = *id;
  if (!num(v, "created", x)) return false;
  out.created = static_cast<int64_t>(x);
  if (!num(v, "hidden", x)) return false;
  out.hidden = static_cast<int>(x);
  if (!num(v, "inter", x)) return false;
  out.inter = static_cast<int>(x);
  if (!num(v, "experts", x)) return false;
  out.experts = static_cast<int>(x);
  if (!num(v, "first_layer", x)) return false;
  out.first_layer = static_cast<int>(x);
  if (!num(v, "layers", x)) return false;
  out.layers = static_cast<int>(x);
  const json::Value *src = v.get_array("source"), *files = v.get_array("files"), *pl = v.get_object("place");
  if (src == nullptr || files == nullptr || pl == nullptr || files->arr.empty()) {
    err = "no source, files or place";
    return false;
  }
  for (const json::Value &s : src->arr) {
    IqStripeManifest::Source r;
    const std::string *f = s.get_string("file");
    if (f == nullptr || !num(s, "size", x)) return err = "a source entry has no file or size", false;
    r.file = *f, r.size = static_cast<uint64_t>(x);
    if (!num(s, "mtime", x)) return false;
    r.mtime = static_cast<int64_t>(x);
    out.source.push_back(std::move(r));
  }
  for (const json::Value &f : files->arr) {
    IqStripeManifest::File r;
    const std::string *n = f.get_string("name");
    if (n == nullptr || !num(f, "size", x)) return err = "a file entry has no name or size", false;
    r.name = *n, r.size = static_cast<uint64_t>(x);
    if (!num(f, "mtime", x)) return false;
    r.mtime = static_cast<int64_t>(x);
    if (!num(f, "weight", x)) return false;
    r.weight = x;
    if (!num(f, "experts", x)) return false;
    r.experts = static_cast<uint64_t>(x);
    out.files.push_back(std::move(r));
  }
  const json::Value *d = pl->get_array("dir"), *o = pl->get_array("off");
  const size_t n = static_cast<size_t>(std::max(out.layers, 0)) * static_cast<size_t>(std::max(out.experts, 0));
  if (d == nullptr || o == nullptr || d->arr.size() != n || o->arr.size() != n) {
    err = "place.dir and place.off are not one number for each of the " + std::to_string(n) + " experts";
    return false;
  }
  for (size_t i = 0; i < n; ++i) {
    if (!d->arr[i].is_number() || !o->arr[i].is_number() || d->arr[i].num < 0 || d->arr[i].num >= static_cast<double>(out.files.size()) || o->arr[i].num < 0) {
      err = "place entry " + std::to_string(i) + " is not a dir and an offset";
      return false;
    }
    out.dir.push_back(static_cast<int32_t>(d->arr[i].num));
    out.off.push_back(static_cast<uint64_t>(o->arr[i].num));
  }
  return true;
}

}  // namespace xenithium::arch::common
