// Xenithium · /metrics series of the expert store's drives (header only: the server's metrics_body appends it, and
// tests/test_expert_store_metrics_host.cpp checks the render). vLLM has no counterpart with these names (its store's
// counters are log lines), so they keep the `xenithium:` prefix (decision D1). Every series carries dir="<directory>": a
// stripe directory, or the GGUF's directory when the experts are read in place.
//   xenithium:expert_store_read_bytes_total{dir}   counter    bytes the drive's reads returned (whole 4 KiB ranges)
//   xenithium:expert_store_reads_total{dir}        counter    experts read from the drive
//   xenithium:expert_store_read_seconds{dir}       histogram  wall time of one expert's read from the drive
//   xenithium:expert_store_read_max_seconds{dir}   gauge      the longest read so far
//   xenithium:expert_store_buffered_reads_total{dir} counter  reads its O_DIRECT descriptor refused (done through the page cache)
//   xenithium:expert_store_inflight_reads{dir}     gauge      reads running now
//   xenithium:expert_store_queued_reads{dir}       gauge      reads waiting for a thread of the drive's pool
//   xenithium:expert_store_readers{dir}            gauge      threads of the drive's pool
//   xenithium:expert_store_placed_bytes{dir}       gauge      bytes of experts the drive holds (stripes)
//   xenithium:expert_store_weight{dir}             gauge      the drive's share of the read bandwidth the placement used
// The series appear when the model reads its experts through the store (glm53, deepseek41).
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

#include "xenithium/core/engine.hpp"

namespace xenithium::server {

inline std::string expert_store_label_value(const std::string &s) {
  std::string o;
  for (const char c : s) {
    if (c == '\\' || c == '"') o += '\\', o += c;
    else if (c == '\n') o += "\\n";
    else o += c;
  }
  return o;
}

// `label` is the server's model label (`{model_name="..."}` or empty).
inline void append_expert_store_metrics(std::string &s, const core::Stats &st, const std::string &label) {
  if (!st.expert_store || st.expert_store->dirs.empty()) return;
  const core::ExpertStoreInfo &x = *st.expert_store;
  const std::string base = label.empty() ? std::string("{") : label.substr(0, label.size() - 1) + ",";
  auto labels = [&](const core::ExpertStoreDir &d, const char *extra = "") { return base + "dir=\"" + expert_store_label_value(d.path) + "\"" + extra + "}"; };
  auto head = [&](const char *name, const char *type, const char *help) {
    s += std::string("# HELP ") + name + " " + help + "\n# TYPE " + name + " " + type + "\n";
  };
  char b[64];
  auto series = [&](const char *name, const char *type, const char *help, auto value) {
    head(name, type, help);
    for (const core::ExpertStoreDir &d : x.dirs) {
      s += name + labels(d) + " ";
      std::snprintf(b, sizeof b, "%.15g\n", static_cast<double>(value(d)));
      s += b;
    }
  };
  series("xenithium:expert_store_read_bytes_total", "counter", "Bytes the expert store's reads from this drive returned (whole 4 KiB ranges).",
         [](const core::ExpertStoreDir &d) { return d.read_bytes; });
  series("xenithium:expert_store_reads_total", "counter", "Experts read from this drive (one read = one expert's bytes).", [](const core::ExpertStoreDir &d) { return d.reads; });
  const char *hist = "xenithium:expert_store_read_seconds";
  head(hist, "histogram", "Wall time of one expert's read from this drive.");
  for (const core::ExpertStoreDir &d : x.dirs) {
    uint64_t cum = 0;
    for (size_t i = 0; i <= x.bounds.size() && i < d.buckets.size(); ++i) {
      cum += d.buckets[i];
      if (i < x.bounds.size()) std::snprintf(b, sizeof b, ",le=\"%g\"", x.bounds[i]);
      else std::snprintf(b, sizeof b, ",le=\"+Inf\"");
      s += std::string(hist) + "_bucket" + labels(d, b) + " " + std::to_string(cum) + "\n";
    }
    std::snprintf(b, sizeof b, " %.17g\n", d.read_s);
    s += std::string(hist) + "_sum" + labels(d) + b;
    s += std::string(hist) + "_count" + labels(d) + " " + std::to_string(d.reads) + "\n";
  }
  series("xenithium:expert_store_read_max_seconds", "gauge", "The longest read from this drive so far.", [](const core::ExpertStoreDir &d) { return d.max_read_ms * 1e-3; });
  series("xenithium:expert_store_buffered_reads_total", "counter", "Reads this drive's O_DIRECT descriptor refused (read through the page cache).",
         [](const core::ExpertStoreDir &d) { return d.buffered; });
  series("xenithium:expert_store_inflight_reads", "gauge", "Reads running on this drive now.", [](const core::ExpertStoreDir &d) { return d.inflight; });
  series("xenithium:expert_store_queued_reads", "gauge", "Reads waiting for a thread of this drive's reader pool.", [](const core::ExpertStoreDir &d) { return d.queued; });
  series("xenithium:expert_store_readers", "gauge", "Threads of this drive's reader pool.", [](const core::ExpertStoreDir &d) { return d.readers; });
  if (x.striped) {
    series("xenithium:expert_store_placed_bytes", "gauge", "Bytes of experts this drive's stripe file holds.", [](const core::ExpertStoreDir &d) { return d.placed_bytes; });
    series("xenithium:expert_store_weight", "gauge", "This drive's share of the read bandwidth, as the placement took it.", [](const core::ExpertStoreDir &d) { return d.weight; });
  }
}

}  // namespace xenithium::server
