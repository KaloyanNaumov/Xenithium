// Xenithium · the expert store's per-drive counters as the engine's stats carry them (core::ExpertStoreInfo), for the models
// that read their cold experts through IqExpertStore (deepseek41, glm53). The server renders them as xenithium:expert_store_*.
#pragma once

#include <memory>

#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/core/expert_exchange.hpp"

namespace xenithium::arch::common {

inline std::shared_ptr<const core::ExpertStoreInfo> iq_expert_store_info(const IqExpertStore &st) {
  auto i = std::make_shared<core::ExpertStoreInfo>();
  i->striped = st.striped();
  i->bounds.assign(kIqReadBounds, kIqReadBounds + kIqReadBuckets);
  for (const IqDirStats &d : st.dir_stats()) {
    core::ExpertStoreDir x;
    x.path = d.path, x.weight = d.weight, x.placed_bytes = d.placed_bytes, x.experts = d.experts, x.readers = d.readers;
    x.read_bytes = d.read_bytes, x.reads = d.reads, x.read_s = d.read_s, x.max_read_ms = d.max_read_ms;
    x.buckets.assign(d.buckets, d.buckets + kIqReadBuckets + 1);
    x.buffered = d.buffered, x.inflight = d.inflight, x.queued = d.queued;
    i->dirs.push_back(std::move(x));
  }
  return i;
}

}  // namespace xenithium::arch::common
