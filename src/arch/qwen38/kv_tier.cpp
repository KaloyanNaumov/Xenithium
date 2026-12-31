#include "kv_tier.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace xenithium::arch::qwen38 {

namespace k = xenithium::kernels;
using model::KvBlockCache;

namespace {
// Blocks a round copies at most. A step of four sequences at 128K misses under 900 blocks over the 12 layers while the
// cache holds 58 % of the old ones, and a round takes four steps.
constexpr size_t kRoundFills = 4096;
constexpr int kParities = 2;
constexpr size_t kLineWords = 16;  // 64 bytes: the kernels block-load a row's selected blocks

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

KvTier::KvTier(Fabric &fab, std::vector<CardLayers> cards, const Sizes &sizes, std::vector<int32_t> cache_pages)
    : fab_(fab), cards_(std::move(cards)), sizes_(sizes), cache_pages_(std::move(cache_pages)),
      cache_(static_cast<int>(cards_.at(0).caches.size()), sizes.host_pages, static_cast<int>(cache_pages_.size()) * k::kQsaPageBlocks) {
  static_assert(KvBlockCache::kPageBlocks == k::kQsaPageBlocks);
  auto keep = [&](void *p) {
    mem_.push_back(p);
    return p;
  };
  const size_t layers = cards_[0].caches.size(), layer_entries = static_cast<size_t>(sizes_.host_pages) * k::kQsaPageBlocks;
  for (size_t c = 0; c < cards_.size(); ++c) {
    CardLayers &card = cards_[c];
    auto &q = fab_.compute(c);
    layout_.push_back(k::kv_block_layout(card.shape));
    auto *entries = static_cast<int32_t *>(keep(fab_.alloc(c, layers * layer_entries * sizeof(int32_t))));
    q.parallel_for(sycl::range<2>(layers, layer_entries), [=](sycl::item<2> it) { entries[it.get_linear_id()] = ~static_cast<int32_t>(it[1]); }).wait();
    entries_.push_back(entries);
    std::vector<k::KvBlockLayer> on_card;
    for (size_t l = 0; l < layers; ++l) {
      k::QsaCache &cc = *card.caches[l];
      const k::KvBlockBufs &host = card.host.at(l);
      cc.tier = {.first_page = sizes_.pool_pages,
                 .blocks = entries + l * layer_entries,
                 .host_k = host.base[0],
                 .host_v = host.base[1],
                 .host_ks = reinterpret_cast<const float *>(host.base[2]),
                 .host_vs = reinterpret_cast<const float *>(host.base[3])};
      on_card.push_back({.pool = k::kv_block_bufs(cc), .blocks = entries + l * layer_entries});
    }
    layers_.push_back(static_cast<k::KvBlockLayer *>(keep(fab_.alloc(c, layers * sizeof(k::KvBlockLayer)))));
    q.memcpy(layers_.back(), on_card.data(), layers * sizeof(k::KvBlockLayer)).wait();
    const size_t bytes = staged_bytes(static_cast<int>(c), kRoundFills);
    staging_.push_back({.pinned = static_cast<uint8_t *>(keep(fab_.alloc_host(bytes))), .card = static_cast<uint8_t *>(keep(fab_.alloc(c, bytes)))});
  }
  forget_pages_ = static_cast<int32_t *>(keep(fab_.alloc_host(static_cast<size_t>(sizes_.host_pages) * sizeof(int32_t))));
  const size_t step_bytes = selection_words(cache_.layers(), sizes_.step_rows) * sizeof(int32_t);
  card_selected_ = static_cast<int32_t *>(keep(fab_.alloc(0, kParities * step_bytes)));
  selected_ = static_cast<int32_t *>(keep(fab_.alloc_host(step_bytes)));
  worker_ = std::thread([this] { work(); });
}

KvTier::~KvTier() {
  {
    const std::lock_guard lock(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  worker_.join();
  for (size_t c = 0; c < cards_.size(); ++c) {
    fab_.copy(c).wait();
    fab_.compute(c).wait();
  }
  for (void *p : mem_) fab_.release(p);
}

size_t KvTier::staged_bytes(int card, size_t fills) const {
  return fills * (layout_[static_cast<size_t>(card)].block_bytes() + sizeof(k::KvBlockFill));
}

size_t KvTier::selection_words(int layers, int rows) const {
  const auto r = static_cast<size_t>(rows), counts = (r + kLineWords - 1) / kLineWords * kLineWords;
  return static_cast<size_t>(layers) * (r * k::kQsaTopBlocks + counts);
}

int32_t *KvTier::step_selections(int parity) const {
  return card_selected_ + static_cast<size_t>(parity) * selection_words(cache_.layers(), sizes_.step_rows);
}

void KvTier::keep_selection(int layer, int parity, int rows, k::QsaScratch &sc) const {
  sc.sel = step_selections(parity) + selection_words(layer, rows);
  sc.sel_n = sc.sel + static_cast<size_t>(rows) * k::kQsaTopBlocks;
}

void KvTier::step_done(int parity, std::span<const std::span<const int32_t>> row_pages) {
  if (stage_ == Stage::reading) {
    fab_.copy(0).wait();  // submitted a step ago, so it has landed; the next step writes its source again
    start_worker();
    ++stats_.skipped;
    return;
  }
  if (stage_ == Stage::picking) {
    {
      const std::lock_guard lock(mu_);
      if (!picked_) {
        ++stats_.skipped;
        return;
      }
    }
    stats_.worker_ms += std::exchange(picking_ms_, 0);
    stats_.hits = cache_.hits(), stats_.misses = cache_.misses();
    if (fills_.empty()) {
      stage_ = Stage::idle;
    } else {
      for (size_t c = 0; c < cards_.size(); ++c)
        fab_.copy(c).copy(staging_[c].card, staging_[c].pinned, staged_bytes(static_cast<int>(c), fills_.size()), false);
      stage_ = Stage::copying;
      ++stats_.skipped;
      return;
    }
  }
  if (stage_ == Stage::copying) {
    for (size_t c = 0; c < cards_.size(); ++c)
      if (!fab_.copy(c).done()) {
        ++stats_.skipped;
        return;
      }
    land();
  }
  if (std::ranges::all_of(row_pages, [](const auto &pages) { return pages.empty(); })) return;
  row_pages_.assign(row_pages.begin(), row_pages.end());
  const size_t words = selection_words(cache_.layers(), static_cast<int>(row_pages_.size()));
  fab_.copy(0).copy(selected_, step_selections(parity), words * sizeof(int32_t), false);
  stage_ = Stage::reading;
}

void KvTier::start_worker() {
  stage_ = Stage::picking;
  {
    const std::lock_guard lock(mu_);
    picked_ = false;
    job_ = true;
  }
  cv_.notify_all();
}

void KvTier::land() {
  for (size_t c = 0; c < cards_.size(); ++c) {
    const uint8_t *staged = staging_[c].card;
    const auto *fills = reinterpret_cast<const k::KvBlockFill *>(staged + fills_.size() * layout_[c].block_bytes());
    k::kv_block_fill(fab_.compute(c), layout_[c], layers_[c], fills, static_cast<int>(fills_.size()), staged);
  }
  stats_.fills += fills_.size();
  ++stats_.rounds;
  fills_.clear();
  stage_ = Stage::idle;
}

void KvTier::settle() {
  if (stage_ == Stage::reading) {  // nothing is picked yet: the step's selections are not looked at
    fab_.copy(0).wait();
    stage_ = Stage::idle;
  }
  if (stage_ == Stage::picking) {
    std::unique_lock lock(mu_);
    cv_.wait(lock, [&] { return picked_; });
    lock.unlock();
    // the picked blocks count as cached from here on, so their copies are made
    for (size_t c = 0; c < cards_.size() && !fills_.empty(); ++c)
      fab_.copy(c).copy(staging_[c].card, staging_[c].pinned, staged_bytes(static_cast<int>(c), fills_.size()), false);
    stage_ = fills_.empty() ? Stage::idle : Stage::copying;
  }
  if (stage_ == Stage::copying) {
    for (size_t c = 0; c < cards_.size(); ++c) fab_.copy(c).wait();
    land();
    for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
  }
}

void KvTier::forget(std::span<const int32_t> host_pages) {
  if (host_pages.empty()) return;
  settle();
  cache_.forget(host_pages);
  std::ranges::copy(host_pages, forget_pages_);
  const size_t layers = cards_[0].caches.size(), layer_entries = static_cast<size_t>(sizes_.host_pages) * k::kQsaPageBlocks;
  for (size_t c = 0; c < cards_.size(); ++c)
    fab_.compute(c).parallel_for(sycl::range<3>(layers, host_pages.size(), k::kQsaPageBlocks),
                                 [entries = entries_[c], pages = forget_pages_, layer_entries](sycl::item<3> it) {
                                   const int32_t block = pages[it[1]] * k::kQsaPageBlocks + static_cast<int32_t>(it[2]);
                                   entries[it[0] * layer_entries + static_cast<size_t>(block)] = ~block;
                                 });
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();  // the list is written again by the next call
}

void KvTier::work() {
  std::unique_lock lock(mu_);
  for (;;) {
    cv_.wait(lock, [&] { return job_ || stop_; });
    if (stop_) return;
    job_ = false;
    lock.unlock();
    pick_fills();
    lock.lock();
    picked_ = true;
    cv_.notify_all();
  }
}

void KvTier::pick_fills() {
  const auto t0 = std::chrono::steady_clock::now();
  const int layers = cache_.layers(), rows = static_cast<int>(row_pages_.size());
  for (int l = 0; l < layers; ++l) {
    const int32_t *sel = selected_ + selection_words(l, rows), *sel_n = sel + static_cast<size_t>(rows) * k::kQsaTopBlocks;
    for (size_t r = 0; r < row_pages_.size(); ++r) {
      const std::span<const int32_t> pages = row_pages_[r];
      for (const int32_t block : std::span(sel + r * k::kQsaTopBlocks, static_cast<size_t>(pages.empty() ? 0 : sel_n[r]))) {
        const auto page = static_cast<size_t>(block / k::kQsaPageBlocks);
        if (page >= pages.size()) break;  // the blocks ascend: the rest are in the pool
        cache_.touch(l, pages[page] * k::kQsaPageBlocks + block % k::kQsaPageBlocks);
      }
    }
  }
  fills_ = cache_.take_fills(kRoundFills);
  for (size_t c = 0; c < cards_.size(); ++c) {
    const k::KvBlockLayout &y = layout_[c];
    const size_t block_bytes = y.block_bytes();
    uint8_t *staged = staging_[c].pinned;
    auto *out = reinterpret_cast<k::KvBlockFill *>(staged + fills_.size() * block_bytes);
    for (size_t i = 0; i < fills_.size(); ++i) {
      const KvBlockCache::Fill &f = fills_[i];
      k::kv_block_gather(y, cards_[c].host[static_cast<size_t>(f.layer)], f.block, staged + i * block_bytes);
      out[i] = {.layer = f.layer,
                .entry = f.block,
                .place = cache_pages_[static_cast<size_t>(f.place / k::kQsaPageBlocks)] * k::kQsaPageBlocks + f.place % k::kQsaPageBlocks,
                .evicted = f.evicted};
    }
  }
  picking_ms_ = ms_since(t0);
}

}  // namespace xenithium::arch::qwen38
