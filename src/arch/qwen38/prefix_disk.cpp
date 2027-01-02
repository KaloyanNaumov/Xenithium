// Xenithium · qwen38 prefix cache's on-disk tier: a snapshot's host state and its slot's logical KV pages.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "model_internal.hpp"
#include "xenithium/kernels/attention/kv_copy.hpp"

namespace xenithium::arch::qwen38 {

namespace k = xenithium::kernels;

namespace {

constexpr uint32_t kDiskMagic = 0x51443344u;  // "Q3D"
constexpr uint32_t kDiskVersion = 2;
constexpr size_t kDiskStageBytes = 16ull << 20;

struct DiskMeta {
  uint32_t magic = 0, version = 0;
  int64_t pos = 0;
  int64_t rope_delta = 0;
  uint32_t cards = 0, reserved = 0;
  int64_t mrope_delta = 0, mrope_end = 0;
  std::array<std::array<int64_t, 3>, k::kQsaCompress> mrope_thw{};
  int32_t gdn_par = 0, reserved2 = 0;
  std::array<int64_t, k::kPleMaxNgram - 1> ple_prev{};
  int64_t pages = 0;
  std::array<uint64_t, kMaxCards> state_bytes{};
  std::array<uint64_t, kMaxCards> kv_bytes{};
};
static_assert(std::is_trivially_copyable_v<DiskMeta>);

// The paged KV buffers as the checkpoint's image of a page holds them: one behind the other.
std::vector<k::KvPackBuf> page_image(const std::vector<k::KvPageBuf> &bufs) {
  std::vector<k::KvPackBuf> image;
  image.reserve(bufs.size());
  size_t offset = 0;
  for (const k::KvPageBuf &b : bufs) {
    image.push_back({.base = b.base, .page_bytes = b.page_bytes, .offset = offset});
    offset += b.page_bytes;
  }
  return image;
}

}  // namespace

std::string Model::snap_disk_key() const {
  std::string k = "qwen38:v2:" + ck_.dir() + ":cards=" + std::to_string(nc_) + ":slots=" + std::to_string(slots()) +
                  ":cap=" + std::to_string(cap_) + ":kv=" + std::to_string(static_cast<int>(opt_.kv)) +
                  ":split=" + std::to_string(static_cast<int>(opt_.kv_split)) +
                  ":kv_mean=" + std::to_string(opt_.kv_v_mean ? 1 : 0) +
                  ":mtp=" + std::to_string(mtp_ ? 1 : 0) + ":" + opt_.mtp_dir + ":" + std::to_string(static_cast<int>(opt_.mtp_kv)) +
                  ":dflash=" + std::to_string(dflash_ ? 1 : 0) + ":" + opt_.dflash_dir +
                  ":ple=" + opt_.ple_dir;
  for (int c = 0; c < nc_; ++c)
    k += ":s" + std::to_string(c) + "=" + std::to_string(snap_bytes(c)) +
         ":p" + std::to_string(c) + "=" + std::to_string(kv_page_bytes(c));
  return k;
}

size_t Model::snap_disk_bytes(int slot, int64_t pos) const {
  if (slot < 0 || (slot >= slots() && kv_host_held_tokens(slot) < pos) || pos <= 0 || pos > cap_) return 0;
  size_t total = sizeof(DiskMeta);
  const size_t pages = static_cast<size_t>(model::KvPages::pages_for(pos));
  for (int c = 0; c < nc_; ++c) total += snap_bytes(c) + pages * kv_page_bytes(c);
  return total;
}

// Pages of card c a copy moves at once: what fits the snapshot staging buffer, at most kDiskStageBytes; 0: not one.
size_t Model::disk_stage_pages(int c) const {
  return std::min(std::min(snap_bytes(c), kDiskStageBytes) / kv_page_bytes(c), static_cast<size_t>(kvp_.slot_pages()));
}

bool Model::snap_disk_export(int slot, int snap_id, int64_t pos, uint8_t *dst, size_t bytes) {
  if (slot >= 0) kv_copy_finish(slot);
  const size_t want = snap_disk_bytes(slot, pos);  // (0: no such sequence)
  if (want == 0 || snap_id < 0 || snap_id >= static_cast<int>(snaps_.size()) ||
      !snaps_[static_cast<size_t>(snap_id)].used || snaps_[static_cast<size_t>(snap_id)].pos != pos || bytes != want || !dst)
    return false;
  const size_t pages = static_cast<size_t>(model::KvPages::pages_for(pos));
  // The slot's first pages may be in host memory (a parked sequence: all of them), the rest in the pool.
  const size_t in_host = std::min(pages, static_cast<size_t>(kv_host_.held_pages(slot)));
  if (in_host < pages && kvp_.held_pages(slot) < static_cast<int>(pages)) return false;
  const std::vector<int32_t> pool_ids = pool_pages_of(slot, in_host < pages ? static_cast<int>(pages) : 0);  // read from in_host on
  const SnapRec &r = snaps_[static_cast<size_t>(snap_id)];
  for (int c = 0; c < nc_; ++c)
    if (!r.host[c] || !fork_pages_[c] || !snap_stage_[c] || disk_stage_pages(c) == 0) return false;
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();

  DiskMeta meta{};
  meta.magic = kDiskMagic;
  meta.version = kDiskVersion;
  meta.pos = pos;
  meta.rope_delta = r.rope_delta;
  meta.cards = static_cast<uint32_t>(nc_);
  meta.mrope_delta = r.mrope.delta;
  meta.mrope_end = r.mrope.end;
  meta.mrope_thw = r.mrope.thw;
  meta.gdn_par = r.gdn_par;
  meta.ple_prev = r.ple.prev;
  meta.pages = static_cast<int64_t>(pages);
  for (int c = 0; c < nc_; ++c) {
    meta.state_bytes[static_cast<size_t>(c)] = snap_bytes(c);
    meta.kv_bytes[static_cast<size_t>(c)] = kv_page_bytes(c);
  }
  std::memcpy(dst, &meta, sizeof meta);
  uint8_t *p = dst + sizeof meta;
  for (int c = 0; c < nc_; ++c) {
    const size_t sb = snap_bytes(c);
    std::memcpy(p, r.host[c], sb);
    p += sb;
  }
  for (int c = 0; c < nc_; ++c) {
    const size_t pb = kv_page_bytes(c);
    if (in_host > 0) k::kv_pack_pages_ref(page_image(kv_host_bufs_[c]), kv_host_.pages_of(slot).data(), static_cast<int>(in_host), p, pb);
    const std::vector<k::KvPackBuf> image = page_image(kv_page_bufs(c));
    auto *stage = static_cast<uint8_t *>(snap_stage_[c]);
    auto &q = fab_.compute(static_cast<size_t>(c));
    const size_t chunk = disk_stage_pages(c);
    for (size_t start = in_host; start < pages; start += chunk) {
      const size_t count = std::min(chunk, pages - start);
      // each step waited: the in-order queue alone did not order a copy and the next kernel on the B60 (L0 v2)
      q.memcpy(fork_pages_[c], pool_ids.data() + start, count * sizeof(int32_t)).wait();
      k::kv_pack_pages(q, image, fork_pages_[c], static_cast<int>(count), stage, pb);
      q.wait();
      q.memcpy(p + start * pb, stage, count * pb).wait();
    }
    p += pages * pb;
  }
  return p == dst + bytes;
}

bool Model::snap_disk_import(int slot, int64_t pos, const uint8_t *src, size_t bytes) {
  const size_t want = snap_disk_bytes(slot, pos);
  if (slot < 0 || slot >= slots() || pos <= 0 || pos > cap_ || bytes != want || !src) return false;
  DiskMeta meta{};
  std::memcpy(&meta, src, sizeof meta);
  const size_t pages = static_cast<size_t>(model::KvPages::pages_for(pos));
  if (meta.magic != kDiskMagic || meta.version != kDiskVersion || meta.pos != pos ||
      meta.cards != static_cast<uint32_t>(nc_) || meta.pages != static_cast<int64_t>(pages) ||
      kvp_.held_pages(slot) < static_cast<int>(pages) || pf_run_slot() == slot || seqs_[static_cast<size_t>(slot)].pending)
    return false;
  for (int c = 0; c < nc_; ++c)
    if (meta.state_bytes[c] != snap_bytes(c) || meta.kv_bytes[c] != kv_page_bytes(c)) return false;
  for (int c = 0; c < nc_; ++c)
    if (!fork_pages_[c] || !snap_stage_[c] || disk_stage_pages(c) == 0) return false;
  if (dflash_) dflash_->settle(slot, 0);

  SnapRec tmp{};
  tmp.pos = pos;
  tmp.rope_delta = meta.rope_delta;
  tmp.mrope.delta = meta.mrope_delta;
  tmp.mrope.end = meta.mrope_end;
  for (size_t i = 0; i < tmp.mrope.thw.size(); ++i) tmp.mrope.thw[i] = meta.mrope_thw[i];
  tmp.gdn_par = meta.gdn_par;
  tmp.ple.prev = meta.ple_prev;
  tmp.used = true;
  const uint8_t *p = src + sizeof meta;
  for (int c = 0; c < nc_; ++c) {
    tmp.host[c] = const_cast<uint8_t *>(p);
    p += snap_bytes(c);
  }
  snap_copy(slot, tmp, false);
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();  // the copies below reuse its staging buffer
  for (int c = 0; c < nc_; ++c) {
    const size_t pb = kv_page_bytes(c);
    const std::vector<k::KvPackBuf> image = page_image(kv_page_bufs(c));
    auto *stage = static_cast<uint8_t *>(snap_stage_[c]);
    auto &q = fab_.compute(static_cast<size_t>(c));
    const std::vector<int32_t> ids = pool_pages_of(slot, static_cast<int>(pages));
    const size_t chunk = disk_stage_pages(c);
    for (size_t start = 0; start < pages; start += chunk) {
      const size_t count = std::min(chunk, pages - start);
      q.memcpy(fork_pages_[c], ids.data() + start, count * sizeof(int32_t)).wait();
      q.memcpy(stage, p + start * pb, count * pb).wait();
      k::kv_unpack_pages(q, image, fork_pages_[c], static_cast<int>(count), stage, pb);
      q.wait();
    }
    p += pages * pb;
  }
  Seq &sq = seqs_[static_cast<size_t>(slot)];
  sq = Seq{};
  sq.pos = pos;
  sq.rope_delta = meta.rope_delta;
  sq.mrope.delta = meta.mrope_delta;
  sq.mrope.end = meta.mrope_end;
  for (size_t i = 0; i < sq.mrope.thw.size(); ++i) sq.mrope.thw[i] = meta.mrope_thw[i];
  sq.gdn_par = meta.gdn_par;
  sq.ple_ctx.prev = meta.ple_prev;
  sq.pf_committed = true;
  sq.last_rows = 0;
  batch_slots_.erase(std::remove(batch_slots_.begin(), batch_slots_.end(), slot), batch_slots_.end());
  return p == src + bytes;
}

}  // namespace xenithium::arch::qwen38
