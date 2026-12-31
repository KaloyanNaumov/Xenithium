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
  if (slot < 0 || slot >= slots() || pos <= 0 || pos > cap_) return 0;
  size_t total = sizeof(DiskMeta);
  const size_t pages = static_cast<size_t>(model::KvPages::pages_for(pos));
  for (int c = 0; c < nc_; ++c) total += snap_bytes(c) + pages * kv_page_bytes(c);
  return total;
}

std::vector<std::pair<void *, size_t>> Model::snap_kv_bufs(int c) const {
  std::vector<std::pair<void *, size_t>> v;
  const Card &K = *cards_.at(static_cast<size_t>(c));
  auto add = [&](const k::QsaCache &cc, const k::QsaShape &sh) {
    const size_t kb = k::qsa_page_kv_bytes(sh), vb = k::qsa_page_v_bytes(sh);
    const size_t ks = k::qsa_page_scale_floats(sh) * 4, vs = k::qsa_page_vscale_floats(sh) * 4;
    const size_t kc = k::qsa_page_kc_elems() * 2;
    if (kb) v.push_back({cc.k, kb});
    if (vb) v.push_back({cc.v, vb});
    if (ks) v.push_back({cc.ks, ks});
    if (vs) v.push_back({cc.vs, vs});
    if (kc) v.push_back({cc.kc, kc});
  };
  for (int l : qs_.layers) add(K.qc[static_cast<size_t>(l)], qs_.shape_of(c));
  if (mtp_) add(mtp_->cards[static_cast<size_t>(c)].qc, mtp_shape(qs_, opt_.mtp_kv, c));
  return v;
}

bool Model::snap_disk_export(int slot, int snap_id, int64_t pos, uint8_t *dst, size_t bytes) {
  const size_t want = snap_disk_bytes(slot, pos);
  if (slot < 0 || slot >= slots() || pos <= 0 || pos > cap_ || snap_id < 0 || snap_id >= static_cast<int>(snaps_.size()) ||
      !snaps_[static_cast<size_t>(snap_id)].used || snaps_[static_cast<size_t>(snap_id)].pos != pos || bytes != want || !dst)
    return false;
  const size_t pages = static_cast<size_t>(model::KvPages::pages_for(pos));
  if (kvp_.held_pages(slot) < static_cast<int>(pages)) return false;
  const SnapRec &r = snaps_[static_cast<size_t>(snap_id)];
  for (int c = 0; c < nc_; ++c)
    if (!r.host[c]) return false;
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
    if (pages == 0 || pb == 0) continue;
    if (!fork_pages_[c]) return false;
    const auto raw = snap_kv_bufs(c);
    std::vector<k::KvPackBuf> bufs;
    bufs.reserve(raw.size());
    size_t off = 0;
    for (const auto &[base, n] : raw) {
      bufs.push_back({base, n, off});
      off += n;
    }
    if (off != pb) return false;
    std::vector<int32_t> ids(pages);
    for (size_t i = 0; i < pages; ++i) ids[i] = kvp_.page(slot, static_cast<int>(i));
    const size_t stage_pages = snap_bytes(c) / std::max<size_t>(1, pb);
    if (!snap_stage_[c] || stage_pages == 0) return false;
    const size_t max_chunk = std::min(stage_pages, std::max<size_t>(1, kDiskStageBytes / std::max<size_t>(1, pb)));
    const size_t chunk = std::min({pages, max_chunk, static_cast<size_t>(kvp_.slot_pages())});
    uint8_t *stage = static_cast<uint8_t *>(snap_stage_[c]);
    auto &q = fab_.compute(static_cast<size_t>(c));
    for (size_t start = 0; start < pages; start += chunk) {
      const int count = static_cast<int>(std::min(chunk, pages - start));
      q.memcpy(fork_pages_[c], ids.data() + start, static_cast<size_t>(count) * sizeof(int32_t));
      k::kv_pack_pages(q, bufs, fork_pages_[c], count, stage, pb);
      q.memcpy(p + start * pb, stage, static_cast<size_t>(count) * pb);
      q.wait();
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
    if (!fork_pages_[c] || !snap_stage_[c]) return false;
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
  for (int c = 0; c < nc_; ++c) {
    const size_t pb = kv_page_bytes(c);
    if (pages == 0 || pb == 0) continue;
    if (!fork_pages_[c]) return false;
    const auto raw = snap_kv_bufs(c);
    std::vector<k::KvPackBuf> bufs;
    bufs.reserve(raw.size());
    size_t off = 0;
    for (const auto &[base, n] : raw) {
      bufs.push_back({base, n, off});
      off += n;
    }
    if (off != pb) return false;
    std::vector<int32_t> ids(pages);
    for (size_t i = 0; i < pages; ++i) ids[i] = kvp_.page(slot, static_cast<int>(i));
    const size_t stage_pages = snap_bytes(c) / std::max<size_t>(1, pb);
    if (!snap_stage_[c] || stage_pages == 0) return false;
    const size_t max_chunk = std::min(stage_pages, std::max<size_t>(1, kDiskStageBytes / std::max<size_t>(1, pb)));
    const size_t chunk = std::min({pages, max_chunk, static_cast<size_t>(kvp_.slot_pages())});
    uint8_t *stage = static_cast<uint8_t *>(snap_stage_[c]);
    auto &q = fab_.compute(static_cast<size_t>(c));
    for (size_t start = 0; start < pages; start += chunk) {
      const int count = static_cast<int>(std::min(chunk, pages - start));
      q.memcpy(fork_pages_[c], ids.data() + start, static_cast<size_t>(count) * sizeof(int32_t));
      q.memcpy(stage, p + start * pb, static_cast<size_t>(count) * pb);
      k::kv_unpack_pages(q, bufs, fork_pages_[c], count, stage, pb);
      q.wait();
    }
    p += pages * pb;
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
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
