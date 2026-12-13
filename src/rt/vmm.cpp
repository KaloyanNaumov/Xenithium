#include "xenithium/rt/vmm.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "xenithium/rt/l0.hpp"

namespace xenithium::rt {
namespace {

constexpr size_t kMinGranule = size_t{2} << 20;  // the commit unit's floor: fewer, larger mappings

size_t round_to(size_t v, size_t m) { return (v + m - 1) / m * m; }

class L0Vmm final : public VmmBackend {
 public:
  L0Vmm(ze_context_handle_t ctx, ze_device_handle_t dev) : ctx_(ctx), dev_(dev) {
    size_t page = 0;
    l0::check(zeVirtualMemQueryPageSize(ctx_, dev_, kMinGranule, &page), "zeVirtualMemQueryPageSize");
    if (page == 0) page = kMinGranule;
    granule_ = round_to(std::max(page, kMinGranule), page);
  }
  size_t granularity() const override { return granule_; }
  void *reserve(size_t bytes) override {
    void *p = nullptr;
    l0::check(zeVirtualMemReserve(ctx_, nullptr, bytes, &p), "zeVirtualMemReserve");
    return p;
  }
  void release(void *base, size_t bytes) override { l0::check(zeVirtualMemFree(ctx_, base, bytes), "zeVirtualMemFree"); }
  uint64_t create(size_t bytes) override {
    ze_physical_mem_desc_t d{};
    d.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
    d.flags = 0;
    d.size = bytes;
    ze_physical_mem_handle_t h = nullptr;
    l0::check(zePhysicalMemCreate(ctx_, dev_, &d, &h), "zePhysicalMemCreate");
    return reinterpret_cast<uint64_t>(h);
  }
  void map(void *at, size_t bytes, uint64_t phys) override {
    l0::check(zeVirtualMemMap(ctx_, at, bytes, reinterpret_cast<ze_physical_mem_handle_t>(phys), 0, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE),
              "zeVirtualMemMap");
  }
  void unmap(void *at, size_t bytes) override { l0::check(zeVirtualMemUnmap(ctx_, at, bytes), "zeVirtualMemUnmap"); }
  void destroy(uint64_t phys) override { l0::check(zePhysicalMemDestroy(ctx_, reinterpret_cast<ze_physical_mem_handle_t>(phys)), "zePhysicalMemDestroy"); }

 private:
  ze_context_handle_t ctx_;
  ze_device_handle_t dev_;
  size_t granule_ = kMinGranule;
};

}  // namespace

std::shared_ptr<VmmBackend> make_l0_vmm(ze_context_handle_t ctx, ze_device_handle_t dev) { return std::make_shared<L0Vmm>(ctx, dev); }

HostVmm::HostVmm(size_t granule, size_t physical_bytes) : granule_(granule), budget_(physical_bytes) {
  if (granule == 0) throw std::invalid_argument("host vmm: granule 0");
}

HostVmm::~HostVmm() {
  for (auto &r : ranges_) std::free(r.first);
}

void *HostVmm::reserve(size_t bytes) {
  void *p = std::aligned_alloc(granule_, round_to(bytes, granule_));
  if (!p) throw std::runtime_error("host vmm: reserve failed");
  ranges_.emplace_back(p, bytes);
  return p;
}

void HostVmm::release(void *base, size_t) {
  auto it = std::find_if(ranges_.begin(), ranges_.end(), [&](const auto &r) { return r.first == base; });
  if (it == ranges_.end()) throw std::logic_error("host vmm: release of an unknown range");
  std::free(it->first);
  ranges_.erase(it);
}

uint64_t HostVmm::create(size_t bytes) {
  if (bytes % granule_) throw std::invalid_argument("host vmm: create of a non-granule size");
  if (used_ + bytes > budget_) throw std::runtime_error("level zero: zePhysicalMemCreate: ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY");
  used_ += bytes;
  live_.push_back({next_, bytes});
  return next_++;
}

void HostVmm::map(void *at, size_t bytes, uint64_t phys) {
  if (!std::any_of(live_.begin(), live_.end(), [&](const Obj &o) { return o.id == phys && o.bytes == bytes; }))
    throw std::logic_error("host vmm: map of an unknown or differently sized object");
  mapped_ += bytes;
  std::memset(at, 0xA5, bytes);  // fresh memory is not zero: a user that needs zeros writes them
}

void HostVmm::unmap(void *, size_t bytes) { mapped_ -= std::min(mapped_, bytes); }

void HostVmm::destroy(uint64_t phys) {
  auto it = std::find_if(live_.begin(), live_.end(), [&](const Obj &o) { return o.id == phys; });
  if (it == live_.end()) throw std::logic_error("host vmm: destroy of an unknown object");
  used_ -= it->bytes;
  live_.erase(it);
}

VmmRegion::VmmRegion(std::shared_ptr<VmmBackend> backend, size_t max_bytes, size_t max_chunk_bytes) : be_(std::move(backend)) {
  granule_ = be_->granularity();
  chunk_ = max_chunk_bytes ? round_to(max_chunk_bytes, granule_) : 0;
  reserved_ = round_to(std::max<size_t>(max_bytes, 1), granule_);
  base_ = static_cast<uint8_t *>(be_->reserve(reserved_));
  mapped_.assign(reserved_ / granule_, false);
}

VmmRegion::~VmmRegion() {
  try {
    for (auto &c : chunks_) {
      be_->unmap(base_ + c.offset, c.bytes);
      be_->destroy(c.phys);
    }
    if (base_) be_->release(base_, reserved_);
  } catch (...) {  // teardown after a lost device: nothing to do
  }
}

bool VmmRegion::committed(size_t start, size_t end) const {
  if (end > reserved_) return false;
  for (size_t g = start / granule_; g * granule_ < end; ++g)
    if (!mapped_[g]) return false;
  return true;
}

void VmmRegion::commit(size_t start, size_t end) {
  if (start > end) throw std::invalid_argument("vmm region: commit range reversed");
  if (end > reserved_)
    throw std::invalid_argument("vmm region: commit past the reservation (" + std::to_string(end) + " > " + std::to_string(reserved_) + ")");
  if (start == end) return;
  const size_t first = start / granule_, last = (end + granule_ - 1) / granule_;  // [first, last)
  const size_t chunks_before = chunks_.size();
  std::vector<size_t> newly;  // granules this call mapped
  try {
    size_t g = first;
    while (g < last) {
      if (mapped_[g]) {
        ++g;
        continue;
      }
      size_t run_end = g;
      while (run_end < last && !mapped_[run_end]) ++run_end;
      if (chunk_) run_end = std::min(run_end, (g * granule_ / chunk_ + 1) * (chunk_ / granule_));  // one object ends at the next chunk edge
      const size_t bytes = (run_end - g) * granule_;
      const uint64_t h = be_->create(bytes);
      try {
        be_->map(base_ + g * granule_, bytes, h);
      } catch (...) {
        be_->destroy(h);
        throw;
      }
      chunks_.push_back({h, g * granule_, bytes});
      for (size_t i = g; i < run_end; ++i) {
        mapped_[i] = true;
        newly.push_back(i);
      }
      g = run_end;
    }
  } catch (...) {  // all or nothing
    while (chunks_.size() > chunks_before) {
      const Chunk c = chunks_.back();
      chunks_.pop_back();
      be_->unmap(base_ + c.offset, c.bytes);
      be_->destroy(c.phys);
    }
    for (size_t i : newly) mapped_[i] = false;
    throw;
  }
  mapped_granules_ += newly.size();
}

size_t VmmRegion::release(size_t start, size_t end) {
  if (start >= end) return 0;
  size_t released = 0;
  std::vector<Chunk> kept;
  kept.reserve(chunks_.size());
  for (size_t i = 0; i < chunks_.size(); ++i) {
    const Chunk c = chunks_[i];
    if (c.offset < start || c.offset + c.bytes > end) {
      kept.push_back(c);
      continue;
    }
    try {
      be_->unmap(base_ + c.offset, c.bytes);
      be_->destroy(c.phys);
    } catch (...) {  // the books keep this object and the rest: what was released stays released
      for (size_t j = i; j < chunks_.size(); ++j) kept.push_back(chunks_[j]);
      chunks_.swap(kept);
      throw;
    }
    for (size_t g = c.offset / granule_; g < (c.offset + c.bytes) / granule_; ++g) mapped_[g] = false;
    mapped_granules_ -= c.bytes / granule_;
    released += c.bytes;
  }
  chunks_.swap(kept);
  return released;
}

size_t VmmRegion::committed_in(size_t start, size_t end) const {
  size_t n = 0;
  end = std::min(end, reserved_);
  for (size_t g = start / granule_; g * granule_ < end; ++g) n += mapped_[g] ? 1 : 0;
  return n * granule_;
}

size_t VmmRegion::uncommitted_in(size_t start, size_t end) const {
  size_t n = 0;
  end = std::min(end, reserved_);
  for (size_t g = start / granule_; g * granule_ < end; ++g) n += mapped_[g] ? 0 : 1;
  return n * granule_;
}

size_t VmmRegion::mapped_end(size_t from) const {
  size_t g = from / granule_;
  while (g < mapped_.size() && mapped_[g]) ++g;
  return std::max(from, g * granule_);
}

}  // namespace xenithium::rt
