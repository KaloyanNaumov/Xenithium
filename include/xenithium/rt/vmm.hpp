// Xenithium · device virtual memory: a reserved address range whose physical pages are committed later.
// The KV pool reserves its largest size once, so every pointer a recorded graph holds stays valid, and commits the
// physical pages after the warm-up and the graph capture, from the memory then measured free (memory/kv_sizing.hpp).
// Level Zero's virtual memory API (zeVirtualMemReserve, zePhysicalMemCreate, zeVirtualMemMap) sits behind VmmBackend; a
// host backend with the same contract lets the commit logic run in host tests.
#pragma once

#include <level_zero/ze_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace xenithium::rt {

// One card's virtual memory calls. A commit unit is `granularity()` bytes (the driver's page size for the mapping,
// floored at 2 MiB so the bookkeeping stays small).
class VmmBackend {
 public:
  virtual ~VmmBackend() = default;
  virtual size_t granularity() const = 0;
  virtual void *reserve(size_t bytes) = 0;                 // a virtual range, no memory behind it
  virtual void release(void *base, size_t bytes) = 0;      // the range back (nothing mapped in it)
  virtual uint64_t create(size_t bytes) = 0;               // physical memory; throws when the card has no room
  virtual void map(void *at, size_t bytes, uint64_t phys) = 0;  // read-write
  virtual void unmap(void *at, size_t bytes) = 0;
  virtual void destroy(uint64_t phys) = 0;
};

// Level Zero on one card of a context.
std::shared_ptr<VmmBackend> make_l0_vmm(ze_context_handle_t ctx, ze_device_handle_t dev);

// Host memory standing in for a card (tests): the range is host-allocated, `physical_bytes` bounds what create() hands
// out (more throws like an out-of-memory), and the counters read what was mapped.
class HostVmm : public VmmBackend {
 public:
  HostVmm(size_t granule, size_t physical_bytes);
  ~HostVmm() override;
  size_t granularity() const override { return granule_; }
  void *reserve(size_t bytes) override;
  void release(void *base, size_t bytes) override;
  uint64_t create(size_t bytes) override;
  void map(void *at, size_t bytes, uint64_t phys) override;
  void unmap(void *at, size_t bytes) override;
  void destroy(uint64_t phys) override;
  size_t physical_used() const { return used_; }
  size_t mapped_bytes() const { return mapped_; }
  size_t live_objects() const { return live_.size(); }

 private:
  struct Obj {
    uint64_t id;
    size_t bytes;
  };
  size_t granule_, budget_, used_ = 0, mapped_ = 0;
  uint64_t next_ = 1;
  std::vector<Obj> live_;
  std::vector<std::pair<void *, size_t>> ranges_;
};

// One reservation of `max_bytes` (rounded up to granules) with physical memory committed over byte ranges of it. The
// base never moves. commit() is all or nothing; a granule already committed is skipped, so ranges may abut or overlap.
//
// A physical object is released whole (the driver unmaps what was mapped), so `max_chunk_bytes` (> 0, rounded up to
// granules) cuts every committed run into objects at multiples of it counted from byte 0: release(start, end) then gives
// back every object wholly inside the range, and a pool that shrinks by a few pages keeps at most one chunk mapped past
// its end. 0 maps each run as one object (nothing but the whole run can be given back).
class VmmRegion {
 public:
  VmmRegion(std::shared_ptr<VmmBackend> backend, size_t max_bytes, size_t max_chunk_bytes = 0);
  ~VmmRegion();
  VmmRegion(const VmmRegion &) = delete;
  VmmRegion &operator=(const VmmRegion &) = delete;

  uint8_t *base() const { return base_; }
  size_t reserved_bytes() const { return reserved_; }
  size_t committed_bytes() const { return mapped_granules_ * granule_; }
  size_t granule() const { return granule_; }
  // Back [start, end) with physical memory. Throws (and maps nothing of this call) when a granule cannot be had or the
  // range passes the reservation.
  void commit(size_t start, size_t end);
  bool committed(size_t start, size_t end) const;
  // Unmap and give back every physical object wholly inside [start, end) (the range's ends round inward to objects, never
  // outward; bytes outside keep their contents). Returns the bytes released. The caller guarantees that nothing reads or
  // writes the range any more and that the device work on it is done. A driver failure leaves the books matching the
  // device: objects already released stay released.
  size_t release(size_t start, size_t end);
  // Physical bytes mapped inside [start, end) (granules), and the end of the run of mapped granules that starts at `from`
  // (from itself when it is not mapped).
  size_t committed_in(size_t start, size_t end) const;
  // What commit(start, end) would map: the unmapped granules from round_down(start) to round_up(end), bytes. The pool's real
  // cost of a size is the sum of this over its arrays, each rounded up to a granule, not pages x page bytes.
  size_t uncommitted_in(size_t start, size_t end) const;
  size_t mapped_end(size_t from) const;
  size_t chunk_bytes() const { return chunk_; }
  // The first byte of the granule `start` falls in, and the end of the one `end - 1` falls in: what commit(start, end)
  // makes resident.
  size_t round_down(size_t v) const { return v / granule_ * granule_; }
  size_t round_up(size_t v) const { return (v + granule_ - 1) / granule_ * granule_; }

 private:
  struct Chunk {
    uint64_t phys;
    size_t offset, bytes;
  };
  std::shared_ptr<VmmBackend> be_;
  size_t granule_ = 0, reserved_ = 0, mapped_granules_ = 0, chunk_ = 0;
  uint8_t *base_ = nullptr;
  std::vector<bool> mapped_;  // per granule
  std::vector<Chunk> chunks_;
};

}  // namespace xenithium::rt
