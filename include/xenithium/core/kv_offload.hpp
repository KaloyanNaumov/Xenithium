// Xenithium · KV offload: sequences that gave up their KV pages, kept in pinned host RAM.
//
// The batch engine offers a sequence when its pages are taken (a parked conversation evicted, a request preempted) and
// asks for the longest stored prefix when it places a prompt. An entry is a whole sequence: its tokens, its KV rows and
// the states it can continue from (model/kv_image.hpp), in blocks of the memory the model pinned at its load
// (StepModel::kv_offload_memory). Full: the least recently used entry makes room. One thread copies off the cards; the
// scheduler thread makes every call here, and only the calls that say so wait.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

#include "xenithium/core/engine.hpp"
#include "xenithium/model/kv_image.hpp"

namespace xenithium::core {

class KvOffload {
 public:
  struct Sequence {
    // The tokens behind the KV rows, and the one after them when it is known: a state at position p of a model with a
    // drafter continues only a prompt with the same token p (StepModel::prefix_strict).
    std::vector<int32_t> tokens;
    int tier = 0;          // its YaRN tier: a prompt continues it in that tier only
    model::KvImage image;  // without blocks
  };
  struct Hit {
    uint64_t id = 0;  // 0: none
    int64_t pos = 0;  // the prompt tokens it holds
    int state = -1;   // index in the image's states
  };

  KvOffload(std::span<const std::span<uint8_t>> memory, bool strict);  // strict: StepModel::prefix_strict
  ~KvOffload();  // the copies under way end first
  KvOffload(const KvOffload &) = delete;
  KvOffload &operator=(const KvOffload &) = delete;

  // Room for a sequence: its id and, in image(id), its blocks; the caller then starts the copy with save(). 0: an entry
  // holds all of it already, or there is no room (counted as dropped).
  uint64_t admit(Sequence s);
  void save(uint64_t id, std::unique_ptr<model::KvExport> copy);

  // The entry with the longest state `usable` takes (a position in the prompt). It makes no room before the next find.
  Hit find(std::span<const int32_t> prompt, int tier, const std::function<bool(int64_t)> &usable);
  [[nodiscard]] bool copying(uint64_t id) const { return entries_.at(id).copy != nullptr; }  // not whole yet: wait_change, reclaim, find again
  [[nodiscard]] const model::KvImage &image(uint64_t id) const { return entries_.at(id).seq.image; }

  void count_restore(const Hit &h) { ++stats_.restores, stats_.restored_tokens += static_cast<uint64_t>(h.pos); }

  void reclaim();                             // takes in what the copies did since: their pages go back to the pool
  [[nodiscard]] int64_t held_tokens() const;  // the tokens whose pages copies still hold
  bool wait_pages();                          // waits until some come back; false: none are held
  void wait_change();                         // waits for a copy to get on, a few ms at most

  [[nodiscard]] KvOffloadStats stats() const;

 private:
  enum class Copy : uint8_t { running, done, failed };
  struct Entry {
    Sequence seq;
    uint64_t used = 0;
    std::vector<uint64_t> replaces;         // entries this one holds all of: gone once it is whole
    std::unique_ptr<model::KvExport> copy;  // null: the entry is whole
    Copy state = Copy::running;             // under mu_: what the thread says of `copy`
  };

  bool take_blocks(Entry &e);
  void remove(std::map<uint64_t, Entry>::iterator it);
  void run(const std::stop_token &stop);

  bool strict_ = false;
  std::vector<uint8_t *> free_;
  uint64_t found_ = 0, next_id_ = 1, tick_ = 0;  // found_: find's last answer
  std::map<uint64_t, Entry> entries_;
  KvOffloadStats stats_;

  std::mutex mu_;  // the queue, the copies' states and the count of their steps
  std::condition_variable_any cv_;
  std::deque<Entry *> queue_;
  uint64_t steps_ = 0, seen_ = 0;
  std::jthread copier_;  // last: it ends before anything it uses
};

}  // namespace xenithium::core
