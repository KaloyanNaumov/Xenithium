// Xenithium · which of a card's two in-order compute queues the calling thread submits to.
// With the decode overlap on (ModelOptions::decode_overlap) every card has a second in-order queue on the same compute
// queue group: the decode stream. A thread that holds a StreamScope(Stream::decode) gets that queue from
// Fabric::compute(r); every other thread, and the thread outside such a scope, gets the main queue. The choice is a
// thread-local word, so the decode path's code (verify, the head, the drafter, the KV table upload) takes the decode
// queue without naming it, and the prefill path keeps the main one.
// The scope never nests across streams: an inner scope restores what the outer one held.
#pragma once

#include <cstdint>

namespace xenithium::rt {

enum class Stream : uint8_t { main, decode };

namespace detail {
inline thread_local Stream g_stream = Stream::main;
}  // namespace detail

inline Stream current_stream() { return detail::g_stream; }

class StreamScope {
 public:
  explicit StreamScope(Stream s) : prev_(detail::g_stream) { detail::g_stream = s; }
  ~StreamScope() { detail::g_stream = prev_; }
  StreamScope(const StreamScope &) = delete;
  StreamScope &operator=(const StreamScope &) = delete;

 private:
  Stream prev_;
};

// The queue of a card's pair the calling thread submits to: the decode queue inside a decode StreamScope when the card has
// one (decode non-null), else the main one. Fabric::compute is this; the template keeps the rule testable without a device.
template <class Q>
Q &pick_queue(Q &main, Q *decode) {
  return decode != nullptr && current_stream() == Stream::decode ? *decode : main;
}

// A drain of the card: every queue it has, the main one and the decode one. Fabric::wait_compute is this.
template <class Q>
void wait_both(Q &main, Q *decode) {
  main.wait();
  if (decode != nullptr) decode->wait();
}

}  // namespace xenithium::rt
