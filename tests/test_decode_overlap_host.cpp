// Host-only gate: the decode overlap's queue rule (rt/stream.hpp) and the places that drain.
//
// With --decode-overlap every card has a second in-order queue, the decode stream. What can be shown without a card:
//   which queue a thread gets (pick_queue / Fabric::compute): the decode queue only inside a StreamScope(decode) on a card
//     that has one, the main queue everywhere else, on every other thread, and again after the scope (nested scopes restore);
//   the drain (wait_both / Fabric::wait_compute) waits both queues, and only the main one on a card with a single queue;
//   that the code that must drain does: quiesce_for_kv, lend_idle, exchange_quiesce, graph_room and prefill_abort wait
//     through Fabric::wait_compute (a compute(c).wait() there is the decode queue's inside a decode scope and would leave a
//     prefill part running through a KV resize, a lend, an expert swap or a graph eviction): the function bodies are read
//     from the source tree;
//   that no stage of the expert exchange or of the expert cache runs beside a prompt part in flight (it would change a blob
//     the part reads), while a prompt call that is only between its parts holds none off;
//   that the decode path takes the second QSA scratch: the step's qsa_decode and the drafter's passes name qsc_decode(),
//     the prompt's qsa_rows keep qsc (the one scratch a part and a step both took).
// What two queues do on a card (that the kernels overlap, that the step's graph replays on the other queue) is the card's.
// No GPU, no checkpoint, no network.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/rt/stream.hpp"

namespace rt = xenithium::rt;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

struct FakeQueue {
  int waits = 0;
  void wait() { ++waits; }
};

std::string read_file(const std::string &rel) {
  std::ifstream in(std::string(XENITHIUM_SOURCE_DIR) + "/" + rel, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// The body of `head` (a function's first line) up to the next line that is a lone `}`.
std::string body_of(const std::string &src, const std::string &head) {
  const size_t at = src.find(head);
  if (at == std::string::npos) return {};
  const size_t end = src.find("\n}\n", at);
  return src.substr(at, end == std::string::npos ? std::string::npos : end - at);
}

int count_of(const std::string &s, const std::string &part) {
  int n = 0;
  for (size_t at = s.find(part); at != std::string::npos; at = s.find(part, at + part.size())) ++n;
  return n;
}

void test_queue_rule() {
  FakeQueue main_q, decode_q;
  expect(&rt::pick_queue(main_q, &decode_q) == &main_q, "outside a scope a thread gets the main queue");
  {
    rt::StreamScope s(rt::Stream::decode);
    expect(&rt::pick_queue(main_q, &decode_q) == &decode_q, "inside a decode scope it gets the decode queue");
    expect(&rt::pick_queue(main_q, static_cast<FakeQueue *>(nullptr)) == &main_q, "a card with no decode queue stays on its main queue in a decode scope");
    {
      rt::StreamScope inner(rt::Stream::main);
      expect(&rt::pick_queue(main_q, &decode_q) == &main_q, "a main scope inside a decode scope gets the main queue");
    }
    expect(&rt::pick_queue(main_q, &decode_q) == &decode_q, "leaving the inner scope restores the decode queue");
    const FakeQueue *other = nullptr;
    std::thread t([&] { other = &rt::pick_queue(main_q, &decode_q); });
    t.join();
    expect(other == &main_q, "another thread is not in the scope: the main queue");
  }
  expect(&rt::pick_queue(main_q, &decode_q) == &main_q, "after the scope the main queue again");
}

void test_drain() {
  FakeQueue main_q, decode_q;
  rt::wait_both(main_q, &decode_q);
  expect(main_q.waits == 1 && decode_q.waits == 1, "a drain waits the main and the decode queue");
  {
    rt::StreamScope s(rt::Stream::decode);
    rt::wait_both(main_q, &decode_q);  // the drain does not follow the scope
  }
  expect(main_q.waits == 2 && decode_q.waits == 2, "a drain inside a decode scope still waits both");
  FakeQueue single;
  rt::wait_both(single, static_cast<FakeQueue *>(nullptr));
  expect(single.waits == 1, "a card with one queue waits that one");
}

void test_sources() {
  const std::string model = read_file("src/arch/qwen38/model.cpp");
  const std::string prefill = read_file("src/arch/qwen38/prefill.cpp");
  const std::string drafter = read_file("src/arch/qwen38/drafter.cpp");
  expect(!model.empty() && !prefill.empty() && !drafter.empty(), "the sources are read");
  struct Fn {
    const std::string *src;
    const char *head;
  };
  for (const Fn &f : {Fn{&model, "void Model::quiesce_for_kv() {"}, Fn{&model, "int Model::lend_idle(int max_blobs) {"},
                      Fn{&model, "void Model::exchange_quiesce(bool finish_stage1) {"}, Fn{&prefill, "void Model::prefill_abort() {"}}) {
    const std::string b = body_of(*f.src, f.head);
    expect(!b.empty() && b.find("wait_compute(") != std::string::npos && b.find("compute(c).wait()") == std::string::npos &&
               b.find("compute(static_cast<size_t>(c)).wait()") == std::string::npos,
           std::string(f.head) + " drains through Fabric::wait_compute (both queues)");
  }
  const std::string room = model.substr(model.find("no evicted graph may be in flight"));
  expect(model.find("fab_.wait_compute(static_cast<size_t>(c));  // no evicted graph may be in flight") != std::string::npos && !room.empty(),
         "a graph's eviction waits both queues");
  expect(model.find("qsa_pair_region(K.qsc_decode(), qsa_ord_") != std::string::npos && model.find("qsa_pair_region(K.qsc, qsa_ord_") == std::string::npos,
         "the step's QSA layers take the decode scratch");
  expect(drafter.find("qsa_pair_region(K.qsc_decode(),") != std::string::npos && drafter.find("qsa_pair_region(K.qsc,") == std::string::npos,
         "the drafter's decode pass takes the decode scratch");
  expect(prefill.find("pos0, K.qsc,") != std::string::npos && prefill.find("K.qsc_decode()") == std::string::npos, "the prompt's qsa_rows keep the prompt scratch");
  // every stage that moves an expert waits for the part in flight, not for the whole prompt call
  const std::string cache = read_file("src/arch/qwen38/expert_cache.cpp");
  const std::string header = read_file("include/xenithium/arch/qwen38/model.hpp");
  expect(header.find("bool exchange_boundary() { return !pf_part_pending_ && copy_queues_idle(); }") != std::string::npos,
         "a boundary for the exchange: no prompt part in flight, the copies done");
  const std::string tick = body_of(model, "void Model::exchange_tick() {");
  expect(!tick.empty() && count_of(tick, "if (!exchange_boundary())") == 2 && count_of(tick, "if (pf_part_pending_ || ") == 1,
         "the exchange's three stages are put off while a prompt part is in flight");
  expect(!tick.empty() && tick.find("pf_run_slot()") == std::string::npos, "a prompt call between its parts puts no exchange round off");
  for (const char *head : {"void Model::cache_round_begin() {", "void Model::cache_round_finish() {"}) {
    const std::string b = body_of(cache, head);
    expect(count_of(b, "if (!exchange_boundary())") == 1 && b.find("pf_run_slot()") == std::string::npos,
           std::string(head) + " waits for the part in flight, not for the call");
  }
  // verify_batch refuses a step beside a pending part that is not in the decode stream, or that holds the part's slot
  const std::string vb = body_of(model, "void Model::verify_batch(const std::vector<SeqRows> &segs) {");
  expect(vb.find("pf_part_pending_") != std::string::npos && vb.find("current_stream() != rt::Stream::decode") != std::string::npos &&
             vb.find("pf_uses_slot(g.slot)") != std::string::npos,
         "verify_batch refuses a step beside a pending part outside the decode stream, and on a slot the part holds");
}

}  // namespace

int main() {
  std::printf("== decode-overlap gate ==\n");
  try {
    test_queue_rule();
    test_drain();
    test_sources();
  } catch (const std::exception &x) {
    std::printf("[FAIL] exception: %s\n", x.what());
    ++g_failures;
  }
  if (g_failures) {
    std::printf("FAILED: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("OK: 0 failure(s)\n");
  return 0;
}
