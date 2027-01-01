// Host-only gate: expert exchange rounds start while a prompt is read in parts.
//
// Between two parts a call holds no table entry and no blob, so a stage of the exchange or of the decode expert cache may
// run there. Every stage waits for the copy queues (Model::exchange_boundary), none for the whole prompt call. The function
// bodies are read from the source tree. No GPU, no checkpoint, no network.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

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

}  // namespace

int main() {
  std::printf("== exchange-parts gate ==\n");
  const std::string model = read_file("src/arch/qwen38/model.cpp");
  const std::string cache = read_file("src/arch/qwen38/expert_cache.cpp");
  const std::string header = read_file("include/xenithium/arch/qwen38/model.hpp");
  expect(header.find("bool exchange_boundary() { return copy_queues_idle(); }") != std::string::npos, "a boundary for the exchange: the copies done");
  const std::string tick = body_of(model, "void Model::exchange_tick() {");
  expect(!tick.empty() && count_of(tick, "if (!exchange_boundary())") == 2, "the exchange's later stages wait for the boundary");
  expect(!tick.empty() && tick.find("pf_run_slot()") == std::string::npos, "a prompt call between its parts puts no exchange round off");
  for (const char *head : {"void Model::cache_round_begin() {", "void Model::cache_round_finish() {"}) {
    const std::string b = body_of(cache, head);
    expect(count_of(b, "if (!exchange_boundary())") == 1 && b.find("pf_run_slot()") == std::string::npos,
           std::string(head) + " waits for the boundary, not for the prompt call");
  }
  if (g_failures) {
    std::printf("FAILED: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("OK: 0 failure(s)\n");
  return 0;
}
