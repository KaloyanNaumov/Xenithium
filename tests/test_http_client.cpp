// Xenithium · util/http's request(): its timeout ends what would otherwise hang.
//
//   a connect that never completes: a loopback listener whose backlog is full drops further connection attempts;
//   a send that never completes: a peer that accepts and never reads, and a body past the socket buffers;
//   the plain paths still hold: an answer is read, a port nobody listens on is refused at once.
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/util/http.hpp"

namespace http = xenithium::http;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

// A loopback listener that nothing accepts from.
struct Listener {
  int fd = -1;
  sockaddr_in addr{};
  explicit Listener(int backlog) {
    fd = ::socket(AF_INET, SOCK_STREAM, 0);
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof addr);
    ::listen(fd, backlog);
    socklen_t len = sizeof addr;
    ::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len);
  }
  ~Listener() { ::close(fd); }
  [[nodiscard]] std::string url() const { return "http://127.0.0.1:" + std::to_string(ntohs(addr.sin_port)) + "/"; }
};

struct Outcome {
  std::string error;  // empty = a response came
  int status = 0;
  double seconds = 0;
};

// The request on a thread of its own; one that is still running after 20 s is reported and ends the program.
Outcome timed(const std::string &url, const std::string &body, double timeout_s) {
  std::promise<Outcome> done;
  std::future<Outcome> result = done.get_future();
  std::thread t([&done, url, body, timeout_s] {
    Outcome o;
    const auto t0 = std::chrono::steady_clock::now();
    try {
      o.status = http::request("POST", url, body, timeout_s).status;
    } catch (const std::exception &e) {
      o.error = e.what();
    }
    o.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    done.set_value(o);
  });
  if (result.wait_for(std::chrono::seconds(20)) != std::future_status::ready) {
    expect(false, "a request with a " + std::to_string(timeout_s) + " s timeout is still running after 20 s");
    std::_Exit(1);
  }
  t.join();
  return result.get();
}

void test_connect_deadline() {
  Listener l(0);
  // fill the accept queue until a further connection attempt stays unanswered
  std::vector<int> held;
  bool stuck = false;
  for (int i = 0; i < 16 && !stuck; ++i) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL) | O_NONBLOCK);
    ::connect(fd, reinterpret_cast<sockaddr *>(&l.addr), sizeof l.addr);
    pollfd p{fd, POLLOUT, 0};
    stuck = ::poll(&p, 1, 300) == 0;
    held.push_back(fd);
  }
  expect(stuck, "connect: with the listener's queue full a further connection attempt is not answered");
  if (stuck) {
    const Outcome o = timed(l.url(), "{}", 1.0);
    expect(o.error.find("connect") != std::string::npos && o.error.find("timeout") != std::string::npos && o.seconds >= 0.9 && o.seconds < 3.0,
           "connect: a 1 s request ends as a connect timeout (" + std::to_string(o.seconds) + " s: " + o.error + ")");
  }
  for (const int fd : held) ::close(fd);
}

void test_send_deadline() {
  Listener l(8);  // the kernel completes the connection; nobody ever reads
  const Outcome o = timed(l.url(), std::string(64u << 20, 'x'), 1.0);
  expect(o.error.find("timeout") != std::string::npos && o.seconds >= 0.9 && o.seconds < 5.0,
         "send: a 1 s request with a 64 MiB body to a peer that does not read ends at its timeout (" + std::to_string(o.seconds) + " s: " + o.error + ")");
}

void test_plain_paths() {
  Listener l(8);
  std::thread peer([&l] {
    const int c = ::accept(l.fd, nullptr, nullptr);
    char buf[4096];
    (void)::recv(c, buf, sizeof buf, 0);
    const std::string r = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
    (void)::send(c, r.data(), r.size(), MSG_NOSIGNAL);
    ::close(c);
  });
  const Outcome ok = timed(l.url(), "{}", 5.0);
  peer.join();
  expect(ok.error.empty() && ok.status == 200, "request: an answer is read (" + ok.error + ")");
  const Outcome refused = timed("http://127.0.0.1:1/", "{}", 5.0);
  expect(refused.error.find("connect") != std::string::npos && refused.seconds < 1.0, "connect: a port nobody listens on is refused at once (" + refused.error + ")");
}

}  // namespace

int main() {
  test_plain_paths();
  test_connect_deadline();
  test_send_deadline();
  std::printf("%s (%d failures)\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_failures);
  return g_failures == 0 ? 0 : 1;
}
