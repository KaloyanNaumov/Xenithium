// Xenithium · the web console's HTTP/1.1 server (http_server.hpp).
#include "http_server.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace xenithium::launch::web {

namespace {

// Browsers open at most six connections per origin; a few tabs and a benchmark client stay far below this. Past it a
// connection gets 503 at once instead of a thread.
constexpr size_t kMaxConnections = 64;
// A keep-alive connection with no request for this long is closed (the browser opens a new one when it needs it).
constexpr int kIdleTimeoutS = 75;
// How often a waiting connection checks whether the server is stopping.
constexpr int kPollStepMs = 1000;
// A write the peer does not take within this time ends the connection: a stuck tab must not hold a thread forever.
constexpr int kSendTimeoutS = 30;
constexpr size_t kReadChunkBytes = 64 * 1024;
constexpr int kListenBacklog = 64;

const char *reason_of(int s) {
  switch (s) {
    case 100: return "Continue";
    case 200: return "OK";
    case 201: return "Created";
    case 202: return "Accepted";
    case 204: return "No Content";
    case 304: return "Not Modified";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 409: return "Conflict";
    case 411: return "Length Required";
    case 413: return "Content Too Large";
    case 417: return "Expectation Failed";
    case 421: return "Misdirected Request";
    case 422: return "Unprocessable Content";
    case 429: return "Too Many Requests";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 502: return "Bad Gateway";
    case 503: return "Service Unavailable";
    case 504: return "Gateway Timeout";
    case 505: return "HTTP Version Not Supported";
    default: return "Status";
  }
}

// 1xx, 204 and 304 answers carry no body (RFC 9110 section 6.4.1); 204 not even a Content-Length.
bool has_body(int http_status) { return http_status >= 200 && http_status != 204 && http_status != 304; }

Peer peer_of(const sockaddr_storage &sa) {
  char buf[INET6_ADDRSTRLEN] = {};
  if (sa.ss_family == AF_INET) {
    const auto *in = reinterpret_cast<const sockaddr_in *>(&sa);
    inet_ntop(AF_INET, &in->sin_addr, buf, sizeof buf);
  } else if (sa.ss_family == AF_INET6) {
    const auto *in6 = reinterpret_cast<const sockaddr_in6 *>(&sa);
    inet_ntop(AF_INET6, &in6->sin6_addr, buf, sizeof buf);
  }
  std::string address = buf;
  if (address.rfind("::ffff:", 0) == 0) address = address.substr(7);  // an IPv4 peer on a dual-stack socket
  return {.address = address, .loopback = is_loopback_address(address)};
}

void tune_connection(int fd) {
  const timeval send_timeout{.tv_sec = kSendTimeoutS, .tv_usec = 0};
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &send_timeout, sizeof send_timeout);
  const int on = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on);  // an event is sent as it happens
}

}  // namespace

bool is_loopback_address(std::string_view address) { return address.rfind("127.", 0) == 0 || address == "::1" || address == "localhost"; }

// ---- Response

Response::Response(int fd, bool head_only, bool client_keep_alive) : fd_(fd), head_only_(head_only), keep_alive_(client_keep_alive) {}

std::string Response::head_of(int http_status, std::string_view content_type, const HeaderList &headers) const {
  char line[96];
  std::snprintf(line, sizeof line, "HTTP/1.1 %d %s\r\n", http_status, reason_of(http_status));
  std::string head = line;
  if (!content_type.empty()) head += "Content-Type: " + std::string(content_type) + "\r\n";
  head += keep_alive_ ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
  head += "X-Content-Type-Options: nosniff\r\n";
  for (const auto &[name, value] : headers) head += name + ": " + value + "\r\n";
  return head;
}

bool Response::write_all(std::string_view bytes) {
  while (!bytes.empty() && !failed_) {
    const ssize_t n = ::send(fd_, bytes.data(), bytes.size(), MSG_NOSIGNAL);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) {
      failed_ = true;
      break;
    }
    bytes.remove_prefix(static_cast<size_t>(n));
  }
  return !failed_;
}

bool Response::send(int http_status, std::string_view content_type, std::string_view body, const HeaderList &headers) {
  if (started_) return false;
  started_ = true;
  std::string out = head_of(http_status, has_body(http_status) ? content_type : std::string_view(), headers);
  if (http_status != 204) out += "Content-Length: " + std::to_string(has_body(http_status) ? body.size() : 0) + "\r\n";
  out += "\r\n";
  if (!head_only_ && has_body(http_status)) out += body;
  return write_all(out);
}

bool Response::begin_stream(int http_status, std::string_view content_type, const HeaderList &headers) {
  if (started_) return false;
  started_ = true;
  streaming_ = true;
  if (head_only_) {  // the head of what a GET would stream, and nothing after it
    ended_ = true;
    keep_alive_ = false;
    return write_all(head_of(http_status, content_type, headers) + "\r\n");
  }
  return write_all(head_of(http_status, content_type, headers) + "Transfer-Encoding: chunked\r\n\r\n");
}

bool Response::write(std::string_view bytes) {
  if (!streaming_ || ended_) return !failed_;
  if (bytes.empty()) return !failed_;  // a zero-size chunk would end the body
  char size[24];
  std::snprintf(size, sizeof size, "%zx\r\n", bytes.size());
  std::string out = size;
  out += bytes;
  out += "\r\n";
  return write_all(out);
}

bool Response::end() {
  if (!streaming_ || ended_) return !failed_;
  ended_ = true;
  return write_all("0\r\n\r\n");
}

bool Response::peer_closed() const {
  if (failed_) return true;
  pollfd p{.fd = fd_, .events = POLLIN | POLLRDHUP, .revents = 0};
  if (::poll(&p, 1, 0) <= 0) return false;
  if (p.revents & (POLLRDHUP | POLLHUP | POLLERR | POLLNVAL)) return true;
  char byte;
  return ::recv(fd_, &byte, 1, MSG_PEEK | MSG_DONTWAIT) == 0;  // readable with nothing to read: the peer's FIN
}

// ---- HttpServer

HttpServer::HttpServer(Handler handler) : handler_(std::move(handler)) {}

HttpServer::~HttpServer() { stop(); }

void HttpServer::start(const std::string &host, int port) {
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
  addrinfo *found = nullptr;
  const std::string where = host + ":" + std::to_string(port);
  if (const int rc = getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &found); rc != 0)
    throw std::runtime_error("cannot listen on " + where + ": " + gai_strerror(rc) + "; give an address such as 127.0.0.1:8800");
  std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> guard(found, &freeaddrinfo);
  listen_fd_ = ::socket(found->ai_family, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (listen_fd_ < 0) throw std::runtime_error("cannot listen on " + where + ": " + std::strerror(errno));
  const int on = 1;
  setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
  if (::bind(listen_fd_, found->ai_addr, found->ai_addrlen) != 0 || ::listen(listen_fd_, kListenBacklog) != 0) {
    const std::string why = std::strerror(errno);
    ::close(listen_fd_);
    listen_fd_ = -1;
    throw std::runtime_error("cannot listen on " + where + ": " + why + (why.find("in use") != std::string::npos ? " (another program holds the port: pick another with --web ADDR:PORT)" : ""));
  }
  sockaddr_storage bound{};
  socklen_t len = sizeof bound;
  getsockname(listen_fd_, reinterpret_cast<sockaddr *>(&bound), &len);
  port_ = ntohs(bound.ss_family == AF_INET6 ? reinterpret_cast<sockaddr_in6 *>(&bound)->sin6_port : reinterpret_cast<sockaddr_in *>(&bound)->sin_port);
  if (pipe2(wake_pipe_, O_CLOEXEC) != 0) throw std::runtime_error(std::string("cannot create the stop pipe: ") + std::strerror(errno));
  stopping_ = false;
  acceptor_ = std::thread([this] { accept_loop(); });
}

void HttpServer::stop() {
  if (stopping_.exchange(true)) return;
  if (wake_pipe_[1] >= 0) {
    const char byte = 1;
    [[maybe_unused]] const ssize_t n = ::write(wake_pipe_[1], &byte, 1);
  }
  if (acceptor_.joinable()) acceptor_.join();
  {
    std::lock_guard<std::mutex> g(mu_);
    for (auto &c : connections_) ::shutdown(c->fd, SHUT_RDWR);  // blocked reads and writes return at once
  }
  for (auto &c : connections_)
    if (c->thread.joinable()) c->thread.join();
  connections_.clear();
  for (int *fd : {&listen_fd_, &wake_pipe_[0], &wake_pipe_[1]})
    if (*fd >= 0) ::close(*fd), *fd = -1;
}

void HttpServer::reap_finished() {
  std::lock_guard<std::mutex> g(mu_);
  for (auto it = connections_.begin(); it != connections_.end();) {
    if ((*it)->done) {
      if ((*it)->thread.joinable()) (*it)->thread.join();
      it = connections_.erase(it);
    } else {
      ++it;
    }
  }
}

void HttpServer::accept_loop() {
  while (!stopping_) {
    pollfd fds[2] = {{.fd = listen_fd_, .events = POLLIN, .revents = 0}, {.fd = wake_pipe_[0], .events = POLLIN, .revents = 0}};
    if (::poll(fds, 2, kPollStepMs) < 0 && errno != EINTR) break;
    reap_finished();
    if (stopping_ || !(fds[0].revents & POLLIN)) continue;
    sockaddr_storage sa{};
    socklen_t len = sizeof sa;
    const int fd = ::accept4(listen_fd_, reinterpret_cast<sockaddr *>(&sa), &len, SOCK_CLOEXEC);
    if (fd < 0) continue;
    tune_connection(fd);
    std::lock_guard<std::mutex> g(mu_);
    if (connections_.size() >= kMaxConnections) {
      Response busy(fd, false, false);
      busy.send(503, "text/plain; charset=utf-8", "Too many connections to the console. Close a tab and try again.\n", {{"Retry-After", "5"}});
      ::close(fd);
      continue;
    }
    auto c = std::make_unique<Connection>();
    c->fd = fd;
    Connection &ref = *c;
    const Peer peer = peer_of(sa);
    c->thread = std::thread([this, &ref, peer] {
      serve(ref, peer);
      ::close(ref.fd);
      ref.done = true;
    });
    connections_.push_back(std::move(c));
  }
}

void HttpServer::serve(Connection &c, const Peer &peer) {
  std::string in;
  http::RequestParser parser;
  bool continue_sent = false;
  int idle_ms = 0;
  while (!stopping_) {
    const http::RequestParser::Status st = in.empty() ? http::RequestParser::Status::need_more : parser.feed(in);
    if (st == http::RequestParser::Status::error) {
      Response bad(c.fd, false, false);
      bad.send(parser.error_status(), "text/plain; charset=utf-8", parser.error_message() + "\n");
      return;
    }
    if (st == http::RequestParser::Status::need_more) {
      if (parser.wants_continue() && !continue_sent) {
        continue_sent = true;
        const std::string_view cont = "HTTP/1.1 100 Continue\r\n\r\n";
        ::send(c.fd, cont.data(), cont.size(), MSG_NOSIGNAL);
      }
      pollfd p{.fd = c.fd, .events = POLLIN, .revents = 0};
      const int ready = ::poll(&p, 1, kPollStepMs);
      if (ready < 0 && errno != EINTR) return;
      if (ready <= 0) {
        idle_ms += kPollStepMs;
        if (idle_ms >= kIdleTimeoutS * 1000) return;
        continue;
      }
      char buf[kReadChunkBytes];
      const ssize_t n = ::recv(c.fd, buf, sizeof buf, 0);
      if (n <= 0) return;
      in.append(buf, static_cast<size_t>(n));
      idle_ms = 0;
      continue;
    }
    const http::Request req = std::move(parser.request());
    in.erase(0, parser.consumed());
    parser.reset();
    continue_sent = false;
    Response res(c.fd, req.method == "HEAD", req.keep_alive);
    handler_(req, peer, res);
    if (!res.started()) res.send(500, "text/plain; charset=utf-8", "The console wrote no answer.\n");
    if (res.streaming()) res.end();
    if (!res.reusable()) return;
  }
}

}  // namespace xenithium::launch::web
