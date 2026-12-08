// Xenithium · the web console's HTTP/1.1 server: one thread per connection (a console has a few browsers, each with at
// most six connections), keep-alive, and responses either whole (Content-Length) or streamed (chunked: server-sent
// events and the engine proxy). Requests are read with the server's incremental parser (xenithium/server/http.hpp).
#pragma once

#include <atomic>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "xenithium/server/http.hpp"

namespace xenithium::launch::web {

using HeaderList = std::vector<std::pair<std::string, std::string>>;

// The other end of a connection, from the socket (never from a header).
struct Peer {
  std::string address{};  // "127.0.0.1", "192.168.1.20", "::1"
  bool loopback = false;
};

[[nodiscard]] bool is_loopback_address(std::string_view address);

// The answer to one request on one connection: send() once, or begin_stream(), write() pieces and end(). A HEAD request
// gets the head only. False from any call = the connection is gone (the peer closed it, or the write timed out).
class Response {
 public:
  Response(int fd, bool head_only, bool client_keep_alive);
  Response(const Response &) = delete;
  Response &operator=(const Response &) = delete;

  bool send(int http_status, std::string_view content_type, std::string_view body, const HeaderList &headers = {});
  bool begin_stream(int http_status, std::string_view content_type, const HeaderList &headers = {});
  bool write(std::string_view bytes);
  bool end();

  [[nodiscard]] bool started() const { return started_; }
  [[nodiscard]] bool streaming() const { return streaming_ && !ended_; }
  // The peer closed its side (checked without blocking): a stream stops writing.
  [[nodiscard]] bool peer_closed() const;
  // The connection may carry the next request: the answer is complete, nothing failed, and keep-alive holds.
  [[nodiscard]] bool reusable() const { return keep_alive_ && !failed_ && (!streaming_ || ended_); }
  void close_after() { keep_alive_ = false; }

 private:
  std::string head_of(int http_status, std::string_view content_type, const HeaderList &headers) const;
  bool write_all(std::string_view bytes);

  int fd_;
  bool head_only_;
  bool keep_alive_;
  bool started_ = false;
  bool streaming_ = false;
  bool ended_ = false;
  bool failed_ = false;
};

using Handler = std::function<void(const http::Request &, const Peer &, Response &)>;

class HttpServer {
 public:
  explicit HttpServer(Handler handler);
  ~HttpServer();
  HttpServer(const HttpServer &) = delete;
  HttpServer &operator=(const HttpServer &) = delete;

  // Binds host:port (port 0 = a free one) and starts accepting. Throws std::runtime_error naming the address and why.
  void start(const std::string &host, int port);
  [[nodiscard]] int port() const { return port_; }
  // Closes the listening socket and every connection (a stream's writes then fail), and joins their threads.
  void stop();

 private:
  struct Connection {
    int fd = -1;
    std::thread thread{};
    std::atomic<bool> done{false};
  };
  void accept_loop();
  void serve(Connection &c, const Peer &peer);
  void reap_finished();

  Handler handler_;
  int listen_fd_ = -1;
  int wake_pipe_[2] = {-1, -1};  // stop() writes a byte: the accept loop's poll returns
  int port_ = 0;
  std::atomic<bool> stopping_{false};
  std::thread acceptor_{};
  std::mutex mu_;
  std::list<std::unique_ptr<Connection>> connections_;
};

}  // namespace xenithium::launch::web
