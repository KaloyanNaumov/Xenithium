// Host gate of POST /v1/audio/speech (server/speech.hpp): the server over a scripted speech engine and a fake speech
// hook. The engine answers a prompt with one event per frame after a first frameless event (Event::frame, as the
// batch engine does), each frame's codes a function of the prompt and the step; the hook's "decode" turns a frame
// into four samples that are a function of its codes, on its own thread, a run per frame. So the audio a client gets
// is a known function of its input, and any frame lost, repeated or given to the wrong utterance changes it.
// Checks: the WAV's header and samples; pcm == the WAV's data bytes, streamed in chunks; utterances at once each get
// their own audio; two requests on one keep-alive connection answered in order; the request's sampling and token
// budget reach the engine; every refusal (400 / 404 / 405) names its field; the text routes refuse on a speech model
// and the route is 404 on a text one; an engine error and a decode error answer 500; a client that leaves cancels
// its engine request and drops its decoder.
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "socket_probe.hpp"
#include "xenithium/core/engine.hpp"
#include "xenithium/server/server.hpp"
#include "xenithium/server/speech.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/http.hpp"
#include "xenithium/util/json.hpp"
#include "xenithium/util/wav.hpp"

namespace core = xenithium::core;
namespace server = xenithium::server;
namespace json = xenithium::json;

namespace {

int g_pass = 0, g_fail = 0;

void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}

constexpr int kFrameWidth = 4;        // codes a frame
constexpr int kSamplesPerFrame = 4;   // the fake decode's samples a frame
constexpr int kSampleRate = 24000;
constexpr int kMaxFrames = 50;        // the hook's limit
constexpr int32_t kContext = 4096;    // the engine's max_model_len
constexpr int kStepMs = 2;            // the engine's pace
constexpr int kSlowStepMs = 200;      // ... for an input starting "slow": a client can leave mid-utterance
constexpr int32_t kCodecEos = 99;     // the token a finished utterance ends on

// ---- the scripted engine ----------------------------------------------------------------------------------------
// Prompt [frames, flags, text bytes...]: `frames` events with a frame after a first one without; flag 1 = the engine
// fails the request after its first frame, flag 2 = slow steps.
class ScriptedEngine final : public core::Engine {
 public:
  ScriptedEngine() {
    info_.name = "fake-speech";
    info_.max_model_len = kContext;
    info_.default_sampling.temperature = 0.9f;
    info_.default_sampling.top_k = 50;
    info_.default_sampling.repetition_penalty = 1.05f;
  }
  ~ScriptedEngine() override { stop(); }

  void start(core::EventSink *sink) override {
    sink_ = sink;
    thread_ = std::thread([this] { loop(); });
  }
  void stop() override {
    {
      std::lock_guard lk(mu_);
      if (stopping_) return;
      stopping_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
  }
  void submit(uint64_t id, std::vector<int32_t> prompt, const core::SamplingParams &params) override {
    std::lock_guard lk(mu_);
    live_[id] = Live{.prompt = std::move(prompt)};
    params_[id] = params;
    cv_.notify_all();
  }
  void cancel(uint64_t id) override {
    std::lock_guard lk(mu_);
    cancelled_.insert(id);
    if (auto it = live_.find(id); it != live_.end()) it->second.cancel = true;
    cv_.notify_all();
  }
  core::Stats stats() const override { return {}; }
  const core::ModelInfo &model() const override { return info_; }

  [[nodiscard]] core::SamplingParams params_of(uint64_t id) {
    std::lock_guard lk(mu_);
    return params_.at(id);
  }
  [[nodiscard]] std::vector<uint64_t> submitted() {
    std::lock_guard lk(mu_);
    std::vector<uint64_t> ids;
    for (const auto &[id, p] : params_) ids.push_back(id);
    return ids;
  }
  [[nodiscard]] bool was_cancelled(uint64_t id) {
    std::lock_guard lk(mu_);
    return cancelled_.contains(id);
  }

  // A frame's codes: a function of the prompt and the frame's index.
  static std::vector<int32_t> frame_of(const std::vector<int32_t> &prompt, int frame) {
    uint32_t h = 2166136261u;
    for (int32_t t : prompt) h = (h ^ static_cast<uint32_t>(t)) * 16777619u;
    std::vector<int32_t> f(kFrameWidth);
    for (int k = 0; k < kFrameWidth; ++k) f[k] = static_cast<int32_t>(((h >> (k * 5)) + static_cast<uint32_t>(frame * 37 + k * 11)) % 2048);
    return f;
  }

 private:
  struct Live {
    std::vector<int32_t> prompt;
    int step = 0;
    bool cancel = false;
    std::chrono::steady_clock::time_point next{};
  };

  void loop() {
    std::unique_lock lk(mu_);
    while (!stopping_) {
      cv_.wait_for(lk, std::chrono::milliseconds(kStepMs));
      const auto now = std::chrono::steady_clock::now();
      std::vector<core::Event> out;
      for (auto it = live_.begin(); it != live_.end();) {
        Live &r = it->second;
        core::Event ev;
        ev.id = it->first;
        if (r.cancel) {
          ev.finish = core::Finish::cancelled;
          out.push_back(std::move(ev));
          it = live_.erase(it);
          continue;
        }
        if (now < r.next) {
          ++it;
          continue;
        }
        const int frames = r.prompt.at(0), flags = r.prompt.at(1);
        r.next = now + std::chrono::milliseconds(flags == 2 ? kSlowStepMs : kStepMs);
        ev.n = 1;
        ev.tokens[0] = r.step < frames ? 7 : kCodecEos;
        if (r.step > 0) ev.frame = frame_of(r.prompt, r.step - 1);  // the frame the fed token completed
        bool done = false;
        if (flags == 1 && r.step == 1) {
          ev.finish = core::Finish::error;
          ev.error = "the scripted engine fails this request";
          done = true;
        } else if (r.step == frames) {
          ev.finish = core::Finish::stop;
          ev.stop_token = true;
          done = true;
        }
        ++r.step;
        out.push_back(std::move(ev));
        it = done ? live_.erase(it) : std::next(it);
      }
      if (!out.empty()) {
        lk.unlock();
        sink_->on_events(out.data(), out.size());
        lk.lock();
      }
    }
  }

  core::ModelInfo info_;
  core::EventSink *sink_ = nullptr;
  std::thread thread_;
  std::mutex mu_;
  std::condition_variable cv_;
  bool stopping_ = false;
  std::map<uint64_t, Live> live_;
  std::map<uint64_t, core::SamplingParams> params_;
  std::set<uint64_t> cancelled_;
};

// ---- the fake speech hook ---------------------------------------------------------------------------------------
// prompt(): [frames = input bytes (at most kMaxFrames), flags, bytes]; "fail-engine" / "slow" / "fail-decode" set the
// modes; language "klingon" is refused. The decode runs on its own thread, a run per pushed frame.
class FakeHook final : public server::SpeechHook {
 public:
  FakeHook() : thread_([this] { loop(); }) {}
  ~FakeHook() override {
    {
      std::lock_guard lk(mu_);
      stopping_ = true;
    }
    cv_.notify_all();
    thread_.join();
  }

  std::variant<std::vector<int32_t>, server::SpeechRefusal> prompt(const server::SpeechRequest &r) const override {
    if (r.language == "klingon") return server::SpeechRefusal{"language 'klingon' is not one the model speaks", "language"};
    const int flags = r.input.starts_with("fail-engine") ? 1 : r.input.starts_with("slow") ? 2 : 0;
    std::vector<int32_t> p{std::min<int32_t>(static_cast<int32_t>(r.input.size()), kMaxFrames), flags};
    for (unsigned char ch : r.input) p.push_back(ch);
    for (unsigned char ch : r.instructions) p.push_back(1000 + ch);
    return p;
  }
  int sample_rate() const override { return kSampleRate; }
  int samples_per_frame() const override { return kSamplesPerFrame; }
  int max_frames() const override { return kMaxFrames; }
  void set_deliver(Deliver d) override {
    std::lock_guard lk(deliver_mu_);
    deliver_ = std::move(d);
  }
  void open(uint64_t id) override { post({.kind = Op::Kind::open, .id = id}); }
  void push(uint64_t id, std::span<const int32_t> frame) override {
    post({.kind = Op::Kind::push, .id = id, .frame = std::vector<int32_t>(frame.begin(), frame.end())});
  }
  void finish(uint64_t id) override { post({.kind = Op::Kind::finish, .id = id}); }
  void drop(uint64_t id) override {
    post({.kind = Op::Kind::drop, .id = id});
    std::lock_guard lk(mu_);
    dropped_.insert(id);
  }
  // Mark an utterance's decode to fail at its first frame.
  void fail_decode(uint64_t id) {
    std::lock_guard lk(mu_);
    fail_.insert(id);
  }
  [[nodiscard]] bool was_dropped(uint64_t id) {
    std::lock_guard lk(mu_);
    return dropped_.contains(id);
  }
  [[nodiscard]] size_t open_utterances() {
    std::lock_guard lk(mu_);
    return open_.size();
  }

  // The fake decode: four samples a frame, a function of its codes.
  static std::vector<float> decode(const std::vector<int32_t> &frame) {
    std::vector<float> s(kSamplesPerFrame);
    for (int i = 0; i < kSamplesPerFrame; ++i) s[i] = static_cast<float>(frame[i % kFrameWidth] - 1024) / 2048.f;
    return s;
  }

 private:
  struct Op {
    enum class Kind { open, push, finish, drop } kind = Kind::open;
    uint64_t id = 0;
    std::vector<int32_t> frame{};
  };
  void post(Op op) {
    std::lock_guard lk(mu_);
    ops_.push_back(std::move(op));
    cv_.notify_all();
  }
  void give(Audio a) {
    std::lock_guard lk(deliver_mu_);
    if (deliver_) deliver_(std::move(a));
  }
  void loop() {
    std::unique_lock lk(mu_);
    while (true) {
      cv_.wait(lk, [&] { return stopping_ || !ops_.empty(); });
      if (stopping_) return;
      Op op = std::move(ops_.front());
      ops_.pop_front();
      if (op.kind == Op::Kind::open) {
        open_.insert(op.id);
        continue;
      }
      if (op.kind == Op::Kind::drop) {
        open_.erase(op.id);
        continue;
      }
      if (!open_.contains(op.id)) continue;  // dropped: nothing more for it
      Audio a{.id = op.id};
      if (op.kind == Op::Kind::push && fail_.contains(op.id)) {
        a.error = "the fake decoder fails this utterance";
        open_.erase(op.id);
      } else if (op.kind == Op::Kind::push) {
        a.samples = decode(op.frame);
      } else {
        a.last = true;
        open_.erase(op.id);
      }
      lk.unlock();
      give(std::move(a));
      lk.lock();
    }
  }

  std::mutex mu_, deliver_mu_;
  std::condition_variable cv_;
  std::deque<Op> ops_;
  std::set<uint64_t> open_, dropped_, fail_;
  bool stopping_ = false;
  Deliver deliver_;
  std::thread thread_;
};

// ---- helpers ----------------------------------------------------------------------------------------------------

struct Running {
  std::unique_ptr<server::Server> srv;
  core::Engine *engine = nullptr;
  std::thread th;
  std::string base;
  int port = 0;
  // The engine stops before the server goes: its thread calls the server's sink.
  ~Running() {
    if (srv) srv->stop();
    if (th.joinable()) th.join();
    if (engine) engine->stop();
  }
};

void start(Running &r, core::Engine &e, const xenithium::text::Tokenizer &tok, server::SpeechHook *hook) {
  server::Config cfg;
  cfg.sse_keepalive_ms = 0;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.speech = hook;
  r.srv = std::make_unique<server::Server>(cfg, e, tok, nullptr);
  r.engine = &e;
  std::string err;
  if (!r.srv->listen(err)) {
    std::printf("listen: %s\n", err.c_str());
    std::exit(1);
  }
  e.start(r.srv->sink());
  r.port = r.srv->port();
  r.base = "http://127.0.0.1:" + std::to_string(r.port);
  r.th = std::thread([&r] { r.srv->run(); });
}

xenithium::http::Response post(const Running &r, const std::string &path, const std::string &body) {
  return xenithium::http::request("POST", r.base + path, body, 30);
}

// The 16-bit samples the server should send for an input: every frame the engine gives the prompt, decoded.
std::string expected_pcm(const FakeHook &hook, const std::string &input, const std::string &instructions = {}) {
  server::SpeechRequest req{.input = input, .instructions = instructions};
  const auto p = std::get<std::vector<int32_t>>(hook.prompt(req));
  std::vector<float> samples;
  for (int f = 0; f < p[0]; ++f)
    for (float x : FakeHook::decode(ScriptedEngine::frame_of(p, f))) samples.push_back(x);
  return xenithium::util::pcm16(samples);
}

uint32_t le32(const std::string &s, size_t at) {
  uint32_t v = 0;
  for (int i = 3; i >= 0; --i) v = (v << 8) | static_cast<unsigned char>(s[at + i]);
  return v;
}

std::string error_param(const std::string &body) {
  json::Value v;
  if (!json::parse(body, v)) return "<not json>";
  const json::Value *e = v.get_object("error");
  const std::string *p = e ? e->get_string("param") : nullptr;
  return p ? *p : "";
}

size_t count_of(const std::string &s, const std::string &what) {
  size_t n = 0;
  for (size_t at = s.find(what); at != std::string::npos; at = s.find(what, at + 1)) ++n;
  return n;
}

constexpr std::string_view kLastChunk = "\r\n0\r\n\r\n";  // a chunked body's end

// Bytes on a raw connection until `enough` says so, the other end closes, or the time is up.
template <class Enough>
std::string read_until(int fd, Enough enough, int ms) {
  std::string got;
  const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
  while (!enough(got) && std::chrono::steady_clock::now() < end) {
    const std::string part = xenithium::test::read_within(fd, 50);
    if (part == "closed") break;
    got += part;
  }
  return got;
}

// ---- the cases --------------------------------------------------------------------------------------------------

void test_audio(Running &r, FakeHook &hook) {
  const std::string input = "hello, speech";
  const std::string want = expected_pcm(hook, input, "a calm voice");
  const auto wav = post(r, "/v1/audio/speech", R"({"model":"fake-speech","input":"hello, speech","instructions":"a calm voice","voice":"alloy"})");
  expect(wav.status == 200 && wav.body.size() == 44 + want.size(), "wav: 200 and a 44-byte header + " + std::to_string(want.size()) + " bytes of samples (got " +
                                                                           std::to_string(wav.status) + ", " + std::to_string(wav.body.size()) + " bytes)");
  if (wav.body.size() >= 44) {
    const bool header = wav.body.compare(0, 4, "RIFF") == 0 && wav.body.compare(8, 4, "WAVE") == 0 && le32(wav.body, 24) == kSampleRate &&
                        le32(wav.body, 40) == want.size() && le32(wav.body, 4) == 36 + want.size();
    expect(header, "wav: RIFF / WAVE, the hook's sample rate, exact data and file sizes");
    expect(wav.body.substr(44) == want, "wav: the samples are every frame of the prompt, decoded in order");
  }
  const auto pcm = post(r, "/v1/audio/speech", R"({"input":"hello, speech","instructions":"a calm voice","response_format":"pcm"})");
  expect(pcm.status == 200 && pcm.body == want, "pcm: the WAV's data bytes, streamed (" + std::to_string(pcm.body.size()) + " bytes)");

  // Utterances at once: each gets its own audio.
  constexpr int kAtOnce = 4;
  std::vector<std::string> inputs, got(kAtOnce);
  for (int i = 0; i < kAtOnce; ++i) inputs.push_back("utterance number " + std::to_string(i) + std::string(static_cast<size_t>(i) * 3, 'x'));
  std::vector<std::thread> clients;
  for (int i = 0; i < kAtOnce; ++i)
    clients.emplace_back([&, i] { got[i] = post(r, "/v1/audio/speech", R"({"response_format":"pcm","input":")" + inputs[i] + "\"}").body; });
  for (auto &t : clients) t.join();
  int right = 0;
  for (int i = 0; i < kAtOnce; ++i) right += got[i] == expected_pcm(hook, inputs[i]);
  expect(right == kAtOnce, std::to_string(kAtOnce) + " utterances at once: each gets its own frames' audio (" + std::to_string(right) + " right)");

  // Two requests on one keep-alive connection: the second waits for the first's audio, then is answered.
  const int fd = xenithium::test::connect_ipv4(0x7f000001u, r.port);
  const std::string body = R"({"input":"one connection","response_format":"pcm"})";
  const std::string req = "POST /v1/audio/speech HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                          "\r\n\r\n" + body;
  const std::string two = req + req;
  [[maybe_unused]] const ssize_t sent = ::send(fd, two.data(), two.size(), 0);
  const std::string answer = read_until(fd, [](const std::string &s) { return count_of(s, std::string(kLastChunk)) >= 2; }, 5000);
  ::close(fd);
  expect(count_of(answer, "HTTP/1.1 200") == 2 && count_of(answer, std::string(kLastChunk)) == 2,
         "keep-alive: two pipelined requests get two whole chunked answers, in order");
}

void test_sampling(Running &r, ScriptedEngine &engine) {
  const auto before = engine.submitted();
  const auto res = post(r, "/v1/audio/speech", R"({"input":"sampled","temperature":0.3,"top_p":0.8,"top_k":20,"seed":7})");
  const auto after = engine.submitted();
  uint64_t id = 0;
  for (uint64_t a : after)
    if (std::find(before.begin(), before.end(), a) == before.end()) id = a;
  const core::SamplingParams sp = id ? engine.params_of(id) : core::SamplingParams{};
  expect(res.status == 200 && sp.temperature == 0.3f && sp.top_p == 0.8f && sp.top_k == 20 && sp.has_seed && sp.seed == 7,
         "sampling: the request's temperature, top_p, top_k and seed reach the engine");
  expect(sp.repetition_penalty == 1.05f, "sampling: the model's defaults stay for what the request does not set (repetition penalty)");
  expect(sp.max_tokens == kMaxFrames + 1,
         "sampling: the token budget is the hook's frames and the last token, which completes none (" + std::to_string(sp.max_tokens) + ")");
}

// max_duration: the frames that fill it (rounded up) become the engine request's budget (plus the token that completes
// no frame), under the hook's limit (the engine stops a request at its budget; the scripted one here does not model that).
void test_max_duration(Running &r, ScriptedEngine &engine) {
  constexpr double kFrameSeconds = static_cast<double>(kSamplesPerFrame) / kSampleRate;
  constexpr int kWantFrames = 7;
  const auto budget_of = [&](const std::string &body) {
    const auto before = engine.submitted();
    const auto res = post(r, "/v1/audio/speech", body);
    uint64_t id = 0;
    for (uint64_t a : engine.submitted())
      if (std::find(before.begin(), before.end(), a) == before.end()) id = a;
    return std::pair{res.status, id ? engine.params_of(id).max_tokens : -1};
  };
  char body[128];
  std::snprintf(body, sizeof body, R"({"input":"hi","max_duration":%.9f})", 6.5 * kFrameSeconds);  // 6.5 frames of audio
  const auto [status, tokens] = budget_of(body);
  expect(status == 200 && tokens == kWantFrames + 1,
         "max_duration: 6.5 frames' seconds give the engine a budget of 7 frames, 8 tokens (got " + std::to_string(tokens) + " tokens)");
  const auto [long_status, long_tokens] = budget_of(R"({"input":"hi","max_duration":3600})");
  expect(long_status == 200 && long_tokens == kMaxFrames + 1, "max_duration: an hour is taken, and the hook's own limit still applies (" +
                                                                  std::to_string(long_tokens) + " tokens)");
}

void test_refusals(Running &r) {
  struct Case {
    const char *body, *param;
    int status;
    const char *what;
  };
  const Case cases[] = {
      {R"({"input":""})", "input", 400, "an empty input"},
      {R"({"voice":"alloy"})", "input", 400, "no input"},
      {R"({"input":5})", "input", 400, "an input that is not a string"},
      {R"({"input":"hi","response_format":"mp3"})", "response_format", 400, "a format other than wav / pcm"},
      {R"({"input":"hi","speed":2})", "speed", 400, "a speed other than 1"},
      {R"({"input":"hi","stream_format":"sse"})", "stream_format", 400, "stream_format sse"},
      {R"({"input":"hi","temperature":3})", "temperature", 400, "a temperature past 2"},
      {R"({"input":"hi","top_k":1.5})", "top_k", 400, "a top_k that is not an integer"},
      {R"({"input":"hi","max_duration":0})", "max_duration", 400, "a max_duration of 0"},
      {R"({"input":"hi","max_duration":3601})", "max_duration", 400, "a max_duration past an hour"},
      {R"({"input":"hi","max_duration":"5"})", "max_duration", 400, "a max_duration that is not a number"},
      {R"({"input":"hi","language":"klingon"})", "language", 400, "a language the hook refuses (its own message)"},
      {R"({"input":"hi","model":"other"})", "model", 404, "another model"},
      {R"([1,2])", "", 400, "a body that is not an object"},
  };
  int right = 0;
  for (const Case &k : cases) {
    const auto res = post(r, "/v1/audio/speech", k.body);
    const bool ok = res.status == k.status && error_param(res.body) == k.param;
    if (!ok) std::printf("       %s: %d %s\n", k.what, res.status, res.body.c_str());
    right += ok;
  }
  expect(right == static_cast<int>(std::size(cases)), "refusals: " + std::to_string(right) + " of " + std::to_string(std::size(cases)) +
                                                           " answer their status and name their field");
  const std::string long_input(server::kMaxSpeechInputChars + 1, 'a');
  expect(post(r, "/v1/audio/speech", R"({"input":")" + long_input + "\"}").status == 400, "refusals: an input past the API's limit");
  expect(xenithium::http::request("GET", r.base + "/v1/audio/speech", "", 10).status == 405, "refusals: GET is 405");
  for (const char *route : {"/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"}) {
    const auto res = post(r, route, R"({"messages":[{"role":"user","content":"hi"}],"prompt":"hi","input":"hi"})");
    expect(res.status == 400 && res.body.find("/v1/audio/speech") != std::string::npos,
           std::string("a speech model's ") + route + " is 400 and points at /v1/audio/speech");
  }
}

void test_failures(Running &r, ScriptedEngine &engine, FakeHook &hook) {
  const auto engine_fail = post(r, "/v1/audio/speech", R"({"input":"fail-engine please"})");
  expect(engine_fail.status == 500 && engine_fail.body.find("scripted engine fails") != std::string::npos,
         "an engine error before any audio is a 500 naming it");
  // A decode error: the hook is told which utterance fails once its id is known (the next one the engine sees).
  std::atomic<bool> done{false};
  xenithium::http::Response decode_fail;
  const auto before = engine.submitted();
  std::thread client([&] {
    decode_fail = post(r, "/v1/audio/speech", R"({"input":"slow decode please"})");
    done = true;
  });
  uint64_t id = 0;
  for (int i = 0; i < 200 && !id; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    for (uint64_t a : engine.submitted())
      if (std::find(before.begin(), before.end(), a) == before.end()) id = a;
  }
  if (id) hook.fail_decode(id);
  client.join();
  expect(id && decode_fail.status == 500 && decode_fail.body.find("fake decoder fails") != std::string::npos,
         "a decode error before any audio is a 500 naming it");
  expect(id && engine.was_cancelled(id), "a decode error cancels the utterance's engine request");

  // A client that leaves mid-utterance: its engine request is cancelled and its decoder dropped.
  const auto before_leave = engine.submitted();
  const int fd = xenithium::test::connect_ipv4(0x7f000001u, r.port);
  const std::string body = R"({"input":"slow and long","response_format":"pcm"})";
  const std::string req = "POST /v1/audio/speech HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                          "\r\n\r\n" + body;
  [[maybe_unused]] const ssize_t sent = ::send(fd, req.data(), req.size(), 0);
  const std::string first = read_until(fd, [](const std::string &s) { return !s.empty(); }, 3000);  // the chunked head and a first run
  ::close(fd);
  uint64_t left = 0;
  for (uint64_t a : engine.submitted())
    if (std::find(before_leave.begin(), before_leave.end(), a) == before_leave.end()) left = a;
  bool cancelled = false;
  for (int i = 0; i < 200 && !cancelled; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    cancelled = left && engine.was_cancelled(left) && hook.was_dropped(left);
  }
  expect(first.find("HTTP/1.1 200") != std::string::npos && cancelled,
         "a client that leaves mid-utterance: its engine request cancelled, its decoder dropped");
  for (int i = 0; i < 200 && (r.srv->live_generations() || hook.open_utterances()); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  expect(r.srv->live_generations() == 0 && hook.open_utterances() == 0, "afterwards no utterance is left in the server or the hook");
}

void test_text_model() {
  ScriptedEngine engine;
  xenithium::text::Tokenizer tok;
  Running r;
  start(r, engine, tok, nullptr);
  const auto res = post(r, "/v1/audio/speech", R"({"input":"hi"})");
  expect(res.status == 404 && res.body.find("does not speak") != std::string::npos, "a text model's /v1/audio/speech is 404");
}

}  // namespace

int main() {
  {
    ScriptedEngine engine;
    FakeHook hook;
    xenithium::text::Tokenizer tok;
    Running r;
    start(r, engine, tok, &hook);
    test_audio(r, hook);
    test_sampling(r, engine);
    test_max_duration(r, engine);
    test_refusals(r);
    test_failures(r, engine, hook);
  }
  test_text_model();
  std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
