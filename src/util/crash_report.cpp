// Xenithium · the crash and uncaught-exception reports: the fatal-signal handler (async-signal-safe until the frames are
// captured and the cause written, then a watched attempt at describing the frames) and the terminate handler.
#include "xenithium/util/crash_report.hpp"

#include <signal.h>
#include <sys/uio.h>
#include <ucontext.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/util/stack_trace.hpp"

namespace xenithium::util {
namespace {

// The program name every report line starts with, copied at install: the signal path reads it without allocating.
constexpr size_t kProgramNameMax = 64;
std::array<char, kProgramNameMax> g_program{};
size_t g_program_size = 0;

std::string_view program_name() { return {g_program.data(), g_program_size}; }

// How long the signal handler may spend describing the frames, in seconds. Describing allocates: a crash inside malloc
// that holds its lock (heap corruption) would hang the dying process for good.
constexpr unsigned kDescribeLimitS = 10;

struct FatalSignal {
  int number = 0;
  std::string_view name;  // as the report's first line has always named it (the console looks for "server: crashed")
};
constexpr std::array kFatalSignals{
    FatalSignal{.number = SIGSEGV, .name = "SIGSEGV (segmentation fault)"}, FatalSignal{.number = SIGABRT, .name = "SIGABRT (abort)"},
    FatalSignal{.number = SIGBUS, .name = "SIGBUS (bus error)"},           FatalSignal{.number = SIGILL, .name = "SIGILL (illegal instruction)"},
    FatalSignal{.number = SIGFPE, .name = "SIGFPE (arithmetic trap)"}};

// The crash being reported. The first thread to take a fatal signal writes the report; another one waits for it to end
// the process, and the reporter faulting again (inside the description) falls back to the raw addresses.
std::atomic<pid_t> g_reporter{0};
volatile sig_atomic_t g_signal = 0;
StackFrames g_frames;  // captured by the reporter before anything else reads them

// write(2) until all of it is out (async-signal-safe).
void write_text(std::string_view text) {
  while (!text.empty()) {
    const ssize_t n = ::write(STDERR_FILENO, text.data(), text.size());
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return;
    text.remove_prefix(static_cast<size_t>(n));
  }
}

// A line from parts with one writev(2) (async-signal-safe), so other threads' output does not split it; a short
// write's rest follows part by part.
void write_line(std::initializer_list<std::string_view> parts) {
  constexpr size_t kMaxParts = 12;
  std::array<iovec, kMaxParts> iov{};
  size_t count = 0;
  for (std::string_view p : parts)
    if (count < iov.size()) iov[count++] = {.iov_base = const_cast<char *>(p.data()), .iov_len = p.size()};
  const ssize_t written = writev(STDERR_FILENO, iov.data(), static_cast<int>(count));
  size_t done = written > 0 ? static_cast<size_t>(written) : 0;
  for (size_t i = 0; i < count; ++i) {
    const size_t length = iov[i].iov_len;
    if (done >= length) {
      done -= length;
      continue;
    }
    write_text({static_cast<const char *>(iov[i].iov_base) + done, length - done});
    done = 0;
  }
}

// A number's text in the caller's buffer (no allocation: the signal path uses it).
std::string_view number_text(uint64_t value, int base, std::span<char> buffer) {
  const std::to_chars_result r = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value, base);
  return {buffer.data(), static_cast<size_t>(r.ptr - buffer.data())};
}

// The raw frames, a line each ("  #3 0x7f3a1c2b4d10"): the report when describing them failed. An address of the
// program itself (not position-independent) is also its file address: addr2line -f -i -C -e <binary> <address>.
void write_raw_frames(std::span<void *const> pcs) {
  for (size_t i = 0; i < pcs.size(); ++i) {
    std::array<char, 24> index{}, address{};
    write_line({"  #", number_text(i, 10, index), " 0x", number_text(reinterpret_cast<uintptr_t>(pcs[i]), 16, address), "\n"});
  }
}

// Ends the process by `sig` with its default action (core dump, exit status 128 + sig), as if no handler had run.
[[noreturn]] void die_of(int sig) {
  struct sigaction default_action {};
  default_action.sa_handler = SIG_DFL;
  sigemptyset(&default_action.sa_mask);
  sigaction(sig, &default_action, nullptr);
  sigset_t this_signal;
  sigemptyset(&this_signal);
  sigaddset(&this_signal, sig);
  pthread_sigmask(SIG_UNBLOCK, &this_signal, nullptr);
  raise(sig);
  _exit(128 + sig);  // only if the signal did not end the process after all
}

void write_crash_header(int sig) {
  const auto it = std::ranges::find(kFatalSignals, sig, &FatalSignal::number);
  const std::string_view name = it != kFatalSignals.end() ? it->name : "a fatal signal";
  std::array<char, 24> number{}, status{};
  write_line({"\n", program_name(), ": crashed on ", name, " (signal ", number_text(static_cast<uint64_t>(sig), 10, number), ", exit status ",
              number_text(static_cast<uint64_t>(128 + sig), 10, status), "); backtrace:\n"});
}

// Where the fault stopped: the interrupted instruction, from the signal's machine context (x86-64).
const void *fault_address(const void *context) {
  if (!context) return nullptr;
  return reinterpret_cast<const void *>(static_cast<const ucontext_t *>(context)->uc_mcontext.gregs[REG_RIP]);
}

// The frames a crash report describes and how its first one was taken: from the frame where the fault stopped outwards
// (the handler's own frames and the kernel's signal trampoline before it dropped). When the unwinder did not get past
// the trampoline, the fault address alone; without a fault address, every frame captured.
struct CrashTrace {
  std::array<void *, StackFrames::kMax> pc{};
  size_t count = 0;
  FirstFrame first = FirstFrame::return_address;
  [[nodiscard]] std::span<void *const> view() const { return {pc.data(), count}; }
};

CrashTrace crash_trace(const StackFrames &captured, const void *fault) {
  CrashTrace trace;
  std::span<void *const> frames = captured.view();
  if (fault) {
    trace.first = FirstFrame::fault;
    const auto at = std::ranges::find(frames, fault);
    if (at == frames.end()) {
      trace.pc[0] = const_cast<void *>(fault);
      trace.count = 1;
      return trace;
    }
    frames = frames.subspan(static_cast<size_t>(at - frames.begin()));
  }
  std::ranges::copy(frames, trace.pc.begin());
  trace.count = frames.size();
  return trace;
}

// Frame lines from `first` on, numbered from 0, written with one write (allocates).
void write_frames(std::span<const FrameInfo> frames, size_t first = 0) {
  std::string text;
  for (size_t i = first; i < frames.size(); ++i) text += frame_line(i - first, frames[i]) + "\n";
  write_text(text);
}

// The deadline on describing a crash's frames: the raw addresses, then the death the first signal would have given.
void on_describe_deadline(int) {
  std::array<char, 24> seconds{};
  write_line({program_name(), ": describing the frames took over ", number_text(kDescribeLimitS, 10, seconds), " s; the raw addresses:\n"});
  write_raw_frames(g_frames.view());
  die_of(g_signal);
}

void arm_describe_deadline() {
  struct sigaction on_alarm {};
  on_alarm.sa_handler = on_describe_deadline;
  sigemptyset(&on_alarm.sa_mask);
  sigaction(SIGALRM, &on_alarm, nullptr);
  alarm(kDescribeLimitS);
}

void on_fatal_signal(int sig, siginfo_t *, void *context) {
  const pid_t self = gettid();
  pid_t reporter = 0;
  if (!g_reporter.compare_exchange_strong(reporter, self)) {
    if (reporter != self)
      for (;;) pause();  // another thread is writing the report; it ends the process
    write_line({program_name(), ": describing the frames faulted; the raw addresses:\n"});
    write_raw_frames(g_frames.view());
    die_of(g_signal);
  }
  g_signal = sig;
  write_crash_header(sig);
  g_frames = capture_stack();
  const CrashTrace trace = crash_trace(g_frames, fault_address(context));
  arm_describe_deadline();
  try {
    write_frames(describe_frames(trace.view(), trace.first));
  } catch (...) {  // out of memory while describing them; nothing may unwind past the handler into the faulted code
    write_raw_frames(trace.view());
  }
  alarm(0);
  die_of(sig);
}

// The runtime's own frames at the top of an uncaught exception's stack, between this handler and the code that threw:
// the terminate machinery, the throw, and the terminate call a noexcept function makes.
constexpr std::array<std::string_view, 7> kRuntimeFrames{"std::terminate()", "__cxxabiv1::__terminate(", "__cxa_throw", "__cxa_rethrow",
                                                         "std::rethrow_exception(",  "__clang_call_terminate",   "__cxa_call_terminate"};

bool is_runtime_frame(const FrameInfo &frame) {
  return std::ranges::any_of(kRuntimeFrames, [&frame](std::string_view name) { return frame.function.starts_with(name); });
}

// The first frame of the code that threw (or called std::terminate): the one after the run of runtime frames that
// follows this handler's own. 0 when there is no such run (the whole stack is reported).
size_t first_thrower_frame(std::span<const FrameInfo> frames) {
  size_t first = 0;
  bool in_runtime = false;
  for (size_t i = 0; i < frames.size(); ++i) {
    if (is_runtime_frame(frames[i])) {
      first = i + 1;
      in_runtime = true;
    } else if (in_runtime) {
      break;
    }
  }
  return first;
}

// The message of the exception being handled. Its text lives in the exception object, which `current` keeps alive.
const char *message_of(const std::exception_ptr &current) {
  if (!current) return "terminate called without an active exception";
  try {
    std::rethrow_exception(current);
  } catch (const std::exception &e) {
    return e.what();
  } catch (...) {
    return "unknown exception";
  }
}

// An exception nobody caught: no handler was found, so nothing has unwound and the stack still holds the throw.
[[noreturn]] void on_terminate() {
  const StackFrames captured = capture_stack();
  const std::exception_ptr current = std::current_exception();
  write_line({program_name(), ": ", message_of(current), "\n"});
  try {
    const std::vector<FrameInfo> frames = describe_frames(captured.view());
    write_frames(frames, first_thrower_frame(frames));
  } catch (...) {  // out of memory while describing them (the uncaught exception may be std::bad_alloc)
    write_raw_frames(captured.view());
  }
  std::_Exit(1);
}

}  // namespace

void install_crash_report(std::string_view program) {
  const std::string_view name = program.substr(0, g_program.size());
  std::ranges::copy(name, g_program.begin());
  g_program_size = name.size();
  prime_stack_capture();
  for (const FatalSignal &s : kFatalSignals) {
    struct sigaction on_signal {};
    on_signal.sa_sigaction = on_fatal_signal;
    on_signal.sa_flags = SA_SIGINFO | SA_NODEFER;  // NODEFER: a fault inside the description comes back to the handler
    sigemptyset(&on_signal.sa_mask);
    sigaction(s.number, &on_signal, nullptr);
  }
  std::set_terminate(on_terminate);
}

}  // namespace xenithium::util
