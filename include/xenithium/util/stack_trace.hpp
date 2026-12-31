// Xenithium · stack traces for the fatal-error reports: the calling thread's return addresses, and for each one the
// function, its source file and line (a build with line tables, cmake/Xenithium.cmake) or else its module and offset.
// The names come from the running program's and its libraries' files on disk (util/elf_file.hpp,
// util/dwarf_lines.hpp): no library, nothing past C++20.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "xenithium/util/dwarf_lines.hpp"

namespace xenithium::util {

// The calling thread's return addresses, innermost first; frames past kMax are cut.
struct StackFrames {
  static constexpr size_t kMax = 64;
  std::array<void *, kMax> pc{};
  size_t count = 0;
  [[nodiscard]] std::span<void *const> view() const { return {pc.data(), count}; }
};

// Allocates nothing once prime_stack_capture() has run (glibc's unwinder loads libgcc_s at its first use), so a signal
// handler may call it.
[[nodiscard]] StackFrames capture_stack() noexcept;
void prime_stack_capture() noexcept;

// What one address of a trace is.
struct FrameInfo {
  const void *pc = nullptr;
  std::string module;                // the file it lies in, by name ("libc.so.6", "xenithium-server"); empty = unknown
  uint64_t offset = 0;               // the address looked up, in that file (run-time address minus the load bias)
  std::string function;              // demangled; empty when no symbol covers the address
  std::optional<SourceLine> source;  // innermost (for a call inlined into `function`, the inlined code's line); the
                                     // engine's own files named from the source root (src/...)
};

// How a trace's first address was taken: a return address (the instruction after a call: looked up one byte back, so
// the line is the call's) or the address a fault stopped at (looked up as it is).
enum class FirstFrame { return_address, fault };

// Every frame described; reads each module's file once. Allocates: not for a signal handler's first steps.
[[nodiscard]] std::vector<FrameInfo> describe_frames(std::span<void *const> pcs, FirstFrame first = FirstFrame::return_address);

// The report line of a frame: "  #3 xenithium::core::BatchEngine::loop() at src/core/batch_engine.cpp:812", "  #4 epoll_wait
// in libc.so.6" without a line, "  #5 libsycl.so.8+0x2a601" without a symbol. The launcher and the console know a frame
// line by its "  #N " start (tools/launch/log_tail.hpp).
[[nodiscard]] std::string frame_line(size_t index, const FrameInfo &frame);

}  // namespace xenithium::util
