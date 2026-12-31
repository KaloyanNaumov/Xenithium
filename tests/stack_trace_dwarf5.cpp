// Xenithium · a translation unit of gate stack-trace written with DWARF 5 line tables (tests/CMakeLists.txt), so the
// reader is checked on both line table versions the engine's compiler writes (DWARF 4 by default).
#include "xenithium/util/stack_trace.hpp"

namespace stack_probe {

// The frames seen from a call in this unit; `call_line` = that call's line.
[[gnu::noinline]] xenithium::util::StackFrames frames_from_dwarf5_unit(int &call_line) {
  call_line = __LINE__ + 1;
  xenithium::util::StackFrames frames = xenithium::util::capture_stack();
  asm volatile("" ::: "memory");  // keeps the call from becoming a tail call
  return frames;
}

}  // namespace stack_probe
