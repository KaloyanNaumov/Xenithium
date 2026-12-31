// Xenithium · what a fatal error leaves in the log: a crash signal (SIGSEGV, SIGABRT, SIGBUS, SIGILL, SIGFPE) or an
// exception nobody catches (one that escapes the engine's step loop or the load: request errors are values, exceptions
// are the fatal path). Each report names the cause on a `<program>: ` line, then the stack a line per frame
// (util/stack_trace.hpp): from where the fault stopped, or from where the exception was thrown.
#pragma once

#include <string_view>

namespace xenithium::util {

// Installs both reports for this process; `program` starts their lines ("server" -> "server: crashed on SIGSEGV ...").
// Call it first thing in main: it copies the name and loads what the signal path needs while that is still safe.
//   - A crash: "<program>: crashed on SIGSEGV (segmentation fault) (signal 11, exit status 139); backtrace:" and the
//     frames, then the process dies of the signal as it would have (core dump, exit status 128 + N). Describing the
//     frames allocates: if that stalls (a crash inside malloc holding its lock) or faults, the raw addresses are written
//     instead and the process dies of the first signal all the same.
//   - An uncaught exception: "<program>: <what()>" and the frames from the code that threw, then exit status 1 without
//     unwinding (destructors of half-built devices and threads hung when main caught it).
void install_crash_report(std::string_view program);

}  // namespace xenithium::util
