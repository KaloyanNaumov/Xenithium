// Xenithium · gate stack-trace: the stack traces of the fatal-error reports (util/elf_file.hpp, util/dwarf_lines.hpp,
// util/stack_trace.hpp, util/crash_report.hpp). Written for this engine. Host only.
//   - this program's own frames name their functions and the file and line of each call, from a DWARF 4 unit (this
//     file) and a DWARF 5 one (stack_trace_dwarf5.cpp), and print as the launcher and the console expect;
//   - line tables cut short or with bytes flipped, and an ELF file cut short or flipped, never crash the readers; a cut
//     table still gives each address the line the whole table gives it, or none;
//   - the crash and uncaught-exception reports end to end in child processes: the cause line, the frame of the code
//     that faulted, threw or aborted with its line, and the exit status.
#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/util/crash_report.hpp"
#include "xenithium/util/dwarf_lines.hpp"
#include "xenithium/util/elf_file.hpp"
#include "xenithium/util/stack_trace.hpp"

namespace util = xenithium::util;

namespace stack_probe {

xenithium::util::StackFrames frames_from_dwarf5_unit(int &call_line);  // stack_trace_dwarf5.cpp

[[gnu::noinline]] util::StackFrames inner_frames(int &call_line) {
  call_line = __LINE__ + 1;
  util::StackFrames frames = util::capture_stack();
  asm volatile("" ::: "memory");  // keeps each call from becoming a tail call
  return frames;
}

[[gnu::noinline]] util::StackFrames outer_frames(int &inner_line, int &call_line) {
  call_line = __LINE__ + 1;
  util::StackFrames frames = inner_frames(inner_line);
  asm volatile("" ::: "memory");
  return frames;
}

// The ends of the child processes. Each sets `line` to the line of the statement that ends the process, and runs it
// only when `run` is set: the parent calls it without, to learn the line the child's report must name.
volatile int *volatile g_null = nullptr;  // read at run time: the compiler cannot see that the store below hits 0

[[gnu::noinline]] void throw_uncaught(bool run, int &line) {
  line = __LINE__ + 1;
  if (run) throw std::runtime_error("checkpoint: tensor model.layers.3.mlp.down_proj.qweight is missing");
}

[[gnu::noinline]] void fault_on_null(bool run, int &line) {
  line = __LINE__ + 1;
  if (run) *g_null = 1;
}

[[gnu::noinline]] void abort_directly(bool run, int &line) {
  line = __LINE__ + 1;
  if (run) std::abort();
}

[[gnu::noinline]] void terminate_directly(bool run, int &line) {
  line = __LINE__ + 1;
  if (run) std::terminate();
}

}  // namespace stack_probe

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

constexpr std::string_view kThisFile = "tests/test_stack_trace.cpp";
constexpr std::string_view kDwarf5File = "tests/stack_trace_dwarf5.cpp";
constexpr const char *kSelfExe = "/proc/self/exe";

const util::FrameInfo *frame_of(const std::vector<util::FrameInfo> &frames, std::string_view function) {
  const auto it = std::ranges::find(frames, function, &util::FrameInfo::function);
  return it == frames.end() ? nullptr : &*it;
}

// The frame sits at `line` of a file whose path ends in `file` (relative to the source root in a Release build, absolute
// in a Debug one).
bool at_line(const util::FrameInfo *f, std::string_view file, int line) {
  return f && f->source && f->source->file.ends_with(file) && f->source->line == static_cast<uint32_t>(line);
}

std::string where(const util::FrameInfo *f) {
  if (!f) return "no such frame";
  if (!f->source) return f->function + " without a source line";
  return f->function + " at " + f->source->file + ":" + std::to_string(f->source->line);
}

// The DWARF versions of the line table units in a .debug_line section (a header walk of its own, apart from the reader).
std::set<unsigned> line_table_versions(std::span<const std::byte> line) {
  std::set<unsigned> versions;
  size_t at = 0;
  while (line.size() - at >= 6) {
    uint32_t length32 = 0;
    std::memcpy(&length32, line.data() + at, 4);
    size_t header = 4;
    uint64_t length = length32;
    if (length32 == 0xffffffffu) {
      if (line.size() - at < 14) break;
      std::memcpy(&length, line.data() + at + 4, 8);
      header = 12;
    }
    uint16_t version = 0;
    std::memcpy(&version, line.data() + at + header, 2);
    versions.insert(version);
    if (length > line.size() - at - header) break;
    at += header + static_cast<size_t>(length);
  }
  return versions;
}

util::LineTableSections line_tables_of(const util::ElfFile &f) {
  return {.line = f.section(".debug_line"), .line_str = f.section(".debug_line_str"), .str = f.section(".debug_str")};
}

// This program's own frames: names, lines, module and the report line's form. Returns the file addresses of the frames
// in this program (for the damaged-table checks).
std::vector<uint64_t> check_own_frames() {
  int inner_line = 0, outer_line = 0;
  const util::StackFrames frames = stack_probe::outer_frames(inner_line, outer_line);
  const std::vector<util::FrameInfo> info = util::describe_frames(frames.view());
  const util::FrameInfo *inner = frame_of(info, "stack_probe::inner_frames(int&)");
  const util::FrameInfo *outer = frame_of(info, "stack_probe::outer_frames(int&, int&)");
  CHECK(at_line(inner, kThisFile, inner_line), "own frames: inner_frames at line %d: %s", inner_line, where(inner).c_str());
  CHECK(at_line(outer, kThisFile, outer_line), "own frames: outer_frames at line %d: %s", outer_line, where(outer).c_str());
  CHECK(frame_of(info, "main") != nullptr, "own frames: main named (%zu frames)", info.size());
  CHECK(outer && outer->module == "xenithium-test-stack-trace", "own frames: the module is the program's file: %s", outer ? outer->module.c_str() : "-");
  // from the source root whether the compiler had the path absolute (prefix-mapped) or relative (ccache); a Debug build
  // keeps it absolute
  CHECK(outer && outer->source && (outer->source->file == kThisFile || outer->source->file.starts_with('/')),
        "own frames: the file named from the source root: %s", where(outer).c_str());
  if (outer && outer->source) {
    const std::string want = "  #2 stack_probe::outer_frames(int&, int&) at " + outer->source->file + ":" + std::to_string(outer_line);
    CHECK(util::frame_line(2, *outer) == want, "frame line: %s", util::frame_line(2, *outer).c_str());
  }
  std::vector<uint64_t> offsets;
  for (const util::FrameInfo &f : info)
    if (outer && f.module == outer->module) offsets.push_back(f.offset);
  return offsets;
}

// The report line's other forms: a frame without a source line, one without a symbol, one without a module.
void check_frame_line_forms() {
  util::FrameInfo no_line{.pc = nullptr, .module = "libc.so.6", .offset = 0x11a3b2, .function = "epoll_wait", .source = std::nullopt};
  CHECK(util::frame_line(4, no_line) == "  #4 epoll_wait in libc.so.6", "no line: %s", util::frame_line(4, no_line).c_str());
  util::FrameInfo no_symbol{.pc = nullptr, .module = "libsycl.so.8", .offset = 0x2a601, .function = "", .source = std::nullopt};
  CHECK(util::frame_line(5, no_symbol) == "  #5 libsycl.so.8+0x2a601", "no symbol: %s", util::frame_line(5, no_symbol).c_str());
  util::FrameInfo nothing{.pc = reinterpret_cast<const void *>(uintptr_t{0x7f00dead0000}), .module = "", .offset = 0, .function = "", .source = std::nullopt};
  CHECK(util::frame_line(0, nothing) == "  #0 0x7f00dead0000", "no module: %s", util::frame_line(0, nothing).c_str());
}

// A frame in the DWARF 5 unit, and both versions present in this program's line tables.
void check_dwarf5_unit() {
  int line = 0;
  const util::StackFrames frames = stack_probe::frames_from_dwarf5_unit(line);
  const std::vector<util::FrameInfo> info = util::describe_frames(frames.view());
  const util::FrameInfo *f = frame_of(info, "stack_probe::frames_from_dwarf5_unit(int&)");
  CHECK(at_line(f, kDwarf5File, line), "DWARF 5 unit: frame at line %d: %s", line, where(f).c_str());
  CHECK(f && f->source && (f->source->file == kDwarf5File || f->source->file.starts_with('/')), "DWARF 5 unit: the file named from the source root: %s",
        where(f).c_str());
  const std::optional<util::ElfFile> self = util::ElfFile::open(kSelfExe);
  const std::set<unsigned> versions = self ? line_table_versions(self->section(".debug_line")) : std::set<unsigned>{};
  CHECK(versions.contains(4) && versions.contains(5), "line tables of both DWARF 4 and DWARF 5 in this program (%zu versions)", versions.size());
}

// Line tables cut short and with bytes flipped: every read returns; a cut table gives each address the line the whole
// table gives it, or none (a unit the cut runs through is left out whole).
void check_damaged_line_tables(const std::vector<uint64_t> &addresses) {
  const std::optional<util::ElfFile> self = util::ElfFile::open(kSelfExe);
  CHECK(self.has_value(), "the program's own file opens");
  if (!self) return;
  const util::LineTableSections whole = line_tables_of(*self);
  CHECK(!whole.line.empty() && !addresses.empty(), "line tables and addresses to read (%zu bytes, %zu addresses)", whole.line.size(), addresses.size());
  const std::vector<std::optional<util::SourceLine>> truth = util::source_lines(whole, addresses);
  constexpr size_t kCuts = 97;
  size_t wrong = 0, found = 0;
  for (size_t k = 0; k <= kCuts; ++k) {
    util::LineTableSections cut = whole;
    cut.line = whole.line.first(whole.line.size() * k / kCuts);
    const std::vector<std::optional<util::SourceLine>> got = util::source_lines(cut, addresses);
    for (size_t i = 0; i < got.size(); ++i) {
      if (!got[i]) continue;
      ++found;
      wrong += !truth[i] || got[i]->file != truth[i]->file || got[i]->line != truth[i]->line;
    }
  }
  CHECK(wrong == 0 && found > 0, "cut tables: %zu lines found, %zu differ from the whole table's", found, wrong);
  std::vector<std::byte> copy(whole.line.begin(), whole.line.end());
  constexpr size_t kFlips = 257;
  for (size_t k = 0; k < kFlips; ++k) {
    const size_t at = (copy.size() - 1) * k / (kFlips - 1);
    copy[at] ^= std::byte{0xff};
    util::LineTableSections flipped = whole;
    flipped.line = copy;
    (void)util::source_lines(flipped, addresses);
    copy[at] ^= std::byte{0xff};
  }
  CHECK(true, "flipped tables: every read returned");
}

// An ELF file cut short or with bytes flipped (in its header and its section table) opens or not, but never crashes.
void check_damaged_elf(const std::vector<uint64_t> &addresses) {
  constexpr size_t kElfHeaderBytes = 64;         // Elf64_Ehdr
  constexpr size_t kSectionShoffAt = 0x28;       // Elf64_Ehdr::e_shoff, the section table's file offset
  constexpr size_t kSectionHeaderBytes = 64;     // Elf64_Shdr
  constexpr size_t kSectionHeadersFlipped = 40;  // the first headers of the table: every section the readers use
  constexpr size_t kPageBytes = 4096;
  std::ifstream in(kSelfExe, std::ios::binary);
  const std::vector<char> image{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  CHECK(image.size() > kPageBytes, "the program's own file read (%zu bytes)", image.size());
  if (image.size() <= kPageBytes) return;
  const std::filesystem::path scratch = std::filesystem::temp_directory_path() / ("xenithium-test-stack-trace-" + std::to_string(getpid()));
  const auto try_open = [&](const std::vector<char> &bytes) {
    std::ofstream(scratch, std::ios::binary | std::ios::trunc).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (const std::optional<util::ElfFile> f = util::ElfFile::open(scratch.string())) {
      for (uint64_t a : addresses) (void)f->function_at(a);
      (void)util::source_lines(line_tables_of(*f), addresses);
    }
  };
  for (size_t size : {size_t{0}, size_t{3}, kElfHeaderBytes - 1, kElfHeaderBytes, kPageBytes, image.size() / 2, image.size() - 1})
    try_open(std::vector<char>(image.begin(), image.begin() + static_cast<std::ptrdiff_t>(size)));
  uint64_t section_table = 0;
  std::memcpy(&section_table, image.data() + kSectionShoffAt, sizeof section_table);
  std::vector<char> flipped = image;
  for (size_t at = 0; at < kElfHeaderBytes; at += 3) {
    flipped[at] = static_cast<char>(~flipped[at]);
    try_open(flipped);
    flipped[at] = image[at];
  }
  const uint64_t flipped_end = section_table + kSectionHeaderBytes * kSectionHeadersFlipped;
  for (uint64_t at = section_table; at < flipped_end && at < image.size(); at += 37) {  // 37: a stride prime to the header size
    flipped[at] = static_cast<char>(~flipped[at]);
    try_open(flipped);
    flipped[at] = image[at];
  }
  std::filesystem::remove(scratch);
  CHECK(true, "damaged ELF files: every open returned");
}

// A child process's stderr and how it ended.
struct ChildEnd {
  std::vector<std::string> lines;
  int status = 0;  // as waitpid gives it
};

// Runs `act` in a child that has installed the reports and collects what the child leaves. The child is not dumpable:
// its crash writes no core file and wakes no crash collector (a core size limit of 0 still calls a piped collector).
template <class Act>
ChildEnd run_child(Act act) {
  int fds[2];
  if (pipe(fds) != 0) return {};
  const pid_t pid = fork();
  if (pid == 0) {
    dup2(fds[1], STDERR_FILENO);
    close(fds[0]);
    close(fds[1]);
    prctl(PR_SET_DUMPABLE, 0);
    util::install_crash_report("probe-child");
    act();
    _exit(0);
  }
  close(fds[1]);
  std::string output;
  char buffer[4096];
  for (ssize_t n; (n = read(fds[0], buffer, sizeof buffer)) > 0;) output.append(buffer, static_cast<size_t>(n));
  close(fds[0]);
  ChildEnd end;
  waitpid(pid, &end.status, 0);
  for (size_t at = 0; at < output.size();) {
    const size_t nl = output.find('\n', at);
    const size_t stop = nl == std::string::npos ? output.size() : nl;
    end.lines.push_back(output.substr(at, stop - at));
    at = stop + 1;
  }
  return end;
}

// The line after `header` in a child's output ("" when there is none).
std::string line_after(const ChildEnd &end, std::string_view header) {
  const auto it = std::ranges::find(end.lines, header);
  return it == end.lines.end() || std::next(it) == end.lines.end() ? std::string() : *std::next(it);
}

// The report's frame line `#0` names `function` at `line` of this file.
bool names_frame(const std::string &frame, std::string_view function, int line) {
  return frame.starts_with("  #0 " + std::string(function) + " at ") && frame.ends_with(std::string(kThisFile) + ":" + std::to_string(line));
}

void check_uncaught_exception_report() {
  int line = 0;
  stack_probe::throw_uncaught(false, line);
  const ChildEnd end = run_child([] {
    int unused = 0;
    stack_probe::throw_uncaught(true, unused);
  });
  CHECK(WIFEXITED(end.status) && WEXITSTATUS(end.status) == 1, "uncaught exception: exit status 1 (wait status %d)", end.status);
  const std::string cause = "probe-child: checkpoint: tensor model.layers.3.mlp.down_proj.qweight is missing";
  const std::string frame = line_after(end, cause);
  CHECK(names_frame(frame, "stack_probe::throw_uncaught(bool, int&)", line), "uncaught exception: the cause, then the throw at line %d: '%s'", line,
        frame.c_str());
}

void check_terminate_report() {
  int line = 0;
  stack_probe::terminate_directly(false, line);
  const ChildEnd end = run_child([] {
    int unused = 0;
    stack_probe::terminate_directly(true, unused);
  });
  CHECK(WIFEXITED(end.status) && WEXITSTATUS(end.status) == 1, "std::terminate: exit status 1 (wait status %d)", end.status);
  const std::string frame = line_after(end, "probe-child: terminate called without an active exception");
  CHECK(names_frame(frame, "stack_probe::terminate_directly(bool, int&)", line), "std::terminate: the caller at line %d: '%s'", line, frame.c_str());
}

void check_crash_report() {
  int line = 0;
  stack_probe::fault_on_null(false, line);
  const ChildEnd end = run_child([] {
    int unused = 0;
    stack_probe::fault_on_null(true, unused);
  });
  CHECK(WIFSIGNALED(end.status) && WTERMSIG(end.status) == SIGSEGV, "crash: the child dies of SIGSEGV (wait status %d)", end.status);
  const std::string frame = line_after(end, "probe-child: crashed on SIGSEGV (segmentation fault) (signal 11, exit status 139); backtrace:");
  CHECK(names_frame(frame, "stack_probe::fault_on_null(bool, int&)", line), "crash: the header, then the faulting store at line %d: '%s'", line,
        frame.c_str());
}

void check_abort_report() {
  int line = 0;
  stack_probe::abort_directly(false, line);
  const ChildEnd end = run_child([] {
    int unused = 0;
    stack_probe::abort_directly(true, unused);
  });
  CHECK(WIFSIGNALED(end.status) && WTERMSIG(end.status) == SIGABRT, "abort: the child dies of SIGABRT (wait status %d)", end.status);
  const auto header = std::ranges::find(end.lines, "probe-child: crashed on SIGABRT (abort) (signal 6, exit status 134); backtrace:");
  const std::string tail = std::string(kThisFile) + ":" + std::to_string(line);
  const bool named = header != end.lines.end() && std::any_of(header, end.lines.end(), [&](const std::string &l) {
                       return l.starts_with("  #") && l.find(" stack_probe::abort_directly(bool, int&) at ") != std::string::npos && l.ends_with(tail);
                     });
  CHECK(named, "abort: the header, then a frame of the caller of abort at line %d (%zu lines)", line, end.lines.size());
}

}  // namespace

int main() {
  const std::vector<uint64_t> own = check_own_frames();
  check_frame_line_forms();
  check_dwarf5_unit();
  check_damaged_line_tables(own);
  check_damaged_elf(own);
  check_uncaught_exception_report();
  check_terminate_report();
  check_crash_report();
  check_abort_report();
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
