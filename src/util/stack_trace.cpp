// Xenithium · stack capture (glibc backtrace) and description: the loaded module holding each address
// (dl_iterate_phdr), its function (ElfFile) and source line (source_lines), names demangled.
#include "xenithium/util/stack_trace.hpp"

#include <cxxabi.h>
#include <execinfo.h>
#include <link.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string_view>

#include "xenithium/util/elf_file.hpp"

namespace xenithium::util {
namespace {

// The running program's own file: dl_iterate_phdr names it with an empty string.
constexpr const char *kSelfExe = "/proc/self/exe";

// A loaded module holding an address: its file and its load bias (file address = run-time address - bias).
struct Module {
  std::string path;
  uintptr_t bias = 0;
};

struct ModuleSearch {
  uintptr_t address = 0;
  std::optional<Module> found;
};

int find_module(dl_phdr_info *info, size_t, void *data) {
  auto *search = static_cast<ModuleSearch *>(data);
  for (size_t i = 0; i < info->dlpi_phnum; ++i) {
    const Elf64_Phdr &segment = info->dlpi_phdr[i];
    if (segment.p_type != PT_LOAD) continue;
    const uintptr_t begin = info->dlpi_addr + segment.p_vaddr;
    if (search->address - begin < segment.p_memsz) {  // unsigned: an address below the segment wraps past its size
      search->found = Module{.path = info->dlpi_name && info->dlpi_name[0] ? info->dlpi_name : kSelfExe, .bias = info->dlpi_addr};
      return 1;  // stops the walk
    }
  }
  return 0;
}

std::optional<Module> module_of(uintptr_t address) {
  ModuleSearch search{.address = address, .found = std::nullopt};
  dl_iterate_phdr(find_module, &search);
  return search.found;
}

// Whether the file at `path` is the one the process mapped: a library rebuilt while the program runs is a new file
// (a new inode) whose names would describe other code. The program itself is read through /proc/self/exe, which is
// always the mapped file.
bool is_mapped_file(const std::string &path) {
  if (path == kSelfExe) return true;
  struct stat st {};
  if (stat(path.c_str(), &st) != 0) return false;
  std::ifstream maps("/proc/self/maps");
  for (std::string line; std::getline(maps, line);) {
    unsigned dev_major = 0, dev_minor = 0;
    unsigned long long inode = 0;
    // start-end perms offset major:minor inode path
    if (std::sscanf(line.c_str(), "%*s %*s %*s %x:%x %llu", &dev_major, &dev_minor, &inode) == 3 && inode == st.st_ino &&
        dev_major == major(st.st_dev) && dev_minor == minor(st.st_dev))
      return true;
  }
  return false;
}

// A module's name in a report line: its file's name (the program's own read through /proc/self/exe).
std::string display_name(const std::string &path) {
  std::string real = path;
  if (path == kSelfExe) {
    std::array<char, 4096> target{};
    const ssize_t n = readlink(kSelfExe, target.data(), target.size());
    if (n > 0) real.assign(target.data(), static_cast<size_t>(n));
  }
  const size_t slash = real.rfind('/');
  return slash == std::string::npos ? real : real.substr(slash + 1);
}

struct FreeDeleter {
  void operator()(char *p) const noexcept { std::free(p); }
};

std::string demangle(std::string_view mangled) {
  const std::string name(mangled);  // NUL-terminated for the ABI call
  int status = 0;
  const std::unique_ptr<char, FreeDeleter> plain(abi::__cxa_demangle(name.c_str(), nullptr, nullptr, &status));
  return status == 0 && plain ? std::string(plain.get()) : name;
}

std::string hex(uint64_t value) {
  std::array<char, 16> digits{};
  const char *end = std::to_chars(digits.data(), digits.data() + digits.size(), value, 16).ptr;
  return "0x" + std::string(digits.data(), static_cast<size_t>(end - digits.data()));
}

// The frames that lie in one module (indices into the trace).
struct ModuleFrames {
  std::string path;
  std::vector<size_t> frames;
};

// A source path as a report shows it. A path the compiler was given relative to the object's build folder (ccache
// rewrites absolute paths so under its base_dir) climbs to a folder above the sources first: shown from below the
// climb, it names the file from the source root (src/..., tools/...), like a path the prefix map shortened.
std::string shown_path(std::string_view path) {
  while (path.starts_with("./") || path.starts_with("../")) path.remove_prefix(path.starts_with("./") ? 2 : 3);
  return std::string(path);
}

// Names and source lines for one module's frames, from its file.
void describe_module(const ModuleFrames &m, std::vector<FrameInfo> &frames) {
  const std::string name = display_name(m.path);
  for (size_t i : m.frames) frames[i].module = name;
  if (!is_mapped_file(m.path)) return;
  const std::optional<ElfFile> file = ElfFile::open(m.path);
  if (!file) return;
  std::vector<uint64_t> offsets;
  for (size_t i : m.frames) {
    offsets.push_back(frames[i].offset);
    if (const std::optional<ElfFile::Function> f = file->function_at(frames[i].offset)) frames[i].function = demangle(f->name);
  }
  const LineTableSections lines{.line = file->section(".debug_line"), .line_str = file->section(".debug_line_str"), .str = file->section(".debug_str")};
  if (lines.line.empty()) return;
  std::vector<std::optional<SourceLine>> sources = source_lines(lines, offsets);
  for (size_t k = 0; k < m.frames.size(); ++k) {
    if (sources[k]) sources[k]->file = shown_path(sources[k]->file);
    frames[m.frames[k]].source = std::move(sources[k]);
  }
}

}  // namespace

StackFrames capture_stack() noexcept {
  StackFrames frames;
  const int n = backtrace(frames.pc.data(), static_cast<int>(frames.pc.size()));
  frames.count = n > 0 ? static_cast<size_t>(n) : 0;
  return frames;
}

void prime_stack_capture() noexcept { (void)capture_stack(); }

std::vector<FrameInfo> describe_frames(std::span<void *const> pcs, FirstFrame first) {
  std::vector<FrameInfo> frames(pcs.size());
  std::vector<ModuleFrames> modules;  // in the order the trace meets them
  for (size_t i = 0; i < pcs.size(); ++i) {
    frames[i].pc = pcs[i];
    const uintptr_t pc = reinterpret_cast<uintptr_t>(pcs[i]);
    const bool exact = (i == 0 && first == FirstFrame::fault) || pc == 0;
    const uintptr_t address = exact ? pc : pc - 1;
    const std::optional<Module> m = module_of(address);
    if (!m) continue;
    frames[i].offset = address - m->bias;
    auto it = std::ranges::find(modules, m->path, &ModuleFrames::path);
    if (it == modules.end()) it = modules.insert(modules.end(), ModuleFrames{.path = m->path, .frames = {}});
    it->frames.push_back(i);
  }
  for (const ModuleFrames &m : modules) describe_module(m, frames);
  return frames;
}

std::string frame_line(size_t index, const FrameInfo &frame) {
  std::string line = "  #" + std::to_string(index) + " ";
  if (!frame.function.empty()) line += frame.function;
  else if (!frame.module.empty()) line += frame.module + "+" + hex(frame.offset);
  else line += hex(reinterpret_cast<uintptr_t>(frame.pc));
  if (frame.source && !frame.source->file.empty()) {
    line += " at " + frame.source->file;
    if (frame.source->line != 0) line += ":" + std::to_string(frame.source->line);
  } else if (!frame.function.empty() && !frame.module.empty()) {
    line += " in " + frame.module;
  }
  return line;
}

}  // namespace xenithium::util
