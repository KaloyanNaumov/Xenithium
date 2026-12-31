// Xenithium · the source line of code addresses from a module's DWARF line tables (.debug_line, DWARF versions 2 to 5):
// what the stack traces of the fatal-error reports print after a function's name. Written from the DWARF 5 standard,
// section 6.2 "Line Number Information". A unit this reader cannot follow (an unknown version, form or layout, a
// truncated program) is left out whole: a damaged table gives no line rather than a wrong one, and no read leaves a
// section.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace xenithium::util {

// The sections of one module the line tables are read from (an empty span: the module has none).
struct LineTableSections {
  std::span<const std::byte> line;      // .debug_line: the line number programs
  std::span<const std::byte> line_str;  // .debug_line_str: file and directory names of DWARF 5 tables
  std::span<const std::byte> str;       // .debug_str: names a DWARF 5 table may point into instead
};

struct SourceLine {
  std::string file;   // as the compiler recorded it, behind its directory when the table names one (never the
                      // compilation's folder: a name relative to it stays as recorded)
  uint32_t line = 0;  // 0 = code the compiler gave no line
};

// The source line of every address (file addresses: run-time minus the module's load bias), in the order given; nullopt
// for an address no table covers. One pass over all the tables serves every address.
[[nodiscard]] std::vector<std::optional<SourceLine>> source_lines(const LineTableSections &sections, std::span<const uint64_t> addresses);

}  // namespace xenithium::util
