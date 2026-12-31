// Xenithium · DWARF line tables: unit headers (versions 2 to 5) and the line number program's state machine (DWARF 5,
// section 6.2.5), matched against the addresses asked for in one pass over all units.
#include "xenithium/util/dwarf_lines.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <string_view>

namespace xenithium::util {
namespace {

// The DWARF constants this reader uses (DWARF 5 standard, tables 7.6, 7.25, 7.26 and 7.27; section 7.4 for lengths).
namespace dw {
// standard opcodes with an effect on the row (the others only have operands to step over)
constexpr uint8_t kCopy = 0x01, kAdvancePc = 0x02, kAdvanceLine = 0x03, kSetFile = 0x04, kConstAddPc = 0x08, kFixedAdvancePc = 0x09;
// extended opcodes
constexpr uint8_t kEndSequence = 0x01, kSetAddress = 0x02, kDefineFile = 0x03;
// what a field of a DWARF 5 directory or file entry holds
constexpr uint64_t kContentPath = 0x1, kContentDirectoryIndex = 0x2;
// the forms those fields come in
constexpr uint64_t kFormData2 = 0x05, kFormData4 = 0x06, kFormData8 = 0x07, kFormString = 0x08, kFormBlock = 0x09, kFormData1 = 0x0b,
                   kFormStrp = 0x0e, kFormUdata = 0x0f, kFormStrx = 0x1a, kFormData16 = 0x1e, kFormLineStrp = 0x1f, kFormStrx1 = 0x25,
                   kFormStrx2 = 0x26, kFormStrx3 = 0x27, kFormStrx4 = 0x28;
// a 32-bit unit length at or above kLengthReserved is no length: kLength64 announces a 64-bit one (64-bit DWARF)
constexpr uint64_t kLengthReserved = 0xfffffff0, kLength64 = 0xffffffff;
}  // namespace dw

constexpr uint16_t kMinVersion = 2, kMaxVersion = 5;

// A sequence starting at 0 or in the top half of the address space is code the linker dropped: it leaves the line rows
// of a discarded function (a duplicate inline or template copy) at 0, or at a tombstone value near 2^64.
constexpr uint64_t kDroppedCodeFrom = uint64_t{1} << 63;

// Little-endian reads over a section (or one unit of it) with the bounds checked: a read past the end marks the cursor
// failed for good and yields 0 or an empty string, so a parse checks failed() once per step, not before every read.
class Cursor {
 public:
  Cursor(std::span<const std::byte> bytes, size_t offset) : bytes_(bytes), pos_(offset), failed_(offset > bytes.size()) {}

  [[nodiscard]] bool failed() const { return failed_; }
  [[nodiscard]] size_t offset() const { return pos_; }
  [[nodiscard]] size_t remaining() const { return failed_ ? 0 : bytes_.size() - pos_; }
  [[nodiscard]] bool at_end() const { return remaining() == 0; }

  // An unsigned integer of `width` bytes, 1 to 8.
  uint64_t fixed(size_t width) {
    if (width > sizeof(uint64_t) || remaining() < width) return fail();
    uint64_t value = 0;
    for (size_t i = 0; i < width; ++i) value |= static_cast<uint64_t>(bytes_[pos_ + i]) << (8 * i);
    pos_ += width;
    return value;
  }
  uint8_t u8() { return static_cast<uint8_t>(fixed(1)); }
  uint16_t u16() { return static_cast<uint16_t>(fixed(2)); }

  uint64_t uleb() {
    uint64_t value = 0;
    for (unsigned shift = 0; shift < kLebMaxBits; shift += kLebGroupBits) {
      const uint8_t b = u8();
      if (shift < 64) value |= static_cast<uint64_t>(b & kLebValueBits) << shift;
      if ((b & kLebMore) == 0) return failed_ ? 0 : value;
    }
    return fail();
  }

  int64_t sleb() {
    uint64_t value = 0;
    for (unsigned shift = 0; shift < kLebMaxBits; shift += kLebGroupBits) {
      const uint8_t b = u8();
      if (shift < 64) value |= static_cast<uint64_t>(b & kLebValueBits) << shift;
      if ((b & kLebMore) == 0) {
        const unsigned width = shift + kLebGroupBits;
        if (width < 64 && (b & kLebSign) != 0) value |= ~uint64_t{0} << width;
        return failed_ ? 0 : static_cast<int64_t>(value);
      }
    }
    return static_cast<int64_t>(fail());
  }

  // The NUL-terminated string here (the NUL consumed).
  std::string_view cstr() {
    if (failed_) return {};
    const char *s = reinterpret_cast<const char *>(bytes_.data() + pos_);
    const void *nul = std::memchr(s, '\0', bytes_.size() - pos_);
    if (!nul) {
      fail();
      return {};
    }
    const size_t length = static_cast<size_t>(static_cast<const char *>(nul) - s);
    pos_ += length + 1;
    return {s, length};
  }

  void skip(uint64_t bytes) {
    if (bytes > remaining()) fail();
    else pos_ += static_cast<size_t>(bytes);
  }

  bool seek(size_t offset) {
    if (failed_ || offset > bytes_.size()) {
      fail();
      return false;
    }
    pos_ = offset;
    return true;
  }

 private:
  // LEB128: 7 value bits per byte, the top bit says another byte follows; 10 bytes hold any 64-bit value
  static constexpr unsigned kLebGroupBits = 7, kLebMaxBits = 70;
  static constexpr uint8_t kLebValueBits = 0x7f, kLebMore = 0x80, kLebSign = 0x40;

  uint64_t fail() {
    failed_ = true;
    return 0;
  }

  std::span<const std::byte> bytes_;
  size_t pos_ = 0;
  bool failed_ = false;
};

struct FileEntry {
  std::string_view name;
  uint64_t directory = 0;  // its index in the unit's directories
};

// One unit's header, as far as its program needs it.
struct LineProgram {
  uint16_t version = 0;
  uint8_t min_instruction_length = 1;
  int8_t line_base = 0;
  uint8_t line_range = 1;
  uint8_t opcode_base = 1;
  std::array<uint8_t, 256> operand_counts{};  // the LEB128 operands of each standard opcode, by opcode
  std::vector<std::string_view> directories;  // by the index a file names
  std::vector<FileEntry> files;               // by the index the program's file register holds
};

// The state machine's registers this reader follows (DWARF's initial values).
struct Row {
  uint64_t address = 0;
  uint64_t file = 1;
  int64_t line = 1;
};

// The rows of the sequence being run: the last one covers [last.address, the next row's address).
struct Sequence {
  std::optional<Row> last;
  uint64_t start = 0;  // the first row's address
};

// The addresses asked for, sorted, with their places in the caller's order.
struct Wanted {
  uint64_t address = 0;
  size_t index = 0;
};

// A wanted address a row covers.
struct Hit {
  size_t index = 0;
  uint64_t file = 0;
  uint32_t line = 0;
};

// DWARF 2-4 file entry after its name: directory index, modification time, length (the last two unused).
FileEntry file_entry_v2(Cursor &cur, std::string_view name) {
  const uint64_t directory = cur.uleb();
  cur.uleb();
  cur.uleb();
  return {.name = name, .directory = directory};
}

// DWARF 2-4: the include directories, then the files, each list ended by an empty string. Neither lists entry 0
// (directory 0 is the compilation's, named only in .debug_info; files count from 1), so both get an empty one in front.
bool read_tables_v2(Cursor &cur, LineProgram &p) {
  p.directories.emplace_back();
  for (std::string_view d = cur.cstr(); !cur.failed() && !d.empty(); d = cur.cstr()) p.directories.push_back(d);
  p.files.emplace_back();
  for (std::string_view name = cur.cstr(); !cur.failed() && !name.empty(); name = cur.cstr()) p.files.push_back(file_entry_v2(cur, name));
  return !cur.failed();
}

struct EntryField {
  uint64_t content = 0;  // dw::kContent*
  uint64_t form = 0;     // dw::kForm*
};

struct FieldValue {
  std::string_view text;
  uint64_t number = 0;
};

// One field of a DWARF 5 directory or file entry: the text of the string forms, the number of the constant ones; other
// forms are stepped over. False for a form a line table header has no business with (the unit is left out).
bool read_field(Cursor &cur, uint64_t form, const LineTableSections &s, size_t offset_size, FieldValue &value) {
  switch (form) {
    case dw::kFormString: value.text = cur.cstr(); break;
    case dw::kFormLineStrp: value.text = Cursor(s.line_str, cur.fixed(offset_size)).cstr(); break;
    case dw::kFormStrp: value.text = Cursor(s.str, cur.fixed(offset_size)).cstr(); break;
    // an index into .debug_str_offsets, whose base only the unit's .debug_info entry gives: the name stays unknown
    case dw::kFormStrx: cur.uleb(); break;
    case dw::kFormStrx1: cur.skip(1); break;
    case dw::kFormStrx2: cur.skip(2); break;
    case dw::kFormStrx3: cur.skip(3); break;
    case dw::kFormStrx4: cur.skip(4); break;
    case dw::kFormUdata: value.number = cur.uleb(); break;
    case dw::kFormData1: value.number = cur.fixed(1); break;
    case dw::kFormData2: value.number = cur.fixed(2); break;
    case dw::kFormData4: value.number = cur.fixed(4); break;
    case dw::kFormData8: value.number = cur.fixed(8); break;
    case dw::kFormData16: cur.skip(16); break;  // an MD5 checksum
    case dw::kFormBlock: cur.skip(cur.uleb()); break;
    default: return false;
  }
  return !cur.failed();
}

// A DWARF 5 entry list: its fields described first (count, then each one's content and form), then the entry count and
// the entries. Every form takes at least one byte, so a count beyond the bytes left is a damaged header.
bool read_entries_v5(Cursor &cur, const LineTableSections &s, size_t offset_size, std::vector<FileEntry> &entries) {
  std::vector<EntryField> format(cur.u8());
  for (EntryField &f : format) f = {.content = cur.uleb(), .form = cur.uleb()};
  const uint64_t count = cur.uleb();
  if (cur.failed() || count > cur.remaining() || (format.empty() && count != 0)) return false;
  for (uint64_t i = 0; i < count; ++i) {
    FileEntry entry;
    for (const EntryField &f : format) {
      FieldValue value;
      if (!read_field(cur, f.form, s, offset_size, value)) return false;
      if (f.content == dw::kContentPath) entry.name = value.text;
      else if (f.content == dw::kContentDirectoryIndex) entry.directory = value.number;
    }
    entries.push_back(entry);
  }
  return true;
}

bool read_tables_v5(Cursor &cur, const LineTableSections &s, size_t offset_size, LineProgram &p) {
  std::vector<FileEntry> directories;
  if (!read_entries_v5(cur, s, offset_size, directories) || !read_entries_v5(cur, s, offset_size, p.files)) return false;
  for (const FileEntry &d : directories) p.directories.push_back(d.name);
  return true;
}

// The unit header after the unit length; the cursor is left at the start of the program. nullopt = not a unit this
// reader can follow.
std::optional<LineProgram> read_header(Cursor &cur, const LineTableSections &s, size_t offset_size) {
  LineProgram p;
  p.version = cur.u16();
  if (cur.failed() || p.version < kMinVersion || p.version > kMaxVersion) return std::nullopt;
  if (p.version >= 5) {
    cur.u8();  // address_size: DW_LNE_set_address says its own operand's width
    cur.u8();  // segment_selector_size: flat address spaces only
  }
  const uint64_t header_length = cur.fixed(offset_size);
  if (cur.failed() || header_length > cur.remaining()) return std::nullopt;
  const size_t program_begin = cur.offset() + static_cast<size_t>(header_length);
  p.min_instruction_length = cur.u8();
  if (p.version >= 4 && cur.u8() != 1) return std::nullopt;  // maximum_operations_per_instruction: VLIW bundles are not followed
  cur.u8();                                                   // default_is_stmt: every row counts here, statement or not
  p.line_base = static_cast<int8_t>(cur.u8());
  p.line_range = cur.u8();
  p.opcode_base = cur.u8();
  if (cur.failed() || p.line_range == 0 || p.opcode_base == 0) return std::nullopt;
  for (unsigned op = 1; op < p.opcode_base; ++op) p.operand_counts[op] = cur.u8();
  const bool tables = p.version >= 5 ? read_tables_v5(cur, s, offset_size, p) : read_tables_v2(cur, p);
  if (!tables || !cur.seek(program_begin)) return std::nullopt;  // a header may hold more than this reader reads
  return p;
}

uint32_t line_of(int64_t line) { return line > 0 && line <= std::numeric_limits<uint32_t>::max() ? static_cast<uint32_t>(line) : 0; }

// A new row: the sequence's last row covers the wanted addresses in [last.address, row.address).
void add_row(const Row &row, Sequence &seq, std::span<const Wanted> wanted, std::vector<Hit> &hits) {
  if (!seq.last) seq.start = row.address;
  const bool kept_code = seq.start != 0 && seq.start < kDroppedCodeFrom;
  if (seq.last && kept_code && row.address > seq.last->address) {
    auto it = std::ranges::lower_bound(wanted, seq.last->address, {}, &Wanted::address);
    for (; it != wanted.end() && it->address < row.address; ++it)
      hits.push_back({.index = it->index, .file = seq.last->file, .line = line_of(seq.last->line)});
  }
  seq.last = row;
}

// An extended opcode (after its 0 byte): DW_LNE_end_sequence closes the sequence, DW_LNE_set_address moves the row,
// DW_LNE_define_file (DWARF 2-4) adds a file; any other is stepped over by its length.
bool run_extended(Cursor &cur, LineProgram &p, Row &row, Sequence &seq, std::span<const Wanted> wanted, std::vector<Hit> &hits) {
  const uint64_t length = cur.uleb();
  if (cur.failed() || length == 0 || length > cur.remaining()) return false;
  const size_t operands_end = cur.offset() + static_cast<size_t>(length);
  const uint8_t op = cur.u8();
  if (op == dw::kEndSequence) {
    add_row(row, seq, wanted, hits);
    seq = Sequence{};
    row = Row{};
  } else if (op == dw::kSetAddress) {
    row.address = cur.fixed(static_cast<size_t>(length - 1));
  } else if (op == dw::kDefineFile && p.version <= 4) {
    const std::string_view name = cur.cstr();
    p.files.push_back(file_entry_v2(cur, name));
  }
  return cur.seek(operands_end);
}

// Runs a unit's program, collecting the rows that cover a wanted address. False when it cannot be followed to its end,
// including a last sequence never closed: then none of its rows count.
bool run_program(Cursor &cur, LineProgram &p, std::span<const Wanted> wanted, std::vector<Hit> &hits) {
  Row row;
  Sequence seq;
  // DW_LNS_const_add_pc advances the address as special opcode 255 would
  const uint64_t const_add_pc = static_cast<uint64_t>((255 - p.opcode_base) / p.line_range) * p.min_instruction_length;
  while (!cur.at_end()) {
    const uint8_t op = cur.u8();
    if (op >= p.opcode_base) {  // a special opcode: address and line advance together, then a row
      const unsigned adjusted = op - p.opcode_base;
      row.address += static_cast<uint64_t>(adjusted / p.line_range) * p.min_instruction_length;
      row.line += p.line_base + static_cast<int64_t>(adjusted % p.line_range);
      add_row(row, seq, wanted, hits);
    } else if (op == 0) {
      if (!run_extended(cur, p, row, seq, wanted, hits)) return false;
    } else if (op == dw::kCopy) {
      add_row(row, seq, wanted, hits);
    } else if (op == dw::kAdvancePc) {
      row.address += cur.uleb() * p.min_instruction_length;
    } else if (op == dw::kAdvanceLine) {
      row.line += cur.sleb();
    } else if (op == dw::kSetFile) {
      row.file = cur.uleb();
    } else if (op == dw::kConstAddPc) {
      row.address += const_add_pc;
    } else if (op == dw::kFixedAdvancePc) {
      row.address += cur.u16();
    } else {  // a standard opcode that does not move the row (column, statement flags, ISA): its operands stepped over
      for (unsigned i = 0; i < p.operand_counts[op]; ++i) cur.uleb();
    }
    if (cur.failed()) return false;
  }
  return !seq.last;
}

// A file's path: its name behind its directory, unless the name is absolute or the directory is the compilation's
// (directory 0: the folder the compiler ran in, which DWARF 2-4 tables do not name and DWARF 5 ones do; a name
// relative to it reads the same in both). As the compiler recorded it: from the source root where
// cmake/Xenithium.cmake's prefix map applied, from the object's build folder where ccache made the path relative.
std::string path_of(const LineProgram &p, uint64_t file) {
  if (file >= p.files.size()) return {};
  const FileEntry &f = p.files[file];
  if (f.name.empty() || f.name.front() == '/' || f.directory == 0 || f.directory >= p.directories.size() || p.directories[f.directory].empty())
    return std::string(f.name);
  std::string path(p.directories[f.directory]);
  path += '/';
  path += f.name;
  return path;
}

// One unit at `offset`: its hits go into `out` (where `out` has none yet) only when the whole unit reads cleanly.
// Returns where the next unit starts; nullopt when the length itself cannot be trusted (nothing after it can be found).
std::optional<size_t> read_unit(const LineTableSections &s, size_t offset, std::span<const Wanted> wanted, std::vector<std::optional<SourceLine>> &out) {
  Cursor length_cursor(s.line, offset);
  uint64_t length = length_cursor.fixed(4);
  size_t offset_size = 4;
  if (length == dw::kLength64) {
    length = length_cursor.fixed(8);
    offset_size = 8;
  } else if (length >= dw::kLengthReserved) {
    return std::nullopt;
  }
  if (length_cursor.failed() || length > length_cursor.remaining()) return std::nullopt;
  const size_t end = length_cursor.offset() + static_cast<size_t>(length);
  Cursor cur(s.line.first(end), length_cursor.offset());
  std::optional<LineProgram> program = read_header(cur, s, offset_size);
  std::vector<Hit> hits;
  if (program && run_program(cur, *program, wanted, hits))
    for (const Hit &h : hits)
      if (!out[h.index]) out[h.index] = SourceLine{.file = path_of(*program, h.file), .line = h.line};
  return end;
}

}  // namespace

std::vector<std::optional<SourceLine>> source_lines(const LineTableSections &sections, std::span<const uint64_t> addresses) {
  std::vector<std::optional<SourceLine>> out(addresses.size());
  if (addresses.empty()) return out;
  std::vector<Wanted> wanted(addresses.size());
  for (size_t i = 0; i < addresses.size(); ++i) wanted[i] = {.address = addresses[i], .index = i};
  std::ranges::sort(wanted, {}, &Wanted::address);
  for (std::optional<size_t> unit = 0; unit && *unit < sections.line.size();) unit = read_unit(sections, *unit, wanted, out);
  return out;
}

}  // namespace xenithium::util
