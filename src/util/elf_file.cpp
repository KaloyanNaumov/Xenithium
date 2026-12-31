// Xenithium · ELF64 section and symbol reading over a mapped file (the layouts of <elf.h>, the System V gABI).
#include "xenithium/util/elf_file.hpp"

#include <elf.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>

namespace xenithium::util {
namespace {

// A struct of type T at byte `offset` of the file, copied out (the mapping need not be aligned for T); nullopt when it
// does not lie inside the file.
template <class T>
std::optional<T> read_at(std::span<const std::byte> file, uint64_t offset) {
  if (offset > file.size() || file.size() - offset < sizeof(T)) return std::nullopt;
  T value;
  std::memcpy(&value, file.data() + offset, sizeof(T));
  return value;
}

// The bytes [offset, offset + size) of the file; empty when they do not lie inside it.
std::span<const std::byte> bytes_at(std::span<const std::byte> file, uint64_t offset, uint64_t size) {
  if (offset > file.size() || file.size() - offset < size) return {};
  return file.subspan(offset, size);
}

// The NUL-terminated string at `offset` of a string table; empty when the offset or the terminator lies outside it.
std::string_view string_at(std::span<const std::byte> table, uint64_t offset) {
  if (offset >= table.size()) return {};
  const char *s = reinterpret_cast<const char *>(table.data() + offset);
  const void *nul = std::memchr(s, '\0', table.size() - offset);
  return nul ? std::string_view(s, static_cast<size_t>(static_cast<const char *>(nul) - s)) : std::string_view();
}

}  // namespace

void ElfFile::Unmap::operator()(const std::byte *data) const noexcept {
  if (data) munmap(const_cast<std::byte *>(data), bytes);
}

std::optional<ElfFile> ElfFile::open(const std::string &path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return std::nullopt;
  struct stat st {};
  void *data = MAP_FAILED;
  if (fstat(fd, &st) == 0 && st.st_size > 0) data = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);  // the mapping keeps the file
  if (data == MAP_FAILED) return std::nullopt;
  ElfFile file(Mapping(static_cast<const std::byte *>(data), Unmap{.bytes = static_cast<size_t>(st.st_size)}));
  if (!file.read_sections()) return std::nullopt;
  file.read_functions();
  return file;
}

bool ElfFile::read_sections() {
  const std::span<const std::byte> file = bytes();
  const std::optional<Elf64_Ehdr> header = read_at<Elf64_Ehdr>(file, 0);
  if (!header || std::memcmp(header->e_ident, ELFMAG, SELFMAG) != 0 || header->e_ident[EI_CLASS] != ELFCLASS64 ||
      header->e_ident[EI_DATA] != ELFDATA2LSB)
    return false;
  if (header->e_shoff == 0) return true;  // no section table: no sections, no symbols
  if (header->e_shentsize != sizeof(Elf64_Shdr)) return false;
  const std::optional<Elf64_Shdr> first = read_at<Elf64_Shdr>(file, header->e_shoff);
  if (!first) return false;
  // Past SHN_LORESERVE sections the count and the name table's index move into section 0 (gABI "extended numbering")
  const uint64_t count = header->e_shnum != 0 ? header->e_shnum : first->sh_size;
  const uint64_t names_index = header->e_shstrndx != SHN_XINDEX ? header->e_shstrndx : first->sh_link;
  if (count > file.size() / sizeof(Elf64_Shdr) || names_index >= count) return false;
  std::vector<Elf64_Shdr> headers;
  headers.reserve(count);
  for (uint64_t i = 0; i < count; ++i) {
    const std::optional<Elf64_Shdr> h = read_at<Elf64_Shdr>(file, header->e_shoff + i * sizeof(Elf64_Shdr));
    if (!h) return false;
    headers.push_back(*h);
  }
  const Elf64_Shdr &names = headers[names_index];
  const std::span<const std::byte> name_table = bytes_at(file, names.sh_offset, names.sh_size);
  sections_.reserve(count);
  for (const Elf64_Shdr &h : headers) {
    const bool has_bytes = h.sh_type != SHT_NOBITS && (h.sh_flags & SHF_COMPRESSED) == 0;
    sections_.push_back({.name = string_at(name_table, h.sh_name),
                         .type = h.sh_type,
                         .link = h.sh_link,
                         .bytes = has_bytes ? bytes_at(file, h.sh_offset, h.sh_size) : std::span<const std::byte>()});
  }
  return true;
}

void ElfFile::read_functions() {
  const auto table_of_type = [this](uint32_t type) -> const Section * {
    const auto it = std::ranges::find_if(sections_, [type](const Section &s) { return s.type == type && !s.bytes.empty(); });
    return it == sections_.end() ? nullptr : &*it;
  };
  const Section *table = table_of_type(SHT_SYMTAB);
  if (!table) table = table_of_type(SHT_DYNSYM);
  if (!table || table->link >= sections_.size()) return;
  const std::span<const std::byte> names = sections_[table->link].bytes;
  const size_t count = table->bytes.size() / sizeof(Elf64_Sym);
  for (size_t i = 0; i < count; ++i) {
    Elf64_Sym s;
    std::memcpy(&s, table->bytes.data() + i * sizeof(Elf64_Sym), sizeof s);
    const unsigned type = ELF64_ST_TYPE(s.st_info);
    if ((type != STT_FUNC && type != STT_GNU_IFUNC) || s.st_shndx == SHN_UNDEF || s.st_value == 0) continue;
    const std::string_view name = string_at(names, s.st_name);
    if (!name.empty()) functions_.push_back({.address = s.st_value, .size = s.st_size, .name = name});
  }
  std::ranges::stable_sort(functions_, {}, &Symbol::address);
}

std::span<const std::byte> ElfFile::section(std::string_view name) const {
  const auto it = std::ranges::find(sections_, name, &Section::name);
  return it == sections_.end() ? std::span<const std::byte>() : it->bytes;
}

std::optional<ElfFile::Function> ElfFile::function_at(uint64_t address) const {
  const auto next = std::ranges::upper_bound(functions_, address, {}, &Symbol::address);
  if (next == functions_.begin()) return std::nullopt;
  const Symbol &s = *std::prev(next);
  const bool inside = s.size > 0 ? address - s.address < s.size : next != functions_.end();
  if (!inside) return std::nullopt;
  return Function{.name = s.name, .address = s.address};
}

}  // namespace xenithium::util
