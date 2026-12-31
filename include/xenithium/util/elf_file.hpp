// Xenithium · a read-only view of an ELF64 file on disk (the running program, a library it loaded): its sections by
// name and the function symbol that covers an address, for the stack traces of the fatal-error reports. The file is
// mapped, not copied, and every offset read from it is checked against its size: a damaged file gives no section or no
// symbol, never a read past its end.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xenithium::util {

class ElfFile {
 public:
  // The file mapped; nullopt when it cannot be read or is not a little-endian ELF64 file.
  [[nodiscard]] static std::optional<ElfFile> open(const std::string &path);

  // A section's bytes: empty when there is none of that name, it holds no bytes in the file (.bss) or it is compressed.
  [[nodiscard]] std::span<const std::byte> section(std::string_view name) const;

  struct Function {
    std::string_view name;  // as the symbol table spells it (mangled, for C++)
    uint64_t address = 0;   // where its code starts, a file address like the one asked for
  };
  // The function whose code holds `address`, a file address (the run-time address minus the module's load bias): from
  // the full symbol table, else the dynamic one (a stripped library keeps only its exported functions).
  [[nodiscard]] std::optional<Function> function_at(uint64_t address) const;

 private:
  struct Unmap {
    size_t bytes = 0;
    void operator()(const std::byte *data) const noexcept;
  };
  using Mapping = std::unique_ptr<const std::byte, Unmap>;

  struct Section {
    std::string_view name;
    uint32_t type = 0;
    uint32_t link = 0;  // for a symbol table: the index of its string table
    std::span<const std::byte> bytes;
  };
  struct Symbol {
    uint64_t address = 0;
    uint64_t size = 0;  // 0 = not recorded (hand-written assembly): taken to run up to the next symbol
    std::string_view name;
  };

  explicit ElfFile(Mapping map) : map_(std::move(map)) {}
  [[nodiscard]] std::span<const std::byte> bytes() const { return {map_.get(), map_.get_deleter().bytes}; }
  [[nodiscard]] bool read_sections();
  void read_functions();

  Mapping map_;
  std::vector<Section> sections_;
  std::vector<Symbol> functions_;  // sorted by address
};

}  // namespace xenithium::util
