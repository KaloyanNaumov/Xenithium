// Routing counts on disk (XRC1): see model/route_counts.hpp.
#include "xenithium/model/route_counts.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <system_error>

namespace xenithium::model {

namespace {

constexpr std::string_view kMagic = "XRC1";
constexpr size_t kHeaderBytes = 12;  // magic, int32 layers, int32 experts

void write_all(int fd, const void *data, size_t n, const std::string &path) {
  const char *p = static_cast<const char *>(data);
  while (n > 0) {
    const ssize_t w = ::write(fd, p, n);
    if (w < 0 && errno == EINTR) continue;
    if (w < 0) throw std::runtime_error("routing counts: cannot write " + path + ": " + std::strerror(errno));
    p += w;
    n -= static_cast<size_t>(w);
  }
}

// The folder's entry on the disk, so the rename survives a power loss (best effort: not every filesystem syncs a folder).
void sync_folder(const std::filesystem::path &file) {
  const std::filesystem::path dir = file.has_parent_path() ? file.parent_path() : std::filesystem::path(".");
  const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (fd < 0) return;
  (void)::fsync(fd);
  ::close(fd);
}

}  // namespace

std::vector<double> read_route_counts(const std::string &path, int layers, int experts) {
  std::ifstream f(path, std::ios::binary);
  if (!f || !std::filesystem::is_regular_file(path)) throw std::runtime_error("routing counts: cannot read " + path);
  char header[kHeaderBytes] = {};
  f.read(header, kHeaderBytes);
  const std::string_view got(header, static_cast<size_t>(f.gcount()));
  if (std::ranges::all_of(got, [](char ch) { return ch == 0; }) || (got.size() < kHeaderBytes && got.substr(0, 4) == kMagic.substr(0, got.size())))
    throw RouteCountsDamaged("routing counts: " + path + " is empty, zeroed or cut short");
  if (got.size() < kHeaderBytes || got.substr(0, 4) != kMagic) throw std::runtime_error("routing counts: cannot read " + path);
  int32_t l = 0, e = 0;
  std::memcpy(&l, header + 4, 4);
  std::memcpy(&e, header + 8, 4);
  if (l != layers || e != experts) throw std::runtime_error("routing counts: " + path + " is for another model shape");
  std::vector<double> c(static_cast<size_t>(l) * e);
  if (!f.read(reinterpret_cast<char *>(c.data()), static_cast<std::streamsize>(c.size() * 8))) throw RouteCountsDamaged("routing counts: short file " + path);
  for (const double v : c)
    if (!std::isfinite(v) || v < 0) throw RouteCountsDamaged("routing counts: " + path + " holds a count that is not a number >= 0");
  return c;
}

void write_route_counts(const std::string &path, int layers, int experts, const std::vector<double> &counts) {
  const std::string tmp = path + ".tmp";
  int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
  if (fd < 0) throw std::runtime_error("routing counts: cannot write " + tmp + ": " + std::strerror(errno));
  try {
    const int32_t l = layers, e = experts;
    write_all(fd, kMagic.data(), kMagic.size(), tmp);
    write_all(fd, &l, 4, tmp);
    write_all(fd, &e, 4, tmp);
    write_all(fd, counts.data(), counts.size() * 8, tmp);
    if (::fsync(fd) != 0) throw std::runtime_error("routing counts: cannot sync " + tmp + ": " + std::strerror(errno));
    const int closed = ::close(fd);
    fd = -1;  // gone whatever close returned
    if (closed != 0) throw std::runtime_error("routing counts: cannot close " + tmp + ": " + std::strerror(errno));
    std::filesystem::rename(tmp, path);
  } catch (...) {
    if (fd >= 0) ::close(fd);
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    throw;
  }
  sync_folder(path);
}

bool read_checkpoint_ranking(const std::string &model_dir, int layers, int experts, std::vector<double> &out, std::string &note) {
  const std::filesystem::path p = std::filesystem::path(model_dir) / "hot-rank.xrc";
  std::error_code ec;
  if (!std::filesystem::exists(p, ec)) {
    note = "the checkpoint has no ranking of its own (" + p.string() + ")";
    return false;
  }
  try {
    out = read_route_counts(p.string(), layers, experts);
  } catch (const std::exception &e) {
    note = e.what();
    return false;
  }
  note = "the checkpoint's own ranking " + p.string();
  return true;
}

}  // namespace xenithium:model
