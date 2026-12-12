// Routing counts on disk (XRC1): see model/route_counts.hpp.
#include "xenithium/model/route_counts.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <system_error>

namespace xenithium::model {

namespace {

constexpr uint32_t kMagic = 0x31435258u;

// All of `n` bytes written, or the errno text.
void write_all(int fd, const void *data, size_t n, const std::string &what) {
  const char *p = static_cast<const char *>(data);
  while (n > 0) {
    const ssize_t w = ::write(fd, p, n);
    if (w < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("routing counts: cannot write " + what + ": " + std::strerror(errno));
    }
    p += w;
    n -= static_cast<size_t>(w);
  }
}

// The folder entry of `path` on the disk (best effort: a filesystem that cannot fsync a folder keeps its rename ordered).
void sync_folder(const std::filesystem::path &path) {
  const std::filesystem::path dir = path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
  const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
  if (fd < 0) return;
  (void)::fsync(fd);
  ::close(fd);
}

}  // namespace

std::vector<double> read_route_counts(const std::string &path, int layers, int experts) {
  std::ifstream f(path, std::ios::binary);
  uint32_t magic = 0;
  int32_t l = 0, e = 0;
  if (!f || !f.read(reinterpret_cast<char *>(&magic), 4) || !f.read(reinterpret_cast<char *>(&l), 4) || !f.read(reinterpret_cast<char *>(&e), 4) || magic != kMagic)
    throw RouteCountsDamaged("routing counts: cannot read " + path + " (empty, cut short or not a ranking file)");
  if (l != layers || e != experts) throw std::runtime_error("routing counts: " + path + " is for another model shape");
  std::vector<double> c(static_cast<size_t>(l) * e);
  if (!f.read(reinterpret_cast<char *>(c.data()), static_cast<std::streamsize>(c.size() * 8))) throw RouteCountsDamaged("routing counts: short file " + path);
  for (const double v : c)
    if (!std::isfinite(v) || v < 0) throw RouteCountsDamaged("routing counts: " + path + " holds a count that is not a number >= 0");
  return c;
}

void write_route_counts(const std::string &path, int layers, int experts, const std::vector<double> &counts) {
  const std::string tmp = path + ".tmp";
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd < 0) throw std::runtime_error("routing counts: cannot write " + tmp + ": " + std::strerror(errno));
  bool open = true;
  try {
    const int32_t l = layers, e = experts;
    write_all(fd, &kMagic, 4, tmp);
    write_all(fd, &l, 4, tmp);
    write_all(fd, &e, 4, tmp);
    write_all(fd, counts.data(), counts.size() * 8, tmp);
    if (::fsync(fd) != 0) throw std::runtime_error("routing counts: cannot sync " + tmp + ": " + std::strerror(errno));
    open = false;  // the descriptor is gone whatever close returns
    if (::close(fd) != 0) throw std::runtime_error("routing counts: cannot close " + tmp + ": " + std::strerror(errno));
  } catch (...) {
    if (open) ::close(fd);
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    throw;
  }
  std::error_code ec;
  std::filesystem::rename(tmp, path, ec);
  if (ec) {
    const std::string why = ec.message();
    std::filesystem::remove(tmp, ec);
    throw std::runtime_error("routing counts: cannot replace " + path + ": " + why);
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
