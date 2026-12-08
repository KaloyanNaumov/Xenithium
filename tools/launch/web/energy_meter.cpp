// Xenithium · the machine's energy counters (energy_meter.hpp).
#include "energy_meter.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>

#include "gpu.hpp"

namespace xenithium::launch::web {

namespace fs = std::filesystem;

namespace {

constexpr double kMicrojoulesPerJoule = 1e6;
// RAPL zone directories: "intel-rapl:0" is a package (or "psys", the whole platform where the firmware offers it);
// "intel-rapl:0:0" its subzones (cores, uncore, DRAM), already inside the package's count.
constexpr std::string_view kRaplPrefix = "intel-rapl:";
constexpr std::string_view kPlatformZone = "psys";
constexpr std::string_view kPackageZonePrefix = "package-";
constexpr size_t kCounterTextBytes = 64;

struct TextRead {
  std::optional<std::string> text{};
  int error = 0;  // errno when it could not be read
};

TextRead read_small_file(const std::string &path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return {.text = std::nullopt, .error = errno};
  char buf[kCounterTextBytes] = {};
  const ssize_t n = ::read(fd, buf, sizeof buf - 1);
  const int err = errno;
  ::close(fd);
  if (n < 0) return {.text = std::nullopt, .error = err};
  std::string s(buf, static_cast<size_t>(n));
  while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
  return {.text = s, .error = 0};
}

std::optional<uint64_t> as_counter(const std::optional<std::string> &text) {
  if (!text || text->empty() || text->find_first_not_of("0123456789") != std::string::npos) return std::nullopt;
  return std::strtoull(text->c_str(), nullptr, 10);
}

}  // namespace

uint64_t counter_advance_uj(uint64_t before_uj, uint64_t now_uj, std::optional<uint64_t> range_uj) {
  if (now_uj >= before_uj) return now_uj - before_uj;
  if (range_uj && before_uj <= *range_uj) return *range_uj - before_uj + now_uj;
  return now_uj;
}

std::optional<double> MeterSample::board_joules() const {
  std::optional<double> sum;
  for (const CardSample &c : cards)
    if (c.joules) sum = sum.value_or(0) + *c.joules;
  return sum;
}

std::optional<double> MeterSample::boards_w() const {
  const std::optional<double> j = board_joules();
  return j && seconds > 0 ? std::optional<double>(*j / seconds) : std::nullopt;
}

EnergyMeter::EnergyMeter(EnergyRoots roots) : roots_(std::move(roots)) {}

std::vector<EnergyMeter::HostZone> EnergyMeter::host_zones() const {
  std::vector<HostZone> packages;
  std::vector<HostZone> platform;
  std::error_code ec;
  for (const auto &e : fs::directory_iterator(roots_.powercap, ec)) {
    const std::string dir = e.path().filename().string();
    if (!dir.starts_with(kRaplPrefix) || dir.find(':', kRaplPrefix.size()) != std::string::npos) continue;
    const std::string name = read_small_file((e.path() / "name").string()).text.value_or("");
    HostZone z{.energy_file = (e.path() / "energy_uj").string(), .range_uj = as_counter(read_small_file((e.path() / "max_energy_range_uj").string()).text)};
    if (name == kPlatformZone) platform.push_back(std::move(z));
    else if (name.starts_with(kPackageZonePrefix)) packages.push_back(std::move(z));
  }
  return platform.empty() ? packages : platform;  // the platform zone already holds the packages
}

EnergyMeter::HostRead EnergyMeter::read_host(const std::vector<HostZone> &zones) const {
  if (zones.empty()) return {.counters_uj = std::nullopt, .reason = "No RAPL energy counter under " + roots_.powercap + "."};
  std::map<std::string, uint64_t> out;
  for (const HostZone &z : zones) {
    const TextRead r = read_small_file(z.energy_file);
    const std::optional<uint64_t> v = as_counter(r.text);
    if (!v) {
      const std::string why = r.error == EACCES ? " can be read by root only" : r.error != 0 ? std::string(": ") + std::strerror(r.error) : " holds no counter";
      return {.counters_uj = std::nullopt, .reason = z.energy_file + why + "."};
    }
    out[z.energy_file] = *v;
  }
  return {.counters_uj = std::move(out), .reason = std::nullopt};
}

MeterSample EnergyMeter::sample(double steady_s) {
  MeterSample s;
  s.seconds = last_s_ ? steady_s - *last_s_ : 0;
  last_s_ = steady_s;
  sample_cards(s);
  sample_host(s);
  return s;
}

void EnergyMeter::sample_cards(MeterSample &s) {
  const std::vector<GpuInfo> gpus = read_gpus(roots_.drm);
  std::map<int, uint64_t> now_uj;
  for (const GpuInfo &g : gpus) {
    CardSample c{.drm_card = g.card,
                 .pci = g.bdf,
                 .joules = std::nullopt,
                 .watts = std::nullopt,
                 .cap_w = g.cap_w > 0 ? std::optional<double>(g.cap_w) : std::nullopt,
                 .temp_c = g.temp_pkg >= 0 ? std::optional<double>(g.temp_pkg) : std::nullopt,
                 .counter_ok = g.have_energy};
    if (g.have_energy) {
      now_uj[g.card] = g.energy_uj;
      if (const auto before = last_card_uj_.find(g.card); before != last_card_uj_.end() && s.seconds > 0) {
        c.joules = static_cast<double>(counter_advance_uj(before->second, g.energy_uj)) / kMicrojoulesPerJoule;
        c.watts = *c.joules / s.seconds;
      }
    }
    s.cards.push_back(c);
  }
  last_card_uj_ = std::move(now_uj);
  if (gpus.empty()) s.boards_reason = "No Intel card with the xe driver's hwmon under " + roots_.drm + ".";
  else if (last_card_uj_.empty()) s.boards_reason = "The cards' hwmon has no readable board energy counter (energy<N>_input, label card).";
}

void EnergyMeter::sample_host(MeterSample &s) {
  const std::vector<HostZone> zones = host_zones();
  const HostRead host = read_host(zones);
  s.host_reason = host.reason;
  if (!host.counters_uj) {
    last_host_uj_.clear();
    return;
  }
  double joules = 0;
  bool all_before = s.seconds > 0;
  for (const HostZone &z : zones) {
    const auto before = last_host_uj_.find(z.energy_file);
    if (before == last_host_uj_.end()) {
      all_before = false;
      break;
    }
    joules += static_cast<double>(counter_advance_uj(before->second, host.counters_uj->at(z.energy_file), z.range_uj)) / kMicrojoulesPerJoule;
  }
  if (all_before) s.host_joules = joules;
  last_host_uj_ = *host.counters_uj;
}

}  // namespace xenithium::launch::web
