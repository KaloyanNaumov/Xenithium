// Xenithium · the machine's energy counters, read once a second by the power module: each card's board energy from the
// xe driver's hwmon (gpu.hpp, energy<N>_label "card"), the host's from RAPL (/sys/class/powercap/intel-rapl:<N>, the
// same interface on AMD) when this user may read it. Energy is always a counter difference, never summed watt samples;
// a figure that cannot be read is nullopt with the reason, never a guess.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace xenithium::launch::web {

// How far an energy counter moved between two readings (microjoules). A counter that reads lower than before has
// wrapped when its range is known (RAPL's max_energy_range_uj: it counts to the range and starts again at 0), and
// was started again from zero when it is not (hwmon's energy<N>_input after a driver reload).
[[nodiscard]] uint64_t counter_advance_uj(uint64_t before_uj, uint64_t now_uj, std::optional<uint64_t> range_uj = std::nullopt);

// Where the counters are (tests give a fake tree).
struct EnergyRoots {
  std::string drm = "/sys/class/drm";
  std::string powercap = "/sys/class/powercap";
};

struct CardSample {
  int drm_card = -1;  // N of /sys/class/drm/cardN
  std::string pci{};  // its PCI address (0000:03:00.0); empty when sysfs does not say
  std::optional<double> joules{};  // since the previous sample; nullopt = not readable now or before
  std::optional<double> watts{};
  std::optional<double> cap_w{};  // the board's power limit (power1_cap), read only
  std::optional<double> temp_c{};
  bool counter_ok = false;  // the energy counter was read now
};

struct MeterSample {
  double seconds = 0;  // since the previous sample; 0 on the first
  std::vector<CardSample> cards{};  // in card order, as GET /api/machine lists them
  std::optional<double> host_joules{};  // RAPL, when readable now and before
  std::optional<std::string> boards_reason{};  // why there is no board figure at all
  std::optional<std::string> host_reason{};  // why the host figure is not RAPL's

  [[nodiscard]] std::optional<double> board_joules() const;  // the cards whose counters advanced, summed
  [[nodiscard]] std::optional<double> boards_w() const;
};

class EnergyMeter {
 public:
  explicit EnergyMeter(EnergyRoots roots);

  // Reads every counter now. `steady_s` is a monotonic clock in seconds: the interval since the previous call.
  [[nodiscard]] MeterSample sample(double steady_s);

 private:
  struct HostZone {
    std::string energy_file{};
    std::optional<uint64_t> range_uj{};
  };
  struct HostRead {
    std::optional<std::map<std::string, uint64_t>> counters_uj{};  // by zone file; nullopt = a zone unreadable
    std::optional<std::string> reason{};
  };
  [[nodiscard]] std::vector<HostZone> host_zones() const;
  [[nodiscard]] HostRead read_host(const std::vector<HostZone> &zones) const;
  void sample_cards(MeterSample &s);
  void sample_host(MeterSample &s);

  EnergyRoots roots_;
  std::optional<double> last_s_{};
  std::map<int, uint64_t> last_card_uj_{};  // by drm card number
  std::map<std::string, uint64_t> last_host_uj_{};  // by zone file
};

}  // namespace xenithium::launch::web
