// Xenithium · the memory a load can have (memory/available.hpp): Level Zero sysman for each card's free VRAM, loaded
// with dlopen (a host without the GPU stack plans with the card table), /proc/meminfo for the host.
#include "xenithium/memory/available.hpp"

#include <dlfcn.h>
#include <level_zero/zes_api.h>

#include <algorithm>
#include <cstdio>
#include <tuple>

#include "xenithium/util/cards.hpp"
#include "xenithium/util/host_mem.hpp"

namespace xenithium::memory {

namespace {

// The sysman entry points this reader calls, resolved from the loader library; empty when it cannot be opened.
struct Sysman {
  decltype(&zesInit) init = nullptr;
  decltype(&zesDriverGet) drivers = nullptr;
  decltype(&zesDeviceGet) devices = nullptr;
  decltype(&zesDeviceGetProperties) properties = nullptr;
  decltype(&zesDevicePciGetProperties) pci = nullptr;
  decltype(&zesDeviceEnumMemoryModules) memories = nullptr;
  decltype(&zesMemoryGetProperties) memory_properties = nullptr;
  decltype(&zesMemoryGetState) memory_state = nullptr;
  [[nodiscard]] bool ok() const { return init && drivers && devices && properties && pci && memories && memory_properties && memory_state; }
};

// The loader stays open for the process's life: sysman's handles live in it.
const Sysman &sysman() {
  static const Sysman s = [] {
    Sysman out;
    void *lib = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return out;
    const auto take = [lib](auto &fn, const char *name) { fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, name)); };
    take(out.init, "zesInit");
    take(out.drivers, "zesDriverGet");
    take(out.devices, "zesDeviceGet");
    take(out.properties, "zesDeviceGetProperties");
    take(out.pci, "zesDevicePciGetProperties");
    take(out.memories, "zesDeviceEnumMemoryModules");
    take(out.memory_properties, "zesMemoryGetProperties");
    take(out.memory_state, "zesMemoryGetState");
    if (!out.ok() || out.init(0) != ZE_RESULT_SUCCESS) out = {};
    return out;
  }();
  return s;
}

// The device memory of one sysman device (its device-local modules summed); false when none reads.
bool read_device_memory(const Sysman &s, zes_device_handle_t d, DeviceReading &card) {
  uint32_t n = 0;
  if (s.memories(d, &n, nullptr) != ZE_RESULT_SUCCESS) return false;
  std::vector<zes_mem_handle_t> mems(n);
  if (s.memories(d, &n, mems.data()) != ZE_RESULT_SUCCESS) return false;
  bool any = false;
  for (zes_mem_handle_t m : mems) {
    zes_mem_properties_t props{};
    props.stype = ZES_STRUCTURE_TYPE_MEM_PROPERTIES;
    zes_mem_state_t st{};
    st.stype = ZES_STRUCTURE_TYPE_MEM_STATE;
    if (s.memory_properties(m, &props) != ZE_RESULT_SUCCESS || props.location != ZES_MEM_LOC_DEVICE) continue;
    if (s.memory_state(m, &st) != ZE_RESULT_SUCCESS) continue;
    card.size_gib += static_cast<double>(st.size) / kGiB;
    card.free_gib += static_cast<double>(st.free) / kGiB;
    any = true;
  }
  return any;
}

// Every Battlemage card sysman lists, in PCI address order: the order the Level Zero loader gives the server its
// devices (card 0 = the lowest address; the server's "card N:" lines name each address).
std::vector<DeviceReading> sysman_cards() {
  const Sysman &s = sysman();
  std::vector<DeviceReading> out;
  if (!s.ok()) return out;
  uint32_t nd = 0;
  if (s.drivers(&nd, nullptr) != ZE_RESULT_SUCCESS) return out;
  std::vector<zes_driver_handle_t> drivers(nd);
  if (s.drivers(&nd, drivers.data()) != ZE_RESULT_SUCCESS) return out;
  for (zes_driver_handle_t drv : drivers) {
    uint32_t n = 0;
    if (s.devices(drv, &n, nullptr) != ZE_RESULT_SUCCESS) continue;
    std::vector<zes_device_handle_t> devs(n);
    if (s.devices(drv, &n, devs.data()) != ZE_RESULT_SUCCESS) continue;
    for (zes_device_handle_t d : devs) {
      zes_device_properties_t props{};
      props.stype = ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES;
      zes_pci_properties_t pci{};
      pci.stype = ZES_STRUCTURE_TYPE_PCI_PROPERTIES;
      if (s.properties(d, &props) != ZE_RESULT_SUCCESS || s.pci(d, &pci) != ZE_RESULT_SUCCESS) continue;
      if (!util::is_battlemage(props.core.deviceId)) continue;
      DeviceReading c{.domain = pci.address.domain, .bus = pci.address.bus, .device = pci.address.device, .function = pci.address.function,
                   .pci_id = props.core.deviceId};
      if (read_device_memory(s, d, c)) out.push_back(c);
    }
  }
  std::ranges::sort(out, {}, [](const DeviceReading &c) { return std::tie(c.domain, c.bus, c.device, c.function); });
  return out;
}

std::string pci_text(const DeviceReading &c) {
  char b[32];
  std::snprintf(b, sizeof b, "%04x:%02x:%02x.%x", c.domain, c.bus, c.device, c.function);
  return b;
}

// The card indices a setup opens (serve::cards_for: TP1 the given card, else the first `cards`).
std::vector<int> setup_cards(const ReadOptions &opt) {
  if (opt.cards == 1) return {opt.first_card};
  std::vector<int> out(static_cast<size_t>(std::max(opt.cards, 1)));
  for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<int>(i);
  return out;
}

// A measured card as the setup sees it: an emulated card keeps the device's free memory less what the emulation hides
// (util::card_view: the nominal GB difference), and an idle card of its kind has the emulated card's free memory.
CardMemory measured_card(const DeviceReading &c, const util::CardSpec *emu) {
  const util::CardSpec *phys = util::card_by_pci(c.pci_id);
  CardMemory m{.pci = pci_text(c), .kind = phys ? phys->key : "", .free_gib = c.free_gib, .idle_free_gib = phys ? phys->free_gib : c.size_gib,
               .source = Source::measured};
  if (emu && emu != phys) {
    const int phys_gb = util::nominal_vram_gb(phys, static_cast<uint64_t>(c.size_gib * kGiB));
    const double cut_gib = std::max(0, phys_gb - emu->vram_gb);
    m.kind = emu->key;
    m.free_gib = std::max(0.0, m.free_gib - cut_gib);
    m.idle_free_gib = emu->free_gib;
  }
  return m;
}

}  // namespace

double Available::tightest_free_gib() const {
  if (cards.empty()) return 0;
  return std::ranges::min(cards, {}, &CardMemory::free_gib).free_gib;
}

HostMemory read_host() {
  const util::HostMem m = util::host_mem();
  return {.total_gib = static_cast<double>(m.total) / kGiB, .available_gib = static_cast<double>(m.available) / kGiB, .ok = m.ok};
}

Available available_from(const std::vector<DeviceReading> &found, const ReadOptions &opt) {
  Available a{.host = read_host()};
  const std::vector<int> index = setup_cards(opt);
  for (size_t k = 0; k < index.size(); ++k) {
    // the card it is emulated as; nullptr: as it is
    const util::CardSpec *emu = util::card_by_key(util::emu_card_key(opt.emu_card, static_cast<size_t>(std::max(index[k], 0))));
    const DeviceReading *d = nullptr;
    if (!opt.pci.empty()) {  // the device the setup opens (the loader's list is ZE_AFFINITY_MASK-filtered, sysman's is not)
      if (k < opt.pci.size())
        for (const DeviceReading &c : found)
          if (pci_text(c) == opt.pci[k]) d = &c;
    } else if (index[k] >= 0 && static_cast<size_t>(index[k]) < found.size()) {
      d = &found[static_cast<size_t>(index[k])];
    }
    if (d) {
      a.cards.push_back(measured_card(*d, emu));
    } else {  // the card table's idle figure: the card it is emulated as, else this machine's card in sysfs
      const util::CardSpec &table_card = emu ? *emu : util::sysfs_card();
      a.cards.push_back({.kind = table_card.key, .free_gib = table_card.free_gib, .idle_free_gib = table_card.free_gib, .source = Source::card_table});
    }
  }
  return a;
}

Available read_available(const ReadOptions &opt) {
  return available_from(opt.figures == CardFigures::measured ? sysman_cards() : std::vector<DeviceReading>{}, opt);
}

}  // namespace xenithium::memory
