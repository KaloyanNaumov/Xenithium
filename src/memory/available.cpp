// Xenithium · the memory a load can have (memory/available.hpp): Level Zero sysman for each card's free VRAM, loaded
// with dlopen (a host without the GPU stack plans with the card table), /proc/meminfo for the host.
// Which sysman device is which card of the setup comes from the Level Zero loader's device list (enumerated, not opened).
#include "xenithium/memory/available.hpp"

#include <dlfcn.h>
#include <level_zero/ze_api.h>
#include <level_zero/zes_api.h>

#include <algorithm>
#include <cstdio>
#include <tuple>

#include "xenithium/util/cards.hpp"
#include "xenithium/util/host_mem.hpp"

namespace xenithium::memory {

namespace {

// One Battlemage device as sysman reports it.
struct SysmanCard {
  uint32_t domain = 0, bus = 0, device = 0, function = 0;
  uint32_t pci_id = 0;
  double size_gib = 0, free_gib = 0;
};

// "0000:0a:00.0"
std::string pci_text(uint32_t domain, uint32_t bus, uint32_t device, uint32_t function) {
  char b[32];
  std::snprintf(b, sizeof b, "%04x:%02x:%02x.%x", domain, bus, device, function);
  return b;
}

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
bool read_device_memory(const Sysman &s, zes_device_handle_t d, SysmanCard &card) {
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

// Every Battlemage card sysman lists, in PCI address order. Sysman lists the whole machine: ZE_AFFINITY_MASK does not
// filter it, so an index into this list is not the server's card index (loader_addresses).
std::vector<SysmanCard> sysman_cards() {
  const Sysman &s = sysman();
  std::vector<SysmanCard> out;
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
      SysmanCard c{.domain = pci.address.domain, .bus = pci.address.bus, .device = pci.address.device, .function = pci.address.function,
                   .pci_id = props.core.deviceId};
      if (read_device_memory(s, d, c)) out.push_back(c);
    }
  }
  std::ranges::sort(out, {}, [](const SysmanCard &c) { return std::tie(c.domain, c.bus, c.device, c.function); });
  return out;
}

// The PCI addresses of this process's devices in the Level Zero loader's order: what the server's card indices
// (serve::cards_for) point into, ZE_AFFINITY_MASK applied. Enumeration only: no context, no allocation. Empty when the
// loader cannot say (no library, no device, no PCI properties); the cards are then taken by index from sysman's list.
std::vector<std::string> loader_addresses() {
  void *lib = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL);  // never closed: the driver stays loaded
  if (!lib) return {};
  decltype(&zeInit) init = nullptr;
  decltype(&zeDriverGet) driver_get = nullptr;
  decltype(&zeDeviceGet) device_get = nullptr;
  decltype(&zeDevicePciGetPropertiesExt) pci_properties = nullptr;
  const auto take = [lib](auto &fn, const char *name) { fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, name)); };
  take(init, "zeInit");
  take(driver_get, "zeDriverGet");
  take(device_get, "zeDeviceGet");
  take(pci_properties, "zeDevicePciGetPropertiesExt");
  if (!init || !driver_get || !device_get || !pci_properties || init(ZE_INIT_FLAG_GPU_ONLY) != ZE_RESULT_SUCCESS) return {};
  uint32_t nd = 0;
  if (driver_get(&nd, nullptr) != ZE_RESULT_SUCCESS) return {};
  std::vector<ze_driver_handle_t> drivers(nd);
  if (driver_get(&nd, drivers.data()) != ZE_RESULT_SUCCESS) return {};
  std::vector<std::string> out;
  for (ze_driver_handle_t drv : drivers) {
    uint32_t n = 0;
    if (device_get(drv, &n, nullptr) != ZE_RESULT_SUCCESS) return {};
    std::vector<ze_device_handle_t> devs(n);
    if (device_get(drv, &n, devs.data()) != ZE_RESULT_SUCCESS) return {};
    for (ze_device_handle_t d : devs) {
      ze_pci_ext_properties_t pci{};
      pci.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
      if (pci_properties(d, &pci) != ZE_RESULT_SUCCESS) return {};
      out.push_back(pci_text(pci.address.domain, pci.address.bus, pci.address.device, pci.address.function));
    }
  }
  return out;
}

// The sysman reading of the setup's card `index`: the device at the address the loader gives that index, else (no loader
// list) sysman's device at the index. nullptr: not readable.
const SysmanCard *card_at(const std::vector<SysmanCard> &found, const std::vector<std::string> &addresses, int index) {
  if (index < 0) return nullptr;
  const auto i = static_cast<size_t>(index);
  if (addresses.empty()) return i < found.size() ? &found[i] : nullptr;
  if (i >= addresses.size()) return nullptr;
  const auto it = std::ranges::find_if(found, [&](const SysmanCard &c) { return pci_text(c.domain, c.bus, c.device, c.function) == addresses[i]; });
  return it == found.end() ? nullptr : &*it;
}

// The card indices a setup opens: the XEN_CARD spec expanded for its card count (util::card_plan, the same expansion
// the server's cards_for makes). A spec the settings check would refuse reads as the first cards: a refused start
// never reaches a plan, and a front end shows the refusal rather than this fallback.
std::vector<int> setup_cards(const ReadOptions &opt) {
  const util::CardPlan plan = util::card_plan(opt.card_spec, opt.cards);
  if (plan.ok()) return plan.cards;
  std::vector<int> out(static_cast<size_t>(std::max(opt.cards, 1)));
  for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<int>(i);
  return out;
}

// A measured card as the setup sees it: an emulated card keeps the device's free memory less what the emulation hides
// (util::card_view: the nominal GB difference), and an idle card of its kind has the emulated card's free memory.
CardMemory measured_card(const SysmanCard &c, const util::CardSpec *emu) {
  const util::CardSpec *phys = util::card_by_pci(c.pci_id);
  CardMemory m{.pci = pci_text(c.domain, c.bus, c.device, c.function), .kind = phys ? phys->key : "", .free_gib = c.free_gib, .idle_free_gib = phys ? phys->free_gib : c.size_gib,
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

Available read_available(const ReadOptions &opt) {
  Available a{.host = read_host()};
  const std::vector<SysmanCard> found = opt.figures == CardFigures::measured ? sysman_cards() : std::vector<SysmanCard>{};
  const std::vector<std::string> addresses = found.empty() ? std::vector<std::string>{} : loader_addresses();
  for (const int index : setup_cards(opt)) {
    // the card it is emulated as; nullptr: as it is
    const util::CardSpec *emu = util::card_by_key(util::emu_card_key(opt.emu_card, static_cast<size_t>(std::max(index, 0))));
    if (const SysmanCard *c = card_at(found, addresses, index)) {
      a.cards.push_back(measured_card(*c, emu));
    } else {  // the card table's idle figure: the card it is emulated as, else this machine's card in sysfs
      const util::CardSpec &table_card = emu ? *emu : util::sysfs_card();
      a.cards.push_back({.kind = table_card.key, .free_gib = table_card.free_gib, .idle_free_gib = table_card.free_gib, .source = Source::card_table});
    }
  }
  return a;
}

}  // namespace xenithium::memory
