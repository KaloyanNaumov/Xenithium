// Xenithium · a stand-in libze_loader.so.1 for the available-cards gate: four B70 at 0a..0d, the middle pair held.
// Sysman lists all four; the Level Zero device list is the ones XEN_FAKE_AFFINITY names (as ZE_AFFINITY_MASK would).
#include <level_zero/ze_api.h>
#include <level_zero/zes_api.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr uint32_t kCards = 4;
constexpr double kFreeGib[kCards] = {31.85, 0.08, 0.09, 31.80};
constexpr double kGib = 1073741824.0;

// A handle is the card's number plus one.
template <class H>
H handle(uint32_t card) {
  return reinterpret_cast<H>(static_cast<uintptr_t>(card) + 1);
}
template <class H>
uint32_t card_of(H h) {
  return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(h) - 1);
}

template <class H>
ze_result_t list(uint32_t *count, H *out, const uint32_t *cards, uint32_t n) {
  if (out)
    for (uint32_t i = 0; i < n && i < *count; ++i) out[i] = handle<H>(cards[i]);
  else
    *count = n;
  return ZE_RESULT_SUCCESS;
}

// XEN_FAKE_AFFINITY="0,3": the devices in that order; unset: all four
uint32_t visible(uint32_t *cards) {
  const char *mask = std::getenv("XEN_FAKE_AFFINITY");
  if (!mask) mask = "0,1,2,3";
  uint32_t n = 0;
  for (const char *p = mask; *p && n < kCards; ++p)
    if (*p >= '0' && *p <= '3') cards[n++] = static_cast<uint32_t>(*p - '0');
  return n;
}

}  // namespace

extern "C" {

ze_result_t zeInit(ze_init_flags_t) { return ZE_RESULT_SUCCESS; }
ze_result_t zeDriverGet(uint32_t *count, ze_driver_handle_t *out) {
  const uint32_t one[1] = {0};
  return list(count, out, one, 1);
}
ze_result_t zeDeviceGet(ze_driver_handle_t, uint32_t *count, ze_device_handle_t *out) {
  uint32_t cards[kCards];
  const uint32_t n = visible(cards);
  return list(count, out, cards, n);
}
ze_result_t zeDevicePciGetPropertiesExt(ze_device_handle_t d, ze_pci_ext_properties_t *p) {
  p->address = {.domain = 0, .bus = 0x0a + card_of(d), .device = 0, .function = 0};
  return ZE_RESULT_SUCCESS;
}

ze_result_t zesInit(zes_init_flags_t) { return ZE_RESULT_SUCCESS; }
ze_result_t zesDriverGet(uint32_t *count, zes_driver_handle_t *out) {
  const uint32_t one[1] = {0};
  return list(count, out, one, 1);
}
ze_result_t zesDeviceGet(zes_driver_handle_t, uint32_t *count, zes_device_handle_t *out) {
  const uint32_t all[kCards] = {0, 1, 2, 3};
  return list(count, out, all, kCards);
}
ze_result_t zesDeviceGetProperties(zes_device_handle_t, zes_device_properties_t *p) {
  p->core.deviceId = 0xe223;  // B70
  return ZE_RESULT_SUCCESS;
}
ze_result_t zesDevicePciGetProperties(zes_device_handle_t d, zes_pci_properties_t *p) {
  p->address = {.domain = 0, .bus = 0x0a + card_of(d), .device = 0, .function = 0};
  return ZE_RESULT_SUCCESS;
}
ze_result_t zesDeviceEnumMemoryModules(zes_device_handle_t d, uint32_t *count, zes_mem_handle_t *out) {
  const uint32_t one[1] = {card_of(d)};
  return list(count, out, one, 1);
}
ze_result_t zesMemoryGetProperties(zes_mem_handle_t, zes_mem_properties_t *p) {
  p->location = ZES_MEM_LOC_DEVICE;
  return ZE_RESULT_SUCCESS;
}
ze_result_t zesMemoryGetState(zes_mem_handle_t m, zes_mem_state_t *s) {
  s->size = static_cast<uint64_t>(32.0 * kGib);
  s->free = static_cast<uint64_t>(kFreeGib[card_of(m)] * kGib);
  return ZE_RESULT_SUCCESS;
}

}  // extern "C"
