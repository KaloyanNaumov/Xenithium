// Xenithium · what an image encode reports, for every vision tower: where its wall time went (EncodeTimes) and the
// tower's ops by kind for a profile's split.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace xenithium::arch {

// The tower's ops by kind, for the profile's split of an encode (exchange: the k / v rows the cards copy to each other
// in every block; gather: the merged rows each card copies to every other card's image rows).
enum class TowerOp : uint8_t { upload, embed, norm, qkv, rope, exchange, attention, proj, mlp, merger, gather };
inline constexpr size_t kTowerOps = static_cast<size_t>(TowerOp::gather) + 1;
[[nodiscard]] std::string_view tower_op_name(TowerOp op);

// Where one encode's wall time went, by the host clock. Always measured, with no wait the encode does not need anyway:
// exchange_ms sums the waits for the copies of the k / v rows between the cards (each wait starts once every card has
// written its own rows, so it times the copies alone), gather_ms is the wait for the merged rows' copies to every
// card. build_ms is the host time oneDNN spent building kernels for a new image size. An encode in parts
// (encode_advance) sums its parts' times: what other work ran between them is not in total_ms. Images encoded at once
// (on other cards) each count the wall time of the parts they ran in, so their totals overlap.
struct EncodeTimes {
  double total_ms = 0;
  int cards = 0;  // the cards the image's rows were split over (the most over a sum of encodes); 0 for an encode on the host CPU
  bool host = false;  // the encode ran on the host CPU (kernels/encoder/vit_host.hpp)
  int threads = 0;    // its threads
  int parts = 0;  // the calls it ran in (1: whole)
  double exchange_ms = 0;
  double gather_ms = 0;
  double build_ms = 0;
  // Profiling only (VisionTowerOptions::profile): the wall time per op kind, from a host wait after every op. The
  // waits keep the host from queueing ahead and run the cards one after another, so a profiled encode is slower than
  // an unprofiled one.
  std::optional<std::array<double, kTowerOps>> op_ms{};
  EncodeTimes &operator+=(const EncodeTimes &o);
};

}  // namespace xenithium::arch
