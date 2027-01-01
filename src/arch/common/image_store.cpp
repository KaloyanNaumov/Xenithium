// Xenithium · the image store's parts that do not depend on the tower (image_store.hpp).
#include "xenithium/arch/common/image_store.hpp"

#include <cstdio>
#include <format>
#include <string>

#include "xenithium/kernels/encoder/vit.hpp"

namespace xenithium::arch::image_rows {

void EncodeLog::add(const ImageFacts &f, const util::ImageHostMs &h, const EncodeTimes &t) {
  ++(f.video ? frames : images);
  patches += f.patches, tokens += f.tokens;
  width = f.width, height = f.height;
  times += t;
  host += h;
}

void EncodeLog::print() const {
  std::string what;  // "1 image of 4096x3072 px", "6 images", "2 images + 64 video frames"
  if (images == 1 && frames == 0) what = std::format("1 image of {}x{} px", width, height);
  else if (images > 0) what = std::format("{} images", images);
  if (frames > 0) what += std::format("{}{} video frames", what.empty() ? "" : " + ", frames);
  const EncodeTimes &t = times;
  std::string where = t.cpu_threads > 0 ? std::format("on the host CPU ({} threads)", t.cpu_threads)
                      : t.cards == 1    ? "on 1 card" : std::format("on {} cards (k / v rows between them {:.1f}, merged rows to every card {:.1f})", t.cards, t.exchange_ms, t.gather_ms);
  if (at_once > 1) where += std::format(", {} images at once", at_once);
  const std::string in_parts = parts > 1 ? std::format(" in {} parts", parts) : "";
  const util::ImageHostMs &h = host;
  std::fprintf(stderr, "%s\n",
               std::format("vision: encoded {} ({} patches -> {} tokens) in {:.1f} ms{} {}; oneDNN builds {:.1f} of it; on the host before: {:.1f} ms "
                           "(fetch {:.1f}, decode {:.1f}, resize {:.1f}, patchify {:.1f}, hash {:.1f})",
                           what, patches, tokens, wall_ms, in_parts, where, build_ms, h.total_ms(), h.fetch_ms, h.decode_ms, h.resize_ms, h.patchify_ms, h.hash_ms)
                   .c_str());
  if (!t.op_ms) return;
  std::string ops;  // "upload 1.2, embed 3.4, ..."
  for (size_t i = 0; i < kTowerOps; ++i) ops += std::format("{}{} {:.1f}", i ? ", " : "", tower_op_name(static_cast<TowerOp>(i)), (*t.op_ms)[i]);
  std::fprintf(stderr, "vision: encode profile, ms per op kind (a wait after every op): %s\n", ops.c_str());
}

int64_t first_fit(std::vector<std::pair<int64_t, int>> held, int64_t rows, int tokens) {
  std::ranges::sort(held);
  int64_t at = 0;
  for (const auto &[row, n] : held) {
    if (row - at >= tokens) return at;
    at = std::max(at, row + n);
  }
  return rows - at >= tokens ? at : -1;
}

std::vector<void *> alloc_pools(Fabric &fab, size_t bytes) {
  std::vector<void *> pools;
  for (size_t c = 0; c < fab.size(); ++c) {  // every card's embedding gather reads the rows
    void *p = fab.alloc(c, bytes);
    if (!p) {
      release_pools(fab, pools);  // the store's destructor does not run for a constructor that throws
      throw std::runtime_error("image store: out of device memory for the image rows on card " + std::to_string(c));
    }
    pools.push_back(p);
  }
  // the tower's cards copy the merged rows into every card's pool: mapped for them now, not at the first image
  if (fab.size() > 1)
    for (size_t c = 0; c < fab.size(); ++c) fab.ready_for_peer_copies(c, pools[c]);
  return pools;
}

void release_pools(Fabric &fab, const std::vector<void *> &pools) {
  for (size_t c = 0; c < pools.size(); ++c) fab.compute(c).wait();
  for (void *p : pools) fab.release(p);
}

double kernel_build_ms() { return kernels::vit_build_totals().ms; }

void warn_unheld(int32_t id) { std::fprintf(stderr, "vision: token %d names no held image: fed as the image token (warned once)\n", id); }

}  // namespace xenithium::arch::image_rows
