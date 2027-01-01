// Xenithium · the image store by name, for headers that only hold a pointer to one (image_store.hpp has the store).
// An arch with its own tower names its store beside that tower (`using XStore = ImageStore<XTower>;`).
#pragma once

#include <cstdint>

namespace xenithium::arch {

// Why ImageStore::add refused an image: it can never fit this server (not a valid grid, more patches than the tower
// takes or more tokens than all the image rows), or it cannot be held now (every row is held by running requests, or
// the image ids ran out until a restart).
enum class ImageRefusal : uint8_t { never_fits, not_now };

template <class Tower>
class ImageStore;

class VisionEncoder;
using VisionStore = ImageStore<VisionEncoder>;  // the Qwen3-VL-family tower's (common/vision.hpp)

}  // namespace xenithium::arch