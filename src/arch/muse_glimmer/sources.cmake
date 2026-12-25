# muse_glimmer: Muse Glimmer 1.5 30B. HOST: config, classification, validation, budget, dense plan and the
# Muse-only preprocessing tables. DEVICE: the Muse-only card ops (kernels.cpp), the 50-block tower loader /
# encode (vision_tower.cpp) and the image-row store (vision_store.cpp). The tower's shared ops are reused from
# src/kernels/encoder/vit.{cpp,onednn.cpp}; the card sources live here because they are Muse-only and are compiled
# into xenithium_arch by this arch's source list (the src/kernels families are arch-neutral).
xenithium_arch_sources(
  HOST   config.cpp arch.cpp settings.cpp vision.cpp
  DEVICE kernels.cpp vision_tower.cpp vision_store.cpp)
