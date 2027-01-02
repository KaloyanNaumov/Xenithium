# common: code shared by several archs' runtimes.
xenithium_arch_sources(
  HOST   dflash_plan.cpp dspine_head.cpp
  DEVICE head_cands.cpp token_deny.cpp vision.cpp image_store.cpp lm_mat.cpp dflash.cpp)
