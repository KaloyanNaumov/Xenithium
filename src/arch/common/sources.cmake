# common: code shared by several archs' runtimes.
xenithium_arch_sources(
  HOST   dflash_plan.cpp dspine_head.cpp exchange_score.cpp iq_stripe.cpp
  DEVICE head_cands.cpp token_deny.cpp vision.cpp image_store.cpp lm_mat.cpp dflash.cpp iq_expert_store.cpp exchange.cpp)
