# glm53: GLM-5.3-Flash (KDA + MLA/DSA, 288-expert MoE with GGUF IQ experts, mHC; TP2): the arch module and the device model.
xenithium_arch_sources(
  HOST   arch.cpp mtp_host.cpp
  DEVICE layers.cpp head.cpp ffn.cpp moe.cpp model.cpp model_group.cpp mtp_drafter.cpp
  SERVE  step_model.cpp serve.cpp)
