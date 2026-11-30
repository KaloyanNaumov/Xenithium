# deepseek41: DeepSeek-V4.1-Flash (CSA attention, 384-expert MoE with GGUF IQ experts, mHC with a lagged collapse, n-gram
# table; TP2). The arch module only, so far.
xenithium_arch_sources(
  HOST   arch.cpp engram_table.cpp)
