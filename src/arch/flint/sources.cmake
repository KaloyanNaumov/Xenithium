# flint: Recursive Flint INT4: the arch module and its MoE block; its runtime is qwen35's.
xenithium_arch_sources(
  HOST   arch.cpp settings.cpp
  DEVICE moe.cpp)
