# inkling2: Inkling 2 Mini (inkling2_loop, 48 visits over 24 layers, NVFP4 / Q8_0 SiTU experts, relative attention; one card) from a .basalt pack.
xenithium_arch_sources(
  HOST   arch.cpp weights.cpp
  DEVICE model.cpp dspark.cpp dspark_hook.cpp
  SERVE  step_model.cpp serve.cpp)
