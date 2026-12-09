# deepseek41: DeepSeek-V4.1-Flash (CSA attention, 384-expert MoE with GGUF IQ experts, mHC with a lagged collapse, n-gram
# table; TP2): the arch module and the device model.
xenithium_arch_sources(
  HOST   arch.cpp)

# The device model needs the parts' kernels. Until each one is in the tree, the model is not built (the arch module is):
# the n-gram table and block (part E), the route mode sqrt_softplus_norm (part G). The device attention (parts A1 and
# A2: csa.cpp, csa_index.cpp) is optional: without it the model runs the host reference (ModelOptions::host_attention).
# Remove these checks when every part is merged.
set(_ds_dir ${CMAKE_CURRENT_LIST_DIR})
set(_ds_src ${_ds_dir}/../..)
set(_ds_inc ${_ds_dir}/../../../include/xenithium)
file(STRINGS ${_ds_inc}/kernels/moe/moe.hpp _ds_route REGEX "sqrt_softplus_norm")
if(EXISTS ${_ds_dir}/engram_table.cpp AND EXISTS ${_ds_inc}/kernels/embed/engram.hpp AND _ds_route)
  xenithium_arch_sources(
    HOST   engram_table.cpp
    DEVICE layers.cpp head.cpp moe.cpp attn_host.cpp model.cpp model_group.cpp)
  if(EXISTS ${_ds_inc}/arch/common/exchange.hpp)  # part R's backend uses the live exchange (part X)
    xenithium_arch_sources(SERVE serve.cpp)
  endif()
  if(EXISTS ${_ds_src}/kernels/attention/csa.cpp AND EXISTS ${_ds_src}/kernels/attention/csa_index.cpp)
    set_source_files_properties(${_ds_dir}/layers.cpp ${_ds_dir}/model.cpp ${_ds_dir}/model_group.cpp PROPERTIES COMPILE_DEFINITIONS XEN_DS_DEVICE_CSA=1)
  endif()
else()
  message(STATUS "deepseek41: the device model is not built yet (it waits for engram_table.cpp, engram.hpp and the route mode sqrt_softplus_norm)")
endif()
