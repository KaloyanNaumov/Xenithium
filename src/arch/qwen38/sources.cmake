# qwen38: Qwen3.8 Flash-Next (MoE + Gated DeltaNet + QSA + PLE + HC; TP2 + EP2).
xenithium_arch_sources(
  HOST   arch.cpp settings.cpp experts.cpp ple_table.cpp ple_read_ahead.cpp mtp.cpp
  DEVICE expert_store.cpp head.cpp hc.cpp moe.cpp gdn.cpp qsa.cpp ple.cpp model.cpp expert_cache.cpp expert_stats.cpp expert_verify.cpp runtime_vram.cpp
         drafter.cpp prefill.cpp kv_tier.cpp prefix.cpp prefix_disk.cpp kv_spill.cpp runtime_control.cpp steer.cpp v_mean.cpp wires.cpp
  SERVE  step_model.cpp serve.cpp)
