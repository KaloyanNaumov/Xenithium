# qwen3_tts: Qwen3-TTS 12 Hz text to speech. HOST: the typed config (talker, code predictor, codec decoder),
# classification, validation of both checkpoints, the byte budget and the dense plan; the voice-design prompt; the host
# references of the talker + code predictor (speech_ref.cpp) and of the codec decoder (codec_ref.cpp), the frame's
# code rules and the code pick's reference (sampling.cpp). DEVICE: the talker + code predictor on one card (model.cpp),
# the code picks (code_pick.cpp), the codec decoder on one card (codec.cpp) and the arch's own card ops with their host
# references (device_ops.cpp, codec_ops.cpp). SERVE: the batch engine's frame model (step_model.cpp), the speech hook
# (speech_hook.cpp: the prompt and the decoder's thread) and the backend (serve.cpp).
xenithium_arch_sources(
  HOST   config.cpp arch.cpp settings.cpp prompt.cpp sampling.cpp speech_ref.cpp codec_ref.cpp
  DEVICE model.cpp device_ops.cpp code_pick.cpp codec_ops.cpp codec_conv_bf16.cpp codec.cpp
  SERVE  step_model.cpp speech_hook.cpp serve.cpp)
# device_ops.cpp, code_pick.cpp and codec_ops.cpp match host references bit for bit: IEEE fp32 on both sides (no
# contraction, no reassociation), so an op's bits are its reference's. Each also turns contraction off in its source
# (`#pragma clang fp contract(off)`): -fp-model=precise alone lets the front end fuse `a * b + c`.
set_source_files_properties(${_xen_arch_dir}/device_ops.cpp PROPERTIES COMPILE_OPTIONS "-fp-model=precise")
set_source_files_properties(${_xen_arch_dir}/code_pick.cpp PROPERTIES COMPILE_OPTIONS "-fp-model=precise")
set_source_files_properties(${_xen_arch_dir}/codec_ops.cpp PROPERTIES COMPILE_OPTIONS "-fp-model=precise")
