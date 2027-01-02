# The gates: xenithium_test(NAME [GPU] [TIMEOUT s] LIBS ...) builds build/xenithium-test-NAME from test_NAME.cpp and
# registers it with ctest under the label host or gpu. scripts/test.sh runs `ctest -L host`, then `-L gpu` when no
# other process holds the cards. A new gate = one line here.

# ---- host --------------------------------------------------------------------------------------------------------------
xenithium_test(settings LIBS xenithium_model)  # the settings catalog: entries, bindings, rules, the resolver, the snapshot, the docs tables
# every shipped preset: each key a setting of the catalog, each value one its arch takes
add_test(NAME settings-presets COMMAND xenithium-settings lint-presets WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(settings-presets PROPERTIES LABELS host TIMEOUT 60)
# `check FILE` names a key that is not a setting of this build, as the server's start does
add_test(NAME settings-check-unknown-key COMMAND xenithium-settings check tests/data/settings_unknown_key.env
         WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(settings-check-unknown-key PROPERTIES LABELS host TIMEOUT 60
                     PASS_REGULAR_EXPRESSION "settings_unknown_key.env:2: XEN_NOT_A_SETTING is not a setting of this build")
xenithium_test(model LIBS xenithium_model)  # checkpoint parsing (synthetic shards + the real model when present)
xenithium_test(qwen3-tts-codec LIBS xenithium_model)  # Qwen3-TTS codec decoder host reference vs the reference's decode, stage by stage
target_compile_definitions(xenithium-test-qwen3-tts-codec PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # tests/data golden
xenithium_test(qwen3-tts-speech LIBS xenithium_model)  # Qwen3-TTS talker + code predictor host reference vs the reference's greedy generation
target_compile_definitions(xenithium-test-qwen3-tts-speech PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # tests/data golden
xenithium_test(qwen3-tts-sampling LIBS xenithium_model)  # Qwen3-TTS prompt-row tokens, code-0 rules, the code predictor's sampler
# Qwen3-TTS on the card: the arch's ops vs their host references, the talker + code predictor teacher-forced vs the host reference, batched == alone, the batch engine through the adapter
xenithium_test(qwen3-tts-model GPU TIMEOUT 600 LIBS xenithium_gpu_engine)
target_compile_definitions(xenithium-test-qwen3-tts-model PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # tests/data golden
# The codec decoder on the card: its ops against their host references, its stages against the reference's decode, the
# chunked waveform against the whole one bit for bit, and the bound
xenithium_test(qwen3-tts-codec-gpu GPU TIMEOUT 900 LIBS xenithium_gpu_engine)
target_compile_definitions(xenithium-test-qwen3-tts-codec-gpu PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # tests/data golden
xenithium_test(muse_glimmer LIBS xenithium_model)  # muse_glimmer: config parse, layer pattern, arch selection, tensor roles
xenithium_test(muse-math)  # host contract for the Muse math: norms, weightless q/k scale, NEOX RoPE, gate, softcap
xenithium_test(muse-vision LIBS xenithium_model)  # Muse vision config + preprocessing tables (resize, grid embed, windows, rope, merge)
xenithium_test(muse-cpu-kernels LIBS xenithium_pack)  # host CPU kernels: Muse prep / int8-fast attention + packed W4A16 rows / swiglu
xenithium_test(adapter LIBS xenithium_model)  # a PEFT LoRA directory: refusals by name, the qwen35 placement on one and two cards
xenithium_test(dense-layout LIBS xenithium_model)  # a dense plan's slices per card on a synthetic checkpoint: the equal split, span tables, the MLP's columns and their guard
xenithium_test(qsa-host LIBS xenithium_pack)
xenithium_test(pad-groups-host)  # the drafter's segment groups at the context limit
xenithium_test(wires-host)  # qwen38: the error words of the waits between the cards, and the report of one that expired
xenithium_test(flag-seq-host)  # qwen38: the numbers on the prompt path's flag lines, per line
xenithium_test(ple-host LIBS xenithium_model xenithium_quant)
xenithium_test(ocast-host LIBS xenithium_model)  # activation steering: the bundle file, routes, profiles, think exit, loops, the state over drafts and trees
xenithium_test(eval LIBS xenithium_eval Threads::Threads)
xenithium_test(tokenizer LIBS xenithium_text)
target_compile_definitions(xenithium-test-tokenizer PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # tests/data goldens
xenithium_test(han-mask LIBS xenithium_text)  # XENITHIUM_TOKENIZER_MODEL adds a checkpoint's vocabulary
xenithium_test(chat LIBS xenithium_text)
target_compile_definitions(xenithium-test-chat PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # tests/data goldens
xenithium_test(jinja LIBS xenithium_text)
target_compile_definitions(xenithium-test-jinja PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(shared-call-cancel LIBS xenithium_serve)  # a request cancelled inside a shared prefill call: the others keep their answers, no later prompt continues from its slot
xenithium_test(server LIBS xenithium_serve)
xenithium_test(frames LIBS xenithium_serve)  # the batch engine's frame models (speech): frames on the events, batched == alone, refusals
xenithium_test(speech_api LIBS xenithium_serve)  # POST /v1/audio/speech over a scripted speech engine and a fake hook: WAV / PCM, refusals, failures, a client leaving
xenithium_test(otel-host TIMEOUT 120 LIBS xenithium_serve Threads::Threads)  # request tracing: traceparent, the span, the OTLP bodies, the exporter's queue, the server end to end
target_compile_definitions(xenithium-test-server PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # tests/data/vision
xenithium_test(launch TIMEOUT 120 LIBS xenithium_launch)
target_compile_definitions(xenithium-test-launch PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(console TIMEOUT 180 LIBS xenithium_console)  # the web console: router, access, embedded app, engine proxy, event relay, server lifecycle (a stub engine)
target_compile_definitions(xenithium-test-console PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # config/console.example.env
xenithium_test(console-power TIMEOUT 120 LIBS xenithium_console)  # the console's power and cost: counters (wraparound), split by loop phase, quarter hours, day rollover, energy log, tariff, budget alert (a fake hwmon / RAPL tree)
xenithium_test(console-keys TIMEOUT 120 LIBS xenithium_console)  # the console's API keys: keys.json the server parses and accepts, names, require / last-key rules, the admin token
xenithium_test(console-settings TIMEOUT 120 LIBS xenithium_console)  # the console's catalogue, settings files with versions and undo, plan, presets (a stub plan)
xenithium_test(console-bench TIMEOUT 600 LIBS xenithium_console)  # the console's benchmarks and Lab: specs, presets, run files with import / export, bands, runs and experiments against a stub engine (relaunch and restore, the busy lease, cancel)
xenithium_test(bench-config TIMEOUT 60 LIBS xenithium_console)  # the server settings a bench run records: GET /xenithium/v1/config with the run's key, skipped without it; format and server_config in the run file (a stub server)
xenithium_test(models-script TIMEOUT 120 LIBS xenithium_launch)  # scripts/download-model.sh: the rejections, the folder it picks, the git-LFS refusal (a stub git, no network)
target_compile_definitions(xenithium-test-models-script PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(containers-script TIMEOUT 120 LIBS xenithium_launch)  # scripts/containers.sh and its callers: other containers refused, unseen ones never read as none (a stub docker)
target_compile_definitions(xenithium-test-containers-script PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(docker-health TIMEOUT 120 LIBS xenithium_launch)  # docker/healthcheck.sh: /health at the address the settings file gives the server (a stub curl)
# the dry run is the server's own --print-command: the sandbox links the built server
target_compile_definitions(xenithium-test-docker-health PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}" XEN_SERVER_BINARY="$<TARGET_FILE:xenithium-server>")
add_dependencies(xenithium-test-docker-health xenithium-server)
xenithium_test(bench LIBS xenithium_bench)  # the benchmark tool: decoders, corpus pin, suites, run file, a local endpoint end to end
xenithium_test(quant-host LIBS xenithium_quant xenithium_model)  # + the qwen38 MTP layer's load-time RTN (== the bake's)
xenithium_test(route-record LIBS xenithium_model)  # the hot-expert ranking recorded while serving
xenithium_test(placement LIBS xenithium_model)  # the live expert exchange's policy
xenithium_test(expert-cache LIBS xenithium_model)  # the decode expert cache's policy
xenithium_test(moe-cpu-host LIBS xenithium_pack)  # the decode MoE's CPU path (ISAs bit-equal, reference, pool; the two halves and uneven spans)
xenithium_test(tp-blob LIBS xenithium_pack)  # a card's span of the expert columns: legality, scale rows, the int4 and FP8 per-card blobs tile the expert
xenithium_test(cards LIBS xenithium_util)  # the Battlemage card table (B70 / B65 / B60 / B50), identification, XEN_EMU_CARD
xenithium_test(card-spans LIBS xenithium_util)  # one span per card from the cards' weights; the rows of a two-card call
xenithium_test(sha256 LIBS xenithium_util)  # SHA-256: the FIPS example digests, split feeds, the constant-time compare
xenithium_test(backoff LIBS xenithium_util)  # the wrong-token backoff of the console and the server: free tries, growth, cap, memory, client cap
xenithium_test(workers LIBS xenithium_util)  # host worker threads: every item once, shared callers, a throwing range, start / stop
xenithium_test(wav LIBS xenithium_util)  # the WAV / PCM writer: header fields, sample rounding and clamping
# the fatal-error reports' stack traces: own frames to function + file:line from a DWARF 4 and a DWARF 5 unit, damaged
# line tables and ELF files, the crash and uncaught-exception reports end to end in child processes
xenithium_test(stack-trace LIBS xenithium_util)
target_sources(xenithium-test-stack-trace PRIVATE stack_trace_dwarf5.cpp)
set_source_files_properties(test_stack_trace.cpp PROPERTIES COMPILE_OPTIONS -fdebug-default-version=4)
set_source_files_properties(stack_trace_dwarf5.cpp PROPERTIES COMPILE_OPTIONS -fdebug-default-version=5)
xenithium_test(memory LIBS xenithium_memory)  # the memory calculator: pools, hot experts, host RAM, findings, JSON, words
# read_available's card choice against a stand-in libze_loader.so.1 (found before the system's by LD_LIBRARY_PATH)
add_library(xenithium-fake-ze-loader SHARED fake_ze_loader.cpp)
xenithium_host(xenithium-fake-ze-loader)
set_target_properties(xenithium-fake-ze-loader PROPERTIES OUTPUT_NAME ze_loader VERSION 1 SOVERSION 1
                      LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/fake_ze)
xenithium_test(available-cards LIBS xenithium_memory)  # the free-VRAM read takes the server's cards, not sysman's first by index
add_dependencies(xenithium-test-available-cards xenithium-fake-ze-loader)
set_tests_properties(available-cards PROPERTIES ENVIRONMENT_MODIFICATION "LD_LIBRARY_PATH=path_list_prepend:${CMAKE_CURRENT_BINARY_DIR}/fake_ze")
xenithium_test(launch-shapes LIBS xenithium_util)  # the launch-shape choices by launch profile; which shipped W4 launches a B70 packs
xenithium_test(image LIBS xenithium_util)  # data URLs, the PNG / JPEG decoders vs the reference's pixels (one thread and several), every PNG row filter, EXIF offsets, the inflate output cap
target_compile_definitions(xenithium-test-image PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(prefix-disk LIBS xenithium_serve)  # the prefix cache disk tier: matching, locking, caps, max age
xenithium_test(http LIBS xenithium_serve)  # the HTTP request parser: body framing, the body limit near 2^64, Content-Length with chunked
xenithium_test(prefix-marks LIBS xenithium_serve)  # a snapshot store full of turn marks still keeps how far a long prompt was read
xenithium_test(http-client TIMEOUT 120 LIBS xenithium_util Threads::Threads)  # util/http's request(): its timeout ends a connect and a send that would hang
xenithium_test(fetch LIBS xenithium_util Threads::Threads)  # media URLs (http, https via dlopen'd OpenSSL)
target_compile_definitions(xenithium-test-fetch PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(video-host LIBS xenithium_model xenithium_text)  # video sampling / sizing / pixels / tokens vs the reference, the ffmpeg frame source
target_compile_definitions(xenithium-test-video-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(vision-host LIBS xenithium_model)  # the image processor (resize, patches, tables) vs the reference; one thread == several
target_compile_definitions(xenithium-test-vision-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(host-vit LIBS xenithium_model)  # the vision tower on the CPU: the same bits over instruction sets and work splits, a small tower against fp64
xenithium_test(nemochonk-vision-host LIBS xenithium_model)  # NemoChonk's Pixtral config, sizing, OpenCV INTER_AREA pixels, patches, RoPE, markers
target_compile_definitions(xenithium-test-nemochonk-vision-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# ---- gpu ---------------------------------------------------------------------------------------------------------------
xenithium_test(l0 GPU TIMEOUT 120 LIBS xenithium_rt)
xenithium_test(kernels GPU LIBS xenithium_kernels)
xenithium_test(nemochonk-topk GPU LIBS xenithium_arch)
xenithium_test(nemochonk-prefill GPU LIBS xenithium_arch)  # the prompt kernels vs the ones decode runs
xenithium_test(nemochonk-vision GPU TIMEOUT 900 LIBS xenithium_arch)
xenithium_test(w4kn GPU LIBS xenithium_kernels)  # onednn-refactor: the kn-layout decode GEMM vs w4a16_gemm_rows
xenithium_test(head GPU LIBS xenithium_kernels)
xenithium_test(moe GPU LIBS xenithium_kernels)
xenithium_test(moe-fp8 GPU TIMEOUT 900 LIBS xenithium_kernels xenithium_model)  # FP8 E4M3 expert kernels bit-exact vs fp8_gate_up_ref / fp8_down_ref; the block on synthetic and (XEN_FP8_CKPT) real experts
xenithium_test(hc-steer GPU LIBS xenithium_kernels)  # activation steering of the streams against a double reference; unsteered rows bit for bit
xenithium_test(gdn GPU LIBS xenithium_kernels)
xenithium_test(qsa GPU TIMEOUT 600 LIBS xenithium_kernels)
# Real trained weights and both reserved B60s are required; not a default ctest.
add_executable(xenithium-check-trained-qsa-storage check_trained_qsa_storage.cpp)
xenithium_sycl(xenithium-check-trained-qsa-storage)
target_link_libraries(xenithium-check-trained-qsa-storage PRIVATE xenithium_arch)
# XRV replay of the trained QSA decode score stage: the FMA reference vs the XMX scorer (XEN_QSA_XMX_SCORE) on fixed inputs,
# timing + top-512 identity against an fp64 CPU reference (exit 1 on a selection mismatch beyond near ties). Not a default ctest.
add_executable(xenithium-xrv-qsa-trained-score xrv_qsa_trained_score.cpp)
xenithium_sycl(xenithium-xrv-qsa-trained-score)
target_link_libraries(xenithium-xrv-qsa-trained-score PRIVATE xenithium_kernels)
xenithium_test(gqa GPU LIBS xenithium_kernels)
xenithium_test(tqsa-accept GPU LIBS xenithium_kernels)  # XEN_ACCEPT_BATCH: batched == per-segment accept, byte for byte
xenithium_test(gqa-muse-select GPU TIMEOUT 600 LIBS xenithium_kernels)  # page-selected prefill at 16 q heads per kv head: bounds, sets, recent window, every page == dense
xenithium_test(muse-page-select GPU LIBS xenithium_kernels)  # opens no device (SYCL headers only): that prefill's page budget at every depth, its setting's text, the page sets' bytes
set_tests_properties(muse-page-select PROPERTIES LABELS host)
xenithium_test(gqa128 GPU TIMEOUT 600 LIBS xenithium_kernels)
xenithium_test(gqa-flint GPU TIMEOUT 600 LIBS xenithium_kernels)
xenithium_test(moe-aff GPU TIMEOUT 600 LIBS xenithium_kernels)
xenithium_test(dflash GPU LIBS xenithium_kernels)
xenithium_test(ple GPU LIBS xenithium_kernels)
xenithium_test(slot-attn GPU LIBS xenithium_kernels)  # slot_attn (Qwen3 q / k norm, rope, per-slot KV) prep + attention vs the host references, bit for bit
xenithium_test(lora GPU LIBS xenithium_arch)  # LoRA deltas: lora_apply vs the host reference through the loaded adapter, zero-adapter invariance, the guards
xenithium_test(qwen38-vram GPU LIBS xenithium_arch)  # the one-card fetch's sizing and buffers, the reads histogram's readers (no card needed; the arch library's SYCL headers)
xenithium_test(wire GPU LIBS xenithium_kernels)  # the two-card sums' bits for every row count and slot width
xenithium_test(kv-copy GPU LIBS xenithium_kernels)  # paged KV checkpoint pack/unpack vs the exact host reference
xenithium_test(rows16 GPU LIBS xenithium_kernels)  # the 16-row kernel shape keeps every row's bits
xenithium_test(vision GPU TIMEOUT 900 LIBS xenithium_arch)  # the encoder kernels + the vision tower vs the reference
target_compile_definitions(xenithium-test-vision PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(vision-model GPU TIMEOUT 900 LIBS xenithium_arch xenithium_text)  # the 27B's M-RoPE (decode == prefill after images, snapshots)
target_compile_definitions(xenithium-test-vision-model PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(autoround GPU LIBS xenithium_quant_gpu xenithium_quant)
