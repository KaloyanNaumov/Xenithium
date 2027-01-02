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
xenithium_test(mla-host LIBS xenithium_pack xenithium_util)
xenithium_test(csa-host TIMEOUT 1800 LIBS xenithium_model)  # DeepSeek-V4.1 CSA reference (+ llama.cpp dumps of a 6-layer test model when present)
xenithium_test(wires-host)  # qwen38: the error words of the waits between the cards, and the report of one that expired
xenithium_test(flag-seq-host)  # qwen38: the numbers on the prompt path's flag lines, per line
xenithium_test(pad-groups-host)  # the drafter's segment groups at the context limit
xenithium_test(pf-merge-host)  # qwen38: the plan of a prompt call for several sequences
xenithium_test(ple-host LIBS xenithium_model xenithium_quant)
xenithium_test(ocast-host LIBS xenithium_model)  # activation steering: the bundle file, routes, profiles, think exit, loops, the state over drafts and trees
xenithium_test(graph-room-host)  # the graph cache room policy and the recording fallback (a failed recording drops all, retries once, then the pass runs without a graph), no card
xenithium_test(kv-sizing LIBS xenithium_model xenithium_rt)  # the extensible KV pool: sizing under --gpu-memory-utilization from scripted free memory, the override, the usage accounting, vLLM's boot line and vllm:cache_config_info, the virtual memory region (host backend), the page pool growing in place
xenithium_test(kv-resize-host TIMEOUT 120 LIBS xenithium_serve xenithium_model xenithium_rt)  # the extensible KV pool the vLLM way: util 1.0 sizing on a TP2 card (KV lending is not an input), the resize plan, KvPages::shrink, VmmRegion::release over whole chunks, the lend layout cut again for a moved pool, the grow / shrink protocol over the real pieces, BatchEngine::kv_resize between steps over a stub model with a real page pool
# the vision tower on the host CPU (--vision-tower host): oneDNN's CPU engine, fp32, against the exact tower and the cards' bf16 pipeline. oneDNN here
# runs its CPU engine on a SYCL CPU device, and its startup hangs without /proc and /sys (the build chroot has neither): the gate skips there, before the
# binary starts.
add_executable(xenithium-test-vision-tower-cpu test_vision_tower_cpu.cpp)
xenithium_host(xenithium-test-vision-tower-cpu)
target_link_libraries(xenithium-test-vision-tower-cpu PRIVATE xenithium_pack xenithium_kernels_xl)
target_include_directories(xenithium-test-vision-tower-cpu PRIVATE ${XENITHIUM_DNNL_INCLUDE})
add_test(NAME vision-tower-cpu COMMAND sh -c "if [ -e /proc/cpuinfo ] && [ -d /sys/devices/system/cpu/cpu0/topology ]; then exec $<TARGET_FILE:xenithium-test-vision-tower-cpu>; fi; echo '[SKIP] no /proc or /sys'"
         WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(vision-tower-cpu PROPERTIES LABELS host TIMEOUT 300)
xenithium_test(vision-tower-host TIMEOUT 120 LIBS xenithium_serve xenithium_model xenithium_rt)  # the vision tower's placement (--vision-tower dynamic): core::TowerPlacement over counters (promote on an image prompt, the idle release, the KV pool's room taken and given back, the hold-off, a failed upload, the setters), BatchEngine over a stub model with a real page pool and a VRAM ledger (image prompts wait and are served, a pool held by running requests, the streams beside, a request during an upload, a fixed pool)
xenithium_test(kv-spill-host LIBS xenithium_model)  # the KV offload store: save -> give up RAM -> byte-identical reload, the byte cap, the atomic .tmp + fsync + rename write, a restart over the directory
xenithium_test(kv-spill-async-host LIBS xenithium_model Threads::Threads)  # the batched KV-image copy plan, the slice-by-8 CRC, the background record writer, the persisted index
xenithium_test(kv-nvme-async-host LIBS xenithium_model Threads::Threads)  # the NVMe tier's I/O off the engine thread: staged demotion with a reload of a record in flight, backpressure drops, read-ahead on reader threads, a crash mid-write, chunk tasks on several writer threads, striped directories, the four combinations
xenithium_test(kv-cpu-tier-host LIBS xenithium_model)  # the CPU primary tier's store (a pool of pinned host memory): a record across slot edges reloads byte-identical, oldest-written eviction with a record and its companion together, a record being read is not a victim, vLLM's occupancy and eviction numbers, the fs tier behind it (demotion, reload from the file, the cap on files only)
xenithium_test(kv-async-save-host LIBS xenithium_model Threads::Threads)  # a slot's KV image saved to the CPU tier by a worker: byte-identical to the synchronous record, nothing visible before the commit, eviction around the in-flight record, cancel / companion gone / device error / exception, pages returned block by block (KvPages::hold)
xenithium_test(row-reader-host LIBS xenithium_model)  # RowReader's residency: the table mapped from its files, the refusals that say why (temp shards)
xenithium_test(row-cache-host LIBS xenithium_model)  # RowCache: the byte-capped CLOCK row cache over temp shards: bytes, hit / miss / eviction counts, the cap, the refusals that say why
xenithium_test(engram-host LIBS xenithium_model)  # DeepSeek-V4.1 n-gram table: ids, IQ4_NL rows vs gguf-py, direct reads (skips without the model)
target_compile_definitions(xenithium-test-engram-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(eval LIBS xenithium_eval Threads::Threads)
xenithium_test(tokenizer LIBS xenithium_text)
target_compile_definitions(xenithium-test-tokenizer PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # tests/data goldens
xenithium_test(han-mask LIBS xenithium_text)  # XENITHIUM_TOKENIZER_MODEL adds a checkpoint's vocabulary
xenithium_test(chat LIBS xenithium_text)
xenithium_test(han-gate LIBS xenithium_text)  # when a request gets the Han mask: its flag, the server default, the auto rule over the user's own words
target_compile_definitions(xenithium-test-chat PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # tests/data goldens
xenithium_test(jinja LIBS xenithium_text)
target_compile_definitions(xenithium-test-jinja PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(shared-call-cancel LIBS xenithium_serve)  # a request cancelled inside a shared prefill call: the others keep their answers, no later prompt continues from its slot
xenithium_test(server LIBS xenithium_serve)
xenithium_test(thinking-budget-host TIMEOUT 120 LIBS xenithium_serve xenithium_settings xenithium_text)  # the thinking budget: the cutoff closes a runaway reasoning block with the encoded --thinking-end-str, drops its pending drafts, keeps the KV state consistent; a request's own thinking_token_budget; the catalog's settings
xenithium_test(thinking-effort-host TIMEOUT 120 LIBS xenithium_serve)  # the per-effort budget table, the reasoning.effort alias, thinking_token_budget as vLLM validates it, --thinking-budget-table text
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
xenithium_test(mhc-host LIBS xenithium_model)  # GLM-5.3 mHC reference vs the golden llama.cpp states (skips without them)
xenithium_test(gguf-host LIBS xenithium_model)  # GGUF reader, dense decoders vs gguf-py
xenithium_test(route-record LIBS xenithium_model)  # the hot-expert ranking recorded while serving
xenithium_test(placement LIBS xenithium_model)  # the live expert exchange's policy
xenithium_test(expert-planner LIBS xenithium_model)  # the expert planner: --eplb-config, the measured load, the VRAM budget (TP1/TP2/TP4), bounded swaps, per-card sets
xenithium_test(kernel-guard-host)  # bodogfoo's kernel < 7.2 guard for XEN_UNCOMPRESSED=all (issue #15): the release parse, the threshold, the override
xenithium_test(gumbel-host)  # util::gumbel: the top 24-bit code gives finite noise (b-line c72bcca8), every other code finite and below it
xenithium_test(exchange-score LIBS xenithium_model Threads::Threads)  # its scorer off the step path: sync == thread, placement generations, exact hit counts
xenithium_test(spill-reload-host TIMEOUT 180 LIBS xenithium_serve)  # a KV offload reload from the fs tier restores the record that was chosen, found by its id after place()'s own evictions wrote and trimmed records (the index's places move): never another sequence's state, never a position past the prompt; a soak with preemptions, the RAM prefix cache and 3 records gives every answer the reference answer; the offloading counters
xenithium_test(spec-metrics-host LIBS xenithium_serve)  # /metrics per draft position: every position up to the configured depth (zeros where no draft reached it) under vLLM's name, the drafted-by-position series a rate divides by
xenithium_test(kv-offload-metrics-host LIBS xenithium_serve)  # /metrics names KV offloading as vLLM does: the exact series list, types, the tier label, TRANSFER_SIZE_BUCKETS, the config info
xenithium_test(vllm-parity-metrics-host LIBS xenithium_serve)  # /metrics carries what vLLM exports for requests and the prompt: prompt_tokens_by_source (the sources add up to prompt tokens), waiting_by_reason, the request histograms, request_success, inter-token latency, iteration tokens: names, types, labels, vLLM's buckets, values
xenithium_test(expert-exchange-metrics-host LIBS xenithium_serve)  # /metrics carries the expert exchange: the exact series list, types, the direction label, the values, nothing with the exchange off
xenithium_test(expert-plan-view-host LIBS xenithium_serve)  # /metrics and GET /xenithium/v1/experts carry the expert planner: the series list, labels, values, the endpoint body
xenithium_test(prefill-moe-rule-host LIBS xenithium_model)  # the prefill experts' form as a pure rule: auto = w4a8 at 2 and 4 cards (cold experts or not), w4a16 at 1 and for int8/FP8 experts; the flag overrides; the banner words
xenithium_test(kv-offload-config-host LIBS xenithium_model)  # --kv-offloading-size / --kv-transfer-config: vLLM's JSON subset, the size alone = the CPU tier (size + fs = both), the host-memory check with its numbers, closed keys, the directory rules
xenithium_test(kv-outgrew-host TIMEOUT 120 LIBS xenithium_serve)  # a request whose prefill the model refuses (position + rows past its slot's KV: "the prompt outgrew the KV capacity") or whose prompt fills the slot fails alone with a 400 naming the counts; neighbours decode on unchanged, the slots are freed, the engine keeps serving; a full shared pool only waits
xenithium_test(shared-call-cancel-host TIMEOUT 120 LIBS xenithium_serve)  # a request cancelled inside a shared prefill call: the other members keep their answers, and no later prompt with its head continues from the slot it left
xenithium_test(exchange-parts-host TIMEOUT 60 LIBS xenithium_util)  # expert exchange rounds start between the parts of a prompt call: every stage waits for the copies, none for the call
target_compile_definitions(xenithium-test-exchange-parts-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(prefill-plan-host LIBS xenithium_util)  # the prefill interleaving policy (--max-num-batched-tokens, --max-num-partial-prefills, --long-prefill-token-threshold): the budget arithmetic, a time budget under a call's fixed cost against the token budget, one-at-a-time against in-turn first tokens, the threshold, decode rows protected
xenithium_test(expert-cache LIBS xenithium_model)  # the decode expert cache's policy
xenithium_test(moe-cpu-host LIBS xenithium_pack)  # the decode MoE's CPU path (ISAs bit-equal, reference, pool; the two halves and uneven spans)
xenithium_test(tp-blob LIBS xenithium_pack)  # a card's span of the expert columns: legality, scale rows, the int4 and FP8 per-card blobs tile the expert
xenithium_test(moe-i8-host LIBS xenithium_pack)  # the signed int8 experts: quantiser, two-card blob and its size, W8A16 / W8A8 references; the 8-bit decode grid (rows 0-63), the W8A8 gate_up's items
xenithium_test(moe-a8-split-host)  # the W4A8 decode gate_up epilogue's blocks through shared local memory in passes (the 32-row shape: two passes of two): plan, layout, and a work-group's phases == the one-pass sum bit for bit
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
xenithium_test(dec-profile-host LIBS xenithium_util)  # qwen38's decode profile: the stamps' marks, the layer and row-shape selection
xenithium_test(step-rows-fit-host LIBS xenithium_memory)  # qwen38's default step rows after the plan's fit: the climb over the shapes' scratch against the free memory and the KV floor, which leg decided, the plan agreeing with the rows chosen
xenithium_test(step-budget-host LIBS xenithium_util)  # qwen38's step budget: the gates by name, the memory leg, the refusal words, the TP4-measured ladder
xenithium_test(owner-rows-host LIBS xenithium_util)  # a decode step's rows by owner over two or four cards: the partition, the inverse, the owner sums' slots, the two-card sum order
xenithium_test(qsa-shape-host LIBS xenithium_util)  # QsaShape's KV split arithmetic: `tokens` where each card holds whole kv heads is a split of one; qwen38's effective split
xenithium_test(fused-host LIBS xenithium_util)  # a mixer launch that runs a decode sum itself: every message of a row once at the sum's slots, the rule that picks the form
xenithium_test(kda-host LIBS xenithium_pack xenithium_util)  # the KDA reference on real GLM layers vs numpy and llama.cpp golden data (skips without the files)
xenithium_test(moe-iq-host LIBS xenithium_pack)  # GLM IQ experts: dequantisers == gguf-py, card blob == GGUF in place, ref vs plain
xenithium_test(moe-iq-ds-host LIBS xenithium_pack)  # DeepSeek IQ experts (iq1_m, iq2_xxs, iq2_xs, inter 2304): dequantisers == gguf-py, card blob == GGUF in place, ref vs plain
xenithium_test(moe-cpu-iq-host LIBS xenithium_pack)  # the CPU cold path's IQ kernels: AVX-512 == scalar bits, NMSE vs moe_iq_ref on GGUF experts
xenithium_test(moe-cpu-iq-ds-host LIBS xenithium_pack xenithium_model)  # the same on DeepSeek-V4.1-Flash experts (IQ1_M, IQ2_XS, inner 2,304); Q4_K_M's types on 4 cards vs gguf_dequant_row
xenithium_test(moe-shared-split-host LIBS xenithium_pack)  # glm53's shared expert split over the cards: the kernels' calls and scales == the replicated matrices'
xenithium_test(lm-head-i8-host LIBS xenithium_pack)  # the int8 lm_head (qwen38's output layer): per-row int8 + scales, the round trip, the logits' error bound, argmax agreement with the bf16 head
xenithium_test(drafter-w8a8-host LIBS xenithium_model)  # a compressed-tensors W8A8 drafter on the drafter loader: the quantization_config refusals, the plan, the slices byte for byte over two cards (codes + widened scales, -128 included), the engine's own rounding moving codes, the s8 x s8 reference vs bf16 within the activation bound
xenithium_test(div-host)  # reciprocal vs true division: the a8 group scale amax / 127 against amax x (1 / 127) (the quantisers of W4A8 / W8A8 activations), and the GDN gated norm product regrouped by the fast floating point (one bf16 ulp)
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
xenithium_test(glm53-arch LIBS xenithium_model)  # GLM-5.3-Flash arch module: config, tensor roles, validate / dense plan / budget on a synthetic pack
target_compile_definitions(xenithium-test-glm53-arch PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(deepseek41-arch LIBS xenithium_model)  # DeepSeek-V4.1-Flash arch module: config, tensor roles, validate / dense plan / budget on a synthetic pack
target_compile_definitions(xenithium-test-deepseek41-arch PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(glm53-serve LIBS xenithium_serve xenithium_model)  # the glm53 serving adapter over a fake model, alone and behind the batch engine
xenithium_test(deepseek41-serve LIBS xenithium_serve xenithium_model)  # the deepseek41 serving adapter over a fake model, the option checks, the exchange switches
xenithium_test(glm53-mtp-host LIBS xenithium_model)  # GLM-5.3 MTP block 45: the expert repack (Q2_K / Q3_K / Q4_K -> the types of the iq4 / iq3 / iq2 sidecar formats), the reference pass and its rollback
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
xenithium_test(moe-fp8 GPU TIMEOUT 1800 LIBS xenithium_kernels xenithium_model)  # FP8 E4M3 expert kernels bit-exact vs fp8_gate_up_ref / fp8_down_ref; the block on synthetic and (XEN_FP8_CKPT) real experts
xenithium_test(moe-iq GPU TIMEOUT 600 LIBS xenithium_kernels)  # GLM IQ experts: the ESIMD gate_up / down vs moe_iq_ref (--bench: card timing)
xenithium_test(moe-iq-ds GPU TIMEOUT 600 LIBS xenithium_kernels)  # DeepSeek IQ experts (5-block down, padded h): ESIMD gate_up / down vs moe_iq_ref (--bench, --bench-decode)
xenithium_test(moe-cpu-iq GPU TIMEOUT 900 LIBS xenithium_kernels)  # GLM cold IQ experts on the CPU pool in moe_decode: vs all hot, 10k steps, stall
xenithium_test(moe-cpu-iq-ds GPU TIMEOUT 1200 LIBS xenithium_kernels)  # DeepSeek cold IQ experts (layers 0, 10) on the CPU pool in moe_decode: vs all hot, 10k steps, stall
xenithium_test(moe-iq-route GPU TIMEOUT 600 LIBS xenithium_kernels xenithium_model)  # GLM-5.3 route (sigmoid_norm), no shared gate, act_clamp; `--host`: host part only
xenithium_test(hc-steer GPU LIBS xenithium_kernels)  # activation steering of the streams against a double reference; unsteered rows bit for bit
xenithium_test(gdn GPU LIBS xenithium_kernels)
xenithium_test(kda GPU LIBS xenithium_kernels)  # the KDA decode block on real GLM layer 0 weights (skips without the weight dump)
xenithium_test(qsa GPU TIMEOUT 600 LIBS xenithium_kernels)
xenithium_test(mla GPU TIMEOUT 900 LIBS xenithium_kernels)  # MLA + DSA decode vs mla_ref (XEN_MLA_CARDS, XEN_MLA_WTS)
xenithium_test(csa GPU TIMEOUT 900 LIBS xenithium_kernels xenithium_model)  # DeepSeek-V4.1 CSA decode vs csa_ref on the 6-layer test model (XEN_CSA_CARDS)
xenithium_test(csa-index GPU TIMEOUT 1800 LIBS xenithium_kernels xenithium_model)  # DeepSeek-V4.1 CSA compressor, indexer and selection vs csa_ref (XEN_CSA_CARDS, XEN_CSA_GGUF, XEN_CSA_GOLDEN)
# MLA + DSA decode times on one card (TP2 half: 32 q heads, no two-card pair_reduce; XEN_BENCH_CARD). Not a ctest.
add_executable(xenithium-bench-mla bench_mla.cpp)
xenithium_sycl(xenithium-bench-mla)
target_link_libraries(xenithium-bench-mla PRIVATE xenithium_kernels)
# The CSA weight projections (csa_proj.hpp) on one card, the TP2 half: k split sweep and the projection chain. Not a ctest.
add_executable(xenithium-bench-csa-proj bench_csa_proj.cpp)
xenithium_sycl(xenithium-bench-csa-proj)
target_include_directories(xenithium-bench-csa-proj PRIVATE ${PROJECT_SOURCE_DIR}/src/kernels)
target_link_libraries(xenithium-bench-csa-proj PRIVATE xenithium_kernels)
# Real trained weights and both reserved B60s are required; not a default ctest.
add_executable(xenithium-check-trained-qsa-storage check_trained_qsa_storage.cpp)
xenithium_sycl(xenithium-check-trained-qsa-storage)
target_link_libraries(xenithium-check-trained-qsa-storage PRIVATE xenithium_arch)
# XRV replay of the trained QSA decode score stage: the FMA reference vs the XMX scorer (XEN_QSA_XMX_SCORE) on fixed inputs,
# timing + top-512 identity against an fp64 CPU reference (exit 1 on a selection mismatch beyond near ties). Not a default ctest.
add_executable(xenithium-xrv-qsa-trained-score xrv_qsa_trained_score.cpp)
xenithium_sycl(xenithium-xrv-qsa-trained-score)
target_link_libraries(xenithium-xrv-qsa-trained-score PRIVATE xenithium_kernels)
# The CPU cold path's speed on GGUF IQ experts (both pools, experts spread over the GGUF map). Not a ctest.
add_executable(xenithium-bench-moe-cpu-iq bench_moe_cpu_iq.cpp)
xenithium_host(xenithium-bench-moe-cpu-iq)
target_link_libraries(xenithium-bench-moe-cpu-iq PRIVATE xenithium_pack)
# DeepSeek-V4.1 n-gram table: read time of 48 rows (direct reads), idle gaps, a second reader, a 4K prompt. Not a ctest.
add_executable(xenithium-bench-engram bench_engram.cpp)
xenithium_host(xenithium-bench-engram)
target_link_libraries(xenithium-bench-engram PRIVATE xenithium_model)
# The KDA decode block's launch times on one card (TP2 half of a GLM-5.3-Flash layer, synthetic weights). Not a ctest.
add_executable(xenithium-bench-kda bench_kda.cpp)
xenithium_sycl(xenithium-bench-kda)
target_link_libraries(xenithium-bench-kda PRIVATE xenithium_kernels)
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
xenithium_test(engram GPU LIBS xenithium_kernels)  # DeepSeek-V4.1 n-gram table block vs the host reference, and its time
xenithium_test(engram-golden GPU LIBS xenithium_kernels xenithium_model)  # DeepSeek-V4.1 n-gram table block on the card with the real weights vs the golden llama.cpp states (skips without them)
xenithium_test(qwen38-vram GPU LIBS xenithium_arch)  # the one-card fetch's sizing and buffers, the reads histogram's readers (no card needed; the arch library's SYCL headers)
xenithium_test(wire GPU LIBS xenithium_kernels)  # the two-card sums' bits for every row count and slot width
xenithium_test(mhc GPU LIBS xenithium_kernels)  # GLM-5.3 mHC pre / post vs the host reference
# The mHC pair's launch times on one card (GLM shape, 1 row). Not a ctest.
add_executable(xenithium-bench-mhc bench_mhc.cpp)
xenithium_sycl(xenithium-bench-mhc)
target_link_libraries(xenithium-bench-mhc PRIVATE xenithium_kernels)
xenithium_test(kv-copy GPU LIBS xenithium_kernels)  # paged KV checkpoint pack/unpack vs the exact host reference
xenithium_test(rows16 GPU LIBS xenithium_kernels)  # the 16-row kernel shape keeps every row's bits
xenithium_test(vision GPU TIMEOUT 900 LIBS xenithium_arch)  # the encoder kernels + the vision tower vs the reference
target_compile_definitions(xenithium-test-vision PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(vision-model GPU TIMEOUT 900 LIBS xenithium_arch xenithium_text)  # the 27B's M-RoPE (decode == prefill after images, snapshots)
target_compile_definitions(xenithium-test-vision-model PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(autoround GPU LIBS xenithium_quant_gpu xenithium_quant)
# The GGUF IQ expert store in host mode (no card is used; a SYCL target because xenithium_arch is): placement, card blobs
# and resolve() vs the GGUF bytes. Needs the GLM-5.3-Flash GGUF (skips without it).
xenithium_test(iq-store-host GPU TIMEOUT 600 LIBS xenithium_arch)
set_tests_properties(iq-store-host PROPERTIES LABELS host)
# The qwen38 exchange follows the MoE CPU path that runs, not the mode asked for: the VRAM plan's spare blobs, the CPU
# state and the refusal words (W4A8 decode experts with --moe-cpu auto keep the exchange). Host only; a SYCL target because xenithium_arch is.
xenithium_test(exchange-guard-host GPU TIMEOUT 120 LIBS xenithium_arch)
set_tests_properties(exchange-guard-host PROPERTIES LABELS host)
# The same store with DeepSeek-V4.1-Flash's shape (inter 2,304) on a deepseek41 pack. Skips without the pack.
xenithium_test(iq-store-ds-host GPU TIMEOUT 600 LIBS xenithium_arch)
set_tests_properties(iq-store-ds-host PROPERTIES LABELS host)
# The store's direct cache (XEN_DIRECT_LRU: O_DIRECT readers, the slots' clock) and its full slab (direct_full: extent
# sizes, the read of every cold expert, the exchange's way back from the card blobs) on a pack that the test writes. No card.
xenithium_test(iq-store-direct-host GPU TIMEOUT 600 LIBS xenithium_arch)
set_tests_properties(iq-store-direct-host PROPERTIES LABELS host)
# The expert store's stripes: the placement rule, the config, the build and the manifest, every view of every expert equal to the
# GGUF-in-place store's, one reader pool and queue for each drive (a slow drive delays only its own experts), the per-drive
# counters. A pack that the test writes; no card.
xenithium_test(iq-store-stripe-host GPU TIMEOUT 600 LIBS xenithium_arch)
set_tests_properties(iq-store-stripe-host PROPERTIES LABELS host)
# /metrics carries the expert store's drives (server/expert_store_metrics.hpp): the exact series list, types, the dir label, buckets.
xenithium_test(expert-store-metrics-host LIBS xenithium_serve)
# The store on the cards: load report, verify(), VRAM read-back. Skips without --model.
xenithium_test(iq-store GPU TIMEOUT 600 LIBS xenithium_arch)
# The live expert exchange on the cards with recorded routes: blob bytes at each table change, check_tables, hit rate
# vs the replay, tick never waits. Skips without --model / --routes.
xenithium_test(exchange GPU TIMEOUT 600 LIBS xenithium_arch)
xenithium_test(schema-constraint-host TIMEOUT 300 LIBS xenithium_serve xenithium_text)  # a client's JSON schema: references back to itself, multiplying alternatives, length bounds without a mask per character, additional properties, anyOf beside properties (XEN_TEST_TOKENIZER_DIR adds a real vocabulary)
xenithium_test(request-rules-host TIMEOUT 120 LIBS xenithium_serve xenithium_text Threads::Threads)  # a request's fields through the real server over the stub engine: effort words, Messages fields, tool_choice required, seeds, cut calls, Responses call ids
xenithium_test(tool-choice-host TIMEOUT 300 LIBS xenithium_serve xenithium_text)  # tool_choice required / named: the constraint over the request's tools, walked with a real tokenizer (XEN_TEST_TOKENIZER_DIR; skips without it)
