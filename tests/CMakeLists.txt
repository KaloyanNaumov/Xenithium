# The gates: xenithium_test(NAME [GPU] [TIMEOUT s] LIBS ...) builds build/xenithium-test-NAME from test_NAME.cpp and
# registers it with ctest under the label host or gpu. scripts/test.sh runs `ctest -L host`, then `-L gpu` when no
# other process holds the cards. A new gate = one line here.

# ---- host --------------------------------------------------------------------------------------------------------------
xenithium_test(model LIBS xenithium_model)  # checkpoint parsing (synthetic shards + the real model when present)
xenithium_test(qsa-host LIBS xenithium_pack)
xenithium_test(mla-host LIBS xenithium_pack xenithium_util)
xenithium_test(csa-host TIMEOUT 1800 LIBS xenithium_model)  # DeepSeek-V4.1 CSA reference (+ llama.cpp dumps of a 6-layer test model when present)
xenithium_test(ple-host LIBS xenithium_model)
xenithium_test(engram-host LIBS xenithium_model)  # DeepSeek-V4.1 n-gram table: ids, IQ4_NL rows vs gguf-py, direct reads (skips without the model)
target_compile_definitions(xenithium-test-engram-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(eval LIBS xenithium_eval Threads::Threads)
xenithium_test(tokenizer LIBS xenithium_text)
xenithium_test(chat LIBS xenithium_text)
xenithium_test(jinja LIBS xenithium_text)
target_compile_definitions(xenithium-test-jinja PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(server LIBS xenithium_serve)
target_compile_definitions(xenithium-test-server PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # tests/data/vision
xenithium_test(launch TIMEOUT 120 LIBS xenithium_launch)
target_compile_definitions(xenithium-test-launch PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(bench LIBS xenithium_bench)  # the benchmark tool: decoders, corpus pin, suites, run file, a local endpoint end to end
xenithium_test(quant-host LIBS xenithium_quant)
xenithium_test(mhc-host LIBS xenithium_model)  # GLM-5.3 mHC reference vs the golden llama.cpp states (skips without them)
xenithium_test(gguf-host LIBS xenithium_model)  # GGUF reader, dense decoders vs gguf-py
xenithium_test(route-record LIBS xenithium_model)  # the hot-expert ranking recorded while serving
xenithium_test(placement LIBS xenithium_model)  # the live expert exchange's policy
xenithium_test(exchange-score LIBS xenithium_model Threads::Threads)  # its scorer off the step path: sync == thread, placement generations, exact hit counts
xenithium_test(moe-cpu-host LIBS xenithium_pack)  # the decode MoE's CPU path (ISAs bit-equal, reference, pool)
xenithium_test(kda-host LIBS xenithium_pack xenithium_util)  # the KDA reference on real GLM layers vs numpy and llama.cpp golden data (skips without the files)
xenithium_test(moe-iq-host LIBS xenithium_pack)  # GLM IQ experts: dequantisers == gguf-py, card blob == GGUF in place, ref vs plain
xenithium_test(moe-iq-ds-host LIBS xenithium_pack)  # DeepSeek IQ experts (iq1_m, iq2_xxs, iq2_xs, inter 2304): dequantisers == gguf-py, card blob == GGUF in place, ref vs plain
xenithium_test(moe-cpu-iq-host LIBS xenithium_pack)  # the CPU cold path's IQ kernels: AVX-512 == scalar bits, NMSE vs moe_iq_ref on GGUF experts
xenithium_test(moe-cpu-iq-ds-host LIBS xenithium_pack xenithium_model)  # the same on DeepSeek-V4.1-Flash experts (IQ1_M, IQ2_XS, inner 2,304); Q4_K_M's types on 4 cards vs gguf_dequant_row
xenithium_test(moe-shared-split-host LIBS xenithium_pack)  # glm53's shared expert split over the cards: the kernels' calls and scales == the replicated matrices'
xenithium_test(cards LIBS xenithium_util)  # B60 / B65 support: the card table, identification, XEN_EMU_CARD
xenithium_test(image LIBS xenithium_util)  # data URLs, the PNG / JPEG decoders vs the reference's pixels
target_compile_definitions(xenithium-test-image PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(fetch LIBS xenithium_util Threads::Threads)  # media URLs (http, https via dlopen'd OpenSSL)
target_compile_definitions(xenithium-test-fetch PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(video-host LIBS xenithium_model xenithium_text)  # video sampling / sizing / pixels / tokens vs the reference, the ffmpeg frame source
target_compile_definitions(xenithium-test-video-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(vision-host LIBS xenithium_model)  # the image processor (resize, patches, tables) vs the reference
target_compile_definitions(xenithium-test-vision-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(glm53-arch LIBS xenithium_model)  # GLM-5.3-Flash arch module: config, tensor roles, validate / dense plan / budget on a synthetic pack
target_compile_definitions(xenithium-test-glm53-arch PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(deepseek41-arch LIBS xenithium_model)  # DeepSeek-V4.1-Flash arch module: config, tensor roles, validate / dense plan / budget on a synthetic pack
target_compile_definitions(xenithium-test-deepseek41-arch PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(glm53-serve LIBS xenithium_serve xenithium_model)  # the glm53 serving adapter over a fake model, alone and behind the batch engine
xenithium_test(deepseek41-serve LIBS xenithium_serve xenithium_model)  # the deepseek41 serving adapter over a fake model, the option checks, the exchange switches
xenithium_test(glm53-mtp-host LIBS xenithium_model)  # GLM-5.3 MTP block 45: the expert repack (Q2_K / Q3_K / Q4_K -> the types of the iq4 / iq3 / iq2 sidecar formats), the reference pass and its rollback

# ---- gpu ---------------------------------------------------------------------------------------------------------------
xenithium_test(l0 GPU TIMEOUT 120 LIBS xenithium_rt)
xenithium_test(kernels GPU LIBS xenithium_kernels)
xenithium_test(w4kn GPU LIBS xenithium_kernels)  # onednn-refactor: the kn-layout decode GEMM vs w4a16_gemm_rows
xenithium_test(head GPU LIBS xenithium_kernels)
xenithium_test(moe GPU LIBS xenithium_kernels)
xenithium_test(moe-iq GPU TIMEOUT 600 LIBS xenithium_kernels)  # GLM IQ experts: the ESIMD gate_up / down vs moe_iq_ref (--bench: card timing)
xenithium_test(moe-iq-ds GPU TIMEOUT 600 LIBS xenithium_kernels)  # DeepSeek IQ experts (5-block down, padded h): ESIMD gate_up / down vs moe_iq_ref (--bench, --bench-decode)
xenithium_test(moe-cpu-iq GPU TIMEOUT 900 LIBS xenithium_kernels)  # GLM cold IQ experts on the CPU pool in moe_decode: vs all hot, 10k steps, stall
xenithium_test(moe-cpu-iq-ds GPU TIMEOUT 1200 LIBS xenithium_kernels)  # DeepSeek cold IQ experts (layers 0, 10) on the CPU pool in moe_decode: vs all hot, 10k steps, stall
xenithium_test(moe-iq-route GPU TIMEOUT 600 LIBS xenithium_kernels xenithium_model)  # GLM-5.3 route (sigmoid_norm), no shared gate, act_clamp; `--host`: host part only
xenithium_test(gdn GPU LIBS xenithium_kernels)
xenithium_test(kda GPU LIBS xenithium_kernels)  # the KDA decode block on real GLM layer 0 weights (skips without the weight dump)
xenithium_test(qsa GPU LIBS xenithium_kernels)
xenithium_test(mla GPU TIMEOUT 900 LIBS xenithium_kernels)  # MLA + DSA decode vs mla_ref (XEN_MLA_CARDS, XEN_MLA_WTS)
xenithium_test(csa GPU TIMEOUT 900 LIBS xenithium_kernels xenithium_model)  # DeepSeek-V4.1 CSA decode vs csa_ref on the 6-layer test model (XEN_CSA_CARDS)
xenithium_test(csa-index GPU TIMEOUT 1800 LIBS xenithium_kernels xenithium_model)  # DeepSeek-V4.1 CSA part A2 (compressor, indexer, selection) vs csa_ref (XEN_CSA_CARDS, XEN_CSA_GGUF, XEN_CSA_GOLDEN)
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
# The GDN decode block's launch times and output bits on one card (synthetic weights, the servers' call shapes). Not a ctest.
add_executable(xenithium-bench-gdn-core bench_gdn_core.cpp)
xenithium_sycl(xenithium-bench-gdn-core)
target_link_libraries(xenithium-bench-gdn-core PRIVATE xenithium_kernels)
# The CPU cold path's speed on GLM's GGUF IQ experts (brief 04: both pools, experts spread over the GGUF map). Not a ctest.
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
xenithium_test(gqa128 GPU TIMEOUT 600 LIBS xenithium_kernels)
xenithium_test(gqa-flint GPU TIMEOUT 600 LIBS xenithium_kernels)
xenithium_test(moe-aff GPU TIMEOUT 600 LIBS xenithium_kernels)
xenithium_test(dflash GPU LIBS xenithium_kernels)
xenithium_test(ple GPU LIBS xenithium_kernels)
xenithium_test(engram GPU LIBS xenithium_kernels)  # DeepSeek-V4.1 n-gram table block vs the host reference, and its time
xenithium_test(engram-golden GPU LIBS xenithium_kernels xenithium_model)  # DeepSeek-V4.1 n-gram table block on the card with the real weights vs the golden llama.cpp states (skips without them)
xenithium_test(wire GPU LIBS xenithium_kernels)  # the two-card sums' bits for every row count and slot width
xenithium_test(mhc GPU LIBS xenithium_kernels)  # GLM-5.3 mHC pre / post vs the host reference
# The mHC pair's launch times on one card (GLM shape, 1 row). Not a ctest.
add_executable(xenithium-bench-mhc bench_mhc.cpp)
xenithium_sycl(xenithium-bench-mhc)
target_link_libraries(xenithium-bench-mhc PRIVATE xenithium_kernels)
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
# The same store with DeepSeek-V4.1-Flash's shape (inter 2,304) on a deepseek41 pack. Skips without the pack.
xenithium_test(iq-store-ds-host GPU TIMEOUT 600 LIBS xenithium_arch)
set_tests_properties(iq-store-ds-host PROPERTIES LABELS host)
# The store's direct cache (XEN_DIRECT_LRU: O_DIRECT readers, the slots' clock) and its full slab (direct_full: extent
# sizes, the read of every cold expert, the exchange's way back from the card blobs) on a pack that the test writes. No card.
xenithium_test(iq-store-direct-host GPU TIMEOUT 600 LIBS xenithium_arch)
set_tests_properties(iq-store-direct-host PROPERTIES LABELS host)
# The store on the cards (acceptance 3): load report, verify(), VRAM read-back. Skips without --model (needs a slot).
xenithium_test(iq-store GPU TIMEOUT 600 LIBS xenithium_arch)
# The live expert exchange on the cards with recorded routes (DeepSeek brief 09, packages 1 and 4): blob bytes at each
# table change, check_tables, hit rate vs the replay, tick never waits. Skips without --model / --routes (needs a slot).
xenithium_test(exchange GPU TIMEOUT 600 LIBS xenithium_arch)
