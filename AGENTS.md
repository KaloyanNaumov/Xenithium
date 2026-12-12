# AGENTS — Xenithium, our line (`main`)

Branch `main` is our line of the Xenithium engine (native C++20 / SYCL / ESIMD LLM inference for Intel Arc Pro B-series). It is
Niluthon/Xenithium v0.1.0 (`b0885338`) as the base and source of truth, plus the model line of khr0za/Xenithium
(GGUF/IQ expert store, GLM-5.3-Flash, DeepSeek-V4.1-Flash), plus later picks from the b-line (nxtlvlyt/b-line) and
others. Unofficial; Apache-2.0. The original engine's conservatism is kept: when in doubt the base behaviour wins.

## Build

1. Needs Intel oneAPI `icpx` (CMake rejects any other compiler), oneDNN (W4A8 prefill GEMMs), CMake >= 3.28, Ninja,
   Level Zero. Device code is compiled ahead of time for Battlemage (`XENITHIUM_SYCL_TARGET=spir64_gen`,
   `XENITHIUM_SYCL_DEVICE=bmg`).
2. Typical configure: `cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release`, then
   `cmake --build build -j <n>`. Point `XENITHIUM_DNNL` / `XENITHIUM_DNNL_INCLUDE` at the oneDNN you want when the
   system one is not the match for the compiler's `libsycl`. Use ccache as the compiler launcher.
3. Host tests (no GPU) are built with the tree (`XENITHIUM_BUILD_TESTS`); GPU tests need cards. `README.md` and
   `docs/` carry the model, server and environment details.

## Branches

1. `main`: our line. Changes land here after review. (`master` is Niluthon's, so `main` is free for ours.)
2. `master`, `dev/rc`, `b-line` and `<source>/<branch>`: fast-forward copies of upstream and contributor branches; never
   committed to. `b-line` is nxtlvlyt's main, kept current.
3. `pr/<topic>`: topic work, cut from `main` and published as it is (not rebased onto upstream), so the work is visible and
   easy to port. `main`, `b-line`, `master` and `pr/*` reach the public fork `KaloyanNaumov/Xenithium` through the push mirror.
4. `wip/*`: scratch nobody needs to see; not published.
5. No force-push on `main`. Merge, do not rebase, when taking in a line.

## Commits

1. Cherry-picks use `git cherry-pick -x`. The message names the source repo, branch and sha.
2. Provenance in the message: who wrote it first, where it was measured, what was not measured.
3. One logical change per commit; no host, path or run names in messages.
4. Keep `NOTICE` current: any file copied or derived from ggml / llama.cpp or another MIT source is listed there.

## Naming

1. Where vLLM has a name or a metric, use vLLM's (flags, API fields, `/metrics` series).
2. Engine-only things use `xenithium:` for metrics and `XEN_` for environment variables.

## Out of scope

Upstream Xenithium changes go to Niluthon/Xenithium; this file governs only our line.
