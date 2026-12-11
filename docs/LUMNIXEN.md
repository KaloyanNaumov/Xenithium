# LumniXen (draft announcement, for co-sign)

LumniXen is a line of the Xenithium inference engine, kept for Intel Arc Pro B70 cards and aimed at a four-card
fleet. It is unofficial: it is not the Xenithium project and it is not endorsed by its authors.

## What it is

LumniXen is Xenithium, the native C++20 / SYCL / ESIMD engine for Intel Arc B-series GPUs, plus the work of two
other lines. The original engine is the source of truth, and its conservative behaviour is kept as the reference.

## Lineage and credit

1. Base: [Niluthon/Xenithium](https://github.com/Niluthon/Xenithium) at tag v0.1.0 (`b0885338`). All of the engine
   comes from here; `main` starts at this commit.
2. Model line: [khr0za/Xenithium](https://github.com/khr0za/Xenithium) `master` (`09bd21f0`), merged on top of the
   base. It brings the GGUF / IQ expert store, GLM-5.3-Flash and DeepSeek-V4.1-Flash. The commits keep their
   authorship in the history.
3. b-line: [nxtlvlyt/b-line](https://github.com/nxtlvlyt/b-line), the downstream line. Its stability, security and
   serving work is to be ported in as it is reviewed; nothing from it is in `main` yet.
4. ggml / llama.cpp: parts of the GGUF paths are copied or derived from it under the MIT License; see `NOTICE`.

## What we add

1. Names and metrics aligned with vLLM where vLLM has them; engine-only items keep the `xenithium:` and `XEN_`
   prefixes.
2. Focus on the Intel Arc Pro B70 four-card fleet: builds, gates and serving settings for that hardware.
3. Provenance in every commit that takes in someone else's work, and cherry-picks recorded with `-x`.

## Licence

Apache-2.0, as in `LICENSE`. Third-party notices are in `NOTICE`.

## Status

This text is a draft. No speed claim is made here. Where the engine's behaviour differs from the base, the commit
history says so.
