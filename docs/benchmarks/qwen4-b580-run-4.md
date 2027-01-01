# Qwen4-35B-A3B W4A16 on 2× Intel Arc B580 (Run 4)

Run 4 of the Xenithium console benchmark, using the `Qwen4 Tuned — B580 1-slot reference` benchmark preset and the `Qwen4 (Tuned)` settings preset. The run used the engine corpus and completed in 353 seconds.

This is a single-slot result. It includes no concurrency scenario and should not be compared directly with the multi-slot Arc Pro B70 results in the README benchmark table.

## Headline results

| Measure | Result |
|---|---:|
| Single-stream decode | **225 tok/s** |
| Tokens per decode step | 2.59 |
| Accepted draft tokens per step | 1.67 |
| Decode TTFT, p95 | 0.484 s |
| Quality checks | 33/34 (97.1%) |
| Vision checks | 9/9 answered across three image sizes |
| Energy per 1M output tokens | Not recorded |

The decode result covers 24 measured requests with fixed 512-token outputs. The detailed decode rate is a 224.98 tok/s median (227.37 tok/s mean; 204.07–254.05 tok/s observed range).

## Prefill

Each requested depth was measured three times. TTFT and speed below are medians; actual input token counts are also shown because they differ slightly from the requested depth.

| Requested depth | Median input tokens | Prefill | TTFT |
|---:|---:|---:|---:|
| 1,024 | 1,071 | 4,224 tok/s | 0.253 s |
| 4,096 | 4,175 | 5,770 tok/s | 0.701 s |
| 32,768 | 32,029 | 6,056 tok/s | 5.166 s |
| 65,536 | 63,443 | 6,014 tok/s | 10.621 s |
| 131,072 | 129,070 | 5,601 tok/s | 23.001 s |

## Decode with a populated context

The deep-decode scenario measured four decode samples at each depth. Cold TTFT is the first request; cached-repeat TTFT is the median of three repeats.

| Requested depth | Median input tokens | Decode | Cold TTFT | Cached-repeat TTFT |
|---:|---:|---:|---:|---:|
| 8,192 | 8,201 | 204.9 tok/s | 1.372 s | 0.032 s |
| 32,768 | 32,028 | 216.1 tok/s | 5.328 s | 0.082 s |
| 131,072 | 124,443 | 206.5 tok/s | 22.139 s | 0.128 s |

## Quality and vision

The quality check passed 33 of 34 known-answer items. Arithmetic, reasoning, code, extraction, and context checks all passed. One format check failed: when asked to write `engine` backwards, the model returned `engine` instead of `enigne`.

The vision scenario answered all three questions at each tested image size:

| Image size | Median prompt tokens | Median TTFT | Median prefill |
|---:|---:|---:|---:|
| 448 px | 251 | 0.150 s | 1,669 tok/s |
| 896 px | 840 | 0.298 s | 2,816 tok/s |
| 1,344 px | 1,079 | 0.354 s | 3,046 tok/s |

## Test setup

| Item | Configuration |
|---|---|
| Model | `qwen4-35b-a3b-w4a16` |
| Hardware | 2× Intel Arc B580, 12 GB each; first card's reported power cap 200 W |
| Parallelism and slots | Tensor parallel 2; 1 slot |
| Context and KV pool | 262,144 tokens each |
| Drafter | DFlash 2 |
| Engine | Xenithium v0.4.0 |
| oneAPI | 2026.2.0 |
| Level Zero driver | 1.17.39758+17 |
| OS and kernel | Ubuntu 26.04.1 LTS; `7.3.11-300.fc45.x86_64` |
| CPU | AMD Ryzen 9 5950X, 32 threads |

The decode scenario used a 2,048-token document prompt, fixed 512-token replies, and three passes. Prefill used three runs at each requested depth. Deep-decode used three repeats and 512-token replies at 8,192, 32,768, and 131,072 tokens. Benchmark sampling used seed 1, temperature 0.7, top-p 0.95, top-k 20, and the model's default thinking behavior. The corpus was engine corpus version 4 (`13373ca1b8581df7`).

All five configured scenarios—decode, prefill, deep-decode, quality, and vision—are present in the saved run data, with zero request errors in each. No concurrency result was collected.
