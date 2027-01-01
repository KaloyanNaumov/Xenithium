# Qwen4-35B-A3B W4A16 on 2× Intel Arc B580 (16-slot comparison)

This is a `xenithium-bench` `standard` suite run against the same workload and scenario depths used for the Arc Pro B70 Qwen4 row in the [README benchmark table](../../README.md). The run took 692 seconds, completed all seven scenarios, and recorded zero failed requests.

## Comparison

| Measure | 2× Arc B580 | 2× Arc Pro B70 reference |
|---|---:|---:|
| Slots | 16 | 16 |
| Single-stream decode, benchmark mix | **222 tok/s** | **446 tok/s** |
| Concurrent aggregate throughput, 1 / 4 / 8 / 16 streams | 189 / 276 / 329 / **347 tok/s** | 373 / 835 / 993 / **1,254 tok/s** |
| Prefill at 8K / 32K / 128K | 5,510 / 5,526 / 5,145 tok/s | 13,241 / 14,023 / 13,604 tok/s |
| Decode at 32K / 109K context | 195 / 186 tok/s | 316 / 305 tok/s |
| 8K prefill TTFT | 1.40 s | 0.6 s |
| Quality | 33/34 (97.1%) | 97% |

Both runs used Qwen4-35B-A3B W4A16 AutoRound, DFlash 2, two-way tensor parallelism, and 16 slots. The B580 run used a 262,144-token context and a 262,144-token KV pool. The B70 reference used a 524,288-token context and a 4,161,472-token KV pool. The reference used `XEN_QSA_PREFILL=xmx`; the B580 production profile used `auto`. The workload is matched for comparison, while memory capacity and prompt-attention settings differ, so these figures describe the complete configurations rather than isolating GPU hardware.

## Decode

The benchmark-mix headline is the weighted mean of the category median rates. The agentic mix is also reported by the harness.

| Output category | Decode | TTFT median / max |
|---|---:|---:|
| Chat | 154 tok/s | 96 / 103 ms |
| Code | 240 tok/s | 103 / 135 ms |
| Reasoning | 202 tok/s | 100 / 107 ms |
| Math | 231 tok/s | 103 / 114 ms |
| Prose | 161 tok/s | 91 / 111 ms |
| JSON | 251 tok/s | 113 / 124 ms |
| Edit | 250 tok/s | 123 / 149 ms |
| Summary | 228 tok/s | 124 / 137 ms |
| **Benchmark mix** | **222 tok/s** | — |
| Agentic mix | 208 tok/s | — |

The server averaged 2.91 tokens per speculative step during this scenario.

## Concurrent streams

The suite used closed-loop requests and reports total throughput for all streams alongside per-stream decode rate.

| Streams | Aggregate throughput | Per-stream decode | TTFT median / max |
|---:|---:|---:|---:|
| 1 | 189 tok/s | 213 tok/s | 101 / 135 ms |
| 4 | 276 tok/s | 81.3 tok/s | 226 / 809 ms |
| 8 | 329 tok/s | 48.0 tok/s | 226 / 1,920 ms |
| 16 | 347 tok/s | 23.8 tok/s | 251 / 4,822 ms |

The server averaged 2.29 tokens per speculative step in this scenario. Throughput increased at each tested concurrency level, with the largest gain between one and four streams.

## Prefill

Each depth used fresh corpus text to defeat prefix-cache reuse. The table shows the actual median input size, prefill throughput, and TTFT.

| Requested depth | Input tokens | Prefill | TTFT |
|---:|---:|---:|---:|
| 8,000 | 7,727 | 5,510 tok/s | 1.402 s |
| 32,000 | 29,960 | 5,526 tok/s | 5.421 s |
| 128,000 | 123,637 | 5,145 tok/s | 24.031 s |

## Decode with a populated context

The first request filled the context; the repeated request used the prefix cache. Decode rate is measured on the generated reply.

| Requested depth | Input tokens | Decode | Cold TTFT | Cached-repeat TTFT |
|---:|---:|---:|---:|---:|
| 32,000 | 31,363 | 195 tok/s | 5.902 s | 120 ms |
| 109,000 | 104,982 | 186 tok/s | 20.075 s | 156 ms |

## Agent conversation and structured output

The conversation scenario re-sent a growing 16K-token document over six turns. The cached token count is the prefix reused for each turn.

| Turn | Prompt tokens | TTFT | Prefill | Cached tokens |
|---:|---:|---:|---:|---:|
| 1 | 16,036 | 3.027 s | 5,297 tok/s | 0 |
| 2 | 17,151 | 585 ms | 2,077 tok/s | 15,936 |
| 3 | 18,210 | 481 ms | 2,466 tok/s | 17,024 |
| 4 | 18,999 | 401 ms | 2,214 tok/s | 18,112 |
| 5 | 20,203 | 561 ms | 2,357 tok/s | 18,880 |
| 6 | 21,262 | 461 ms | 2,529 tok/s | 20,096 |

For turns 2–6, median TTFT was 481 ms and the observed range was 401–585 ms. The server reported 90,048 cached tokens out of 111,861 prompt tokens across the scenario.

The JSON-schema scenario measured 115 tok/s median decode with 152 ms median TTFT. All three replies parsed as valid JSON.

## Quality and stability

| Category | Correct |
|---|---:|
| Arithmetic | 6/6 |
| Reasoning | 6/6 |
| Code | 6/6 |
| Extraction | 6/6 |
| Format | 5/6 |
| Context | 4/4 |
| **Total** | **33/34 (97.1%)** |

The one miss asked for `engine` backwards; the model returned `engine` instead of `enigne`. Every scenario completed and the harness recorded zero request errors. No OOM or skipped-scenario notice was reported.

## Setup and method

| Item | Configuration |
|---|---|
| Model | `qwen4-35b-a3b-w4a16` (W4A16 AutoRound) |
| Hardware | 2× Intel Arc B580, 12 GB each |
| Tensor parallelism / slots | 2 / 16 (16 slots were benchmark-only) |
| Context / total KV pool | 262,144 / 262,144 tokens |
| Drafter | DFlash 2 |
| Engine | Xenithium v0.4.0 |
| oneAPI | 2026.2.0 |
| Level Zero driver | 1.17.39758+17 |
| Prefill attention | `XEN_QSA_PREFILL=auto` |
| Step rows | 32 |
| Sampling | Seed 1, temperature 0.7, top-p 0.95, top-k 20, default thinking |
| Corpus | Engine corpus v4, `13373ca1b8581df7` |
| Suite | Standard: decode, concurrency, prefill, deep-decode, turns, structured, quality |

The [machine-readable result](qwen4-b580-pro-comparison-results.json) contains the scenario data and metrics. The published result omits the private LAN endpoint and local model paths.
