# The runtime, the serving backend and the settings profile of a new model

Answers: whether a new model gets a runtime of its own, what `core::StepModel` and `serve::Backend` require, the order
to build a runtime in, and what the arch's settings profile holds. Read it at steps 4 and 5 of the procedure in
`SKILL.md`.

## Reuse a runtime, or write one

A runtime is the model on the cards: it loads the weights, runs prompt and decode steps, and owns the KV and recurrent
state. Today's runtimes and the archs they serve (`src/serve/registry.cpp`, each runtime's `serve_entry()`):

| runtime | archs | what it is |
| --- | --- | --- |
| `qwen35` (`src/arch/qwen35/`) | `qwen35`, `llama`, `flint`, `muse_glimmer` | dense or MoE decoder layers with GQA attention, optional Gated DeltaNet layers, int4 matrices |
| `qwen38` (`src/arch/qwen38/`) | `qwen38` | the Flash-Next MoE with Gated DeltaNet, hot / cold experts, the PLE table |
| `nemochonk` (`src/arch/nemochonk/`) | `nemochonk` | recurrent GDP layers, sparse attention, MXFP4 experts |

Reuse when the new model's layers are a variant of a runtime's: add config fields with a neutral default to that
runtime's config, branch on those fields (`cfg.llama()`, `cfg.flint`), and add the arch id to its `serve_entry()`
list. Write a runtime when the step's structure differs: another attention family, another residual stream, a cache
shape no runtime has. Ask in the model's issue before writing one; it is the largest part of a model PR to review.

## Order of work inside a runtime

Each step is checked before the next one starts:

1. The weights load and verify (sizes against the checkpoint, a read-back of a few tensors).
2. One layer, teacher-forced, against a host reference of that layer.
3. The whole model's log-probs against the reference implementation: the KL gate
   (`skills/checking-model-output/SKILL.md`). Nothing below is worth timing before this passes.
4. Prompts on many rows per call (prefill), then several sequences per decode step: a reply decoded alone must equal
   the same reply batched with others.
5. The optional capabilities, one at a time, each with its gate.

## `core::StepModel` (`include/xenithium/core/batch_engine.hpp`)

What the batch engine needs from a model. Required: `slots`, `capacity`, `vocab`, `max_rows`, `prefill_chunk`,
`begin`, `prefill`, `prefill_pick`, `prefill_logits`, `step`, `picks`, `logits`. Everything else is an optional
capability with a neutral default; implement what the model has. The contract of each method is the comment above it
in the header, and the batch engine relies on its exact wording.

| capability | methods | without it |
| --- | --- | --- |
| prompt log-probs | `prompt_logprobs`, `prefill_rows` (or the device forms beside them) | not offered; the served KL route cannot read the model, so implement it for a new model |
| speculative decoding | `draft_depth`, `first_drafts`, `verify`, `accept`, `spec_cost`, `kv_ahead` | plain one-row steps |
| prompts in parts | `prefill_layers`, `prefill_begin`, `prefill_advance`, `prefill_abort` | whole prefill calls |
| shared KV pool | `kv_pool_tokens`, `kv_reserve`, `kv_release`, `kv_page_tokens` | every slot owns `capacity()` tokens |
| prefix cache | `snap_capacity`, `snap_save` and the other `snap_*`, `resume`, `kv_trim` | every prompt read from position 0 |
| sampling candidates | `cand_tiles`, `logits_cands` | full logits rows to the host sampler |

## `serve::Backend` (`include/xenithium/serve/backend.hpp`)

A new runtime adds `include/xenithium/arch/<id>/serve.hpp` declaring `serve::BackendEntry serve_entry();`,
`src/arch/<id>/serve.cpp` implementing it (listed as `SERVE` in the arch's `sources.cmake`), and one line in
`src/serve/registry.cpp`. `src/arch/qwen35/serve.cpp` shows the whole contract, memory plan included;
`src/arch/nemochonk/serve.cpp` is the shortest backend, but it has no memory plan yet (`demand = nullptr`), which a
new runtime does not copy.

- The backend's constructor validates what only this arch knows (throwing `serve::OptionError` naming a declared rule)
  before any device is opened, then builds the loader, the cards (`serve::cards_for`), the model and the
  `core::StepModel` adapter, held in members declared in that order so they are destroyed in reverse.
- `step_model()`, `vocab()`, `prefill_part_ms()` and `start()` are required; `start()` runs the warm-up
  (`serve::warm_plan` builds the usual one) and anything that needs the warmed-up engine.
- `BackendEntry::demand` is the memory plan behind `--plan`, the launcher and the console: computed from the
  checkpoint headers and the options, with no device. Every size in it comes from the same function the load calls
  (`skills/sizing-memory/SKILL.md`).
- `BackendEntry::lora_archs` lists the archs whose runtime places a LoRA adapter; every other arch gets `--lora`
  refused (`skills/lora-adapter-support/SKILL.md`).
- The `server: ...` lines printed at load are read by the launcher and scripts: copy the wording of an existing
  runtime's lines.

## The settings profile (`src/arch/<id>/settings.cpp`)

What the arch reads, narrows and refuses of the server's settings, as data (`settings::Profile`,
`include/xenithium/settings/profile.hpp`), judged by one evaluator for the server, the launcher and the console:

- `has`: the capabilities its runtime has (`settings::Capability`, each names a feature, never a model);
- `reads`: keys it reads beyond its capabilities; `narrow`: tighter ranges or fewer values;
- `refuses_unread`: values of settings it does not read that it refuses; `rules`: needs / refuses / warns;
- `setup_key`: the key that picks a `<id>.tp<N>.env` preset; the context, rotary and expert limits of the checkpoint.

An arch on a reused runtime starts from that runtime's profile (`src/arch/llama/settings.cpp` is 20 lines on top of
`qwen35::runtime_profile`). The profile is the `settings` field of the arch's `ArchEntry`. After any change, run
`build/xenithium-settings snapshot --write` and `build/xenithium-settings docs --write` and read both diffs: the
snapshot lists the keys every arch reads. A new setting is `skills/adding-a-setting/SKILL.md`.

## The three serving features

A new arch implements all three, or refuses each it cannot have by name (settings profile rule + docs line with the
reason). Build them after the KL gate and in this order; each is checked against the same model without it.

| feature | what the arch provides | where | gate |
| --- | --- | --- | --- |
| prefix cache | `snap_capacity` > 0 and the `snap_*` methods that save, restore and fork a slot's state at a position, `resume`, `kv_trim`; `prefix_strict()` when a drafter's state depends on the token at the position; the snapshot's host bytes | the `StepModel` adapter, contract in the comments of `batch_engine.hpp` ("The prefix cache"); knobs `XEN_PREFIX_CACHE*` | a reply continued from a snapshot equals the cold reply (or the difference is measured and written in the brief); two requests on one document read it once; the second turn of a chat reports `cached_tokens`; off = byte-equal to a build without the cache |
| step graphs | the decode step recorded once per shape (rows, context bound) and replayed; the graph's VRAM counted in the memory plan and capped (`XEN_STEP_GRAPHS_MAX`, `XEN_GRAPH_ROOM_MIB`); `Capability::step_graphs` in the profile's `has` | the runtime's model class (qwen35 `step_graphs_wanted`, `graphs_recorded`) | replayed step equals the launched step bit for bit on every card count claimed; the first-use record time and per-graph MiB are measured and in the brief; a recording that cannot fit falls back to plain launches, never fails |
| tool-call grammar | `ChatFormat::tool_call_grammar(tools, parallel_calls, strict)` returning an xgrammar structural tag of the format's call markup (text and reasoning outside a call stay free), plus `calls_or_answer_grammar` when the format has an answer of its own | `src/text/chat/formats.cpp` (`qwen_xml_tool_grammar`, `muse_tool_grammar` are the patterns); setting `XEN_TOOL_GRAMMAR` | with the xgrammar build: every constrained call parses in the known-answer tool test, `syntax` and `strict` both; tool_choice named / required / none; a grammar dead end is a bug (an empty mask is ignored by the sampler) |

- Order inside one arch: prefix cache first (it changes what prefill does), step graphs second (they record the steps
  the cache's resumes produce), grammar last (host only, no VRAM).
- Each feature is opt-out, default on where the model supports it, and off must give the output of a build without it.
- A drafter keeps its own state: its snapshots, its pass graphs and its row layout are part of each feature, gated with
  the drafter on.
- Memory: snapshots cost host RAM, graphs cost VRAM per card. Both go into the arch's `demand` (`--plan`) through the
  same functions the load calls (`skills/sizing-memory/SKILL.md`), not into a constant.
