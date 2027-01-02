---
name: adding-a-model
description: "Use when adding a model family or checkpoint to Xenithium."
version: 0.1.0
author: Xenithium contributors
license: Apache-2.0
platforms: [linux]
metadata:
  tags: [models, arch, checkpoint, quantisation, tokenizer, chat-template, runtime, contributor]
---

# Adding a model

Instructions for a coding agent (and its human) who makes Xenithium serve a model it does not serve yet: a new model
family (a `config.json` `model_type` the engine refuses), or a new checkpoint of a served family in another weight
format or shape. The engine serves a model through an **arch**: model-specific code behind three interfaces, joined to
the rest of the engine by one line in each of three registries. Generic code never learns the model's name.

## When to Use

- The server refuses a checkpoint with `<dir>: no architecture module serves model_type '<value>'`.
- A served family's checkpoint in another weight format or with another shape is refused at load.
- A model PR asks "which files, which tests, which docs".

Don't use for: a new server setting (`skills/adding-a-setting/SKILL.md`), a kernel on its own
(`skills/writing-a-kernel/SKILL.md`), LoRA adapters (`skills/lora-adapter-support/SKILL.md`).

## Skills this one uses

| step | skill |
| --- | --- |
| every gate (KL against the reference, identity of the other models, goldens) | `skills/checking-model-output/SKILL.md` |
| a kernel for an op no kernel computes | `skills/writing-a-kernel/SKILL.md` |
| a launch whose shape depends on the card's Xe cores | `skills/launch-profiles/SKILL.md` |
| any VRAM buffer the model adds, the memory plan | `skills/sizing-memory/SKILL.md` |
| a setting the model needs that no other model reads | `skills/adding-a-setting/SKILL.md` |
| the README rows, `docs/models.md`, a model page | `skills/documentation-maintenance/SKILL.md` |

## The three parts of an arch

| part | what | where | always new? |
| --- | --- | --- | --- |
| arch module | reads `config.json` and the tensors: config, roles, validation, budget, dense plan | `src/arch/<id>/arch.cpp` | yes |
| runtime | the model on the cards: weights, prompt and decode steps, KV and state | `src/arch/<runtime>/` | no: reuse a runtime whose layers it varies |
| chat format | prompt renderer and output parser | `src/text/chat/` + one registry line | no: reuse one for a known tool-call syntax |

The runtime choice is `references/runtime-and-serving.md`.

Start from the arch in the tree that is closest to yours:

| your model | start from | it shows |
| --- | --- | --- |
| a dense decoder close to Llama / Qwen | `src/arch/llama/` | the smallest arch: an arch module and a settings profile on the qwen35 runtime |
| an MoE on an existing runtime | `src/arch/flint/` | its own MoE file, affine int4 weights, sliding windows with sinks |
| its own config layout or a vision tower | `src/arch/muse_glimmer/` | the config parser in its own file, a host test on a committed `config.json` |
| a step structure no runtime has | `src/arch/nemochonk/`, and `src/arch/qwen35/` for the full backend | a runtime of its own |

The numerics reference is the model authors' implementation (their published code and checkpoint), never another
inference engine.

## Rules

1. Model-specific code lives only in `src/arch/<id>/` and `include/xenithium/arch/<id>/`. Generic code (core, server,
   serve, model, tools) never compares an arch id or includes an arch header; the registries are the only exception.
   A runtime that serves several archs branches on config fields with neutral defaults, not on the arch id.
2. Registries are explicit lists with one line per entry. Why: a static library drops object files nothing
   references, so self-registered entries silently vanish.
3. Everything comes from `config.json` and the tensors. `parse_config` throws `std::runtime_error` naming the key; a
   value the code does not implement is refused at load with the value named (`src/arch/qwen35/arch.cpp` refuses
   `desc_act: true` that way). Byte budgets are computed from the checkpoint, never typed constants.
4. Reuse a weight format the loader reads (`references/weight-formats.md`). A new format is its own PR first.
5. Write the code yourself from the checkpoint, the config and the model's paper or model card. Reading the reference
   implementation to match its behaviour is fine; copying or translating code from another inference engine is not.
6. A new model changes no served model: every model whose runtime you touched gives byte-equal output before and
   after (`skills/checking-model-output/SKILL.md`, identity).
7. No Python at run time, no new third-party library. The engine's tools and gates are C++; goldens may be generated
   with the reference stack outside the repository and committed as data.
8. A new arch ships with the three serving features, not a promise of them later: the prefix cache, decode step graphs
   and the tool-call grammar. Each is implemented and gated in the PR (`references/runtime-and-serving.md`, "The three
   serving features"). A feature the model cannot have is refused by name in its settings profile and the docs, with the
   reason (a state that cannot be snapshotted, a step shape that changes every call, a chat format with no tool-call
   syntax); it is never silently absent. Why: a model without them is slower to first token on every later turn, slower
   per decode step, and its tool calls can come back malformed, so users see it as a worse engine, not a missing flag.

## Procedure

1. **Open or find an issue** naming the checkpoint (its Hugging Face repository), its `model_type`, its weight format
   (`quantization_config`), the card counts you will test and the arch you plan to start from. Done when a maintainer
   has seen the plan; a new runtime or a new weight format is agreed there before the code.
2. **Read the checkpoint**: `config.json`, the `model.safetensors.index.json` weight map, the shards' headers (names,
   dtypes, shapes). Write down the layer kinds, norms and their epsilon, rotary variant, attention shapes, MLP / MoE
   routing, each Linear's quantisation layout, the tokenizer flags, the chat template and the EOS ids. Done when every
   tensor name maps to one role.
3. **The arch module** (host only): `include/xenithium/arch/<id>/arch.hpp`, `src/arch/<id>/arch.cpp`,
   `src/arch/<id>/sources.cmake` (`xenithium_arch_sources(HOST arch.cpp settings.cpp)`), `<id>` added to
   `XENITHIUM_ARCHS` in `src/CMakeLists.txt`, and `arch::<id>::entry()` in `arch_registry()` in
   `src/model/registry.cpp` (a stricter `matches` before a looser one). `entry()` fills `model::ArchEntry`: id,
   description, launcher label, `model_type`, `matches`, `create`, `settings`, card text. The `model::Arch` methods:
   `describe`, `classify` (an unknown tensor is `Component::other`, never folded into a known role), `validate`,
   `budget`, `dense_plan`, `chat_format`. Done when `build/xenithium-inspect MODEL_DIR` exits 0 and its per-card
   budget matches the tensor bytes.
4. **The host test**: `tests/test_<id>.cpp` and `xenithium_test(<id> LIBS xenithium_model)`. It parses a committed
   `tests/data/<model>-config.json` and edited copies of it (a missing or unimplemented value must throw, naming the
   key), checks arch selection and a tensor role for every name, and runs `validate` and `budget` on the real
   checkpoint only when it is present (skipping with a message naming the variable that points at it otherwise).
   `tests/test_muse_glimmer.cpp` is the pattern for the config part. Done when `ctest -L host -R '^<id>$'` passes.
5. **Tokenizer and chat format** (host only). The tokenizer reads `tokenizer.json` generically and refuses a
   pre-tokenizer or normaliser it does not implement, naming it; extend `src/text/tokenizer.cpp` then. Golden:
   `tests/data/tokenizer_golden_<model>.json` (ids and decodes from the reference tokenizer) and a `run_model` line in
   `tests/test_tokenizer.cpp`. Chat format, in this order of preference: one line in `src/text/chat_registry.cpp` to an
   existing `ChatTemplate` (the checkpoint's own Jinja template renders, its tool-call syntax has a parser); a new
   `parser_<name>.cpp`; a built-in `template_<name>.cpp` only when the interpreter cannot render the template. Golden:
   `tests/data/chat_golden_<model>.json` checked by `tests/test_chat.cpp`; `build/xenithium-gen-chat-golden --model
   DIR --cases FILE --check` gates the Jinja interpreter against the reference prompts. Done when both goldens pass.
6. **Kernels** for every op no kernel computes (`skills/writing-a-kernel/SKILL.md`). Done when each has its bit-exact
   gate.
7. **The runtime and the backend** (`references/runtime-and-serving.md`): reuse one (config fields, the arch id in its
   `serve_entry()`) or write one (model, `core::StepModel` adapter with prompt log-probs, `serve.cpp`, one line in
   `src/serve/registry.cpp`). Done when the KL gate against the reference passes on every card count the PR claims.
7b. **The three serving features**, each after the KL gate and each with its own gate (`references/runtime-and-serving.md`,
   "The three serving features"): the prefix cache (`snap_*`, `resume`, `kv_trim`), decode step graphs (record once
   per step shape, replay after), and the tool-call grammar (`ChatFormat::tool_call_grammar` and
   `calls_or_answer_grammar`). Done when a continued reply, a replayed step and a constrained tool call each equal their
   plain counterpart, or the difference is measured and named in the setting's brief.
8. **The settings profile** in `src/arch/<id>/settings.cpp`, then `build/xenithium-settings snapshot --write` and
   `docs --write`. Done when the snapshot lists exactly the keys the arch reads and `xenithium-settings docs --check`
   exits 0.
9. **Presets and docs**: `models/presets/<id>.env` (plus `<id>.tp<N>.env` per card count) with a header saying what
   it sets and why; `build/xenithium-settings lint-presets` clean. The README's supported-models row and capability
   line, `docs/models.md` (the `model_type` table and the local-name table), and a `docs/<model>.md` page when the
   model has setup steps: the checkpoints and weight formats tested, the card counts, measured speeds with their
   hardware and settings, and the known limitations. Done when every number in them comes from a run of yours.
10. **Gates and the PR** (`skills/checking-model-output/SKILL.md`). Done when the PR's `Gates` section lists: the
    build with no warning, `ctest -L host`, the new host tests and goldens, each new kernel's gate, KL and top-1
    against the reference with the reference's self-KL, alone-versus-batched identity, identity of the other models on
    the runtime you touched, the three serving-feature gates (prefix cache, step graphs, tool grammar) or the named
    refusal of each, and a served smoke (a chat, a tool call, a long prompt, a long reply, a second turn that hits the
    cache).

## Pitfalls

- Every unit test passed while the model was wrong because the test and the code shared one wrong reading of
  `config.json`: run the whole-model KL gate as soon as the model runs, not at the end.
- A `matches` that accepts another family's config (a shared `architectures[]` name) steals its checkpoints: check
  `model_type` first and keep the stricter entry earlier in `arch_registry()`.
- A multimodal checkpoint keeps the language model's fields under `text_config`.
- A test that needs a checkpoint must skip, not fail, when it is absent, and take its path from an environment
  variable (`XENITHIUM_TOKENIZER_MODEL` is the pattern).
- A chat template that calls `strftime_now` puts the date in the prompt: pin it in goldens and A/B runs.
- A designated initialiser that names only some members fails the warnings-as-errors build under `icpx`
  (`-Wmissing-designated-field-initializers`): name every member, or default-construct and assign.

## Verification

- `build/xenithium-inspect MODEL_DIR` exits 0; the new host test and both goldens pass; the build prints no warning.
- The KL table against the reference (with its self-KL) and the identity results are in the PR, per card count.
- A served second turn reports `cached_tokens` > 0; the step-graph run logs a replay and matches the ungraphed run
  token for token; a request with `tools` and `XEN_TOOL_GRAMMAR` on returns a parseable call (or each feature's refusal
  is printed at start and listed in the docs).
- `xenithium-settings snapshot --check`, `docs --check` and `lint-presets` exit 0; the README and `docs/models.md`
  name the model, its checkpoints and the card counts it was tested on.
