# Contributing to Xenithium

Thank you for helping. Bug fixes, new models, kernels, server features, docs and test reports from other hardware are
all welcome. This page has the rules every contribution follows and, for each kind of change, the skill that holds
its procedure. For a new model, a new runtime, a new weight format or any large change, open an issue first (or
comment on an existing one) so the plan is agreed before the code is written.

## Use the skills: they are the contribution procedure

The repository ships the procedure for each kind of change as a skill: a `SKILL.md` file under [`skills/`](skills/)
with the files to touch, the order of work, the tests and the gates a reviewer checks. They are written for coding
agents and read as plain step-by-step guides by people.

Before you change code, find every row below that matches your change and follow the skills it names. If you work with
a coding agent, have it load those skills before it edits anything (an agent that does not discover `skills/` on its
own can be given the file paths). A reviewer checks the pull request against the same skills.

| Your change | Skills you must use |
| --- | --- |
| A new model family, or a new checkpoint or weight format of a served model | [adding-a-model](skills/adding-a-model/SKILL.md), [checking-model-output](skills/checking-model-output/SKILL.md), and the skills adding-a-model names for its steps |
| A new or changed GPU kernel, or a CPU reference kernel | [writing-a-kernel](skills/writing-a-kernel/SKILL.md), [checking-model-output](skills/checking-model-output/SKILL.md) |
| Any change on the path a model's tokens take (an arch's runtime, the loader, the sampler, the KV cache, the batch engine, the tokenizer, a chat template or parser), refactors included | [checking-model-output](skills/checking-model-output/SKILL.md) |
| A server setting: a new flag or `XEN_*` key, a default, a range, a refusal, a rename | [adding-a-setting](skills/adding-a-setting/SKILL.md) |
| A buffer in VRAM added, resized or removed | [sizing-memory](skills/sizing-memory/SKILL.md) |
| A kernel launch whose shape depends on the card's Xe core count, or a launch constant (rows per pass, tiles, threads) tuned on one card | [launch-profiles](skills/launch-profiles/SKILL.md) |
| LoRA adapter support: a module, a model, an adapter variant | [lora-adapter-support](skills/lora-adapter-support/SKILL.md) |
| `README.md` or a page under `docs/` | [documentation-maintenance](skills/documentation-maintenance/SKILL.md) |

- A change that matches several rows uses every skill they name (a new model usually adds settings, buffers and docs
  too).
- The pull request names the skills it followed.
- A skill that is wrong, out of date or missing a step you needed is fixed in the same pull request, so the next
  contributor gets the corrected procedure.
- A change no row covers (the web console, the benchmark tool, scripts) follows the rules below, and its pull request
  says how it was tested.

## Rules for every contribution

### Licence and origin

- Xenithium is licensed under the Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). A contribution you submit
  is licensed under the same terms (section 5 of the licence).
- Write the code yourself. Do not copy or translate code from other inference engines. Reading a model's reference
  implementation, its paper or its model card to match its behaviour is expected; generating test goldens with the
  reference stack is fine.
- An idea, algorithm or file format taken from someone else's published work is credited in [NOTICE](NOTICE), as the
  existing entries do.
- No Python at run time and no new third-party library without agreeing it in an issue first. The engine's tools and
  tests are C++; an offline helper under `scripts/` (a checkpoint or adapter converter) may be a script.

### Architecture

- Dependencies point inward: tools, then the server, then the core, then the model interfaces. Model-specific code
  lives only in `src/arch/<id>/` behind `model::Arch` and `core::StepModel`; generic code never compares an arch id.
- New behaviour is a new implementation of an interface or one line in a registry, never `if (arch == ...)` or a
  boolean passed through several signatures (group options in a struct).
- A new feature is opt-in. Switched off, it reads nothing, books no VRAM, launches nothing extra and leaves every
  output byte-equal to the build before it.
- A speed change that keeps every output byte-equal may be on by default, once the identity gate of
  [checking-model-output](skills/checking-model-output/SKILL.md) passes on the default settings with inputs that reach
  the new path.
- A setting is parsed in one place (the settings catalog) and carried in the options struct; a combination that is
  not supported is refused with its reason.
- A change that alters a model's output (another precision, another summation order) stays behind a switch, off by
  default, unless the maintainers decide otherwise from its KL and speed tables.

### Code

- Modern C++20 that is easy to read and extend: one function, one job, a name that says it; names carry units
  (`prefill_part_ms`); a named `constexpr` saying where a value comes from instead of a magic number.
- RAII (no naked `new` / `delete`, no manual unlock), `std::span` / `std::string_view` views, `enum class`,
  `std::optional` / `std::variant` instead of sentinels, `[[nodiscard]]`, concepts instead of SFINAE, designated
  initialisers for options, const-correct code. Hot kernel loops keep their fastest form; the code around them follows
  these rules.
- Style: 2-space indent, lines up to about 160 columns, `snake_case` functions and files, `CamelCase` types, `kName`
  constants, a trailing `_` on members, namespaces `xenithium::<layer>` and `xenithium::arch::<id>`. A new file starts
  with a one-line comment saying what it is (`// Xenithium · <what>`).
- Comments say why and what must stay true, not what the next line does.
- Errors name the failing value and how to fix it.
- No dead, commented-out or temporary code; factor code out at its second user.
- No build warnings: build with warnings as errors (below).
- English only: code, comments, docs, commit messages.

### Tests and measurements

- Every behaviour change comes with its test; a bug fix comes with a test that fails on the code before the fix.
- Changes on a model path prove their output with the gate [checking-model-output](skills/checking-model-output/SKILL.md)
  names for them.
- Every number in a pull request or in the docs was measured, and says on what hardware, with which settings and by
  which method. An estimate is labelled as one.
- A speed claim compares the base build and the new one on the same host, interleaved (base, new, new, base), at
  least three runs each, and gives the ranges. Ranges that overlap are no gain, and a gain under 0.5 % is not claimed.
  Why: run-to-run spread can be as large as one change's gain, and only ranges show which it is.
- Code, tests and docs do not name other inference engines: write "the reference" (the implementation a result was
  matched against) or name the technique. Attribution belongs in [NOTICE](NOTICE).

## Build and test

```bash
scripts/install-deps.sh                     # once: the oneAPI compiler, the GPU runtime, oneDNN
source scripts/oneapi-env.sh
cmake -S . -B build -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release -DCMAKE_COMPILE_WARNING_AS_ERROR=ON
scripts/build-host.sh                       # incremental build into build/
ctest --test-dir build -L host --output-on-failure
scripts/test.sh                             # the host tests, then the GPU tests when no other GPU process holds the cards
```

The GPU tests need Intel Arc Pro B-series cards. Without them, or with fewer cards than a change affects, run the host
tests and list in the pull request which GPU tests and model gates you could not run; a maintainer runs them. A build
with a device compiler (IGC) other than the tested one runs the checks in [README.md](README.md#device-compiler-versions)
once.

## Pull requests

- Open pull requests against the development branch `dev/rc`; `master` holds releases.
- One topic per pull request. A refactor goes in its own pull request, or at least its own commits, apart from a
  behaviour change.
- Commit subjects read `area: what changed`, where the area is an arch id (`qwen35`, `nemochonk`) or a part of the
  engine (`kernels`, `server`, `launch`, `console`, `docs`, `skills`).
- The pull request description has four sections:
  - **Problem**: what was wrong or missing, for whom.
  - **How it works**: one bullet per changed function, struct field, setting or file, and why the result holds.
  - **Measured**: the hardware, the method and the numbers before and after, with their ranges.
  - **Gates**: each gate you ran with its result, and each one you could not run with the reason.
- Commit under a name and e-mail that GitHub links to your account. If an agent commits for you, set `user.name` and
  `user.email` in the repository it commits from.
- Keep out unrelated edits, host-specific files, personal paths, scratch probes and generated reports.
- Your commits are merged as you wrote them, under a merge commit; the maintainers may add follow-up commits after
  the merge to fit the repository's rules.

Checklist to copy into the description:

```
- [ ] Skills followed: <names>
- [ ] Build with -DCMAKE_COMPILE_WARNING_AS_ERROR=ON: no warnings
- [ ] ctest -L host passes
- [ ] GPU tests and model gates for this change: run (results in Gates) or listed as not run, with the reason
- [ ] Settings docs and snapshot regenerated if a setting changed
- [ ] No code copied from other engines; NOTICE updated if the work builds on someone's idea or format
```

## New models

The procedure is [adding-a-model](skills/adding-a-model/SKILL.md). In short:

- **Weight formats.** A model is served from the checkpoint as published (`config.json`, safetensors, its
  `quantization_config`). It reuses a weight format the engine already reads: int4 GPTQ / AutoRound,
  compressed-tensors (with or without zero points), MLX affine int4, FP8 block-scaled experts, MXFP4 experts
  ([the list](skills/adding-a-model/references/weight-formats.md)). There is no requirement to cover every weight /
  activation combination: activations are bf16 unless a kernel's int8 path passed a KL gate or the checkpoint was
  tuned for int8 activations. A new format is a separate pull request with its loader, kernels and gates.
- **Reference implementation.** Start from the arch in the tree closest to yours (`llama` for a dense decoder, `flint`
  for an MoE, `muse_glimmer` for its own config layout or a vision tower, `nemochonk` for a runtime of its own). The
  numerics reference is the model authors' own implementation.
- **Structure.** Each model has its own arch module in `src/arch/<id>/`, joined to the engine by one line in each
  registry; it reuses a runtime when its layers are a variant of one.
- **Tests.** A host test of the config parser and tensor roles, tokenizer and chat-template goldens, a bit-exact test
  for each new kernel, KL against the reference implementation, alone-versus-batched identity, and identity of the
  other models on any runtime the change touches.
- **Docs.** A row in the README's supported models, `docs/models.md`, presets in `models/presets/`, and a page for the
  model with the checkpoints and weight formats tested, the card counts, measured speeds and known limitations.

## Reporting a bug

Open an issue with the version (`curl -s http://localhost:8000/version`, or `git describe --tags` for a build from
source), the cards and their count, the driver packages and the device compiler version (`ocloc --version`), the
settings file or command line, and the server log from the start to the failure.
