---
name: checking-model-output
description: "Use when proving a change kept or matched model output."
version: 0.1.0
author: Xenithium contributors
license: Apache-2.0
platforms: [linux]
metadata:
  tags: [gates, tests, kl, perplexity, numerics, bit-exact, goldens, contributor]
---

# Checking a change against the model's output

Instructions for a coding agent (and its human) whose change touches anything a model's tokens pass through: which
gate the change needs, how to run it with the tools in this repository, and what the pull request's `Gates` section
must say. A change is not done because the build passes and the replies "look right": every class of change below has
one gate that proves it, and the PR names it with its result.

## When to Use

- A change to a kernel, an arch's runtime, the weight loader, the sampler, the KV cache, the batch engine, the
  tokenizer, a chat template or an output parser.
- A new model or a new checkpoint format: its output against the model authors' reference implementation.
- A speed change that alters arithmetic: another precision, another summation order, a fused path that rounds at
  another point.
- A refactor of code on a model path ("no behaviour change" is a claim this skill proves).

Don't use for: measuring speed (`docs/bench-guide.md`, `build/xenithium-bench`); writing the kernel itself
(`skills/writing-a-kernel/SKILL.md`).

## Pick the gate

| the change | the gate | it passes when |
| --- | --- | --- |
| refactor, move, rename; an opt-in feature switched off | identity | replies and log-prob dumps byte-equal to the base build's |
| a speed change on by default that claims the same output | identity, on the default settings | as above, from inputs that reach the new path, plus proof it ran (a log line, a host test's pick) |
| a new or changed kernel | bit-exact against its CPU reference | every claimed shape and a degenerate input give equal bits |
| numerics: precision, summation order, KV format, a fused path | KL beside a null variant | KL(base \|\| new) not above the null's |
| a new model or checkpoint format | KL against the reference implementation | KL and top-1 within the reference's self-KL and the null |
| tokenizer, chat template, output parser | goldens | ids, prompts, parsed messages equal to the reference stack's |
| several sequences per step, a drafter, prompts in parts | rows | a reply alone equals it batched, drafted or read in parts |

A change that falls in two rows runs both gates. Identity means `cmp` prints nothing; KL is read on held-out text, the
switch is kept, and a new model's ppl lands close to the reference's.

## Rules

1. Compare against the base build. Build the PR's merge base in its own build directory and keep its binaries; every
   comparison is base against new on the same host, the same settings and the same card count. Why: a number from
   another build, host or setting compares nothing.
2. One model load, many cases. A load takes tens of seconds; the cases are cheap. Put every case on one load and state
   the number of runs before starting them.
3. Judge numerics by KL beside a null variant, never against zero. Any change of bits moves whole-model KL to a floor
   (about 0.02 on Qwen3.8 Flash-Next, teacher-forced) and moves ppl by about 1 %. The null variant is the same
   precision with another fp32 summation order, or the prompt path against the decode path on the same text. Why:
   without the null, a harmless reordering and a real precision loss read the same.
4. Gate the whole model before trusting layer-by-layer agreement. Why: a wrong reading of `config.json` shared by the
   code and its unit tests passes every unit test while the model's ppl is orders of magnitude off the reference's.
5. A path behind a size threshold is tested only by inputs past it: a text longer than the prompt chunk and the
   attention selection budget for prompt paths, rows past 4 for 8-row kernel shapes, several sequences for batched
   steps.
6. Dump the reference twice and report its self-KL beside engine-against-reference KL. Why: the reference is not
   deterministic either, and its spread is the scale the engine's number is read on.
7. A task score (a question set, a coding set) goes beside KL, never instead. Why: such scores sit near their ceiling
   and stay tied while a large share of the replies' text changed.
8. A numerics change is off by default unless the maintainers decide otherwise from your KL table and your speed
   table: keep the switch, and put old and new KL / ppl beside the speed gain in the PR.

## Tools

- Gates registered with ctest, labelled `host` or `gpu`: `ctest --test-dir build -L host --output-on-failure`, then
  `-L gpu` with free cards. `scripts/test.sh` runs both and skips the GPU part while another GPU process or container
  holds the cards.
- Token file for the KL tools: an int32 chunk count, then per chunk an int32 length and the ids
  (`include/xenithium/eval/reference.hpp`). Write it from the reference tokenizer's ids with a few lines of your own,
  outside the repository; held-out text, not the model's training or calibration data.
- `build/xenithium-kl dump --tokens FILE --out REF.xlp --base-url URL --model NAME [--k 20]`: sends every chunk as
  token ids to `/v1/completions` with `prompt_logprobs` and `return_tokens_as_token_ids`. It works against any server
  that answers those fields: the reference server, and `xenithium-server` itself for an arch whose step model offers
  prompt log-probs. Keep `k` at 20 or below: `xenithium-server` refuses `prompt_logprobs` above 20, and a reference
  server may cap it lower.
- `build/xenithium-kl compare REF.xlp TEST.xlp [--buckets 128,512,2048,8192,32768]`: KL(REF || TEST) per position
  bucket, the ppl of each side and top-1 agreement.
- Without a server: the probe's model commands write the same dumps (`build/xenithium-probe model` for qwen38,
  `model35` for qwen35; `--ppl FILE --lp-out DIR`, the directory created first; `--lp-ref F` scores against a
  reference dump exactly).
- Served identity: start the base and the new server with the same settings file, send the same requests at
  temperature 0, compare the replies byte for byte.

## Procedure

1. **Classify the change** with the table. Done when you can name the gate, the reference it compares against and the
   base commit.
2. **Build both arms** in separate build directories (`cmake -S . -B build-base ...` at the base commit,
   `scripts/build-host.sh` for yours). Done when both build with no warning and you know which binary is which.
3. **Run the control first**: base against base, or new with the change switched off against base. Done when it reads
   identical (identity gates) or KL 0 (KL gates). A control that differs is a bug in the harness or a run-to-run
   effect to find before anything else.
4. **Run the gate.** For a numerics change, run the null variant on the same load. For a new model, dump the reference
   twice. Done when each run's output ends with its result line and the kernel log shows no GPU fault in the run's
   window (`journalctl -k` for `CAT error`, `Engine reset` or `Timedout job`).
5. **Write the `Gates` section** of the PR: one line per gate with the model and checkpoint, card count, settings
   that differ from the preset, the reference, and the result (the tool's own summary line). Then what you could not
   run and why (no second card, no four cards, no reference server). Done when every gate the table asks for is
   either reported or listed as not run.

## Pitfalls

- Probe defaults can differ from the served preset: pass the preset's numerics settings so the gate runs the path
  users get.
- Kernel tests at 1-4 rows passed while the 8-row path was broken: test every row shape a kernel has.
- A null variant that reads KL 0 tested nothing: check that it moves bits before leaning on it.
- Chat replies compared across a UTC midnight: a template that calls `strftime_now` puts the date in the prompt, so
  every reply moves with nothing else changed. Keep both arms within one UTC day.
- A GPU run whose window holds an engine reset proves nothing even when its summary passes: the card recovers and the
  test finishes on data that spans the reset.
- `--lp-out DIR` fails when the directory does not exist.

## Verification

- The PR's `Gates` section names, for each row of the table the change falls in, the gate, its configuration and its
  result line, and lists the gates not run with the reason.
- `ctest -L host` passes on the final tree, and the GPU tests whose source names the changed code pass with free cards.
