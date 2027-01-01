---
name: writing-a-kernel
description: "Use when adding or changing a GPU kernel or its reference."
version: 0.1.0
author: Xenithium contributors
license: Apache-2.0
platforms: [linux]
metadata:
  tags: [kernels, sycl, esimd, dpas, reference, bit-exact, contributor]
---

# Writing a GPU kernel

Instructions for a coding agent (and its human) who adds a device kernel, changes one, or adds the CPU reference a
kernel is checked against. Kernels are SYCL / ESIMD, compiled ahead of time for Battlemage (`bmg`), and every one is
bit-exact against a host reference before anyone times it. Which gate a change to an existing kernel needs at the
model level is `skills/checking-model-output/SKILL.md`; a launch whose shape depends on the card's Xe core count is
`skills/launch-profiles/SKILL.md`.

## When to Use

- A model needs an op no kernel computes yet (a new attention variant, norm, MoE layout, weight format).
- A kernel gets a new shape, a new row count, a faster body or another weight layout.
- A CPU reference is added or corrected.

Don't use for: a whole decode or prompt step's speed (measure the step served, `docs/bench-guide.md`); a new weight
format's loader side (`skills/adding-a-model/references/weight-formats.md`).

## Where a kernel lives

| What | Where |
| --- | --- |
| the kernel | `src/kernels/<family>/<op>.cpp`, its public header in `include/xenithium/kernels/<family>/` |
| private device helpers of a family | `src/kernels/<family>/*.hpp` |
| the CPU reference | `src/kernels/<family>/<op>_ref.cpp`, declared in the family's public header |
| the build list | the family's `xenithium_kernel_family(...)` block in `src/kernels/CMakeLists.txt` |
| a new family | one more `xenithium_kernel_family(<dir> ...)` block |
| the gate | `tests/test_<op>.cpp` plus `xenithium_test(<op> GPU LIBS xenithium_kernels)` in `tests/CMakeLists.txt` |
| timing | a subcommand of `tools/probe/` (declared in `probe.hpp`, dispatched in `main.cpp`) |

A family's block lists its files under `SOURCES` (128 GRF), `XL` (only kernels that spill at 128 GRF) or `REF` (host
references).

A kernel is named by the op it computes, not by the first model that needed it, and goes to that op's family
(`moe/moe_aff.cpp` is the affine-quantised MoE, used by flint). Arch-specific shapes are parameters or template
arguments. The families and their ops are listed in `src/kernels/CMakeLists.txt`; which kernel runs where for the
dense 27B is in `docs/kernel-map.md`.

## Rules

1. The CPU reference comes first: plain loops, the exact rounding points the model applies (bf16 where it rounds,
   the accumulator type it sums in). `REF` sources build into `xenithium_pack` with `-fp-model=precise`. Why: in a SYCL
   translation unit fast math removes roundings silently, so a reference compiled there can agree with a wrong kernel.
2. Bit-exact before any timing: the gate checks every shape the kernel claims plus a degenerate input (all-zero
   weights, a single row), with the output buffer poisoned first. Why: a fast wrong kernel is the usual result of a
   layout bug. A kernel whose sums cannot be exact (another order on purpose) gets an exact-input mode that is
   bit-exact, plus a bound against a double reference with the device's roundings, and run-to-run identity.
3. Row counts are compile-time shapes dispatched from the host (`include/xenithium/kernels/rows.hpp`), never a
   runtime branch inside the kernel, and a row's bits do not depend on how many rows its step carries. Why: the batch
   engine relies on a reply decoded alone being equal to the same reply batched with others.
4. Every USM allocation is at least 4 KiB aligned. Why: a 512-byte ESIMD block load from a smaller alignment faults
   the GPU.
5. Assert the DPAS execution width you compiled for (16 on Xe2). Why: width 8 compiles and computes garbage silently.
6. A kernel goes to `XL` (256 GRF) only if it spills at 128. Why: at 256 GRF a kernel gets half the threads per EU, so
   a kernel that does not spill gets slower. Check with `cmake -DXENITHIUM_DEVICE_COMPILER_NOTES=ON` and the build
   log's `Spill memory used = N bytes for kernel ...` lines; the default build hides those notes.
7. No new third-party library and no collective library between cards: a two-card sum is a write into the peer's
   mailbox plus a local reduce (`src/kernels/comm/`).
8. A restructure of device arithmetic is a numerics change until the model's dumps say otherwise (identity or KL,
   `skills/checking-model-output/SKILL.md`). "Only the layout changed" is not a proof: reshaping a shared-memory read
   has moved bits before.

## Procedure

1. **Write the reference** in the family's header and `<op>_ref.cpp`, listed under `REF`. Done when it builds in
   `xenithium_pack` and runs on the real shapes (taken from the checkpoint's `config.json`, not typed by hand).
2. **Spike the kernel** outside the tree if it helps (one translation unit with `icpx -fsycl` builds in seconds), with
   real shapes, full-entropy data and the reference check. Done when it prints bit-exact.
3. **Move it into the family** under `SOURCES` (or `XL` after rule 6), with its header carrying the semantics and the
   rounding points. Done when `scripts/build-host.sh` builds with no warning.
4. **Write the gate** `tests/test_<op>.cpp` and its `xenithium_test(... GPU ...)` line: every claimed shape, every row
   shape, a degenerate input, outputs poisoned. Done when `ctest --test-dir build -R '^<op>$'` passes with free cards
   and the gate's pass count grew by your cases.
5. **Time it** with a probe subcommand: full-entropy data (constant fills compress), weights rotated past the cache
   (more than four times the L2), warmed up, several repeats. Judge it against its byte floor: the bytes it must read
   divided by the card's read floor (`floor_gbs` in `include/xenithium/util/cards.hpp`), per card. Done when the PR
   states the time, the floor and the card.
6. **Wire it into the model** behind the interface its caller already uses, then run the model-level gate. Done when
   the gate from `skills/checking-model-output/SKILL.md` passes and the step's speed A/B follows the speed-claim rule
   in `CONTRIBUTING.md` (interleaved arms, ranges).

## Pitfalls

- Constant or low-entropy test data hides layout bugs and reads up to twice the real bandwidth.
- A test that passes only with spare room after its buffers is hiding an out-of-bounds write. Fix the kernel, or
  make its real write extent (rows rounded up to the kernel's shape) a named size that the memory plan and the test
  both use. Room added in the test alone leaves the write in production.
- A kernel test that never runs the 8-row or 16-row shape passes while that shape is broken.
- `break`, `return` or a runtime-index `if` inside a `#pragma unroll` ESIMD loop can miscompile or crash the device
  compiler on another IGC version even when it builds here: unroll by hand or predicate.
- An ESIMD work-group of 64 items reduced across items gave wrong sums silently: stay at 32 items or fewer.
- A device compiler other than the tested one (`README.md`, "Device compiler versions") can miscompile a kernel that
  passes here; after a build with another IGC run `ctest -L gpu -R '^(moe|wire|gqa)$'`.
- A GPU fault (`CAT error`, `Engine reset`, `Timedout job` in `journalctl -k`) during a test run voids that run even
  when its summary passes.

## Verification

- The reference is under `REF`, the kernel under `SOURCES` or `XL` with the spill line that justifies `XL`.
- The kernel's gate passes with every claimed shape and a degenerate input; the build prints no warning.
- The PR gives the kernel's time against its byte floor with the card, and the model-level gate's result.
