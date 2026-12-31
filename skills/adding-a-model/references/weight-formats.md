# Weight formats the engine reads

Answers: which checkpoint weight formats the loader and the kernels read today, what "W4A16" or "W4A8" means here,
and what a new format takes. Read it before choosing the checkpoint a new model is served from, and before adding a
format.

## The policy

- A model is served from the checkpoint its authors (or a quantiser) publish: `config.json`, `*.safetensors` and its
  `quantization_config`, read as they are (`docs/models.md`). There is no conversion step for users.
- A new model reuses a format below. A PR names the exact checkpoints it was tested with; supporting more formats of
  the same model is welcome as later PRs, each with its own gates.
- There is no requirement to cover every weight / activation combination. The weight format is the checkpoint's; the
  activation precision is the engine's choice per kernel: bf16 by default, int8 only where a KL gate kept it (a
  numerics change, `skills/checking-model-output/SKILL.md`) or where the checkpoint was tuned for int8 activations
  (AutoRound `act_bits: 8`, read by qwen38 for its decode experts). No path quantises activations to 4 bits.
- A format the loader cannot read is refused at load with the value it read and the values it takes, never loaded
  approximately. `src/arch/qwen35/arch.cpp` (`quantization_config.quant_method '...' (want compressed-tensors,
  auto-round or gptq)`) is the pattern.

## Dense (non-expert) matrices: `model::DenseSpec` (`include/xenithium/model/arch.hpp`)

An arch's `dense_plan()` says, per tensor, how it is split over the cards (`Split`) and stored (`Store`); the loader
(`src/load/dense_store.cpp`, `src/load/dense_layout.cpp`) does the rest.

| `Store` | the checkpoint holds | on the card |
| --- | --- | --- |
| `raw` | any tensor (vectors, tables) | the bytes as stored; f16 converted to bf16 |
| `bf16` | a bf16 Linear | bf16 |
| `i8` | a bf16 Linear | int8, one scale per row, quantised at load |
| `w4` | an int4 Linear, layout `W4Layout` below | the engine's W4 block layout |
| `w4r` | a bf16 Linear | int4 by round-to-nearest at load (group 128, fp16 scale), then as `w4` |
| `w4d` | a GPTQ int4 Linear | dequantised at load to the dense precision |

| `W4Layout` | checkpoint tensors | served example |
| --- | --- | --- |
| `ct` | compressed-tensors pack-quantized, symmetric: `weight_packed` [n][k/8], `weight_scale` [n][k/128] | Qwen3.8-27B W4A16 (the dbirks export, stored as compressed-tensors) |
| `gptq` | GPTQ / AutoRound (`auto_round:auto_gptq` packing), symmetric: `qweight` [k/8][n], `scales` [k/128][n], `qzeros` [k/128][n/8] (all `0x77777777`) | Swift-1.5 27B AutoRound, the 27B int4-baked export, Muse-Glimmer GPTQ |
| `ct_zp` | compressed-tensors asymmetric: `weight_packed` [n][k/8], `weight_scale` [n][k/group], `weight_zero_point` I32 [n/8][k/group] | Nanbeige4.3-33B (`llama`) |
| `mlx` | MLX affine: `weight` U8 [n][k/2], `scales` and `biases` bf16 [n][k/group], group 64 | Recursive Flint (`flint`) |

`ct` and `gptq` land in the same block layout on the card, so every int4 GEMM serves both. The archs check the
`quantization_config` keys before any tensor is read: for example GPTQ with `desc_act: true` (activation order) is
refused, and AutoRound must use the `auto_round:auto_gptq` packing.

## Routed experts (MoE)

| format | checkpoint | kernels | served example |
| --- | --- | --- | --- |
| int4 symmetric, group 128, `auto_round:auto_gptq` packing | AutoRound / GPTQ exports | `src/kernels/moe/` (`moe`, `moe_rows`) | Qwen3.8 Flash-Next, Qwen4-35B-A3B W4A16 |
| MLX affine int4 | MLX export | `src/kernels/moe/moe_aff*.cpp` | Recursive Flint |
| FP8 E4M3, 128 x 128 blocks, F32 `weight_scale_inv` (`quant_method: fp8`) | the published FP8 checkpoint | `src/kernels/moe/moe_fp8.cpp`; weights widened, activations bf16 (W8A16) | Qwen4-35B-A3B FP8 |
| MXFP4 (E2M1 codes, E8M0 scales) | the published checkpoint | `src/arch/nemochonk/` | NemoChonk Nano |

## Names used in the docs

- `W4A16`: int4 weights, bf16 activations (the default decode path of the int4 models).
- `W4A8`: int4 weights, activations quantised to int8 at run time inside a kernel (some prompt paths, and qwen38's
  decode experts for a checkpoint tuned with `act_bits: 8`).
- `W8A16`: FP8 expert weights widened in the kernel, bf16 activations (the Qwen4-35B-A3B FP8 checkpoint).

## Adding a format

A format no row above reads is its own PR, ahead of the model that needs it:

1. The loader side: a `Store` or `W4Layout` value (or an expert format of the arch's runtime) with its tensors' names,
   dtypes and shapes checked in the arch's `validate()`, and a `quantization_config` check that refuses every value
   it does not read.
2. Every consumer of a shared enum gets the new value or an explicit refusal. Why: a `x == a ? ... : b-path` silently
   runs a new value down the wrong path with the wrong strides.
3. The kernels and their CPU references (`skills/writing-a-kernel/SKILL.md`), bit-exact on every shape.
4. Memory: the new layout's bytes per card through the same function the load calls (`skills/sizing-memory/SKILL.md`).
5. One stored copy of the weights. A second layout of the same matrix in VRAM is not accepted: it comes out of the KV
   cache. Repack per call into a scratch buffer, or move every reader to the new layout.
6. The model-level gate: KL of the new format against the reference implementation on the same checkpoint
   (`skills/checking-model-output/SKILL.md`), and identity for every model that does not use it.
