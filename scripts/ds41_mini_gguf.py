#!/usr/bin/env python3
# ds41_mini_gguf.py [--gguf-py DIR] SHARD1 OUT.gguf: a 6-layer DeepSeek-V4.1-Flash GGUF for the csa_ref check against
# llama.cpp (tests/test_csa_host.cpp).
#   SHARD1    the first shard of the IQ2_XXS build (NAME-00001-of-0000N.gguf); the other shards are found beside it
#   --gguf-py llama.cpp's gguf-py folder, when the gguf package is not installed
#
# New layer i is old layer OLD[i] of the IQ2_XXS build, with its own attention role (compress ratio, kv / index /
# candidate source). The attention matrices and the compressor / indexer matrices are decoded to F32 with gguf-py, so
# that llama.cpp on the CPU computes them in fp32 (with Q8_0 / Q5_K / BF16 weights it rounds the activations first).
# The routed experts are cut to the first 8 (top-6 of 8), output.weight is a copy of token_embd (the logits are not
# checked), and there is no Engram table (no ple.* keys). candidate_top_k_blocks is 96, not 2048: with 2048 blocks of
# 8 rows every block is a candidate below 16,384 compressed rows, so a 3,000-token test would not exercise the
# candidate mask (96 x 8 = 768 rows > top_k 512 + 7). Reads about 1.6 GB of the GGUF; drops those pages after.
import argparse, os, re, sys

ap = argparse.ArgumentParser(description="a 6-layer DeepSeek-V4.1-Flash test GGUF")
ap.add_argument("--gguf-py", help="llama.cpp's gguf-py folder (when the gguf package is not installed)")
ap.add_argument("shard1", help="the first shard of the IQ2_XXS build (NAME-00001-of-0000N.gguf)")
ap.add_argument("out", help="the GGUF to write")
args = ap.parse_args()
if args.gguf_py:
    sys.path.insert(0, args.gguf_py)
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType, GGMLQuantizationType as Q
from gguf.quants import dequantize

m = re.match(r"(.*-)(\d{5})-of-(\d{5})\.gguf$", args.shard1)
if not m or int(m.group(2)) != 1:
    sys.exit(f"{args.shard1}: want the first shard, NAME-00001-of-0000N.gguf")
SHARDS = [f"{m.group(1)}{k:05d}-of-{m.group(3)}.gguf" for k in range(1, int(m.group(3)) + 1)]
OLD = [0, 2, 3, 20, 24, 25]
RATIOS = [0, 2, 2, 1, 1, 1]
KV_SRC, IDX_SRC, CAND_SRC, CAND_BLOCKS = [1, 3], [1, 3, 4], 3, 96
N_EXPERT = 8
A = "deepseek41."

F32_NAMES = {"attn_q_a.weight", "attn_q_b.weight", "attn_kv.weight", "attn_output_a.weight", "attn_output_b.weight",
             "attn_compressor_kv.weight", "attn_compressor_gate.weight", "indexer.attn_k.weight",
             "indexer.attn_q_b.weight", "indexer.proj.weight", "ffn_gate_inp.weight"}
EXPERTS = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_inp.weight", "exp_probs_b.bias"}
SKIP = {"exp_probs_b_vl.bias"}

head = GGUFReader(SHARDS[0])
src = {}
for path in SHARDS:
    for t in (head if path == SHARDS[0] else GGUFReader(path)).tensors:
        src.setdefault(t.name, (path, t))

# (new name, source tensor, how): how = "f32" (decode), "raw" (bytes as they are), "cut" (first N_EXPERT experts)
plan = [("token_embd.weight", "token_embd.weight", "raw"), ("output_norm.weight", "output_norm.weight", "raw"),
        ("output.weight", "token_embd.weight", "raw")]
for i, l in enumerate(OLD):
    pre = f"blk.{l}."
    for name in sorted(n for n in src if n.startswith(pre)):
        short = name[len(pre):]
        if short in SKIP:
            continue
        how = "f32" if short in F32_NAMES else "raw"
        if short in EXPERTS:
            how = "cut" if how == "raw" else "cut_f32"
        plan.append((f"blk.{i}.{short}", name, how))


def data_of(t, how):
    d = t.data
    if how.startswith("cut"):
        d = d[:N_EXPERT]
    if how.endswith("f32"):
        return np.ascontiguousarray(dequantize(d, t.tensor_type).astype(np.float32, copy=False))
    return np.ascontiguousarray(d)


w = GGUFWriter(args.out, "deepseek41")
over = {
    A + "block_count": (len(OLD), GGUFValueType.UINT32, None),
    A + "expert_count": (N_EXPERT, GGUFValueType.UINT32, None),
    A + "attention.compress_ratios": (RATIOS, GGUFValueType.ARRAY, GGUFValueType.UINT32),
    A + "attention.kv_source_layers": (KV_SRC, GGUFValueType.ARRAY, GGUFValueType.UINT32),
    A + "attention.indexer.source_layers": (IDX_SRC, GGUFValueType.ARRAY, GGUFValueType.UINT32),
    A + "attention.indexer.candidate_source_layer": (CAND_SRC, GGUFValueType.INT32, None),
    A + "attention.indexer.candidate_top_k_blocks": (CAND_BLOCKS, GGUFValueType.UINT32, None),
    A + "swiglu_clamp_exp": ([10.0] * len(OLD), GGUFValueType.ARRAY, GGUFValueType.FLOAT32),
    A + "swiglu_clamp_shexp": ([10.0] * len(OLD), GGUFValueType.ARRAY, GGUFValueType.FLOAT32),
    "general.name": ("DeepSeek-V4.1-Flash csa mini (layers " + ",".join(map(str, OLD)) + ")", GGUFValueType.STRING, None),
}
for key, f in head.fields.items():
    if key.startswith("GGUF.") or key.startswith("split.") or key.startswith(A + "ple.") or key.startswith(A + "engram.") \
            or key == A + "embedding_length_per_layer_input" or key in w.kv_data[0]:
        continue
    if key in over:
        continue
    vt = f.types[0]
    w.add_key_value(key, f.contents(), vt, f.types[-1] if vt == GGUFValueType.ARRAY else None)
for key, (v, vt, st) in over.items():
    if key in (A + "attention.indexer.candidate_source_layer", A + "attention.indexer.candidate_top_k_blocks"):
        vt = head.fields[key].types[0]
    w.add_key_value(key, v, vt, st)

for new, old, how in plan:
    t = src[old][1]
    if how.endswith("f32"):
        shape = list(reversed([int(x) for x in t.shape]))
        if how.startswith("cut"):
            shape[0] = N_EXPERT
        w.add_tensor_info(new, shape, np.dtype(np.float32), 4 * int(np.prod(shape)))
    else:
        shape = list(t.data.shape)
        if how.startswith("cut"):
            shape[0] = N_EXPERT
        dt = t.data.dtype
        nbytes = int(np.prod(shape)) * dt.itemsize
        raw = t.tensor_type if t.tensor_type not in (Q.F32, Q.F16) else None
        w.add_tensor_info(new, shape, dt, nbytes, raw_dtype=raw)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
read = 0
for new, old, how in plan:
    path, t = src[old]
    arr = data_of(t, how)
    w.write_tensor_data(arr)
    nb = t.n_bytes if not how.startswith("cut") else t.n_bytes * N_EXPERT // int(t.shape[-1])
    read += nb
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, int(t.data_offset), nb, os.POSIX_FADV_DONTNEED)
    os.close(fd)
    print(f"{new:40s} <- {old:36s} {how:7s} {list(arr.shape)}", flush=True)
w.close()
print(f"read {read / 1e9:.2f} GB of the GGUF; wrote {os.path.getsize(args.out) / 1e9:.2f} GB")
