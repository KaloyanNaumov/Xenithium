#!/usr/bin/env python3
# ds41_store_check.py [--gguf-py DIR] PACK DUMP: the DeepSeek-V4.1 expert store's card blobs and the pack's trunk
# against gguf-py (needs numpy).
#   1. Each card blob in DUMP (m{m}_e{e}_c{c}.bin, written by xenithium-test-iq-store-ds-host with XEN_DS_DUMP) equals
#      the blob built here from gguf-py's bytes by the 2-card IQ blob layout: [gate rows c*1152..][up rows][down rows:
#      5 super-blocks from super-block 4c], sections at multiples of 64, zero gaps, stride = bytes rounded up to 4 KiB.
#   2. One dense tensor of each source type (Q5_K, Q8_0, BF16, F32 as BF16, F32 as F32) in the pack's trunk equals
#      gguf-py's dequantised values, rounded to BF16 (round to nearest even) where the pack stores BF16.
# --gguf-py DIR: llama.cpp's gguf-py folder, when the gguf package is not installed.
# Reads the GGUF through numpy maps: only the bytes compared (a few hundred MB).
import argparse, glob, json, os, re, struct, sys

ap = argparse.ArgumentParser(description="check the DeepSeek-V4.1 card blobs and trunk against gguf-py")
ap.add_argument("--gguf-py", help="llama.cpp's gguf-py folder (when the gguf package is not installed)")
ap.add_argument("pack", help="the model folder (native/XIQ.json, trunk-*.safetensors)")
ap.add_argument("dump", help="the card blobs written with XEN_DS_DUMP")
args = ap.parse_args()
if args.gguf_py:
    sys.path.insert(0, args.gguf_py)
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

pack, dump = args.pack, args.dump
xiq = json.load(open(os.path.join(pack, "native", "XIQ.json")))
by_name = {}
for sh in xiq["shards"]:
    for t in GGUFReader(sh["file"]).tensors:
        by_name[t.name] = t
def tensor(name):
    return by_name[name]

BS = {"iq1_m": 56, "iq2_xxs": 66, "iq2_xs": 74, "iq1_s": 50, "iq2_s": 82}
H, I, C = xiq["hidden"], xiq["inter"], 2
IC = I // C
def up64(v): return (v + 63) // 64 * 64

fails = 0
files = sorted(glob.glob(os.path.join(dump, "m*_e*_c*.bin")))
for f in files:
    m, e, c = map(int, re.match(r"m(\d+)_e(\d+)_c(\d+)\.bin", os.path.basename(f)).groups())
    lay = xiq["layers"][m]
    assert lay["m"] == m
    gbs, dbs = BS[lay["gu"]], BS[lay["dn"]]
    G = tensor(f"blk.{m}.ffn_gate_exps.weight").data   # (384, 2304, row bytes)
    U = tensor(f"blk.{m}.ffn_up_exps.weight").data
    D = tensor(f"blk.{m}.ffn_down_exps.weight").data   # (384, 5120, 9 * dbs)
    gu = IC * (H // 256) * gbs
    first, nb = c * IC // 256, IC // 256 + (1 if IC % 256 else 0)
    up_off = up64(gu); dn_off = up64(up_off + gu); nbytes = dn_off + H * nb * dbs
    want = np.zeros((nbytes + 4095) // 4096 * 4096, np.uint8)
    want[0:gu] = np.asarray(G[e, c * IC:(c + 1) * IC]).reshape(-1)
    want[up_off:up_off + gu] = np.asarray(U[e, c * IC:(c + 1) * IC]).reshape(-1)
    want[dn_off:nbytes] = np.asarray(D[e, :, first * dbs:(first + nb) * dbs]).reshape(-1)
    got = np.fromfile(f, np.uint8)
    ok = got.size == want.size and np.array_equal(got, want)
    fails += not ok
    if not ok:
        print(f"[FAIL] blob m {m} e {e} card {c} ({lay['gu']}, {lay['dn']}): size {got.size} want {want.size}")
pairs = sorted({(xiq['layers'][int(os.path.basename(f)[1:3])]['gu'], xiq['layers'][int(os.path.basename(f)[1:3])]['dn']) for f in files})
print(f"blobs: {len(files)} card blobs, {len(pairs)} type pairs {pairs}, {fails} differ from gguf-py")

def trunk_index():
    idx = {}
    for p in sorted(glob.glob(os.path.join(pack, "trunk-*.safetensors"))):
        with open(p, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        for k, v in h.items():
            if k != "__metadata__":
                idx[k] = (p, 8 + n, v)
    return idx

def bf16_round(x):
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    nan = np.isnan(x)
    r[nan] = ((u[nan] >> 16) | 0x40).astype(np.uint16)
    return r

idx = trunk_index()
dense = ["blk.0.attn_q_b.weight", "blk.0.attn_q_a.weight", "blk.0.ffn_gate_inp.weight", "blk.0.hc_attn_fn.weight",
         "blk.0.attn_norm.weight", "blk.1.engram_gate.weight", "blk.2.attn_compressor_kv.weight", "token_embd.weight"]
dfails = 0
for name in dense:
    if name not in idx:
        print(f"dense: {name} not in the pack (skipped)")
        continue
    t = tensor(name)
    ref = dequantize(np.asarray(t.data), t.tensor_type).astype(np.float32).reshape(-1)
    p, base, e = idx[name]
    a, b = e["data_offsets"]
    raw = np.fromfile(p, np.uint8, count=b - a, offset=base + a)
    if e["dtype"] == "BF16":
        ok = np.array_equal(raw.view(np.uint16), bf16_round(ref))
    else:
        ok = np.array_equal(raw.view(np.float32).view(np.uint32), ref.view(np.uint32))
    shape_ok = list(e["shape"]) == [int(x) for x in reversed(t.shape)]
    dfails += not (ok and shape_ok)
    print(f"dense: {name} {t.tensor_type.name} -> {e['dtype']} {e['shape']}: {'equal' if ok and shape_ok else 'DIFFERS'}")
print(f"dense: {dfails} differ")
sys.exit(1 if fails or dfails else 0)
