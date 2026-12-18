"""tools/ds4/fix_engram_wkv.py - quantize the 13 F16 matrices Mia-AiLab's 1214 EXL3 v3 left dense, and add the
drafter tensors its converter omitted.

    python tools/ds4/fix_engram_wkv.py --model ~/models/DSV4-1214 --src ~/models/DeepSeek-V4.1-Flash-1214

Writes model-00042-of-00042.safetensors (57 tensors: the 13 matrices' trellis / suh / svh / mul1,
mtp.{0,1,2}.ffn.gate.bias_vl, mtp.2.markov_head.embed.weight and mtp.2.markov_head.head.weight) and
model.safetensors.index.json.new.  The original shards are not modified; rename the index after checking it.

The 13 matrices are the ones the exllamav3 converter left as plain F16 `.weight` where the engine reads an EXL3
linear: engram.wkv layers 1/14, attn.compressor.wkv layers 2/8/14/20, attn.compressor.wgate layers 2/8/14 and
attn.indexer.wk layers 2/8/14/20.  K is taken from the 1017 pack's trellis shapes (last dim 80 -> K 5, 128 -> K 8);
the quantization is exllamav3's uncalibrated fallback (no Hessian), so its proxy_err is printed per matrix.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

OUT_SHARD = "model-00042-of-00042.safetensors"
GROUPS = [
    ("engram.wkv", 5, [1, 14]),
    ("attn.compressor.wkv", 5, [2, 8, 14, 20]),
    ("attn.compressor.wgate", 5, [2, 8, 14]),
    ("attn.indexer.wk", 8, [2, 8, 14, 20]),
]
BIAS_VL = ("mtp.0.ffn.gate.bias_vl", "mtp.1.ffn.gate.bias_vl", "mtp.2.ffn.gate.bias_vl")
MARKOV = (
    ("mtp.2.markov_head.embed.weight", "mtp.2.markov_head.markov_w1.weight"),
    ("mtp.2.markov_head.head.weight", "mtp.2.markov_head.markov_w2.weight"),
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the 1214 EXL3 quant folder")
    ap.add_argument("--src", help="DeepSeek-V4.1-Flash-1214 folder (for mtp.{0,1,2}.ffn.gate.bias_vl)")
    ap.add_argument("--out", default=OUT_SHARD, help="output shard, relative to --model (default: %(default)s)")
    a = ap.parse_args()

    model = pathlib.Path(a.model).expanduser().resolve()
    src = pathlib.Path(a.src).expanduser().resolve() if a.src else None

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

    idx_path = model / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text())
    old_wm = dict(idx["weight_map"])
    tensors = {}
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    print(f"device: {dev}", flush=True)

    for suffix, k_bits, layers in GROUPS:
        for layer in layers:
            key = f"layers.{layer}.{suffix}.weight"
            shard = old_wm.get(key)
            if shard is None:
                print(f"skip {key}: not in the index", file=sys.stderr)
                continue
            with safe_open(str(model / shard), framework="pt") as f:
                w = f.get_tensor(key)
            if w.dtype != torch.float16 or w.dim() != 2:
                raise SystemExit(f"{key}: expected F16 2D, got {w.dtype} {tuple(w.shape)}")
            W = w.T.contiguous().float().to(dev)   # (in, out) row-major fp32
            n = W.shape[0]
            H_data = {
                "H": torch.zeros(n, n, dtype=torch.float32, device="meta"),
                "packed": False, "n": n, "first_key": f"layers.{layer}.{suffix}",
                "count": 0, "finalized": False, "num_total": 0,
                "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
                "device": dev,
            }
            quant_args = {
                "seed": 12140 + layer, "K": k_bits, "devices": [dev],
                "apply_out_scales": False, "mul1": True,
                "key": f"layers.{layer}.{suffix}",
            }
            _, err, out = quantize_exl3(W, H_data, quant_args, return_weight_q=False, verbose=False)
            print(f"{key}: K={k_bits} proxy_err={err:.6f}", flush=True)
            for name, t in out.items():
                tensors[f"layers.{layer}.{suffix}.{name}"] = t.cpu().contiguous()

    if src is not None:
        src_idx = json.loads((src / "model.safetensors.index.json").read_text())
        for key in BIAS_VL:
            if key in tensors:
                continue
            fn = src_idx["weight_map"].get(key)
            if fn is None:
                print(f"skip {key}: not in {src}/model.safetensors.index.json", file=sys.stderr)
                continue
            with safe_open(str(src / fn), framework="pt") as f:
                tensors[key] = f.get_tensor(key).contiguous()
            print("copied", key, tuple(tensors[key].shape), tensors[key].dtype, flush=True)
    else:
        print("no --src: skipping mtp.{0,1,2}.ffn.gate.bias_vl", file=sys.stderr)

    for dst, old_key in MARKOV:
        if dst in old_wm:
            print(f"skip {dst}: already in the index", file=sys.stderr)
            continue
        fn = old_wm.get(old_key)
        if fn is None:
            print(f"skip {dst}: neither {old_key} nor {dst} in the index", file=sys.stderr)
            continue
        with safe_open(str(model / fn), framework="pt") as f:
            tensors[dst] = f.get_tensor(old_key).contiguous()
        print("renamed", old_key, "->", dst, tuple(tensors[dst].shape), tensors[dst].dtype, flush=True)

    if not tensors:
        print("nothing to add", file=sys.stderr)
        return 1

    out_path = (model / a.out).resolve()
    out_name = os.path.relpath(out_path, model).replace(os.sep, "/")
    save_file(tensors, str(out_path), metadata={"format": "pt"})
    added = 0
    for key, t in tensors.items():
        if key not in old_wm:
            added += t.numel() * t.element_size()
        idx["weight_map"][key] = out_name
    if "metadata" in idx and "total_size" in idx["metadata"]:
        idx["metadata"]["total_size"] = int(idx["metadata"]["total_size"]) + added
    new_path = pathlib.Path(str(idx_path) + ".new")
    new_path.write_text(json.dumps(idx, indent=2))
    print(f"wrote {out_path.name} {len(tensors)} tensors + {new_path.name} (total_size +{added})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
