#!/usr/bin/env python3
"""mtp_int4.py MTP_FILE CONFIG_DIR OUT_DIR [GROUP]: int4 draft folder for Qwen4-35B-A3B's MTP layer, compressed-tensors format.

Round-to-nearest symmetric int4 of the MTP routed experts only (256 experts x gate/up/down); every other MTP tensor
stays BF16. Output matches a compressed-tensors pack-quantized target: weight_packed int32 [out, in/8],
weight_scale bf16 [out, in/GROUP], weight_shape int64, no zero point. Serve it as the draft with
--speculative-config '{"method":"mtp","model":"OUT_DIR","num_speculative_tokens":N}'.

MTP_FILE    one safetensors file holding the mtp.* tensors (e.g. the 12-08 MTP head), in Qwen's stacked layout
            (experts.gate_up_proj [E, 2*inter, hidden], experts.down_proj [E, hidden, inter]) or one tensor per expert
CONFIG_DIR  the served target checkpoint: config.json, tokenizer and remote-code files are copied from it
GROUP       quantization group size, 128 (default) or 32 (lower error, larger scales)
"""
import json
import os
import re
import shutil
import sys

import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32, unpack_from_int32
from safetensors import safe_open
from safetensors.torch import save_file

src, cfg_dir, dst = sys.argv[1], sys.argv[2], sys.argv[3]
G = int(sys.argv[4]) if len(sys.argv) > 4 else 128
EXPERT_RE = r"re:.*mlp\.experts\.\d+\.(gate|up|down)_proj$"


def quantize(w: torch.Tensor):
    """w [out, in] -> (weight_packed int32 [out, in/8], weight_scale bf16 [out, in/G], relative error)."""
    out_f, in_f = w.shape
    assert in_f % G == 0, (w.shape, G)
    wf = w.float().view(out_f, in_f // G, G)
    scale = (wf.abs().amax(dim=2) / 7.5).clamp_min(1e-8).to(torch.bfloat16)  # symmetric int4: [-8, 7]
    s = scale.float().unsqueeze(2)
    q = torch.round(wf / s).clamp_(-8, 7).to(torch.int8).view(out_f, in_f)
    packed = pack_to_int32(q, 4, packed_dim=1)
    # round trip through the library's unpacker: proves the packing, not just the rounding
    back = unpack_from_int32(packed, 4, torch.Size([out_f, in_f]), packed_dim=1).float().view(out_f, in_f // G, G)
    err = ((back * s).view(out_f, in_f) - w.float()).norm().item() / w.float().norm().item()
    return packed, scale, err


out, errs, nq, nk = {}, [], 0, 0
with safe_open(src, "pt") as f:
    keys = [k for k in f.keys() if k.startswith("mtp.")]
    assert keys, f"no mtp.* tensors in {src}"
    for k in keys:
        t = f.get_tensor(k)
        stacked = k.endswith(".mlp.experts.gate_up_proj") or k.endswith(".mlp.experts.down_proj")
        per_expert = re.search(r"\.mlp\.experts\.\d+\.(gate|up|down)_proj\.weight$", k) is not None
        if stacked:
            base = k.rsplit(".", 1)[0]  # ...mlp.experts
            # vLLM maps gate_up_proj -> [gate_proj, up_proj]: gate rows first
            parts = (("gate_proj", lambda w: w[: w.shape[0] // 2]), ("up_proj", lambda w: w[w.shape[0] // 2:])) \
                if k.endswith("gate_up_proj") else (("down_proj", lambda w: w),)
            for i in range(t.shape[0]):
                for pname, pick in parts:
                    w = pick(t[i]).contiguous()
                    packed, scale, err = quantize(w)
                    b = f"{base}.{i}.{pname}"
                    out[b + ".weight_packed"], out[b + ".weight_scale"] = packed, scale
                    out[b + ".weight_shape"] = torch.tensor(list(w.shape), dtype=torch.int64)
                    errs.append(err)
                    nq += 1
        elif per_expert:
            b = k[: -len(".weight")]
            packed, scale, err = quantize(t)
            out[b + ".weight_packed"], out[b + ".weight_scale"] = packed, scale
            out[b + ".weight_shape"] = torch.tensor(list(t.shape), dtype=torch.int64)
            errs.append(err)
            nq += 1
        else:
            out[k] = t.contiguous()
            nk += 1
assert nq, "no MTP routed-expert tensors found"

os.makedirs(dst, exist_ok=True)
save_file(out, os.path.join(dst, "model.safetensors"), metadata={"format": "pt"})
skip = {"config.json", "model.safetensors.index.json", "README.md"}
for fn in os.listdir(cfg_dir):
    p = os.path.join(cfg_dir, fn)
    if os.path.isfile(p) and not fn.endswith(".safetensors") and fn not in skip and os.path.getsize(p) < 64 * 2**20:
        shutil.copy2(p, os.path.join(dst, fn))

cfg = json.load(open(os.path.join(cfg_dir, "config.json")))
qc = cfg["quantization_config"]
assert qc.get("quant_method") == "compressed-tensors", qc.get("quant_method")
weights = dict(next(iter(qc["config_groups"].values()))["weights"])
weights.update(num_bits=4, type="int", symmetric=True, strategy="group", group_size=G, actorder=None)
qc["config_groups"] = {"group_0": {"targets": [EXPERT_RE], "weights": weights,
                                   "input_activations": None, "output_activations": None, "format": "pack-quantized"}}
qc["ignore"] = []
json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)

sz = os.path.getsize(os.path.join(dst, "model.safetensors")) / 2**30
print(f"MTP_INT4_DONE group {G}: quantized {nq} projections, kept {nk} tensors BF16; "
      f"rel err min/mean/max {min(errs):.4f}/{sum(errs) / len(errs):.4f}/{max(errs):.4f}; {sz:.3f} GiB")
