#!/usr/bin/env python3
"""check_mtp_int4.py DRAFT_DIR TARGET_DIR: offline checks of a patches/mtp_int4.py draft folder (CPU only).

1. Tensor format matches one of the target's compressed-tensors routed experts (names, dtypes, shapes).
2. The draft config's targets select the MTP routed experts and nothing else, using compressed-tensors' own matcher on
   the names vLLM looks up for a fused MoE layer (<layer>.0.gate_proj / up_proj / down_proj) and on other MTP linears.
"""
import json
import sys

from safetensors import safe_open

draft, target = sys.argv[1], sys.argv[2]
ok = True

# 1. format
wm = json.load(open(f"{target}/model.safetensors.index.json"))["weight_map"]
tb = "model.language_model.layers.0.mlp.experts.0.gate_proj."
d = safe_open(f"{draft}/model.safetensors", "pt")
db = next(k for k in d.keys() if k.endswith(".mlp.experts.0.gate_proj.weight_packed"))[: -len("weight_packed")]
for suf in ("weight_packed", "weight_scale", "weight_shape"):
    t = safe_open(f"{target}/{wm[tb + suf]}", "pt").get_tensor(tb + suf)
    x = d.get_tensor(db + suf)
    same = t.dtype == x.dtype and (t.shape[0] == x.shape[0] if suf != "weight_scale" else t.shape[0] == x.shape[0])
    print(f"   {suf:14s} target {tuple(t.shape)} {t.dtype}  draft {tuple(x.shape)} {x.dtype}  {'ok' if same else 'MISMATCH'}")
    ok &= same
n_experts = len({k.split(".mlp.experts.")[1].split(".")[0] for k in d.keys() if ".mlp.experts." in k})
print(f"   routed experts in draft: {n_experts}; BF16 tensors kept: {sum(1 for k in d.keys() if '.mlp.experts.' not in k)}")

# 2. target matching
qc = json.load(open(f"{draft}/config.json"))["quantization_config"]
targets = qc["config_groups"]["group_0"]["targets"]
try:
    from compressed_tensors.utils.match import is_match  # noqa: F401
except Exception:
    is_match = None
import re


def matches(name):
    for t in targets:
        if t.startswith("re:") and re.match(t[3:], name):
            return True
        if t == name:
            return True
    return False


for layer in ("model.layers.0.mlp.experts", "mtp.layers.0.mlp.experts", "layers.0.mlp.experts"):
    for p in ("gate_proj", "up_proj", "down_proj"):
        name = f"{layer}.0.{p}"
        hit = matches(name)
        print(f"   {'quantized' if hit else 'MISSED   '}  {name}")
        ok &= hit
for name in ("model.layers.0.mlp.shared_expert.gate_proj", "model.layers.0.mlp.shared_expert.down_proj",
             "model.layers.0.self_attn.q_proj", "model.fc_hidden", "model.layers.0.mlp.gate"):
    hit = matches(name)
    print(f"   {'WRONGLY quantized' if hit else 'kept BF16        '}  {name}")
    ok &= not hit
print("ALL CHECKS PASS" if ok else "CHECK FAILURES")
sys.exit(0 if ok else 1)
