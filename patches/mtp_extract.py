import json, os, sys
from safetensors import safe_open
from safetensors.torch import save_file
src, out = sys.argv[1], sys.argv[2]
wm = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
keys = sorted(k for k in wm if k.startswith("mtp."))
t = {}
for f in sorted({wm[k] for k in keys}):
    with safe_open(os.path.join(src, f), "pt") as h:
        for k in keys:
            if wm[k] == f:
                t[k] = h.get_tensor(k)
save_file(t, out, metadata={"format": "pt"})
print(len(t), "tensors", round(sum(v.numel() * v.element_size() for v in t.values()) / 2**30, 2), "GiB ->", out)
