#!/usr/bin/env python3
"""Split MTP tensors out of the Twu31 g128-original checkpoint and add Qwen's 12-08 MTP.

Result in MODEL dir:
  mtp-1204.safetensors  (the checkpoint's own MTP, from shards 20-22)
  mtp-1208.safetensors  (Qwen/Qwen4-35B-A3B @ c93e56b887)
  mtp.safetensors -> one of the two (index maps every mtp.* key here)
Switch drafter: ln -sfn mtp-1204.safetensors mtp.safetensors (or 1208).
"""
import json, os, sys
from safetensors import safe_open
from safetensors.torch import save_file

MODEL = sys.argv[1]
NEW_MTP = sys.argv[2]  # single file with Qwen 12-08 mtp.* tensors (qwen4-mtp-extract.py)
idx_path = os.path.join(MODEL, "model.safetensors.index.json")
idx = json.load(open(idx_path))
wm = idx["weight_map"]
mtp_keys = sorted(k for k in wm if k.startswith("mtp."))
assert mtp_keys, "no mtp keys"
if all(wm[k] == "mtp.safetensors" for k in mtp_keys):
    sys.exit("already grafted")

def load(dirpath, index, keys):
    out, by_file = {}, {}
    for k in keys:
        by_file.setdefault(index[k], []).append(k)
    for f, ks in by_file.items():
        with safe_open(os.path.join(dirpath, f), "pt") as h:
            for k in ks:
                out[k] = h.get_tensor(k)
    return out

old = load(MODEL, wm, mtp_keys)
with safe_open(NEW_MTP, "pt") as h:
    new = {k: h.get_tensor(k) for k in h.keys()}
assert sorted(new) == mtp_keys, f"key sets differ: {set(new) ^ set(mtp_keys)}"
for k in mtp_keys:
    assert old[k].shape == new[k].shape and old[k].dtype == new[k].dtype, (k, old[k].shape, new[k].shape, old[k].dtype, new[k].dtype)
same = sum(bool((old[k] == new[k]).all()) for k in mtp_keys)
print(f"{len(mtp_keys)} mtp tensors, {same} identical between 1204 and 1208")

save_file(old, os.path.join(MODEL, "mtp-1204.safetensors"), metadata={"format": "pt"})
save_file(new, os.path.join(MODEL, "mtp-1208.safetensors"), metadata={"format": "pt"})

# Rewrite the shards that held MTP tensors without them (write tmp, then rename).
for f in sorted({wm[k] for k in mtp_keys}):
    p = os.path.join(MODEL, f)
    with safe_open(p, "pt") as h:
        meta = h.metadata() or {"format": "pt"}
        keep = {k: h.get_tensor(k) for k in h.keys() if not k.startswith("mtp.")}
    save_file(keep, p + ".tmp", metadata=meta)
    os.replace(p + ".tmp", p)
    print("rewrote", f, len(keep), "tensors kept")

for k in mtp_keys:
    wm[k] = "mtp.safetensors"
json.dump(idx, open(idx_path + ".tmp", "w"), indent=2)
os.replace(idx_path + ".tmp", idx_path)
link = os.path.join(MODEL, "mtp.safetensors")
if os.path.lexists(link):
    os.remove(link)
os.symlink("mtp-1208.safetensors", link)
print("mtp.safetensors -> mtp-1208.safetensors")
