#!/usr/bin/env python3
"""finish_download.py <local-dir>: finish the g128-original download with curl -C - (resumes), reusing hf's latest partials, then sha256-verify."""
import glob, hashlib, json, os, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO, REV = "Twu31/Qwen4-35B-A3B-INT4-GPTQ-LowLatency", "g128-original"
D = sys.argv[1]  # the --local-dir the interrupted `hf download` was writing into
PART = os.path.join(D, ".cache/huggingface/download")
tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/tree/{REV}?recursive=true"))
files = [f for f in tree if f["type"] == "file" and not f["path"].startswith(("evaluation/", "recipe/"))]

todo = []
for f in files:
    dst = os.path.join(D, f["path"])
    size = f.get("lfs", {}).get("size", f["size"])
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        continue
    oid = f.get("lfs", {}).get("oid")
    if oid and not os.path.exists(dst):
        parts = sorted(glob.glob(os.path.join(PART, f"*.{oid}.*.incomplete")), key=os.path.getsize)
        if parts:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.replace(parts[-1], dst)
    todo.append((f["path"], dst, size, oid))
print(f"{len(todo)} files to finish, {sum(t[2] for t in todo) / 2**30:.1f} GiB total size", flush=True)

def fetch(t):
    path, dst, size, oid = t
    url = f"https://huggingface.co/{REPO}/resolve/{REV}/{path}"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    r = subprocess.run(["curl", "-sSfL", "--retry", "5", "-C", "-", "-o", dst, url])
    got = os.path.getsize(dst) if os.path.exists(dst) else -1
    ok = r.returncode == 0 and got == size
    if ok and oid:
        h = hashlib.sha256()
        with open(dst, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
        ok = h.hexdigest() == oid
    print(("ok  " if ok else "BAD ") + path, got, size, flush=True)
    return ok

with ThreadPoolExecutor(8) as ex:
    results = list(ex.map(fetch, todo))
print("== done" if all(results) else f"== FAILED {results.count(False)} files", flush=True)
sys.exit(0 if all(results) else 1)
