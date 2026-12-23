# step_cost.py: milliseconds per decode step: greedy, sampled without a filter, sampled with top-k/top-p (the served default).
import json, time, urllib.request

import os
BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("MODEL", "qwen4")
U = BASE_URL
P = ["Write a Go HTTP server with /healthz and /sum endpoints and graceful shutdown.", "Explain how a tide forms and why some coasts get two a day.",
     "Write a Python LRU cache class with get/put in O(1). Include type hints."]
MODES = {"greedy": {"temperature": 0}, "sampled, no filter": {"temperature": 1.0, "top_k": -1, "top_p": 1.0},
         "top_k 20 only": {"temperature": 1.0, "top_k": 20, "top_p": 1.0}, "top_p 0.95 only": {"temperature": 1.0, "top_k": -1, "top_p": 0.95},
         "top_k 20 + top_p 0.95 (default)": {"temperature": 1.0, "top_k": 20, "top_p": 0.95}}


def counters():
    a = r = 0.0
    for l in urllib.request.urlopen(U + "/metrics", timeout=30).read().decode().splitlines():
        if l.startswith("vllm:spec_decode_num_accepted_tokens_total"): a += float(l.split()[-1])
        if l.startswith("vllm:spec_decode_num_drafts_total"): r += float(l.split()[-1])
    return a, r


def run(p, extra, seed):
    b = {"model": MODEL, "stream": True, "max_tokens": 400, "seed": seed, "stream_options": {"include_usage": True},
         "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": p}], **extra}
    r = urllib.request.Request(U + "/v1/chat/completions", json.dumps(b).encode(), {"content-type": "application/json"})
    first = None; n = 0
    with urllib.request.urlopen(r, timeout=300) as f:
        for l in f:
            l = l.decode().strip()
            if not l.startswith("data: ") or l == "data: [DONE]": continue
            d = json.loads(l[6:])
            if d.get("usage"): n = d["usage"]["completion_tokens"]
            if first is None and any((c.get("delta") or {}).get("content") for c in d.get("choices") or []): first = time.time()
    return n, time.time() - first


for rnd in (1, 2):
    for name, extra in MODES.items():
        a0, r0 = counters(); n = s = 0
        for p in P:
            x, dt = run(p, extra, rnd); n += x; s += dt
        a1, r1 = counters()
        print(f"round {rnd} {name:32s} {n / s:6.1f} t/s  {1 + (a1 - a0) / (r1 - r0):.2f} tok/step  {1000 * s / (r1 - r0):5.1f} ms/step", flush=True)
