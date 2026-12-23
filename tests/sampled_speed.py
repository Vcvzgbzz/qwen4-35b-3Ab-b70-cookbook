# sampled_speed.py <tag>: decode speed and tokens/step at the served default sampling: prose, code, thinking, 24K context; 3 seeds
import json, sys, time, urllib.request

import os
BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("MODEL", "qwen4")
CORPUS_CODE = os.environ.get("CORPUS_CODE", "corpus/code.txt")
U = BASE_URL
src = open(CORPUS_CODE, errors="ignore").read()[:85_000]
SETS = {
    "prose": (False, ["Explain how a tide forms and why some coasts get two a day.", "Write a short story about a lighthouse keeper who finds a letter.",
                      "Compare renting and buying a home for someone who may move in three years.", "Explain how vaccines train the immune system."]),
    "code": (False, ["Write a Python LRU cache class with get/put in O(1). Include type hints.", "Write a Go HTTP server with /healthz and /sum endpoints and graceful shutdown.",
                     "Write a React component in TSX: a searchable, keyboard-navigable dropdown.", "Write a Rust function that parses a CSV line with quoted fields. Include tests."]),
    "think": (True, ["A train leaves at 14:05 and covers 210 km at 84 km/h with a 12 minute stop. When does it arrive?",
                     "Find the bug: def mean(xs): return sum(xs) / len(xs) if xs else None or 0", "Plan a zero-downtime Postgres major upgrade."]),
    "24K": (False, [src + "\n\nExplain in detail what the last file above does, function by function.", src + "\n\nWrite unit tests for the last file above."]),
}


def counters():
    a = r = 0.0
    for line in urllib.request.urlopen(U + "/metrics", timeout=30).read().decode().splitlines():
        if line.startswith("vllm:spec_decode_num_accepted_tokens_total"): a += float(line.split()[-1])
        if line.startswith("vllm:spec_decode_num_drafts_total"): r += float(line.split()[-1])
    return a, r


def run(prompt, think, seed):
    body = {"model": MODEL, "stream": True, "max_tokens": 500, "seed": seed, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": think}, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(U + "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    first = None; n = 0
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"): n = d["usage"]["completion_tokens"]
            for c in d.get("choices") or []:
                x = c.get("delta") or {}
                if first is None and (x.get("content") or x.get("reasoning") or x.get("reasoning_content")): first = time.time()
    return n - 1, time.time() - first


tag = sys.argv[1]
for name, (think, prompts) in SETS.items():
    if name == "24K":
        for p in prompts: run(p, think, 0)  # fill the cache
    a0, r0 = counters(); tok = sec = 0.0; per_seed = []
    for seed in (1, 2, 3):
        t = s = 0.0
        for p in prompts:
            n, dt = run(p, think, seed); t += n; s += dt
        per_seed.append(t / s); tok += t; sec += s
    a1, r1 = counters()
    print(f"{tag} sampled {name:5s}: {tok / sec:6.1f} t/s | {1 + (a1 - a0) / (r1 - r0):.2f} tok/step | per seed " + " ".join(f"{x:.0f}" for x in per_seed), flush=True)
