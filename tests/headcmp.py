#!/usr/bin/env python3
"""Teacher-forced lm_head comparison via prompt_logprobs.

dump <tag>        : score fixed corpus chunks on $BASE_URL, save per-position top-5 -> $HEADCMP_DIR/<tag>.json
compare <ref> <c> : top-1 agreement, confident flips (ref top-1 p > 0.5 and cand top-1 differs), mean |dlogp| of ref top-1
"""
import json, math, os, sys, urllib.request
import os
BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("MODEL", "qwen4")
CORPUS_TEXT = os.environ.get("CORPUS_TEXT", "corpus/text.txt")
CORPUS_CODE = os.environ.get("CORPUS_CODE", "corpus/code.txt")


OUT = os.environ.get("HEADCMP_DIR", "headcmp")
CORPORA = {"code": CORPUS_CODE, "text": CORPUS_TEXT}
CHUNK_CHARS, N_CHUNKS = 1800, 30  # ~450-500 tokens each


def chunks(path):
    t = open(path, errors="ignore").read()
    step = max(CHUNK_CHARS, (len(t) - CHUNK_CHARS) // N_CHUNKS)
    return [t[i : i + CHUNK_CHARS] for i in range(0, step * N_CHUNKS, step)][:N_CHUNKS]


def dump(tag):
    os.makedirs(OUT, exist_ok=True)
    res = {}
    for name, path in CORPORA.items():
        rows = []
        for c in chunks(path):
            body = {"model": MODEL, "prompt": c, "max_tokens": 1, "temperature": 0,
                    "prompt_logprobs": 5, "return_tokens_as_token_ids": True}
            j = json.load(urllib.request.urlopen(urllib.request.Request(
                BASE_URL + "/v1/completions", json.dumps(body).encode(),
                {"Content-Type": "application/json"}), timeout=600))
            pl = j["choices"][0].get("prompt_logprobs") or []
            rows.append([None if p is None else {k: (v["logprob"] if isinstance(v, dict) else v) for k, v in p.items()} for p in pl])
        res[name] = rows
        print(f"   {tag} {name}: {sum(len(r) for r in rows)} positions", flush=True)
    json.dump(res, open(f"{OUT}/{tag}.json", "w"))


def compare(ref_tag, cand_tag):
    ref = json.load(open(f"{OUT}/{ref_tag}.json"))
    cand = json.load(open(f"{OUT}/{cand_tag}.json"))
    for name in CORPORA:
        n = agree = conf = flips = 0
        dl = 0.0
        for rr, cc in zip(ref[name], cand[name]):
            for r, c in zip(rr, cc):
                if not r or not c:
                    continue
                rt = max(r, key=r.get)
                ct = max(c, key=c.get)
                n += 1
                agree += rt == ct
                if math.exp(r[rt]) > 0.5:
                    conf += 1
                    flips += rt != ct
                if rt in c:
                    dl += abs(c[rt] - r[rt])
        print(f"   {cand_tag:16s} vs {ref_tag} [{name}]: top-1 agree {100 * agree / n:.2f}%  "
              f"confident flips {100 * flips / max(conf, 1):.2f}% ({flips}/{conf})  mean |dlogp| {dl / n:.4f}  (n={n})", flush=True)


if __name__ == "__main__":
    {"dump": lambda: dump(sys.argv[2]), "compare": lambda: compare(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
