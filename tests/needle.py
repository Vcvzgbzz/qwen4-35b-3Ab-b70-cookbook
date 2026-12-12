#!/usr/bin/env python3
"""needle.py <tag> <approx-tokens...>: multi-needle retrieval at long context on $BASE_URL (greedy, thinking off).

Per size: TRIALS haystacks of real text+code, 4 vault codes at depths 10/35/65/90%, ask for all four.
Prints found/4 per trial, TTFT and answer decode speed.
"""
import json, random, sys, time, urllib.request
import os
BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("MODEL", "qwen4")
CORPUS_TEXT = os.environ.get("CORPUS_TEXT", "corpus/text.txt")
CORPUS_CODE = os.environ.get("CORPUS_CODE", "corpus/code.txt")


URL = BASE_URL + "/v1/chat/completions"
TRIALS = 2
NAMES = ["AMBER", "COBALT", "SAFFRON", "JUNIPER", "OBSIDIAN", "MARIGOLD", "VERMILION", "TUNDRA"]
DEPTHS = [0.10, 0.35, 0.65, 0.90]
CHARS_PER_TOK = 3.55
corpus = open(CORPUS_TEXT, errors="ignore").read() + "\n\n" + open(CORPUS_CODE, errors="ignore").read()
paras = [p for p in corpus.split("\n\n") if p.strip()]


def haystack(n_chars, rng):
    out, size, i = [], 0, rng.randrange(len(paras))
    while size < n_chars:
        p = paras[i % len(paras)]
        out.append(p)
        size += len(p) + 2
        i += 1
    return out


def trial(n_tok, seed):
    rng = random.Random(seed)
    names = rng.sample(NAMES, 4)
    codes = {n: f"{rng.randrange(100000, 999999)}" for n in names}
    hs = haystack(int(n_tok * CHARS_PER_TOK), rng)
    for d, n in zip(DEPTHS, names):
        hs.insert(int(len(hs) * d), f"Note for the record: the access code for vault {n} is {codes[n]}.")
    ask = (f"\n\nThe document above contains access codes for four vaults: {', '.join(names)}. "
           "List each vault's access code, one per line, in the form NAME=CODE. Reply with the four lines only.")
    body = {"model": MODEL, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 120,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "\n\n".join(hs) + ask}]}
    t0 = time.monotonic(); first = None; text = ""; usage = {}
    with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line.endswith(b"[DONE]"):
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            for c in d.get("choices") or []:
                piece = (c.get("delta") or {}).get("content") or ""
                if piece and first is None:
                    first = time.monotonic()
                text += piece
    end = time.monotonic()
    found = sum(f"{n}={codes[n]}" in text.replace(" ", "") for n in names)
    ntok = usage.get("completion_tokens", 1)
    tps = (ntok - 1) / (end - first) if first and ntok > 1 else 0.0
    return usage.get("prompt_tokens", 0), found, (first or end) - t0, tps, text.strip().replace("\n", " | ")[:140]


tag = sys.argv[1]
for n in map(int, sys.argv[2:]):
    tot = 0
    for t in range(TRIALS):
        p, found, ttft, tps, ans = trial(n, seed=n * 10 + t)
        tot += found
        print(f"   {tag} needle {p:6d} tok trial {t}: {found}/4  ttft {ttft:6.1f}s  decode {tps:5.1f} t/s  | {ans}", flush=True)
    print(f"   {tag} needle ~{n // 1000}K: {tot}/{4 * TRIALS}", flush=True)
