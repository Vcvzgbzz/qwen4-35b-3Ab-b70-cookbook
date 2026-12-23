# turns.py <tag>: multi-turn chats. Per follow-up turn: time to first token, cached and recomputed prompt tokens.
# Every turn plants a code; the last turn asks for all of them (catches a cache resume that corrupts context).
import json, random, statistics as st, sys, time, urllib.request, uuid

import os
BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("MODEL", "qwen4")
CORPUS_CODE = os.environ.get("CORPUS_CODE", "corpus/code.txt")
URL = BASE_URL + "/v1/chat/completions"
src = open(CORPUS_CODE, errors="ignore").read()
while len(src) < 900_000:
    src += src


def ask(msgs, think, max_tokens):
    body = {"model": MODEL, "stream": True, "max_tokens": max_tokens, "temperature": 0, "messages": msgs,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": think}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"content-type": "application/json"})
    t0 = time.time(); first = None; text = []; usage = {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            for c in d.get("choices") or []:
                x = c.get("delta") or {}
                if first is None and (x.get("content") or x.get("reasoning") or x.get("reasoning_content")):
                    first = time.time() - t0
                text.append(x.get("content") or "")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return first or 0.0, usage["prompt_tokens"], cached, "".join(text)


tag = sys.argv[1]
all_ttft, all_re = [], []
for label, chars, think in (("5K", 15_000, False), ("20K", 70_000, False), ("20K think", 70_000, True),
                            ("70K", 245_000, False), ("150K", 525_000, False)):
    rng = random.Random(label)  # same follow-up sizes and codes in every arm
    codes = [f"{rng.choice('BCDFGHJK')}{rng.randint(1000, 9999)}" for _ in range(7)]
    msgs = [{"role": "user", "content": f"[{uuid.uuid4()}]\n{src[:chars]}\n\nThe code for turn 0 is {codes[0]}. "
             "In two or three sentences, what does the first file above do?"}]
    cap = 700 if think else 200
    ttft0, p0, _, reply = ask(msgs, think, cap)
    rows = []
    for k in range(1, 7):
        msgs.append({"role": "assistant", "content": reply or "OK."})
        at = rng.randrange(0, 400_000); extra = src[at: at + rng.choice((300, 900, 2000, 4000, 7000))]
        msgs.append({"role": "user", "content": f"The code for turn {k} is {codes[k]}. More context:\n{extra}\n\nSummarise that snippet in two or three sentences."})
        t, p, c, reply = ask(msgs, think, cap)
        rows.append((t, p, c))
    msgs += [{"role": "assistant", "content": reply or "OK."},
             {"role": "user", "content": "List the codes for turns 0 to 6, in order, separated by spaces. Codes only."}]
    t, p, c, reply = ask(msgs, think, 1500 if think else 120)
    rows.append((t, p, c))
    ok = sum(x in reply for x in codes)
    tt = [r[0] for r in rows]; re_ = [r[1] - r[2] for r in rows]
    all_ttft += tt; all_re += re_
    print(f"{tag} turns {label:9s} {p0:6d} tok: first {ttft0:5.1f}s | follow-up ttft median {st.median(tt):.2f}s mean {st.mean(tt):.2f}s | "
          f"recomputed median {st.median(re_):.0f} mean {st.mean(re_):.0f} | codes {ok}/7 | " + " ".join(f"{x:.2f}" for x in tt), flush=True)
print(f"{tag} turns ALL {len(all_ttft)} follow-ups: ttft median {st.median(all_ttft):.2f}s mean {st.mean(all_ttft):.2f}s | "
      f"recomputed median {st.median(all_re):.0f} mean {st.mean(all_re):.0f}", flush=True)
