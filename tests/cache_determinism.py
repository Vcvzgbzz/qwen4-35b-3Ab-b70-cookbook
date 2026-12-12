import json, urllib.request, uuid
import os
BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("MODEL", "qwen4")
CORPUS_TEXT = os.environ.get("CORPUS_TEXT", "corpus/text.txt")
CORPUS_CODE = os.environ.get("CORPUS_CODE", "corpus/code.txt")

URL = BASE_URL + "/v1/chat/completions"
src = open(CORPUS_CODE, errors="ignore").read()[:85000]
Q = "\n\nWhat is the name of the first function defined in the text above? Reply with the function name only."
def ask(prefix):
    b = {"model": MODEL, "max_tokens": 24, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
         "messages": [{"role": "user", "content": prefix + src + Q}]}
    j = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
    d = (j.get("usage") or {}).get("prompt_tokens_details") or {}
    return j["choices"][0]["message"]["content"].strip(), d.get("cached_tokens", 0)
print("cold (each cache-busted with a unique prefix):")
for i in range(4):
    a, c = ask(f"[{uuid.uuid4()}]\n")
    print(f"   cold {i}: cached {c:6d}  answer {a!r}")
fixed = f"[{uuid.uuid4()}]\n"
print("same prompt repeated (first fills the cache, rest reuse it):")
for i in range(4):
    a, c = ask(fixed)
    print(f"   rep  {i}: cached {c:6d}  answer {a!r}")
