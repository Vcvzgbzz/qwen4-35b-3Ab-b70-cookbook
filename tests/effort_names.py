import json, os, urllib.request

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("MODEL", "qwen4")
KEY = os.environ.get("API_KEY", "")
cases = [
    ("top-level medium", {"reasoning_effort": "medium"}),
    ("top-level none", {"reasoning_effort": "none"}),
    ("top-level low", {"reasoning_effort": "low"}),
    ("kwargs medium", {"chat_template_kwargs": {"reasoning_effort": "medium"}}),
    ("thinking off + low", {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "low"}}),
    ("thinking off", {"chat_template_kwargs": {"enable_thinking": False}}),
    ("no effort", {}),
]
for name, extra in cases:
    body = dict({"model": MODEL, "max_tokens": 600, "messages": [{"role": "user", "content": "What is 17*23? Answer briefly."}]}, **extra)
    req = urllib.request.Request(BASE_URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", **({"Authorization": f"Bearer {KEY}"} if KEY else {})})
    try:
        j = json.load(urllib.request.urlopen(req, timeout=300))
        m = j["choices"][0]["message"]
        print(f"   OK   {name:20s} reasoning {len(m.get('reasoning_content') or ''):4d} chars | content {(m.get('content') or '')[:50]!r}")
    except urllib.error.HTTPError as e:
        print(f"   FAIL {name:20s} HTTP {e.code}: {e.read()[:160]!r}")
