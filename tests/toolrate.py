import json, sys, urllib.request
import os
BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("MODEL", "qwen4")

URL = BASE_URL + "/v1/chat/completions"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
         {"type": "function", "function": {"name": "run_shell", "description": "Run a shell command", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}}]
prompts = [("Read the file src/main.py using the tool.", "read_file", "src/main.py"),
           ("List the files in the current directory.", "run_shell", "ls")]
REC = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
settings = [("off/default", {"chat_template_kwargs": {"enable_thinking": False}}),
            ("off/qwen-nonthink", dict({"chat_template_kwargs": {"enable_thinking": False}}, **REC)),
            ("effort-low", {"chat_template_kwargs": {"reasoning_effort": "low"}}),
            ("on/high", {})]
for name, extra in settings:
    for p, fn, needle in prompts:
        ok = 0; samples = []
        for _ in range(N):
            body = dict({"model": MODEL, "max_tokens": 1500, "tools": tools, "messages": [{"role": "user", "content": p}]}, **extra)
            j = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
            m = j["choices"][0]["message"]; tc = m.get("tool_calls") or []
            hit = bool(tc) and tc[0]["function"]["name"] == fn and needle in tc[0]["function"]["arguments"]
            ok += hit
            if not hit and len(samples) < 2:
                samples.append((m.get("content") or "")[:90])
        print(f"   tools {name:18s} {fn:9s} {ok:2d}/{N}" + (f"   miss e.g. {samples!r}" if samples else ""), flush=True)
