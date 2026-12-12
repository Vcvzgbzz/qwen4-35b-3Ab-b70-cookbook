#!/usr/bin/env python3
"""embed_uva.py [VLLM_PACKAGE_DIR]: input embeddings read in place from pinned host RAM (gate B70_EMBED_UVA=1).

Hands Qwen4's embed_tokens to vLLM's UVA offloader right after it is built (backup *.bak-embeduva). Serve with
--cpu-offload-gb 2 --cpu-offload-params visual embed_tokens. Frees ~0.95 GiB of the card for KV; prefill and decode
measure unchanged. Unset = stock behaviour.
"""
import os
import shutil
import sys

pkg = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(__import__("vllm").__file__)
p = os.path.join(pkg, "models", "qwen4_exp", "xpu", "model.py")
s = open(p).read()
if "B70_EMBED_UVA" in s:
    print("already patched:", p)
    sys.exit(0)
old = ("            self.embed_tokens = VocabParallelEmbedding(\n"
       "                self.vocab_size, config.hidden_size\n"
       "            )\n")
assert s.count(old) == 1, f"anchor found {s.count(old)} times in {p}"
new = old + (
    "            # B70_EMBED_UVA\n"
    "            import os as _b70os\n"
    "            if _b70os.environ.get('B70_EMBED_UVA') == '1':\n"
    "                from vllm.model_executor.offloader.base import get_offloader as _b70go\n"
    "                _b70go().wrap_modules(iter([self.embed_tokens]), prefix=f\"{prefix}.embed_tokens\")\n")
shutil.copy2(p, p + ".bak-embeduva")
open(p, "w").write(s.replace(old, new))
compile(open(p).read(), p, "exec")
print("patched", p)
