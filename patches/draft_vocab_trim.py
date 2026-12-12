#!/usr/bin/env python3
"""draft_vocab_trim.py [VLLM_PACKAGE_DIR]: MTP draft logits from the first B70_DRAFT_VOCAB token ids plus specials.

Installs models/qwen4_exp/xpu/b70_draft_vocab_trim.py and hooks Qwen4ExpMTP.compute_logits (backup *.bak-vocabtrim).
The draft scores only the kept rows of the shared LM head; every other id gets -inf. The full-vocab target still
verifies every token, so output is unchanged and only acceptance can move. B70_DRAFT_VOCAB unset or 0 = stock path.
Works with a BF16 head and with vLLM's online fp8 head (weight stored [hidden, vocab] fp8, weight_scale [1, vocab]).
"""
import os
import shutil
import sys

HELPER = r'''"""B70: MTP draft logits from a trimmed vocabulary (gate B70_DRAFT_VOCAB=<ids to keep>, written by draft_vocab_trim.py)."""
import os

import torch


class _TrimMethod:
    def __init__(self, base, w, scale, idx, org, fp8):
        self.base, self.w, self.scale, self.idx, self.org, self.fp8 = base, w, scale, idx, org, fp8

    def apply(self, layer, x, bias=None):
        flat = x.reshape(-1, x.shape[-1])
        if self.fp8:
            sub = torch.ops._xpu_C.fp8_gemm_w8a16(flat, self.w, self.scale, None)
        else:
            sub = flat @ self.w.t()
        full = sub.new_full((flat.shape[0], self.org), float("-inf"))
        full.index_copy_(1, self.idx, sub)
        return full.reshape(*x.shape[:-1], self.org)

    def __getattr__(self, name):
        return getattr(self.base, name)


class _TrimHead:
    """Stands in for the shared lm_head inside LogitsProcessor; only quant_method.apply differs."""

    def __init__(self, head, method):
        self.__dict__["_head"], self.__dict__["quant_method"] = head, method

    def __getattr__(self, name):
        return getattr(self.__dict__["_head"], name)


@torch.no_grad()
def trimmed_head(model):
    """The proxy head for the MTP drafter, built once; None when the gate is off or the head is unsupported."""
    keep = int(os.environ.get("B70_DRAFT_VOCAB", "0") or 0)
    if keep <= 0:
        return None
    cached = model.__dict__.get("_b70_trim_head", False)
    if cached is not False:
        return cached
    model._b70_trim_head = None
    head = model.lm_head
    lp = model.logits_processor
    org = getattr(lp, "org_vocab_size", None) or lp.vocab_size
    hi = min(int(os.environ.get("B70_DRAFT_SPECIALS_START", "248044")), org)
    if keep >= hi:
        return None
    w = head.weight
    lo = keep + (-(keep + org - hi)) % 256
    idx = torch.cat([torch.arange(lo), torch.arange(hi, org)]).to(w.device)
    scale = getattr(head, "weight_scale", None)
    if w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and scale is not None and w.dim() == 2 \
            and w.shape[1] >= org and hasattr(torch.ops._xpu_C, "fp8_gemm_w8a16"):
        wt = w.index_select(1, idx).contiguous()          # [hidden, kept] fp8, the kernel's layout
        st = scale.reshape(1, -1).index_select(1, idx).contiguous()
        fp8 = True
    elif w.dtype in (torch.float16, torch.bfloat16) and w.dim() == 2 and w.shape[0] >= org:
        wt, st, fp8 = w.index_select(0, idx).contiguous(), None, False
    else:
        print(f"[B70] draft vocab trim: unsupported lm_head ({w.dtype}, {tuple(w.shape)}); using the full head", flush=True)
        return None
    model._b70_trim_head = _TrimHead(head, _TrimMethod(head.quant_method, wt, st, idx, org, fp8))
    print(f"[B70] draft vocab trim: {idx.numel()} of {org} rows ({'fp8' if fp8 else w.dtype}), "
          f"{wt.numel() * wt.element_size() / 1e9:.2f} GB per draft read", flush=True)
    return model._b70_trim_head
'''

pkg = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(__import__("vllm").__file__)
xpu = os.path.join(pkg, "models", "qwen4_exp", "xpu")
mtp = os.path.join(xpu, "mtp.py")
open(os.path.join(xpu, "b70_draft_vocab_trim.py"), "w").write(HELPER)
s = open(mtp).read()
if "trimmed_head" in s:
    print("hook already present:", mtp)
    sys.exit(0)
old = ('            "lm_head must be shared from the target model before inference"\n'
       '        )\n'
       '        return self.logits_processor(self.lm_head, hidden_states)\n')
assert s.count(old) == 1, f"anchor found {s.count(old)} times in {mtp}"
new = ('            "lm_head must be shared from the target model before inference"\n'
       '        )\n'
       '        from vllm.models.qwen4_exp.xpu.b70_draft_vocab_trim import trimmed_head  # B70_DRAFT_VOCAB\n'
       '        return self.logits_processor(trimmed_head(self) or self.lm_head, hidden_states)\n')
shutil.copy2(mtp, mtp + ".bak-vocabtrim")
open(mtp, "w").write(s.replace(old, new))
compile(open(mtp).read(), mtp, "exec")
print("hooked", mtp)
