#!/usr/bin/env python3
"""check_draft_vocab_trim.py: the trimmed draft head against the full head on one XPU (random weights, both layouts).

Kept ids must match the full head to the kernel's rounding; dropped ids must be -inf; argmax must agree whenever the
full head's argmax is a kept id. Runs on whichever device ONEAPI_DEVICE_SELECTOR exposes; needs vllm installed.
"""
import importlib.util, os, sys, types, time

import torch
import vllm_xpu_kernels._xpu_C  # noqa: F401  registers torch.ops._xpu_C

helper = os.path.join(os.path.dirname(__import__("vllm").__file__), "models", "qwen4_exp", "xpu", "b70_draft_vocab_trim.py")
spec = importlib.util.spec_from_file_location("trim", helper)
trim = importlib.util.module_from_spec(spec)
sys.modules["trim"] = trim
spec.loader.exec_module(trim)

os.environ["B70_DRAFT_VOCAB"] = "98304"
V, H = 248320, 2048
torch.manual_seed(0)
w16 = (torch.randn(V, H, device="xpu") * 0.02).to(torch.bfloat16)
s = w16.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 448.0
wq = (w16.float() / s).to(torch.float8_e4m3fn)
ok = True
for label, weight, scale in (("fp8 [hidden, vocab]", wq.t(), s.t().contiguous()), ("bf16 [vocab, hidden]", w16, None)):
    head = types.SimpleNamespace(weight=weight, weight_scale=scale, quant_method=None)
    model = types.SimpleNamespace(lm_head=head, logits_processor=types.SimpleNamespace(org_vocab_size=V, vocab_size=V))
    th = trim.trimmed_head(model)
    x = torch.randn(6, H, device="xpu", dtype=torch.bfloat16)
    full = torch.ops._xpu_C.fp8_gemm_w8a16(x, wq.t(), s.t().contiguous(), None).float() if scale is not None \
        else (x.float() @ w16.float().t())
    got = th.quant_method.apply(None, x).float()
    idx = th.quant_method.idx
    kept = torch.zeros(V, dtype=torch.bool, device="xpu"); kept[idx] = True
    err = (got[:, kept] - full[:, kept]).abs().max().item() / full[:, kept].abs().max().item()
    dropped_inf = bool(torch.isinf(got[:, ~kept]).all())
    fa, ga = full.argmax(-1), got.argmax(-1)
    agree = bool(((fa == ga) | ~kept[fa]).all())
    print(f"   {label}: kept {int(kept.sum())}  rel err on kept {err:.2e}  dropped all -inf {dropped_inf}  argmax agrees {agree}")
    ok &= err < 2e-2 and dropped_inf and agree
    if scale is not None:
        for name, f in (("full fp8 head", lambda: torch.ops._xpu_C.fp8_gemm_w8a16(x, wq.t(), s.t().contiguous(), None)),
                        ("trimmed fp8 head", lambda: th.quant_method.apply(None, x))):
            for _ in range(5): f()
            torch.xpu.synchronize(); t = time.perf_counter()
            for _ in range(100): f()
            torch.xpu.synchronize(); print(f"   {name}: {(time.perf_counter() - t) * 10:.2f} ms per call (6 rows)")
    model.__dict__.pop("_b70_trim_head", None)
print("ALL CHECKS PASS" if ok else "CHECK FAILURES")
sys.exit(0 if ok else 1)
