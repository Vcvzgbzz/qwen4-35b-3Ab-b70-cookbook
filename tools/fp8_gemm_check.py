import torch, time
import vllm_xpu_kernels  # noqa
try:
    import vllm._xpu_C  # noqa
except Exception as e:
    print("vllm._xpu_C import:", e)
op = getattr(torch.ops._xpu_C, "fp8_gemm_w8a16", None)
print("fp8_gemm_w8a16 present:", op is not None)
dev = "xpu"
torch.manual_seed(0)
V, H = 32768, 2048
w = (torch.randn(V, H, device=dev) * 0.02).to(torch.bfloat16)
s = w.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 448.0
q = (w.float() / s).to(torch.float8_e4m3fn)
qt, st = q.t(), s.t().contiguous()
for M in (1, 4, 6):
    x = torch.randn(M, H, device=dev, dtype=torch.bfloat16)
    ref = x.float() @ w.float().t()
    out = op(x, qt, st, None)
    err = (out.float() - ref).abs().max().item() / ref.abs().max().item()
    agree = (out.float().argmax(-1) == ref.argmax(-1)).float().mean().item()
    print(f"M={M}: out dtype {out.dtype} shape {tuple(out.shape)}, rel max err {err:.4f}, argmax agree {agree:.2f}")
x = torch.randn(4, H, device=dev, dtype=torch.bfloat16)
for name, f in (("bf16 mm", lambda: x @ w.t()), ("fp8 w8a16", lambda: op(x, qt, st, None))):
    for _ in range(5): f()
    torch.xpu.synchronize(); t = time.perf_counter()
    for _ in range(200): f()
    torch.xpu.synchronize(); print(f"{name}: {(time.perf_counter() - t) / 200 * 1e6:.1f} us per call (V={V})")
