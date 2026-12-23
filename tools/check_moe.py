# check_moe.py <b70_moe.so>: the whole-block MoE launch vs the stock launches on real layer weights, then graph-replay time. Env MODEL_DIR. Needs an idle B70.
import os, sys, time, json, torch
from safetensors import safe_open
from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe
torch.ops.load_library(sys.argv[1]); D = "xpu"; bf = torch.bfloat16; M = os.environ["MODEL_DIR"]
idx = json.load(open(M + "/model.safetensors.index.json"))["weight_map"]; files = {}
def get(k):
    f = idx[k]; files.setdefault(f, safe_open(f"{M}/{f}", "pt")); return files[f].get_tensor(k)
def layer(l):
    P = f"model.language_model.layers.{l}.mlp.experts."; g = lambda e, n, t: get(f"{P}{e}.{n}_proj.weight_{t}")
    w13 = torch.stack([torch.cat([g(e, "gate", "packed"), g(e, "up", "packed")]) for e in range(256)]).view(torch.uint8).to(D)
    s13 = torch.stack([torch.cat([g(e, "gate", "scale"), g(e, "up", "scale")]) for e in range(256)]).to(D)
    w2 = torch.stack([g(e, "down", "packed") for e in range(256)]).view(torch.uint8).to(D); s2 = torch.stack([g(e, "down", "scale") for e in range(256)]).to(D)
    P_ = lambda t: torch.nn.Parameter(t, requires_grad=False)
    f = XpuFusedMoe(P_(w13), P_(s13), None, P_(w2), P_(s2), None, 8, "silu", 256, is_int4=True); f.prepack_weights(); return f
# --- whole block vs the stock launches it replaces, real weights ---
import torch.nn.functional as F
from vllm._xpu_ops import xpu_ops  # noqa: F401
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
torch.manual_seed(1); Z = torch.tensor([8], dtype=torch.int8, device=D); RN = "renorm" in sys.argv
def rest(l):
    P = f"model.language_model.layers.{l}.mlp."; g = lambda n, t: get(f"{P}shared_expert.{n}_proj.weight_{t}").to(D)
    w13, w2 = torch.cat([g("gate", "packed"), g("up", "packed")]), g("down", "packed"); s13, s2 = torch.cat([g("gate", "scale"), g("up", "scale")]), g("down", "scale")
    gate, sg = get(P + "gate.weight").to(D), get(P + "shared_expert_gate.weight").to(D)
    comb = torch.cat([gate, sg, sg.new_zeros(15, 2048)]); s4 = lambda w: (w.contiguous().view(torch.uint8) ^ 0x88).contiguous()
    return dict(gate=gate, sg=sg, w13=w13, w2=w2, s13=s13, s2=s2, comb=comb, a=(s4(w13), s13, s4(w2), s2))
def st(f, r, x):
    y = torch.ops._xpu_C.int4_gemm_w4a16(x, r["w13"].t(), None, r["s13"].t().contiguous() if "t13" not in r else r["t13"], Z, 128, None); g, u = y.chunk(2, -1); y = F.silu(g) * u
    sh = torch.ops._xpu_C.int4_gemm_w4a16(y, r["w2"].t(), None, r["t2"], Z, 128, None); gl = F.linear(x, r["sg"]); lg = F.linear(x, r["gate"])
    t = fused_topk(x, lg, 8, RN); w, ids = t[0], t[1]; o = torch.empty_like(x); f.apply(o, x, w, ids); return o, sh, gl
def ou(f, r, x, pad=None): return torch.ops.b70_moe.block(x, r["comb"], f.w13, f.gemm1_wei_scales, f.w2, f.gemm2_wei_scales, *r["a"], RN, pad)
L = [layer(l) for l in (5, 22)]; Q = [rest(l) for l in (5, 22)]; bad = 0
for r in Q: r["t13"], r["t2"] = r["s13"].t().contiguous(), r["s2"].t().contiguous()
def xx(m): return (torch.randn(m, 2048) * 0.6).to(bf).to(D)
for m in range(1, 9):
    f, r, x = L[m % 2], Q[m % 2], xx(m); A, B = st(f, r, x), ou(f, r, x)
    e = [((a.float() - b.float()).abs().max() / a.float().abs().max()).item() for a, b in zip(A, B)]; ok = max(e) < 0.03; bad += not ok
    print(f"block rows {m}: max rel difference from stock routed {e[0]:.5f} shared {e[1]:.5f} gate {e[2]:.5f} {'ok' if ok else 'BAD'}")
x = xx(5); pad = torch.tensor([0, 0, 1, 0, 1], dtype=torch.bool, device=D); o = ou(L[0], Q[0], x, pad)[0]; full = ou(L[0], Q[0], x)[0]
ok = bool((o[[2, 4]] == 0).all()) and bool((o[[0, 1, 3]] == full[[0, 1, 3]]).all()); bad += not ok; print("padding rows route nowhere:", "ok" if ok else "BAD")
ou(L[0], Q[0], torch.full_like(x, float("nan"))); torch.xpu.synchronize(); print("no fault: NaN input")
def bench(fn, m):
    xs = [xx(m) for _ in range(40)]; g = torch.xpu.XPUGraph(); fn(L[0], Q[0], xs[0]); torch.xpu.synchronize()
    with torch.xpu.graph(g): keep = [fn(L[i % 2], Q[i % 2], a) for i, a in enumerate(xs)]
    g.replay(); torch.xpu.synchronize(); t = time.perf_counter()
    for _ in range(30): g.replay()
    torch.xpu.synchronize(); return (time.perf_counter() - t) / 1200 * 1e6
for m in (1, 5):
    for _ in range(2): print(f"whole block, {m} rows: stock {bench(st, m):.1f} us, ours {bench(ou, m):.1f} us")
sys.exit(bad)
