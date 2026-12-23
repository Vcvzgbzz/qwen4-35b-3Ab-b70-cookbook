# check_int8.py <b70_dense.so> <b70_hc_fused.so>: int8 g128 vs 16-bit on real mixer and draft-layer weights: output error against fp32, then time. Env MODEL_DIR, DRAFT_DIR. Needs an idle B70.
import os, sys, time, json, torch, torch.nn.functional as F
from safetensors import safe_open
torch.ops.load_library(sys.argv[1]); torch.ops.load_library(sys.argv[2]); D = "xpu"; bf = torch.bfloat16; torch.manual_seed(0)
M = os.environ["MODEL_DIR"]; idx = json.load(open(M + "/model.safetensors.index.json"))["weight_map"]
get = lambda k: safe_open(f"{M}/{idx[k]}", "pt").get_tensor(k); dr = safe_open(os.environ["DRAFT_DIR"] + "/model.safetensors", "pt")
def i8(w):
    g = w.float().view(w.shape[0], -1, 128); s = g.abs().amax(-1).clamp_min(1e-12) / 127; return (g / s[..., None]).round().to(torch.int8).view(w.shape).contiguous(), s.t().contiguous()
dense, mix = torch.ops.b70_dense.dense, torch.ops.b70_hc.up_mix; rel = lambda a, r: ((a.cpu().float() - r).norm() / r.norm()).item(); bad = 0
P = [f"model.language_model.layers.{l}.{h}_hyper_connection." for l in (0, 7, 21, 39) for h in ("attn", "mlp")]
dn = [torch.cat([get(p + "input_mix_weight_down.weight"), get(p + "block_inject_weight.weight"), torch.zeros(12, 8192, dtype=bf)]).to(D) for p in P]; up = [get(p + "input_mix_weight_up.weight").to(D) for p in P]
qd, qu = [i8(w) for w in dn], [i8(w) for w in up]
for r in (1, 2, 3, 5, 7, 8):
    e = [[], [], [], []]
    for i in range(len(P)):
        x = torch.randn(r, 8192).to(bf).to(D); xc = x.cpu().float(); y = xc @ dn[i].cpu().float().T
        e[0].append(rel(dense(x, dn[i]), y)); e[1].append(rel(dense(x, *qd[i]), y))
        lr = dense(x, dn[i])[:, :256]; z = lr.cpu().float() / 4; z = (F.silu(z) @ up[i].cpu().float().T).sigmoid() * xc; z = z.view(r, 4, 2048).mean(1)
        e[2].append(rel(mix(lr, x, up[i]), z)); e[3].append(rel(mix(lr, x, *qu[i]), z))
    m = [max(v) for v in e]; ok = m[1] < 0.02 and m[3] < 0.02; bad += not ok; print(f"rows {r}: rms error down 16-bit {m[0]:.5f} int8 {m[1]:.5f} | up+mix 16-bit {m[2]:.5f} int8 {m[3]:.5f} {'ok' if ok else 'BAD'}")
def bench(f, ws):
    g = torch.xpu.XPUGraph(); f(ws[0]); torch.xpu.synchronize()
    with torch.xpu.graph(g): keep = [f(w) for w in ws]
    g.replay(); torch.xpu.synchronize(); t = time.perf_counter()
    for _ in range(100): g.replay()
    torch.xpu.synchronize(); return (time.perf_counter() - t) / 100 / len(ws) * 1e6
cp = lambda q: [tuple(t.clone() for t in w) for w in q * 4]
x = torch.randn(5, 8192).to(bf).to(D); lr = torch.randn(5, 272).to(bf).to(D)[:, :256]
print("down 5 rows: 16-bit ks32 %.1f us" % bench(lambda w: dense(x, w[0], None, 32), cp([(w,) for w in dn])), "int8", {k: round(bench(lambda w: dense(x, *w, k), cp(qd)), 1) for k in (8, 16, 32)})
print("up+mix 5 rows: 16-bit %.1f us, int8 %.1f us" % (bench(lambda w: mix(lr, x, w[0]), cp([(w,) for w in up])), bench(lambda w: mix(lr, x, *w), cp(qu))))
for n in ("mtp.fc_hidden", "mtp.layers.0.self_attn.q_proj", "mtp.layers.0.self_attn.o_proj", "mtp.layers.0.mlp.shared_expert.gate_proj", "mtp.layers.0.mlp.shared_expert.down_proj"):
    w = dr.get_tensor(n + ".weight").to(D); q = i8(w); x1 = torch.randn(1, w.shape[1]).to(bf).to(D); y = x1.cpu().float() @ w.cpu().float().T; c = max(4, int(60e6 / w.numel()))
    e = rel(dense(x1, *q), y); bad += e > 0.02; ks = [k for k in (1, 2, 4, 8, 16) if k <= w.shape[1] // 128]
    print(f"{n} {tuple(w.shape)}: error {e:.5f}; stock 16-bit {bench(lambda v: F.linear(x1, v), [w.clone() for _ in range(c)]):.1f} us, int8", {k: round(bench(lambda v: dense(x1, *v, k), [tuple(t.clone() for t in q) for _ in range(c)]), 1) for k in ks})
sys.exit(bad)
