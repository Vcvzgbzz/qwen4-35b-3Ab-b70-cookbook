# check_gdn.py <b70_gdn.so>: one GDN step from a random state, stock and ours vs an fp64 reference with the same bf16 rounding points; then time. Env MODEL_DIR. Needs an idle B70.
import os, sys, time, json, torch
from safetensors import safe_open
from vllm._xpu_ops import xpu_ops  # noqa: F401
from vllm.third_party.flash_linear_attention.ops.layernorm_guard import rmsnorm_fn
torch.ops.load_library(sys.argv[1]); D = "xpu"; bf = torch.bfloat16; torch.manual_seed(0); I = lambda *v: torch.tensor(v, dtype=torch.int32, device=D)
M = os.environ["MODEL_DIR"]; idx = json.load(open(M + "/model.safetensors.index.json"))["weight_map"]
def W(l, n): k = f"model.language_model.layers.{l}.linear_attn.{n}"; return safe_open(f"{M}/{idx[k]}", "pt").get_tensor(k).to(D)
def layer(l): return dict(cw=W(l, "conv1d.weight").to(bf).view(8192, 4).contiguous(), A=W(l, "A_log").float(), dt=W(l, "dt_bias").to(bf), nw=W(l, "norm.weight").to(bf))
LY = [l for l in range(40) if f"model.language_model.layers.{l}.linear_attn.A_log" in idx]
def caches(n=11): return torch.zeros(n, 11, 8192, dtype=bf, device=D), torch.zeros(n, 32, 128, 128, device=D)
def stock(w, x, ba, c, qsl, tok, ix, acc):
    m = x.shape[0]; o = torch.zeros(m, 32, 128, dtype=bf, device=D); z = torch.empty_like(o)
    torch.ops._xpu_C.gdn_attention(o, z, x, ba, 16, 32, 128, 128, conv_state=c[0], ssm_state=c[1], conv_weights=w["cw"], conv_bias=None, activation="silu", A_log=w["A"], dt_bias=w["dt"], num_prefills=0, num_decodes=0, num_spec_decodes=1,
        has_initial_state=None, non_spec_query_start_loc=None, non_spec_token_indx=None, non_spec_state_indices_tensor=I(), spec_query_start_loc=qsl, spec_token_indx=tok, spec_state_indices_tensor=ix, num_accepted_tokens=acc, num_actual_tokens=m, tp_size=1, reorder_input=True)
    return rmsnorm_fn(o, w["nw"], None, z=z, eps=1e-6, group_size=None, norm_before_gate=True, activation="sigmoid")
def ours(w, x, ba, c, qsl, tok, ix, acc):
    o = torch.empty(x.shape[0], 32, 128, dtype=bf, device=D); torch.ops.b70_gdn.step(o, x, ba, c[0], c[1], w["cw"], w["A"], w["dt"], w["nw"], 1e-6, qsl, tok, ix, acc); return o
def ref(w, x, ba, cs, ss, acc):
    m = x.shape[0]; f = lambda t: t.cpu().double(); b16 = lambda t: t.float().to(bf).double(); x, ba, cw, A, dt, nw = map(f, (x, ba, w["cw"], w["A"], w["dt"], w["nw"]))
    win = torch.cat([f(cs)[acc - 1:acc + 2], x[:, :8192]]); y = sum(win[i:i + m] * cw[:, i] for i in range(4)); y = b16(y / (1 + torch.exp(-y)))
    q, k, v = y[:, :2048].view(m, 16, 128).repeat_interleave(2, 1), y[:, 2048:4096].view(m, 16, 128).repeat_interleave(2, 1), y[:, 4096:].view(m, 32, 128)
    nq, nk = q / (q.pow(2).sum(-1, True) + 1e-6).sqrt() / 128 ** .5, k / (k.pow(2).sum(-1, True) + 1e-6).sqrt(); S = f(ss); O = []; SS = []
    for t in range(m):
        g = torch.exp(-A.exp() * torch.nn.functional.softplus(ba[t, 32:] + dt)); be = ba[t, :32].sigmoid(); S = S * g[:, None, None]
        S = S + ((v[t] - (S @ nk[t][..., None])[..., 0]) * be[:, None])[..., None] * nk[t][:, None]; O.append((S @ nq[t][..., None])[..., 0]); SS.append(S)
    o = b16(torch.stack(O)); z = x[:, 8192:].view(m, 32, 128); return b16(o / (o.pow(2).mean(-1, True) + 1e-6).sqrt() * nw * z.sigmoid()), torch.stack(SS)
r64 = lambda a, r: ((a.cpu().double() - r).norm() / r.norm()).item()
bad = 0
for l in (LY[0], LY[7], LY[-1]):
    w = layer(l)
    for m in range(1, 9):
        for acc in {1, (m + 1) // 2, m}:
            a, b = caches(), caches(); a[0].normal_(); a[1].normal_().mul_(.1); b[0].copy_(a[0]); b[1].copy_(a[1])
            x = (torch.randn(m, 12288, device=D) * 2).to(bf); ba = (torch.randn(m, 64, device=D) * 2 - 1).to(bf); O, S = ref(w, x, ba, a[0][1], a[1][acc], acc)
            args = (I(0, m), torch.arange(m, dtype=torch.int32, device=D), I(*range(1, m + 1)).view(1, m), I(acc)); keep = b[1].clone(); p, q = stock(w, x, ba, a, *args), ours(w, x, ba, b, *args)
            e = (r64(p, O), r64(q, O), r64(a[1][1:m + 1], S), r64(b[1][1:m + 1], S)); same = torch.equal(a[0], b[0]) and torch.equal(b[1][m + 1:], keep[m + 1:]) and torch.equal(b[1][0], keep[0])
            ok = e[1] < 5e-4 and e[3] < 5e-5 and same; bad += not ok
            if not ok or (m == 5 and acc == 3): print(f"layer {l} rows {m} accepted {acc}: error vs exact, output stock {e[0]:.1e} ours {e[1]:.1e}, state stock {e[2]:.1e} ours {e[3]:.1e}, caches match {same} {'ok' if ok else 'BAD'}")
ws = [layer(l) for l in LY]; x = torch.randn(5, 12288).to(bf).to(D); ba = torch.randn(5, 64).to(bf).to(D); args = (I(0, 5), torch.arange(5, dtype=torch.int32, device=D), I(1, 2, 3, 4, 5).view(1, 5), I(3)); C = [caches(6) for _ in LY]
def t(f):
    g = torch.xpu.XPUGraph(); f(); torch.xpu.synchronize()
    with torch.xpu.graph(g): keep = f()
    g.replay(); torch.xpu.synchronize(); r = []
    for _ in range(5):
        s = time.perf_counter()
        for _ in range(40): g.replay()
        torch.xpu.synchronize(); r.append((time.perf_counter() - s) / 40 / len(LY) * 1e6)
    return sorted(r)[2]
print(f"per layer, 5 rows: stock {t(lambda: [stock(w, x, ba, c, *args) for w, c in zip(ws, C)]):.1f} us, ours {t(lambda: [ours(w, x, ba, c, *args) for w, c in zip(ws, C)]):.1f} us")
print("bad:", bad); sys.exit(bool(bad))
