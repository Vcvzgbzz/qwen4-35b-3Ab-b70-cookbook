// b70_gdn: one decode step (1-8 rows of ONE sequence) of vLLM's gated delta net in one launch on an Arc B70:
// causal conv + silu -> gated delta rule -> RMS norm gated by sigmoid(z). Replaces zeros + causal_conv1d_spec + gated_delta_rule_spec
// + fla_rms_norm_gated; same bf16 rounding points, same conv/state cache protocol (vllm-xpu-kernels csrc/xpu/gdn_attn).
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/library.h>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

namespace {
namespace es = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
constexpr int KH = 16, VH = 32, D = 128, CONV = 8192, QKVZ = 12288, ITEMS = 64, LANE = 8, VR = 4;  // a group is one k head and its two v heads
constexpr int ROW = 512 * 4;  // SLM bytes per token: q [128], k [128], v [2][128]; the outputs [2][128] follow all tokens

template <int N> inline es::simd<float, N> silu(es::simd<float, N> x) SYCL_ESIMD_FUNCTION { return x / (es::simd<float, N>(1.f) + es::exp(-x)); }
template <int N> inline es::simd<float, N> load(const bf16* p) SYCL_ESIMD_FUNCTION { return es::simd<float, N>(es::block_load<bf16, N>(p, es::properties{es::alignment<16>})); }
template <int N> inline es::simd<float, N> round16(es::simd<float, N> x) SYCL_ESIMD_FUNCTION { return es::simd<float, N>(es::simd<bf16, N>(x)); }
inline float sum(es::simd<float, D> x) SYCL_ESIMD_FUNCTION { return es::reduce<float>(x, std::plus<>()); }

struct Args {
  bf16* out; const bf16 *x, *ba, *cw, *dt, *nw; bf16* cs; float* ss; const float* alog; size_t cs_ld, ss_ld;
  const int *qsl, *tok, *idx, *acc; float eps; int m;
};
template <int R> class Gdn;

template <int R> void launch(sycl::queue& q, Args a) {
  q.parallel_for<Gdn<R>>(sycl::nd_range<1>(KH * ITEMS, ITEMS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<R * (ROW + 2 * D * 4)>();
    const int kh = it.get_group(0), l = it.get_local_id(0);
    const int len = a.qsl[1] - a.qsl[0], n = len < R ? len : R, init = a.acc[0] > 1 ? a.acc[0] - 1 : 0;

    {  // conv over 8 of the group's 512 q/k/v lanes
      const int e = l * LANE, c = e < D ? kh * D + e : e < 2 * D ? KH * D + kh * D + e - D : 2 * KH * D + kh * 2 * D + e - 2 * D;
      es::simd<float, (R + 3) * LANE> win = 0.f;
      bf16* st = a.idx[0] < 0 ? nullptr : a.cs + size_t(a.idx[0]) * a.cs_ld;
      if (st)
#pragma unroll
        for (int i = 0; i < 3; ++i) win.template select<LANE, 1>(i * LANE) = load<LANE>(st + (init + i) * CONV + c);
      es::simd<float, 4 * LANE> w = load<4 * LANE>(a.cw + c * 4);
#pragma unroll
      for (int t = 0; t < R; ++t) {
        if (t >= n) break;
        win.template select<LANE, 1>((t + 3) * LANE) = load<LANE>(a.x + size_t(a.tok[t]) * QKVZ + c);
        es::simd<float, LANE> y = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) y += win.template select<LANE, 1>((t + i) * LANE) * w.template select<LANE, 4>(i);
        es::slm_block_store<float, LANE>(t * ROW + e * 4, round16<LANE>(silu<LANE>(y)));
      }
      if (st)
#pragma unroll
        for (int j = 0; j < R + 2; ++j)
          if (j < n + 2) es::block_store<bf16, LANE>(st + j * CONV + c, es::simd<bf16, LANE>(es::simd<float, LANE>(win.template select<LANE, 1>((j + 1) * LANE))), es::properties{es::alignment<16>});
    }
    es::barrier();

    {  // delta rule over 4 of the group's 256 state rows
      const int hv = l / 32, vh = kh * 2 + hv, j0 = l % 32 * VR;
      const size_t off = size_t(vh) * D * D + j0 * D;
      const float A = -sycl::ext::intel::esimd::exp(a.alog[vh]), dt = float(a.dt[vh]);
      es::simd<float, VR * D> S = 0.f;
      if (const int s = a.idx[init]; s >= 0)
#pragma unroll
        for (int j = 0; j < VR; ++j) S.template select<D, 1>(j * D) = es::block_load<float, D>(a.ss + size_t(s) * a.ss_ld + off + j * D, es::properties{es::alignment<8>});
#pragma unroll
      for (int t = 0; t < R; ++t) {
        if (t >= n) break;
        const bf16* ba = a.ba + size_t(a.tok[t]) * 2 * VH + vh;
        const float beta = 1.f / (1.f + es::exp(-float(ba[0]))), al = float(ba[VH]) + dt;
        const float g = es::exp(A * (al < 20.f ? es::log(1.f + es::exp(al)) : al));
        es::simd<float, D> qv = es::slm_block_load<float, D>(t * ROW), kv = es::slm_block_load<float, D>(t * ROW + D * 4);
        qv *= es::inv(es::sqrt(sum(qv * qv) + 1e-6f)) * 0.08838834764831845f;
        kv *= es::inv(es::sqrt(sum(kv * kv) + 1e-6f));
        es::simd<float, VR> v = es::slm_block_load<float, VR>(t * ROW + (2 * D + hv * D + j0) * 4), y;
        S *= g;
#pragma unroll
        for (int j = 0; j < VR; ++j) {
          es::simd<float, D> r = S.template select<D, 1>(j * D);
          const float d = (v[j] - sum(r * kv)) * beta;
          r += kv * d;
          S.template select<D, 1>(j * D) = r;
          y[j] = sum(r * qv);
        }
        es::slm_block_store<float, VR>(R * ROW + (t * 2 + hv) * D * 4 + j0 * 4, round16<VR>(y));
        if (const int s = a.idx[t]; s >= 0)
#pragma unroll
          for (int j = 0; j < VR; ++j) es::block_store<float, D>(a.ss + size_t(s) * a.ss_ld + off + j * D, es::simd<float, D>(S.template select<D, 1>(j * D)), es::properties{es::alignment<8>});
      }
    }
    es::barrier();

    if (const int t = l / 2; t < n) {  // item (token, v head): norm, then gate
      const int hv = l % 2, vh = kh * 2 + hv;
      es::simd<float, D> x = es::slm_block_load<float, D>(R * ROW + l * D * 4), z = load<D>(a.x + size_t(a.tok[t]) * QKVZ + CONV + vh * D);
      x *= es::inv(es::sqrt(sum(x * x) * (1.f / D) + a.eps));
      x *= load<D>(a.nw) * es::inv(es::simd<float, D>(1.f) + es::exp(-z));
      es::block_store<bf16, D>(a.out + size_t(a.tok[t]) * VH * D + vh * D, es::simd<bf16, D>(x), es::properties{es::alignment<16>});
    } else if (t < a.m) {
      es::block_store<bf16, D>(a.out + size_t(t) * VH * D + (kh * 2 + l % 2) * D, es::simd<bf16, D>(es::simd<float, D>(0.f)), es::properties{es::alignment<16>});
    }
  });
}

void step(at::Tensor& out, const at::Tensor& x, const at::Tensor& ba, at::Tensor& cs, at::Tensor& ss, const at::Tensor& cw, const at::Tensor& alog, const at::Tensor& dt, const at::Tensor& nw, double eps,
          const at::Tensor& qsl, const at::Tensor& tok, const at::Tensor& idx, const at::Tensor& acc) {
  const int64_t m = x.size(0);
  auto c16 = [](const at::Tensor& t) { return t.is_xpu() && t.is_contiguous() && t.scalar_type() == at::kBFloat16 && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0; };
  auto i32 = [](const at::Tensor& t, int64_t n) { return t.is_xpu() && t.is_contiguous() && t.scalar_type() == at::kInt && t.numel() >= n; };
  TORCH_CHECK(m >= 1 && m <= 8 && c16(x) && x.dim() == 2 && x.size(1) == QKVZ && c16(ba) && ba.size(0) == m && ba.size(1) == 2 * VH && c16(out) && out.numel() == m * VH * D, "gdn: bad inputs");
  TORCH_CHECK(c16(cw) && cw.numel() == CONV * 4 && c16(nw) && nw.numel() == D && c16(dt) && dt.numel() == VH && alog.is_xpu() && alog.is_contiguous() && alog.scalar_type() == at::kFloat && alog.numel() == VH, "gdn: bad weights");
  TORCH_CHECK(cs.scalar_type() == at::kBFloat16 && cs.dim() == 3 && cs.size(1) >= m + 2 && cs.size(2) == CONV && cs[0].is_contiguous() && cs.stride(0) % 8 == 0 && ss.scalar_type() == at::kFloat && ss.dim() == 4 && ss.size(1) == VH && ss.size(2) == D && ss.size(3) == D && ss[0].is_contiguous() && ss.stride(0) % 2 == 0, "gdn: bad caches");
  TORCH_CHECK(i32(qsl, 2) && qsl.numel() == 2 && i32(tok, 1) && i32(idx, m) && i32(acc, 1) && acc.numel() == 1, "gdn: bad indices");
  Args a{static_cast<bf16*>(out.data_ptr()), static_cast<const bf16*>(x.data_ptr()), static_cast<const bf16*>(ba.data_ptr()), static_cast<const bf16*>(cw.data_ptr()), static_cast<const bf16*>(dt.data_ptr()), static_cast<const bf16*>(nw.data_ptr()),
         static_cast<bf16*>(cs.data_ptr()), static_cast<float*>(ss.data_ptr()), static_cast<const float*>(alog.data_ptr()), size_t(cs.stride(0)), size_t(ss.stride(0)),
         static_cast<const int*>(qsl.data_ptr()), static_cast<const int*>(tok.data_ptr()), static_cast<const int*>(idx.data_ptr()), static_cast<const int*>(acc.data_ptr()), float(eps), int(m)};
  auto& q = c10::xpu::getCurrentXPUStream().queue();
  switch (m) {
    case 1: launch<1>(q, a); break;
    case 2: launch<2>(q, a); break;
    case 3: launch<3>(q, a); break;
    case 4: launch<4>(q, a); break;
    case 5: launch<5>(q, a); break;
    case 6: launch<6>(q, a); break;
    case 7: launch<7>(q, a); break;
    default: launch<8>(q, a); break;
  }
}
}  // namespace

TORCH_LIBRARY(b70_gdn, m) {
  m.def("step(Tensor(a!) out, Tensor x, Tensor ba, Tensor(b!) conv_state, Tensor(c!) ssm_state, Tensor conv_w, Tensor a_log, Tensor dt_bias, Tensor norm_w, float eps, Tensor qsl, Tensor tok, Tensor idx, Tensor accepted) -> ()");
}
TORCH_LIBRARY_IMPL(b70_gdn, XPU, m) { m.impl("step", step); }
