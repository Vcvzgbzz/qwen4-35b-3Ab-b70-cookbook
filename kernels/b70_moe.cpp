// b70_moe_dec: routed-expert decode for Qwen4-35B-A3B on one B70, 1-8 rows, int4 g128 weights, bf16 activations.
// Replaces remap -> gemm1 -> act_and_mul -> gemm2 -> gather (vllm_xpu_kernels XpuFusedMoe) with three launches and no permuted copies.
// Every thread derives its share of the routing from topk_ids, so there is no routing launch; buffers are indexed by [row][k].
// The per-expert slots and few-row tiers follow the idea of Xenithium's MoE decode (Apache-2.0, github.com/Niluthon/Xenithium); own code.
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/library.h>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>

namespace {
namespace es = sycl::ext::intel::esimd;
namespace sx = sycl::ext::intel::experimental;
using bf16 = sycl::ext::oneapi::bfloat16;
#ifndef B70_GRF
#define B70_GRF 128
#endif
#ifndef KS1
#define KS1 8
#endif
#ifndef KS2
#define KS2 2
#endif
#ifndef TIERS
#define TIERS 5
#endif
#ifndef STAGES
#define STAGES 3
#endif
const auto GRF_PROP = sycl::ext::oneapi::experimental::properties{sx::grf_size<B70_GRF>};
constexpr int H = 2048, I = 512, TOPK = 8, W = 16, GR = 128, MAXE = 64;

struct Slot { int expert = -1, count = 0; es::simd<int, 8> entry; };

// Slot u is table entry u (row * 8 + k) itself: it computes the expert ids[u] for every row that routes to it, unless an earlier
// entry holds the same expert (then the slot is empty). A valid route holds an expert once per row, so at most 8 times. One compare per thread; no compaction, no routing launch.
__attribute__((always_inline)) inline Slot find_slot(es::simd<int, MAXE> ids, int u, int experts) SYCL_ESIMD_FUNCTION {
  Slot s; s.entry = 0;
  const int e = ids[u];
  if (uint32_t(e) >= uint32_t(experts)) return s;  // vLLM's warm-up routes hold -1 and garbage: never form an address from them
  es::simd<int, 32> lo = ids.template select<32, 1>(0), hi = ids.template select<32, 1>(32);
  uint32_t m0 = es::pack_mask(es::simd_mask<32>(lo == e)), m1 = es::pack_mask(es::simd_mask<32>(hi == e));
  if ((m0 ? es::fbl(m0) : 32 + es::fbl(m1)) != uint32_t(u)) return s;
  s.expert = e;
  while (m0 && s.count < 8) { s.entry[s.count++] = es::fbl(m0); m0 &= m0 - 1; }
  while (m1 && s.count < 8) { s.entry[s.count++] = 32 + es::fbl(m1); m1 &= m1 - 1; }
  return s;
}

// 16 columns x 16 k of s4 (two transposed dword columns [2][16]) -> a bf16 VNNI block [8][16][2] holding w + 136:
// bf16 in [128, 256) has ulp 1, so 0x4300 | u4 is exactly 128 + u4, and u4 = s4 ^ 8 = s4 + 8. The caller subtracts 136 * sum(a).
constexpr float OFFSET = 136.f;
__attribute__((always_inline)) inline es::simd<bf16, 256> widen(es::simd<uint32_t, 32> t) SYCL_ESIMD_FUNCTION {
  es::simd<uint32_t, 128> out;
#pragma unroll
  for (int d = 0; d < 8; ++d) {  // d: k pair = one byte of the dword column
    es::simd<uint32_t, 16> v = t.template select<16, 1>(d / 4 * 16);
    if (d % 4) v >>= 8 * (d % 4);
    if (d % 4 != 3) v &= 0xFFu;  // or the next byte leaks into the high half
    out.template select<16, 1>(d * 16) = ((v | (v << 12)) & 0x000F000Fu) ^ 0x43084308u;
  }
  return out.template bit_cast_view<bf16>();
}

// [R][16] partial of one 16-column int4 tile over the k blocks [g0, g0 + NG) of 128: rows a[r] (bf16) x weight tile w;
// sc = its [16][K / SG] scales, one per SG (32 or 128) weights
template <int R, int NG, int K, int SG>
__attribute__((always_inline)) inline es::simd<float, R * W> tile_part(const bf16* const (&a)[R], const uint8_t* w, const bf16* sc, int g0) SYCL_ESIMD_FUNCTION {
  constexpr int PITCH = K / 2, G = K / SG, PER = GR / SG, CALLS = SG / 16;  // scale groups per column, per block; dpas calls per scale group
  es::simd<float, R * W> acc = 0.f;
#pragma unroll
  for (int gi = 0; gi < NG; ++gi) {
    const int g = g0 + gi;
    es::simd<bf16, W * PER> s;  // [PER][16]
    if constexpr (PER == 1) {
      es::simd<bf16, W * G> all = es::block_load<bf16, W * G>(sc, es::properties{es::alignment<2>});
      s = all.template select<W, G>(g);
    } else {  // transposed: one dword = two neighbouring scales of a column
      constexpr int D = PER / 2;
      es::simd<uint32_t, W * D> t;
      if constexpr (G * 2 >= 64) {
        t = es::load_2d<uint32_t, D, W, 1, true, false>(reinterpret_cast<const uint32_t*>(sc), G * 2 - 1, W - 1, G * 2 - 1, g * D, 0);
      } else {  // rows too short for a 2D surface
        es::simd<uint32_t, W * G / 2> all = es::block_load<uint32_t, W * G / 2>(reinterpret_cast<const uint32_t*>(sc), es::properties{es::alignment<4>});
#pragma unroll
        for (int d = 0; d < D; ++d) t.template select<W, 1>(d * W) = all.template select<W, G / 2>(g * D + d);
      }
      auto v = t.template bit_cast_view<bf16>();
#pragma unroll
      for (int q = 0; q < PER; ++q) s.template select<W, 1>(q * W) = v.template select<W, 2>(q / 2 * W * 2 + q % 2);
    }
    es::simd<uint32_t, 256> raw;
#pragma unroll
    for (int h = 0; h < 2; ++h)
      raw.template select<128, 1>(h * 128) = es::load_2d<uint32_t, 8, W, 1, true, false>(reinterpret_cast<const uint32_t*>(w), PITCH - 1, W - 1, PITCH - 1, g * 16 + h * 8, 0);
    es::simd<bf16, R * GR> x;
#pragma unroll
    for (int r = 0; r < R; ++r) x.template select<GR, 1>(r * GR) = es::block_load<bf16, GR>(a[r] + g * GR, es::properties{es::alignment<2>});
#pragma unroll
    for (int q = 0; q < PER; ++q) {
      es::simd<float, R * W> sum = 0.f;
#pragma unroll
      for (int c = q * CALLS; c < (q + 1) * CALLS; ++c) {
        es::simd<bf16, R * 16> ac;
#pragma unroll
        for (int r = 0; r < R; ++r) ac.template select<16, 1>(r * 16) = x.template select<16, 1>(r * GR + c * 16);
        sum = es::xmx::dpas<8, R, float>(sum, widen(raw.template select<32, 1>(c * 32)), ac);
      }
      es::simd<float, W> sg = es::simd<bf16, W>(s.template select<W, 1>(q * W));
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float off = es::reduce<float>(es::simd<float, SG>(x.template select<SG, 1>(r * GR + q * SG)), std::plus<>()) * -OFFSET;
        acc.template select<W, 1>(r * W) += (sum.template select<W, 1>(r * W) + off) * sg;
      }
    }
  }
  return acc;
}

template <typename F> __attribute__((always_inline)) inline void by_rows(int c, F&& f) SYCL_ESIMD_FUNCTION {
  if (c == 1) f.template operator()<1>(); else if (c == 2) f.template operator()<2>();
#if TIERS > 4
  else if (c == 3) f.template operator()<3>();
#endif
  else if (c <= 4) f.template operator()<4>();
#if TIERS > 4
  else if (c == 5) f.template operator()<5>();
#endif
  else f.template operator()<8>();
}

template <int SG> class Gemm1; template <int SG> class Gemm2; template <int SG> class Combine;

// The layer's shared expert rides along as one more slot that every row uses: its products land in rows [m * 8, m * 8 + m) of h and p.
struct Shared { const uint8_t* w13 = nullptr; const bf16* s13 = nullptr; const uint8_t* w2 = nullptr; const bf16* s2 = nullptr; };

__attribute__((always_inline)) inline Slot shared_slot(int m) SYCL_ESIMD_FUNCTION {
  Slot s; s.expert = 0; s.count = m; s.entry = es::simd<int, 8>(m * TOPK, 1);
  return s;
}

class Route; class Pick;

// logits [m, 272] = x @ gate [272, 2048]: 256 routed scores, the shared expert's gate, 15 unused columns
void route(sycl::queue& q, int m, const bf16* x, int x_ld, const bf16* gate, bf16* logits) {
  constexpr int KS = 8, BL = H / GR / KS;
  q.parallel_for<Route>(sycl::nd_range<1>(17 * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<KS * 8 * W * 4>();
    const int t = it.get_group(0), l = it.get_local_id(0);
    const uint32_t* wt = reinterpret_cast<const uint32_t*>(gate + size_t(t) * W * H);
    by_rows(m, [&]<int R>() SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
      constexpr int PB = R * W * 4;
      es::simd<float, R * W> acc = 0.f;
#pragma unroll
      for (int b = 0; b < BL; ++b) {
        const int g = l * BL + b;
        es::simd<bf16, R * GR> a;
#pragma unroll
        for (int r = 0; r < R; ++r) a.template select<GR, 1>(r * GR) = es::block_load<bf16, GR>(x + size_t(r < m ? r : 0) * x_ld + g * GR, es::properties{es::alignment<2>});
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          es::simd<bf16, R * 16> ac;
#pragma unroll
          for (int r = 0; r < R; ++r) ac.template select<16, 1>(r * 16) = a.template select<16, 1>(r * GR + c * 16);
          es::simd<uint32_t, 128> w = es::load_2d<uint32_t, 8, W, 1, true, false>(wt, H * 2 - 1, W - 1, H * 2 - 1, (g * 8 + c) * 8, 0);
          acc = es::xmx::dpas<8, R, float>(acc, es::simd<bf16, 256>(w.template bit_cast_view<bf16>()), ac);
        }
      }
      es::slm_block_store<float, R * W>(l * PB, acc);
      es::barrier();
      if (l >= m) return;  // m <= KS: item l finishes row l
      es::simd<float, W> y = 0.f;
#pragma unroll
      for (int k = 0; k < KS; ++k) y += es::slm_block_load<float, W>(k * PB + l * W * 4);
      es::block_store<bf16, W>(logits + size_t(l) * 272 + t * W, es::simd<bf16, W>(y), es::properties{es::alignment<2>});
    });
  });
}

// softmax over the 256 scores, then the 8 largest in descending order (first index wins a tie); a padding row or NaN scores route nowhere (-1)
void pick(sycl::queue& q, int m, bool renorm, const bf16* logits, const bool* pad, int* ids, float* rw, bf16* sgate) {
  q.parallel_for<Pick>(sycl::nd_range<1>(m, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int r = it.get_global_id(0);
    es::simd<float, 256> v;
#pragma unroll
    for (int c = 0; c < 2; ++c) v.template select<128, 1>(c * 128) = es::block_load<bf16, 128>(logits + r * 272 + c * 128, es::properties{es::alignment<2>});
    sgate[r] = logits[r * 272 + 256];
    es::simd<int, 8> id = -1; es::simd<float, 8> w = 0.f;
    if (!pad || !pad[r]) {
      v -= es::hmax<float>(v);
      v = es::exp(v);
      const float sum = es::reduce<float>(v, std::plus<>());
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        const float top = es::hmax<float>(v);
        int at = -1;
#pragma unroll
        for (int c = 7; c >= 0; --c) {
          const uint32_t hit = es::pack_mask(es::simd_mask<32>(v.template select<32, 1>(c * 32) == top));
          if (hit) at = c * 32 + es::fbl(hit);
        }
        if (at < 0) break;
        id[k] = at; w[k] = top / sum;
        v[at] = -1.f;
      }
      if (renorm) w /= es::reduce<float>(w, std::plus<>());
    }
    es::block_store<int, 8>(ids + r * 8, id, es::properties{es::alignment<4>});
    es::block_store<float, 8>(rw + r * 8, w, es::properties{es::alignment<4>});
  });
}

template <int SG> void launch(sycl::queue& q, int m, int experts, const bf16* x, int x_ld, const int* ids, const float* rw, const uint8_t* w13, const bf16* s13,
            const uint8_t* w2, const bf16* s2, bf16* h, bf16* p, bf16* out, Shared sh = {}) {
  const int n = m * TOPK, slots = n + (sh.w13 != nullptr);
  // Many short threads, so the dispatcher balances experts with one row against experts with five. Empty slots
  // return at once (a replayed graph cannot know how many there are).
  // gemm1 + SwiGLU: a group = (expert, 16 of the 512 columns); its items = (gate | up) x KS1 parts of k
  constexpr int J1 = I / W, L1 = 2 * KS1;
  q.parallel_for<Gemm1<SG>>(sycl::nd_range<1>(size_t(slots) * J1 * L1, L1), GRF_PROP, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<L1 * 8 * W * 4>();
    es::simd<int, MAXE> id = -1;
    for (int r = 0; r < m; ++r) id.template select<8, 1>(r * 8) = es::block_load<int, 8>(ids + r * 8, es::properties{es::alignment<4>});
    const int unit = it.get_group(0), l = it.get_local_id(0);
    const bool shared = unit / J1 == n;
    const Slot s = shared ? shared_slot(m) : find_slot(id, unit / J1, experts);
    if (s.expert < 0) return;
    const int j = unit % J1, t = l / KS1, part = l % KS1;
    by_rows(s.count, [&]<int R>() SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
      const bf16* a[R]; int en[R];
#pragma unroll
      for (int r = 0; r < R; ++r) { en[r] = s.entry[r < s.count ? r : 0]; a[r] = x + size_t(shared ? en[r] - n : en[r] / 8) * x_ld; }
      constexpr int NG = H / GR / KS1, PB = R * W * 4;
      const size_t col = size_t(s.expert) * 2 * I + t * I + j * W;
      es::simd<float, R * W> v = tile_part<R, NG, H, SG>(a, (shared ? sh.w13 : w13) + col * (H / 2), (shared ? sh.s13 : s13) + col * (H / SG), part * NG);
      es::slm_block_store<float, R * W>(l * PB, v);
      es::barrier();
      if (l) return;
      es::simd<float, R * W> g = 0.f, u = 0.f;
#pragma unroll
      for (int k = 0; k < KS1; ++k) { g += es::slm_block_load<float, R * W>(k * PB); u += es::slm_block_load<float, R * W>((KS1 + k) * PB); }
      g = es::simd<float, R * W>(es::simd<bf16, R * W>(g)); u = es::simd<float, R * W>(es::simd<bf16, R * W>(u));  // gemm1 output is bf16
      es::simd<bf16, R * W> y = es::simd<float, R * W>(g * es::inv(es::simd<float, R * W>(1.f) + es::exp(-g)) * u);
#pragma unroll
      for (int r = 0; r < R; ++r)
        if (r < s.count) es::block_store<bf16, W>(h + size_t(en[r]) * I + j * W, es::simd<bf16, W>(y.template select<W, 1>(r * W)), es::properties{es::alignment<2>});
    });
  });
  if (STAGES < 2) return;
  // gemm2: a group = (expert, 16 of the 2048 columns); its items = KS2 parts of k
  constexpr int J2 = H / W;
  q.parallel_for<Gemm2<SG>>(sycl::nd_range<1>(size_t(slots) * J2 * KS2, KS2 * 4), GRF_PROP, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    es::slm_init<KS2 * 4 * 8 * W * 4>();  // four tiles per group
    es::simd<int, MAXE> id = -1;
    for (int r = 0; r < m; ++r) id.template select<8, 1>(r * 8) = es::block_load<int, 8>(ids + r * 8, es::properties{es::alignment<4>});
    const int unit = it.get_global_id(0) / KS2, l = it.get_local_id(0), part = l % KS2;
    const bool shared = unit / J2 == n;
    const Slot s = shared ? shared_slot(m) : find_slot(id, unit / J2, experts);
    if (s.expert < 0) return;
    const int j = unit % J2;
    by_rows(s.count, [&]<int R>() SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
      const bf16* a[R]; int en[R];
#pragma unroll
      for (int r = 0; r < R; ++r) { en[r] = s.entry[r < s.count ? r : 0]; a[r] = h + size_t(en[r]) * I; }
      constexpr int NG = I / GR / KS2, PB = R * W * 4;
      const size_t col = size_t(s.expert) * H + j * W;
      es::simd<float, R * W> v = tile_part<R, NG, I, SG>(a, (shared ? sh.w2 : w2) + col * (I / 2), (shared ? sh.s2 : s2) + col * (I / SG), part * NG);
      if (KS2 > 1) {
        es::slm_block_store<float, R * W>(l * PB, v);
        es::barrier();
        if (part) return;
#pragma unroll
        for (int k = 1; k < KS2; ++k) v += es::slm_block_load<float, R * W>((l + k) * PB);
      }
      es::simd<bf16, R * W> y = v;
#pragma unroll
      for (int r = 0; r < R; ++r)
        if (r < s.count) es::block_store<bf16, W>(p + size_t(en[r]) * H + j * W, es::simd<bf16, W>(y.template select<W, 1>(r * W)), es::properties{es::alignment<2>});
    });
  });
  if (STAGES < 3) return;
  q.parallel_for<Combine<SG>>(sycl::nd_range<1>(m * 16, 8), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int r = it.get_global_id(0) / 16, c = it.get_global_id(0) % 16 * 128;
    es::simd<float, 8> w = es::block_load<float, 8>(rw + r * 8, es::properties{es::alignment<4>});
    es::simd<int, 8> e = es::block_load<int, 8>(ids + r * 8, es::properties{es::alignment<4>});
    es::simd<float, 128> y = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
      if (uint32_t(int(e[k])) < uint32_t(experts)) y += es::simd<float, 128>(es::block_load<bf16, 128>(p + size_t(r * 8 + k) * H + c, es::properties{es::alignment<2>})) * float(w[k]);
    es::block_store<bf16, 128>(out + size_t(r) * H + c, es::simd<bf16, 128>(y), es::properties{es::alignment<2>});
  });
}

void experts(at::Tensor& out, const at::Tensor& x, const at::Tensor& ids, const at::Tensor& rw, const at::Tensor& w13, const at::Tensor& s13,
                   const at::Tensor& w2, const at::Tensor& s2) {
  const int64_t m = x.size(0), E = w13.size(0);
  TORCH_CHECK(m >= 1 && m <= 8 && x.size(1) == H && x.scalar_type() == at::kBFloat16 && x.stride(1) == 1, "moe_dec: bad hidden states");
  TORCH_CHECK(ids.scalar_type() == at::kInt && ids.is_contiguous() && ids.size(0) == m && ids.size(1) == TOPK, "moe_dec: bad topk_ids");
  TORCH_CHECK(rw.scalar_type() == at::kFloat && rw.is_contiguous() && rw.size(0) == m && rw.size(1) == TOPK, "moe_dec: bad topk_weights");
  TORCH_CHECK(out.sizes() == x.sizes() && out.scalar_type() == at::kBFloat16 && out.is_contiguous(), "moe_dec: bad output");
  auto packed = [&](const at::Tensor& t, int64_t n, int64_t k) {
    return t.is_contiguous() && t.element_size() == 1 && t.dim() == 3 && t.size(0) == E && t.size(1) == n && t.size(2) == k / 2 && reinterpret_cast<uintptr_t>(t.data_ptr()) % 64 == 0; };
  const int64_t sg = H / s13.size(-1);
  TORCH_CHECK(sg == 32 || sg == 128, "moe_dec: scale groups of 32 or 128 only");
  auto scale = [&](const at::Tensor& t, int64_t n, int64_t k) {
    return t.is_contiguous() && t.scalar_type() == at::kBFloat16 && t.dim() == 3 && t.size(0) == E && t.size(1) == n && t.size(2) == k / sg && reinterpret_cast<uintptr_t>(t.data_ptr()) % 64 == 0; };
  TORCH_CHECK(packed(w13, 2 * I, H) && packed(w2, H, I) && scale(s13, 2 * I, H) && scale(s2, H, I), "moe_dec: bad weights");
  at::Tensor h = at::empty({m * TOPK, I}, x.options()), p = at::empty({m * TOPK, H}, x.options());
  auto b = [](const at::Tensor& t) { return static_cast<bf16*>(t.data_ptr()); };
  (sg == 32 ? launch<32> : launch<128>)(c10::xpu::getCurrentXPUStream().queue(), m, E, b(x), x.stride(0), static_cast<const int*>(ids.data_ptr()), static_cast<const float*>(rw.data_ptr()),
         static_cast<const uint8_t*>(w13.data_ptr()), b(s13), static_cast<const uint8_t*>(w2.data_ptr()), b(s2), b(h), b(p), b(out), Shared{});
}

// The whole decode MoE block in five launches: route, pick, gemm1, gemm2, combine. Returns (routed, ungated shared, shared gate logits).
std::tuple<at::Tensor, at::Tensor, at::Tensor> block(const at::Tensor& x, const at::Tensor& gate, const at::Tensor& w13, const at::Tensor& s13, const at::Tensor& w2,
    const at::Tensor& s2, const at::Tensor& sw13, const at::Tensor& ss13, const at::Tensor& sw2, const at::Tensor& ss2, bool renorm, const c10::optional<at::Tensor>& pad) {
  const int64_t m = x.size(0), E = w13.size(0);
  TORCH_CHECK(m >= 1 && m <= 8 && x.dim() == 2 && x.size(1) == H && x.scalar_type() == at::kBFloat16 && x.stride(1) == 1, "moe block: bad hidden states");
  auto ok = [](const at::Tensor& t, at::ScalarType ty, at::IntArrayRef size) {
    return t.scalar_type() == ty && t.is_contiguous() && t.sizes() == size && reinterpret_cast<uintptr_t>(t.data_ptr()) % 64 == 0; };
  TORCH_CHECK(E == 256 && ok(gate, at::kBFloat16, {272, H}), "moe block: bad gate");
  TORCH_CHECK(ok(w13, w13.scalar_type(), {E, 2 * I, H / 2}) && w13.element_size() == 1 && ok(w2, w2.scalar_type(), {E, H, I / 2}) && w2.element_size() == 1 &&
              ok(s13, at::kBFloat16, {E, 2 * I, H / GR}) && ok(s2, at::kBFloat16, {E, H, I / GR}), "moe block: bad expert weights");
  TORCH_CHECK(ok(sw13, at::kByte, {2 * I, H / 2}) && ok(sw2, at::kByte, {H, I / 2}) && ok(ss13, at::kBFloat16, {2 * I, H / GR}) && ok(ss2, at::kBFloat16, {H, I / GR}), "moe block: bad shared expert");
  TORCH_CHECK(!pad || (pad->scalar_type() == at::kBool && pad->is_contiguous() && pad->numel() == m), "moe block: bad padding mask");
  auto o = x.options();
  at::Tensor lg = at::empty({m, 272}, o), sg = at::empty({m, 1}, o), ids = at::empty({m, TOPK}, o.dtype(at::kInt)), rw = at::empty({m, TOPK}, o.dtype(at::kFloat));
  at::Tensor h = at::empty({m * (TOPK + 1), I}, o), p = at::empty({m * (TOPK + 1), H}, o), out = at::empty({m, H}, o);
  auto b = [](const at::Tensor& t) { return static_cast<bf16*>(t.data_ptr()); };
  auto u = [](const at::Tensor& t) { return static_cast<const uint8_t*>(t.data_ptr()); };
  auto& q = c10::xpu::getCurrentXPUStream().queue();
  route(q, m, b(x), x.stride(0), b(gate), b(lg));
  pick(q, m, renorm, b(lg), pad ? static_cast<const bool*>(pad->data_ptr()) : nullptr, static_cast<int*>(ids.data_ptr()), static_cast<float*>(rw.data_ptr()), b(sg));
  launch<GR>(q, m, E, b(x), x.stride(0), static_cast<const int*>(ids.data_ptr()), static_cast<const float*>(rw.data_ptr()), u(w13), b(s13), u(w2), b(s2), b(h), b(p), b(out),
             Shared{u(sw13), b(ss13), u(sw2), b(ss2)});
  return {out, p.narrow(0, m * TOPK, m), sg};
}
}  // namespace

TORCH_LIBRARY(b70_moe, m) { m.def("experts(Tensor(a!) out, Tensor x, Tensor ids, Tensor rw, Tensor w13, Tensor s13, Tensor w2, Tensor s2) -> ()");
  m.def("block(Tensor x, Tensor gate, Tensor w13, Tensor s13, Tensor w2, Tensor s2, Tensor sw13, Tensor ss13, Tensor sw2, Tensor ss2, bool renorm, Tensor? pad) -> (Tensor, Tensor, Tensor)"); }
TORCH_LIBRARY_IMPL(b70_moe, XPU, m) { m.impl("experts", experts); m.impl("block", block); }
