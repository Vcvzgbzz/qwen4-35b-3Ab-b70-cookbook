// b70_dense: y = x @ W^T for decode steps of 1-8 rows on an Arc B70. W stays in vLLM's row-major [N, K] layout:
//   bf16; int8 (one fp32 scale per 128 k in [K / 128, N]); int4 (u4 = value + 8, 8 per dword, one bf16 scale per 128 k in [K / 128, N]); fp8 e4m3 (one fp32 scale per output).
// A work-group is one 16-column tile; its KS items split k and meet in SLM. ks = 0 picks the split from the shape.
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/library.h>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

namespace {
namespace es = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
constexpr int W = 16, GR = 128;
enum class Kind { bf16, int4, fp8, int8 };

// One transposed dword column (16 output columns) -> the VNNI pairs it holds: 1 (bf16), 2 (fp8) or 4 (int4) blocks of [16][2] bf16
template <Kind KD, int P> __attribute__((always_inline)) inline es::simd<bf16, 32> pair(es::simd<uint32_t, 16> t) SYCL_ESIMD_FUNCTION {
  if constexpr (KD == Kind::bf16) {
    return t.template bit_cast_view<bf16>();
  } else if constexpr (KD == Kind::int4) {  // 0x4300 | u4 is exactly 128 + u4 = 136 + value
    if constexpr (P > 0) t >>= 8 * P;
    if constexpr (P < 3) t &= 0xFFu;
    es::simd<uint32_t, 16> u = ((t | (t << 12)) & 0x000F000Fu) | 0x43004300u;
    return u.template bit_cast_view<bf16>();
  } else if constexpr (KD == Kind::int8) {  // exact: 8 significant bits
    auto v = t.template bit_cast_view<int8_t>();
    es::simd<int8_t, 32> c;
    c.template select<16, 2>(0) = v.template select<16, 4>(2 * P);
    c.template select<16, 2>(1) = v.template select<16, 4>(2 * P + 1);
    return es::simd<bf16, 32>(es::simd<float, 32>(c));
  } else {  // e4m3 bits in bf16 position read as value * 2^-120; the product is exact, subnormals included
    if constexpr (P > 0) t >>= 16;
    es::simd<uint32_t, 16> u = (t & 0xFFu) | ((t & 0xFF00u) << 8);
    u = ((u & 0x00800080u) << 8) | ((u & 0x007F007Fu) << 4);
    es::simd<float, 32> f = es::simd<bf16, 32>(u.template bit_cast_view<bf16>());
    return es::simd<bf16, 32>(es::simd<float, 32>(f * 0x1p120f));
  }
}

template <Kind KD, int R, int KS> class Dense;

template <Kind KD, int R, int KS>
void launch(sycl::queue& q, int m, int n, int k, const bf16* x, int x_ld, const void* w, const void* sc, bf16* out) {
  constexpr int PER_DW = KD == Kind::bf16 ? 2 : KD == Kind::int4 ? 8 : 4, PAIRS = PER_DW / 2, DWS = GR / PER_DW, LOADS = DWS / 8;
  const int pitch = k / PER_DW * 4, blocks = k / GR;
  q.parallel_for<Dense<KD, R, KS>>(sycl::nd_range<1>(size_t(n / W) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    constexpr int PART = R * W * sizeof(float);
    if constexpr (KS > 1) es::slm_init<KS * PART>();
    const int t = it.get_group(0), l = it.get_local_id(0);
    const uint32_t* wt = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(w) + size_t(t) * W * pitch);
    es::simd<float, R * W> acc = 0.f;
    for (int g = l * blocks / KS; g < (l + 1) * blocks / KS; ++g) {
      es::simd<bf16, R * GR> a;
#pragma unroll
      for (int r = 0; r < R; ++r) a.template select<GR, 1>(r * GR) = es::block_load<bf16, GR>(x + size_t(r < m ? r : 0) * x_ld + g * GR, es::properties{es::alignment<2>});
      es::simd<float, R * W> sum = 0.f;
      if constexpr (KD != Kind::int4 && KD != Kind::int8) sum = acc;
#pragma unroll
      for (int h = 0; h < LOADS; ++h) {
        es::simd<uint32_t, 128> raw = es::load_2d<uint32_t, 8, W, 1, true, false>(wt, pitch - 1, W - 1, pitch - 1, g * DWS + h * 8, 0);
#pragma unroll
        for (int c = 0; c < PAIRS; ++c) {  // each dpas takes 16 k = 8 pairs
          const int k0 = (h * PAIRS + c) * 16;
          es::simd<bf16, 256> b;
#pragma unroll
          for (int d = 0; d < 8 / PAIRS; ++d) {
            es::simd<uint32_t, 16> dw = raw.template select<16, 1>((c * (8 / PAIRS) + d) * 16);
            b.template select<32, 1>(d * PAIRS * 32) = pair<KD, 0>(dw);
            if constexpr (PAIRS > 1) b.template select<32, 1>((d * PAIRS + 1) * 32) = pair<KD, 1>(dw);
            if constexpr (PAIRS > 2) {
              b.template select<32, 1>((d * PAIRS + 2) * 32) = pair<KD, 2>(dw);
              b.template select<32, 1>((d * PAIRS + 3) * 32) = pair<KD, 3>(dw);
            }
          }
          es::simd<bf16, R * 16> ac;
#pragma unroll
          for (int r = 0; r < R; ++r) ac.template select<16, 1>(r * 16) = a.template select<16, 1>(r * GR + k0);
          sum = es::xmx::dpas<8, R, float>(sum, b, ac);
        }
      }
      if constexpr (KD == Kind::int8) {
        es::simd<float, W> s = es::block_load<float, W>(static_cast<const float*>(sc) + size_t(g) * n + t * W, es::properties{es::alignment<4>});
#pragma unroll
        for (int r = 0; r < R; ++r) acc.template select<W, 1>(r * W) += sum.template select<W, 1>(r * W) * s;
      } else if constexpr (KD == Kind::int4) {
        es::simd<float, W> s = es::block_load<bf16, W>(static_cast<const bf16*>(sc) + size_t(g) * n + t * W, es::properties{es::alignment<2>});
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const float off = es::reduce<float>(es::simd<float, GR>(a.template select<GR, 1>(r * GR)), std::plus<>()) * -136.f;
          acc.template select<W, 1>(r * W) += (sum.template select<W, 1>(r * W) + off) * s;
        }
      } else {
        acc = sum;
      }
    }
    auto finish = [&](es::simd<float, W> y, int r) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
      if (r >= m) return;
      if constexpr (KD == Kind::fp8) y *= es::block_load<float, W>(static_cast<const float*>(sc) + t * W, es::properties{es::alignment<4>});
      es::block_store<bf16, W>(out + size_t(r) * n + t * W, es::simd<bf16, W>(y), es::properties{es::alignment<2>});
    };
    if constexpr (KS == 1) {
#pragma unroll
      for (int r = 0; r < R; ++r) finish(acc.template select<W, 1>(r * W), r);
    } else {
      es::slm_block_store<float, R * W>(l * PART, acc);
      es::barrier();
      for (int r = l; r < R; r += KS) {  // item l finishes rows l, l + KS, ..
        es::simd<float, W> y = 0.f;
#pragma unroll
        for (int p = 0; p < KS; ++p) y += es::slm_block_load<float, W>(p * PART + r * W * 4);
        finish(y, r);
      }
    }
  });
}

int auto_ks(int n, int k) {  // enough items to fill the card's 2048 threads about half way; at least one 128-block of k each
  int ks = 1;
  while (ks < 32 && n / W * ks < 1024 && ks * 2 <= k / GR) ks *= 2;
  return ks;
}

at::Tensor dense(const at::Tensor& x, const at::Tensor& w, const c10::optional<at::Tensor>& scale, int64_t ks) {
  const Kind kd = w.scalar_type() == at::kBFloat16 ? Kind::bf16 : w.scalar_type() == at::kInt ? Kind::int4 : w.scalar_type() == at::kChar ? Kind::int8 : Kind::fp8;
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  TORCH_CHECK(x.is_xpu() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && m >= 1 && m <= 8, "dense: bad x");
  TORCH_CHECK(kd != Kind::fp8 || w.scalar_type() == at::kFloat8_e4m3fn, "dense: weights must be bf16, int8, packed int4 or fp8 e4m3");
  TORCH_CHECK(w.is_xpu() && w.is_contiguous() && w.dim() == 2 && w.size(1) * (kd == Kind::int4 ? 8 : 1) == k && reinterpret_cast<uintptr_t>(w.data_ptr()) % 64 == 0, "dense: bad weight");
  TORCH_CHECK(n % W == 0 && k % GR == 0, "dense: N must be a multiple of 16 and K of 128");
  if (kd != Kind::bf16)
    TORCH_CHECK(scale && scale->is_contiguous() && scale->numel() == (kd == Kind::fp8 ? n : k / GR * n) && scale->scalar_type() == (kd == Kind::int4 ? at::kBFloat16 : at::kFloat), "dense: bad scale");
  if (!ks) ks = auto_ks(n, k);
  TORCH_CHECK(ks <= k / GR, "dense: k split too fine");
  at::Tensor out = at::empty({m, n}, x.options());
  auto& q = c10::xpu::getCurrentXPUStream().queue();
  auto run = [&]<Kind KD, int R, int KS>() {
    launch<KD, R, KS>(q, m, n, k, static_cast<const bf16*>(x.data_ptr()), x.stride(0), w.data_ptr(), scale ? scale->data_ptr() : nullptr, static_cast<bf16*>(out.data_ptr()));
  };
  auto by_ks = [&]<Kind KD, int R>() {
    switch (ks) {
      case 1: run.template operator()<KD, R, 1>(); break;
      case 2: run.template operator()<KD, R, 2>(); break;
      case 4: run.template operator()<KD, R, 4>(); break;
      case 8: run.template operator()<KD, R, 8>(); break;
      case 16: run.template operator()<KD, R, 16>(); break;
      case 32: run.template operator()<KD, R, 32>(); break;
      default: TORCH_CHECK(false, "dense: ks must be 0, 1, 2, 4, 8, 16 or 32");
    }
  };
  auto by_rows = [&]<Kind KD>() {
    if (m == 1) by_ks.template operator()<KD, 1>();
    else if (m <= 4) by_ks.template operator()<KD, 4>();
    else if (m == 5) by_ks.template operator()<KD, 5>();
    else by_ks.template operator()<KD, 8>();
  };
  if (kd == Kind::bf16) by_rows.template operator()<Kind::bf16>();
  else if (kd == Kind::int4) by_rows.template operator()<Kind::int4>();
  else if (kd == Kind::int8) by_rows.template operator()<Kind::int8>();
  else by_rows.template operator()<Kind::fp8>();
  return out;
}
}  // namespace

TORCH_LIBRARY(b70_dense, m) { m.def("dense(Tensor x, Tensor w, Tensor? scale=None, int ks=0) -> Tensor"); }
TORCH_LIBRARY_IMPL(b70_dense, XPU, m) { m.impl("dense", dense); }
