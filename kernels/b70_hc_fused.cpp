// b70_hc_fused: silu + up GEMM + sigmoid gate + mean over the 4 HC streams in ONE launch, for decode steps of 1-8 rows.
// Replaces hc_silu -> oneDNN up projection -> hc_gate_mix (vllm qwen4_exp/xpu/hyperconnection.py), same bf16 rounding points.
// Fusing these three launches is Xenithium's idea (Apache-2.0, github.com/Niluthon/Xenithium, hc_up_mix); this is our own code.
// The weight stays in vLLM's row-major layout: a transposed 2D block load returns the VNNI layout dpas wants.
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/library.h>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

namespace {
namespace es = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
constexpr int S = 4, H = 2048, K = 256, W = 16, PARTS = 2, ITEMS = S * PARTS, CHUNKS = K / 16 / PARTS;

template <int N> inline es::simd<float, N> sigmoid(es::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return es::inv(es::simd<float, N>(1.f) + es::exp(-x));
}

template <int R, bool I8> class HcFused;

// I8: up holds int8 with one fp32 scale per (half of k, output) in sc [2, 8192]; a half is exactly one item's k.
template <int R, bool I8> void launch(sycl::queue& q, const bf16* lr, int lr_ld, const bf16* xn, int xn_ld, const void* up, const float* sc, bf16* out) {
  // One group per 16 output columns; its 8 items are (stream, half of k).
  q.parallel_for<HcFused<R, I8>>(sycl::nd_range<1>(H / W * ITEMS, ITEMS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    constexpr int PART_BYTES = R * W * sizeof(float);
    es::slm_init<ITEMS * PART_BYTES>();
    const int tile = it.get_group(0), l = it.get_local_id(0), s = l / PARTS, p = l % PARTS;

    es::simd<bf16, R * 16> a[CHUNKS];
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < CHUNKS; ++c) {
        es::simd<bf16, 16> raw = es::block_load<bf16, 16>(lr + size_t(r) * lr_ld + (p * CHUNKS + c) * 16, es::properties{es::alignment<2>});
        es::simd<float, 16> x = es::simd<float, 16>(raw) * (1.f / S);
        a[c].template select<16, 1>(r * 16) = es::simd<bf16, 16>(es::simd<float, 16>(x * sigmoid<16>(x)));
      }

    es::simd<float, R * W> acc = 0.f;
    if constexpr (I8) {
      const uint32_t* w = reinterpret_cast<const uint32_t*>(static_cast<const int8_t*>(up) + (size_t(s) * H + tile * W) * K);
#pragma unroll
      for (int h = 0; h < CHUNKS / 2; ++h) {
        es::simd<uint32_t, 128> raw = es::load_2d<uint32_t, 8, 16, 1, true, false>(w, K - 1, W - 1, K - 1, (p * CHUNKS / 2 + h) * 8, 0);
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          es::simd<bf16, 256> b;
#pragma unroll
          for (int d = 0; d < 8; ++d) {  // d: k pair, two per dword column
            es::simd<uint32_t, 16> dw = raw.template select<16, 1>((c * 4 + d / 2) * 16);
            auto v = dw.template bit_cast_view<int8_t>();
            es::simd<int8_t, 32> q;
            q.template select<16, 2>(0) = v.template select<16, 4>(d % 2 * 2);
            q.template select<16, 2>(1) = v.template select<16, 4>(d % 2 * 2 + 1);
            b.template select<32, 1>(d * 32) = es::simd<bf16, 32>(es::simd<float, 32>(q));
          }
          acc = es::xmx::dpas<8, R, float>(acc, b, a[h * 2 + c]);
        }
      }
      es::simd<float, W> f = es::block_load<float, W>(sc + size_t(p) * S * H + s * H + tile * W, es::properties{es::alignment<4>});
#pragma unroll
      for (int r = 0; r < R; ++r) acc.template select<W, 1>(r * W) *= f;
    } else {
      const uint32_t* w = reinterpret_cast<const uint32_t*>(static_cast<const bf16*>(up) + (size_t(s) * H + tile * W) * K);
      for (int c = 0; c < CHUNKS; ++c) {
        es::simd<uint32_t, 128> b = es::load_2d<uint32_t, 8, 16, 1, true, false>(w, K * 2 - 1, W - 1, K * 2 - 1, (p * CHUNKS + c) * 8, 0);
        acc = es::xmx::dpas<8, R, float>(acc, es::simd<bf16, 256>(b.template bit_cast_view<bf16>()), a[c]);
      }
    }
    es::slm_block_store<float, R * W>(l * PART_BYTES, acc);
    es::barrier();

    if (l < R) {  // R <= ITEMS: item l finishes row l
      es::simd<float, W> y = 0.f;
      for (int st = 0; st < S; ++st) {
        es::simd<float, W> g = es::slm_block_load<float, W>(st * PARTS * PART_BYTES + l * W * 4) +
                               es::slm_block_load<float, W>((st * PARTS + 1) * PART_BYTES + l * W * 4);
        g = es::simd<float, W>(es::simd<bf16, W>(g));
        es::simd<bf16, W> x = es::block_load<bf16, W>(xn + size_t(l) * xn_ld + st * H + tile * W, es::properties{es::alignment<2>});
        y += sigmoid<W>(g) * es::simd<float, W>(x);
      }
      es::block_store<bf16, W>(out + size_t(l) * H + tile * W, es::simd<bf16, W>(es::simd<float, W>(y * (1.f / S))), es::properties{es::alignment<2>});
    }
  });
}

at::Tensor up_mix(const at::Tensor& lowrank, const at::Tensor& xn, const at::Tensor& up, const c10::optional<at::Tensor>& scale) {
  const bool i8 = up.scalar_type() == at::kChar;
  const int64_t m = lowrank.size(0);
  for (const auto* t : {&lowrank, &xn})
    TORCH_CHECK(t->is_xpu() && t->scalar_type() == at::kBFloat16 && t->dim() == 2 && t->stride(1) == 1, "hc_up_mix: need 2D row-major bf16 XPU tensors");
  TORCH_CHECK(m >= 1 && m <= 8 && lowrank.size(1) == K && xn.size(0) == m && xn.size(1) == S * H, "hc_up_mix: bad input shape");
  TORCH_CHECK(up.is_xpu() && (i8 || up.scalar_type() == at::kBFloat16) && up.dim() == 2 && up.size(0) == S * H && up.size(1) == K && up.stride(0) == K && reinterpret_cast<uintptr_t>(up.data_ptr()) % 64 == 0, "hc_up_mix: bad weight");
  TORCH_CHECK(!i8 || (scale && scale->is_contiguous() && scale->scalar_type() == at::kFloat && scale->numel() == 2 * S * H), "hc_up_mix: bad scale");
  at::Tensor out = at::empty({m, H}, xn.options());
  auto& q = c10::xpu::getCurrentXPUStream().queue();
  auto p = [](const at::Tensor& t) { return static_cast<const bf16*>(t.data_ptr()); };
  auto run = [&]<int R>() {
    auto* o = static_cast<bf16*>(out.data_ptr());
    if (i8) launch<R, true>(q, p(lowrank), lowrank.stride(0), p(xn), xn.stride(0), up.data_ptr(), static_cast<const float*>(scale->data_ptr()), o);
    else launch<R, false>(q, p(lowrank), lowrank.stride(0), p(xn), xn.stride(0), up.data_ptr(), nullptr, o);
  };
  switch (m) {
    case 1: run.template operator()<1>(); break;
    case 2: run.template operator()<2>(); break;
    case 3: run.template operator()<3>(); break;
    case 4: run.template operator()<4>(); break;
    case 5: run.template operator()<5>(); break;
    case 6: run.template operator()<6>(); break;
    case 7: run.template operator()<7>(); break;
    default: run.template operator()<8>(); break;
  }
  return out;
}
}  // namespace

TORCH_LIBRARY(b70_hc, m) { m.def("up_mix(Tensor lowrank, Tensor xn, Tensor up, Tensor? scale=None) -> Tensor"); }
TORCH_LIBRARY_IMPL(b70_hc, XPU, m) { m.impl("up_mix", up_mix); }
