// b70_hc_down: the HC mixer's merged down + inject projection (8192 -> 272 or 256, bf16) for decode steps of 1-8 rows.
// Few columns and a long k: every 16-column tile is one work-group whose KS items each take k / KS, then meet in SLM.
// The weight stays in vLLM's row-major layout: a transposed 2D block load returns the VNNI layout dpas wants.
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/library.h>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#ifndef KS
#define KS 32
#endif

namespace {
namespace es = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
constexpr int K = 8192, W = 16, CHUNKS = K / 16 / KS, BLK = 8;  // BLK dpas chunks (128 k) per x load
static_assert(CHUNKS % BLK == 0 && KS >= 8);

template <int R> class HcDown;

template <int R> void launch(sycl::queue& q, int tiles, const bf16* x, int x_ld, const bf16* w, bf16* out, int out_ld) {
  q.parallel_for<HcDown<R>>(sycl::nd_range<1>(size_t(tiles) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    constexpr int PART = R * W * sizeof(float);
    es::slm_init<KS * PART>();
    const int t = it.get_group(0), l = it.get_local_id(0);
    const uint32_t* wt = reinterpret_cast<const uint32_t*>(w + size_t(t) * W * K);
    es::simd<float, R * W> acc = 0.f;
    for (int g = l * (CHUNKS / BLK); g < (l + 1) * (CHUNKS / BLK); ++g) {
      es::simd<bf16, R * 128> a;
#pragma unroll
      for (int r = 0; r < R; ++r) a.template select<128, 1>(r * 128) = es::block_load<bf16, 128>(x + size_t(r) * x_ld + g * 128, es::properties{es::alignment<2>});
#pragma unroll
      for (int c = 0; c < BLK; ++c) {
        es::simd<bf16, R * 16> ac;
#pragma unroll
        for (int r = 0; r < R; ++r) ac.template select<16, 1>(r * 16) = a.template select<16, 1>(r * 128 + c * 16);
        es::simd<uint32_t, 128> b = es::load_2d<uint32_t, 8, W, 1, true, false>(wt, K * 2 - 1, W - 1, K * 2 - 1, (g * BLK + c) * 8, 0);
        acc = es::xmx::dpas<8, R, float>(acc, es::simd<bf16, 256>(b.template bit_cast_view<bf16>()), ac);
      }
    }
    es::slm_block_store<float, R * W>(l * PART, acc);
    es::barrier();
    if (l >= R) return;  // R <= KS: item l finishes row l
    es::simd<float, W> y = 0.f;
#pragma unroll
    for (int p = 0; p < KS; ++p) y += es::slm_block_load<float, W>(p * PART + l * W * 4);
    es::block_store<bf16, W>(out + size_t(l) * out_ld + t * W, es::simd<bf16, W>(y), es::properties{es::alignment<2>});
  });
}

at::Tensor down(const at::Tensor& x, const at::Tensor& w) {
  for (const auto* t : {&x, &w})
    TORCH_CHECK(t->is_xpu() && t->scalar_type() == at::kBFloat16 && t->dim() == 2 && t->stride(1) == 1, "hc_down: need 2D row-major bf16 XPU tensors");
  const int64_t m = x.size(0), n = w.size(0);
  TORCH_CHECK(m >= 1 && m <= 8 && x.size(1) == K && w.size(1) == K && w.stride(0) == K && n % W == 0, "hc_down: bad shape");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(w.data_ptr()) % 64 == 0, "hc_down: weight must be 64-byte aligned");
  at::Tensor out = at::empty({m, n}, x.options());
  auto& q = c10::xpu::getCurrentXPUStream().queue();
  auto run = [&]<int R>() {
    launch<R>(q, n / W, static_cast<const bf16*>(x.data_ptr()), x.stride(0), static_cast<const bf16*>(w.data_ptr()), static_cast<bf16*>(out.data_ptr()), n);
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

TORCH_LIBRARY(b70_hcd, m) { m.def("down(Tensor x, Tensor w) -> Tensor"); }
TORCH_LIBRARY_IMPL(b70_hcd, XPU, m) { m.impl("down", down); }
