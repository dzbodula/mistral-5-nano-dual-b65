// W8 (int8 + FP16 scale per 32) weight x FP32 activation GEMV, batch-1 decode.
//
// y[N] = dequant(qs, d)[N,K] * x[K]. Same structure as gemv_bf16: ROWS rows per
// work-group, T ESIMD threads striding over K in chunks of KC, SLM reduction.
// Products in FP32 (int8 -> float is exact), per-block scale applied to the products.
// Requirements: K % KC == 0, KC % 32 == 0; qs rows 16-byte aligned (K % 16 == 0).
#pragma once

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>

namespace nemo::kernels {

template <int ROWS, int T, int KC = 256>
sycl::event gemv_w8(sycl::queue& q, const int8_t* qs, const uint16_t* d, const float* x, float* y, int N, int K,
                    const std::vector<sycl::event>& deps = {}) {
    static_assert(KC % 32 == 0 && KC <= 512, "chunk size");
    constexpr int NB = KC / 32;
    const int groups = (N + ROWS - 1) / ROWS;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>(size_t(groups) * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace esimd = sycl::ext::intel::esimd;
            esimd::slm_init<ROWS * T * sizeof(float)>();
            const int g = int(it.get_group(0));
            const int t = int(it.get_local_id(0));
            const int r0 = g * ROWS;
            const int chunks = K / KC;
            const int KB = K / 32;

            esimd::simd<float, KC> acc[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;

            for (int c = t; c < chunks; c += T) {
                const esimd::simd<float, KC> xv =
                    esimd::block_load<float, KC>(x + c * KC, esimd::properties{esimd::alignment<16>});
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const int row = (r0 + r < N) ? r0 + r : N - 1;
                    const esimd::simd<int8_t, KC> w8 = esimd::block_load<int8_t, KC>(
                        qs + size_t(row) * K + size_t(c) * KC, esimd::properties{esimd::alignment<16>});
                    const esimd::simd<sycl::half, NB> sh = esimd::block_load<sycl::half, NB>(
                        reinterpret_cast<const sycl::half*>(d) + size_t(row) * KB + size_t(c) * NB,
                        esimd::properties{esimd::alignment<4>});
                    const esimd::simd<float, NB> sf = sh;
                    const esimd::simd<float, KC> wf = w8;
                    acc[r] += (wf * xv) * sf.template replicate_vs_w_hs<NB, 1, 32, 0>(0);
                }
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float s = esimd::reduce<float>(acc[r], std::plus<>());
                esimd::slm_scalar_store<float>(uint32_t((r * T + t) * sizeof(float)), s);
            }
            esimd::barrier();
            if (t == 0) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    if (r0 + r < N) {
                        const esimd::simd<float, T> v = esimd::slm_block_load<float, T>(uint32_t(r * T * sizeof(float)));
                        y[r0 + r] = esimd::reduce<float>(v, std::plus<>());
                    }
                }
            }
        });
    });
}

}  // namespace nemo::kernels
