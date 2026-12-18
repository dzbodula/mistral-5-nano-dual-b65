// Multi-token GEMV (M <= MT tokens, FP32 activations): the weights are read once for all M
// tokens. For speculative verification and the MTP head (M = 1..4), where the batched int8
// GEMM is inefficient and decode-like numerics are wanted.
//
// y[m][n] = W[n,:] . x[m,:]   (x rows ldx apart, y rows ldy apart)
// Same structure as gemv_w8 / gemv_bf16: ROWS rows per work-group, T threads striding over K
// in chunks of KC, SLM reduction over threads.
#pragma once

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>

namespace nemo::kernels {

namespace detail {
template <int ROWS, int T, int MT, int KC, bool W8>
sycl::event gemv_mt_impl(sycl::queue& q, const void* W, const uint16_t* d, const float* x, int ldx, float* y, int ldy, int N, int K,
                         int M) {
    static_assert(KC % 32 == 0, "chunk size");
    constexpr int NB = KC / 32;
    const int groups = (N + ROWS - 1) / ROWS;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(size_t(groups) * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace esimd = sycl::ext::intel::esimd;
            esimd::slm_init<ROWS * MT * T * sizeof(float)>();
            const int g = int(it.get_group(0));
            const int t = int(it.get_local_id(0));
            const int r0 = g * ROWS;
            const int chunks = K / KC;
            const int KB = K / 32;
            esimd::simd<float, KC> acc[ROWS][MT];
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;
            for (int c = t; c < chunks; c += T) {
                esimd::simd<float, KC> xv[MT];
#pragma unroll
                for (int m = 0; m < MT; ++m)
                    if (m < M) xv[m] = esimd::block_load<float, KC>(x + size_t(m) * ldx + c * KC, esimd::properties{esimd::alignment<16>});
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const int row = (r0 + r < N) ? r0 + r : N - 1;
                    esimd::simd<float, KC> wf;
                    if constexpr (W8) {
                        const esimd::simd<int8_t, KC> w8 = esimd::block_load<int8_t, KC>(
                            static_cast<const int8_t*>(W) + size_t(row) * K + size_t(c) * KC, esimd::properties{esimd::alignment<16>});
                        const esimd::simd<sycl::half, NB> sh = esimd::block_load<sycl::half, NB>(
                            reinterpret_cast<const sycl::half*>(d) + size_t(row) * KB + size_t(c) * NB, esimd::properties{esimd::alignment<4>});
                        const esimd::simd<float, NB> sf = sh;
                        wf = esimd::simd<float, KC>(w8) * sf.template replicate_vs_w_hs<NB, 1, 32, 0>(0);
                    } else {
                        const esimd::simd<uint16_t, KC> w16 = esimd::block_load<uint16_t, KC>(
                            static_cast<const uint16_t*>(W) + size_t(row) * K + size_t(c) * KC, esimd::properties{esimd::alignment<16>});
                        esimd::simd<uint32_t, KC> w32 = w16;
                        w32 <<= 16;
                        wf = w32.template bit_cast_view<float>().read();
                    }
#pragma unroll
                    for (int m = 0; m < MT; ++m)
                        if (m < M) acc[r][m] += wf * xv[m];
                }
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const float s = esimd::reduce<float>(acc[r][m], std::plus<>());
                    esimd::slm_scalar_store<float>(uint32_t(((r * MT + m) * T + t) * sizeof(float)), s);
                }
            esimd::barrier();
            if (t < ROWS * MT) {
                const int r = t / MT, m = t % MT;
                if (r0 + r < N && m < M) {
                    const esimd::simd<float, T> v = esimd::slm_block_load<float, T>(uint32_t((r * MT + m) * T * sizeof(float)));
                    y[size_t(m) * ldy + r0 + r] = esimd::reduce<float>(v, std::plus<>());
                }
            }
        });
    });
}
}  // namespace detail

// W8 (int8 + FP16 scale per 32). M <= 4.
inline sycl::event gemv_w8_mt(sycl::queue& q, const int8_t* qs, const uint16_t* d, const float* x, int ldx, float* y, int ldy, int N,
                              int K, int M) {
    if (M <= 1) return detail::gemv_mt_impl<2, 8, 1, 256, true>(q, qs, d, x, ldx, y, ldy, N, K, M);
    // M = 2..4 share KC and T: each row's sum is then independent of M (speculative verification
    // gives the same logits whatever the draft depth).
    if (M <= 2) return detail::gemv_mt_impl<2, 8, 2, 128, true>(q, qs, d, x, ldx, y, ldy, N, K, M);
    return detail::gemv_mt_impl<2, 8, 4, 128, true>(q, qs, d, x, ldx, y, ldy, N, K, M);
}

// BF16. M <= 4. K % 128 == 0.
inline sycl::event gemv_bf16_mt(sycl::queue& q, const uint16_t* W, const float* x, int ldx, float* y, int ldy, int N, int K, int M) {
    if (M <= 1) return detail::gemv_mt_impl<4, 8, 1, 128, false>(q, W, nullptr, x, ldx, y, ldy, N, K, M);
    if (M <= 2) return detail::gemv_mt_impl<2, 8, 2, 128, false>(q, W, nullptr, x, ldx, y, ldy, N, K, M);
    return detail::gemv_mt_impl<2, 8, 4, 128, false>(q, W, nullptr, x, ldx, y, ldy, N, K, M);
}

}  // namespace nemo::kernels
