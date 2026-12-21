// Multi-token (M <= 6) GEMV with FP32 activations (W8, W4-g32, or BF16 weights).
// Weights are read once per work-group and applied to all M rows.
#pragma once

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>

namespace nemo::kernels {

namespace detail {
template <int ROWS, int T, int MT, int KC, int FMT>  // FMT: 0=BF16, 1=W8, 2=W4-g32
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
            constexpr int ACCN = (FMT == 2) ? (KC / 2) : KC;
            esimd::simd<float, ACCN> acc[ROWS][MT];
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;
            for (int c = t; c < chunks; c += T) {
                esimd::simd<float, KC> xv[MT];
                esimd::simd<sycl::half, KC / 2> xhe[MT], xho[MT];
#pragma unroll
                for (int m = 0; m < MT; ++m)
                    if (m < M) {
                        xv[m] = esimd::block_load<float, KC>(x + size_t(m) * ldx + c * KC, esimd::properties{esimd::alignment<16>});
                        if constexpr (FMT == 2) {
                            xhe[m] = xv[m].template select<KC / 2, 2>(0);
                            xho[m] = xv[m].template select<KC / 2, 2>(1);
                        }
                    }
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const int row = (r0 + r < N) ? r0 + r : N - 1;
                    if constexpr (FMT == 1) {
                        const esimd::simd<int8_t, KC> w8 = esimd::block_load<int8_t, KC>(
                            static_cast<const int8_t*>(W) + size_t(row) * K + size_t(c) * KC, esimd::properties{esimd::alignment<16>});
                        const esimd::simd<sycl::half, NB> sh = esimd::block_load<sycl::half, NB>(
                            reinterpret_cast<const sycl::half*>(d) + size_t(row) * KB + size_t(c) * NB, esimd::properties{esimd::alignment<4>});
                        const esimd::simd<float, NB> sf = sh;
                        const esimd::simd<float, KC> wf = esimd::simd<float, KC>(w8) * sf.template replicate_vs_w_hs<NB, 1, 32, 0>(0);
#pragma unroll
                        for (int m = 0; m < MT; ++m)
                            if (m < M) acc[r][m] += wf * xv[m];
                    } else if constexpr (FMT == 2) {
                        constexpr int H = KC / 2;
                        const esimd::simd<uint8_t, H> pk = esimd::block_load<uint8_t, H>(
                            static_cast<const uint8_t*>(W) + size_t(row) * (K / 2) + size_t(c) * H, esimd::properties{esimd::alignment<16>});
                        const esimd::simd<sycl::half, NB> sh = esimd::block_load<sycl::half, NB>(
                            reinterpret_cast<const sycl::half*>(d) + size_t(row) * KB + size_t(c) * NB, esimd::properties{esimd::alignment<4>});
                        const esimd::simd<float, NB> sf = sh;
                        const esimd::simd<float, H> sc = sf.template replicate_vs_w_hs<NB, 1, 16, 0>(0);
                        const esimd::simd<int8_t, H> qlo = esimd::simd<int8_t, H>(pk & uint8_t(0x0F)) - int8_t(8);
                        const esimd::simd<int8_t, H> qhi = esimd::simd<int8_t, H>(pk >> 4) - int8_t(8);
                        const esimd::simd<sycl::half, H> wlo = qlo;
                        const esimd::simd<sycl::half, H> whi = qhi;
#pragma unroll
                        for (int m = 0; m < MT; ++m)
                            if (m < M) {
                                acc[r][m] += esimd::simd<float, H>(wlo * xhe[m] + whi * xho[m]) * sc;
                            }
                    } else {
                        const esimd::simd<uint16_t, KC> w16 = esimd::block_load<uint16_t, KC>(
                            static_cast<const uint16_t*>(W) + size_t(row) * K + size_t(c) * KC, esimd::properties{esimd::alignment<16>});
                        esimd::simd<uint32_t, KC> w32 = w16;
                        w32 <<= 16;
                        const esimd::simd<float, KC> wf = w32.template bit_cast_view<float>().read();
#pragma unroll
                        for (int m = 0; m < MT; ++m)
                            if (m < M) acc[r][m] += wf * xv[m];
                    }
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
            for (int idx = t; idx < ROWS * MT; idx += T) {
                const int r = idx / MT, m = idx % MT;
                if (r0 + r < N && m < M) {
                    const esimd::simd<float, T> v = esimd::slm_block_load<float, T>(uint32_t((r * MT + m) * T * sizeof(float)));
                    y[size_t(m) * ldy + r0 + r] = esimd::reduce<float>(v, std::plus<>());
                }
            }
        });
    });
}
}  // namespace detail

// W8 (int8 + FP16 scale per 32). M <= 6. B65-tuned T=6 for K%768==0 (+10%..+49% on real B65).
inline sycl::event gemv_w8_mt(sycl::queue& q, const int8_t* qs, const uint16_t* d, const float* x, int ldx, float* y, int ldy, int N,
                              int K, int M) {
    if (M <= 1) return detail::gemv_mt_impl<2, 6, 1, 256, 1>(q, qs, d, x, ldx, y, ldy, N, K, M);
    const bool t6 = (K % 128 == 0) && ((K / 128) % 6 == 0);
    if (M <= 2) return t6 ? detail::gemv_mt_impl<2, 6, 2, 128, 1>(q, qs, d, x, ldx, y, ldy, N, K, M)
                          : detail::gemv_mt_impl<2, 8, 2, 128, 1>(q, qs, d, x, ldx, y, ldy, N, K, M);
    if (M <= 4) return t6 ? detail::gemv_mt_impl<2, 6, 4, 128, 1>(q, qs, d, x, ldx, y, ldy, N, K, M)
                          : detail::gemv_mt_impl<2, 8, 4, 128, 1>(q, qs, d, x, ldx, y, ldy, N, K, M);
    return t6 ? detail::gemv_mt_impl<1, 6, 6, 128, 1>(q, qs, d, x, ldx, y, ldy, N, K, M)
              : detail::gemv_mt_impl<1, 8, 6, 128, 1>(q, qs, d, x, ldx, y, ldy, N, K, M);
}

// W4-g32 (packed int4 + FP16 scale per 32). M <= 6.
inline sycl::event gemv_w4_mt(sycl::queue& q, const uint8_t* q4, const uint16_t* d, const float* x, int ldx, float* y, int ldy, int N,
                              int K, int M) {
    const bool t6_256 = (K % 256 == 0) && ((K / 256) % 6 == 0);
    const bool t6_128 = (K % 128 == 0) && ((K / 128) % 6 == 0);
    if (M <= 1) {
        if (K == 768) return detail::gemv_mt_impl<4, 6, 1, 128, 2>(q, q4, d, x, ldx, y, ldy, N, K, M);
        if (t6_256) return detail::gemv_mt_impl<2, 6, 1, 256, 2>(q, q4, d, x, ldx, y, ldy, N, K, M);
        return detail::gemv_mt_impl<2, 8, 1, 256, 2>(q, q4, d, x, ldx, y, ldy, N, K, M);
    }
    if (M <= 2) return t6_128 ? detail::gemv_mt_impl<2, 6, 2, 128, 2>(q, q4, d, x, ldx, y, ldy, N, K, M)
                              : detail::gemv_mt_impl<2, 8, 2, 128, 2>(q, q4, d, x, ldx, y, ldy, N, K, M);
    if (M <= 4) return t6_128 ? detail::gemv_mt_impl<2, 6, 4, 128, 2>(q, q4, d, x, ldx, y, ldy, N, K, M)
                              : detail::gemv_mt_impl<2, 8, 4, 128, 2>(q, q4, d, x, ldx, y, ldy, N, K, M);
    return t6_128 ? detail::gemv_mt_impl<1, 6, 6, 128, 2>(q, q4, d, x, ldx, y, ldy, N, K, M)
                  : detail::gemv_mt_impl<1, 8, 6, 128, 2>(q, q4, d, x, ldx, y, ldy, N, K, M);
}

// BF16. M <= 6. K % 128 == 0.
inline sycl::event gemv_bf16_mt(sycl::queue& q, const uint16_t* W, const float* x, int ldx, float* y, int ldy, int N, int K, int M) {
    if (M <= 1) return detail::gemv_mt_impl<4, 8, 1, 128, 0>(q, W, nullptr, x, ldx, y, ldy, N, K, M);
    if (M <= 2) return detail::gemv_mt_impl<2, 8, 2, 128, 0>(q, W, nullptr, x, ldx, y, ldy, N, K, M);
    if (M <= 4) return detail::gemv_mt_impl<2, 8, 4, 128, 0>(q, W, nullptr, x, ldx, y, ldy, N, K, M);
    return detail::gemv_mt_impl<1, 8, 6, 128, 0>(q, W, nullptr, x, ldx, y, ldy, N, K, M);
}

}  // namespace nemo::kernels
