// BF16 weight x FP32 activation GEMV for batch-1 decode (bandwidth-bound).
//
// y[N] = W[N,K] * x[K], W row-major BF16, x/y FP32.
// One work-group computes ROWS consecutive rows; its T ESIMD threads stride over
// K in chunks of KC elements (KC*2 bytes per block_load per row), accumulate in
// FP32 registers, then reduce across threads through SLM.
// Requirements: K % KC == 0, W rows and x 16-byte aligned.
#pragma once

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>

namespace nemo::kernels {

template <int ROWS, int T, int KC = 128>
sycl::event gemv_bf16(sycl::queue& q, const uint16_t* W, const float* x, float* y, int N, int K,
                      const std::vector<sycl::event>& deps = {}) {
    static_assert(KC % 16 == 0 && KC <= 256, "chunk size");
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

            esimd::simd<float, KC> acc[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;

            for (int c = t; c < chunks; c += T) {
                const esimd::simd<float, KC> xv =
                    esimd::block_load<float, KC>(x + c * KC, esimd::properties{esimd::alignment<16>});
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const int row = (r0 + r < N) ? r0 + r : N - 1;
                    const esimd::simd<uint16_t, KC> w16 = esimd::block_load<uint16_t, KC>(
                        W + size_t(row) * K + size_t(c) * KC, esimd::properties{esimd::alignment<16>});
                    esimd::simd<uint32_t, KC> w32 = w16;
                    w32 <<= 16;
                    acc[r] += w32.template bit_cast_view<float>().read() * xv;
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
