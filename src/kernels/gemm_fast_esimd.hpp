// W8A8 GEMM for a few tokens (M <= 16), written for the 20-core B65, where the older kernels were bound by load latency:
//  * a thread owns 8*RB rows and one contiguous slice of K, read as 64-byte-wide 2D blocks, so no cache line is fetched by two threads;
//  * its weight loads are issued G blocks ahead of the math (PF = 0) or prefetched into L1 (PF > 0 blocks ahead).
// The arithmetic is the one of gemm_w8a8_ks2d (int8 DPAS per 32-block, FP32 accumulation of C * sw * sx).
#pragma once
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/sycl.hpp>
#include "kernels/gemm_w8a8_esimd.hpp"

namespace nemo::kernels {

template <int RB, int KS, int G, int PF = 0, int CP = 0>
sycl::event gemm_w8a8_fast(sycl::queue& q, const int8_t* qs, const uint16_t* dT, const ActQ8& a, float* y, int ldy, int N) {
    namespace esimd = sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    namespace xes = sycl::ext::intel::experimental::esimd;
    constexpr int ROWS = RB * 8;
    const int K = a.K, C2 = K / 64, M = a.M, Mpad = a.Mpad, Np = scales_pad(N);
    const int row_tiles = (N + ROWS - 1) / ROWS, per = C2 / KS;
    const int8_t* xq = a.q;
    const float* xs = a.s;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(size_t(row_tiles) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<ROWS * 16 * KS * sizeof(float)>();
            const int r0 = int(it.get_group(0)) * ROWS, ks = int(it.get_local_id(0));
            esimd::simd<float, 128> acc[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) acc[rb] = 0.f;
            xes::config_2d_mem_access<int8_t, 64, 8, 1> w(qs, uint32_t(K - 1), uint32_t(Np - 1), uint32_t(K - 1), 0, 0);
            const int c0 = ks * per, c1 = c0 + per;
            auto pref = [&](int c) SYCL_ESIMD_FUNCTION {
                w.set_x(uint32_t(c * 64));
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    w.set_y(uint32_t(r0 + rb * 8));
                    xes::lsc_prefetch_2d<int8_t, 64, 8, 1, false, false, esimd::cache_hint::cached, esimd::cache_hint::cached>(w);
                }
            };
            if constexpr (PF > 0)
                for (int c = c0; c < c0 + PF && c < c1; ++c) pref(c);
            for (int cg = c0; cg < c1; cg += G) {
                esimd::simd<int8_t, 512> wt[G * RB];
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    if constexpr (PF > 0) if (cg + g + PF < c1) pref(cg + g + PF);
                    w.set_x(uint32_t((cg + g) * 64));
#pragma unroll
                    for (int rb = 0; rb < RB; ++rb) {
                        w.set_y(uint32_t(r0 + rb * 8));
                        wt[g * RB + rb] = xes::lsc_load_2d<int8_t, 64, 8, 1, false, false, CP == 0 ? esimd::cache_hint::cached : esimd::cache_hint::uncached,
                                                                    CP == 2 ? esimd::cache_hint::uncached : esimd::cache_hint::cached>(w);
                    }
                }
#pragma unroll
                for (int g = 0; g < G; ++g) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int kb = (cg + g) * 2 + half;
                        esimd::simd<float, 16> sx = esimd::block_load<float, 16>(xs + size_t(kb) * Mpad);
                        esimd::simd<int8_t, 512> b = esimd::block_load<int8_t, 512>(xq + size_t(kb) * 512);
                        esimd::simd<sycl::half, ROWS> swh = esimd::block_load<sycl::half, ROWS>(reinterpret_cast<const sycl::half*>(dT) + size_t(kb) * Np + r0);
                        esimd::simd<float, ROWS> sw = swh;
#pragma unroll
                        for (int rb = 0; rb < RB; ++rb) {
                            // rows are 64 bytes apart in the block: take this half's 32 bytes of each row
                            esimd::simd<int64_t, 32> al = wt[g * RB + rb].template bit_cast_view<int64_t>().template replicate_vs_w_hs<8, 8, 4, 1>(half * 4);
                            esimd::simd<int32_t, 128> ci = xmx::dpas<8, 8, int32_t>(b, esimd::simd<int8_t, 256>(al.template bit_cast_view<int8_t>()));
                            esimd::simd<float, 128> cf = ci;
                            esimd::simd<float, 8> s8 = sw.template select<8, 1>(rb * 8);
                            acc[rb] += cf * (s8.template replicate_vs_w_hs<8, 1, 16, 0>(0) * sx.template replicate<8>());
                        }
                    }
                }
            }
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) esimd::slm_block_store<float, 128>(uint32_t((ks * RB + rb) * 512), acc[rb]);
            esimd::barrier();
            for (int rb = ks; rb < RB; rb += KS) {
                esimd::simd<float, 128> sum = esimd::slm_block_load<float, 128>(uint32_t(rb * 512));
#pragma unroll
                for (int s = 1; s < KS; ++s) sum += esimd::slm_block_load<float, 128>(uint32_t((s * RB + rb) * 512));
                const int row = r0 + rb * 8;
                if (row + 8 <= N) {
                    for (int t = 0; t < M; ++t) {
                        esimd::simd<float, 8> o = sum.template select<8, 16>(t);
                        esimd::block_store<float, 8>(y + size_t(t) * ldy + row, o, esimd::properties{esimd::alignment<4>});
                    }
                } else {
                    for (int r = 0; r < 8 && row + r < N; ++r)
                        for (int t = 0; t < M; ++t) y[size_t(t) * ldy + row + r] = sum[r * 16 + t];
                }
            }
        });
    });
}

}  // namespace nemo::kernels
