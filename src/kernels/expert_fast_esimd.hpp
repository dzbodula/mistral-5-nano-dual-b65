// MXFP4 half-expert kernels for a few tokens on the 20-core B65: 64-byte-wide 2D weight blocks, a contiguous slice of K per
// thread, G blocks of loads in flight, no launch that waits on one load per expert. Same math as *_half_xmx32.
#pragma once
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/sycl.hpp>
#include "kernels/mxfp4_expert_esimd.hpp"

namespace nemo::kernels {

namespace xf {
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace xes = sycl::ext::intel::experimental::esimd;
// 8 rows x 32 nibbles (16 bytes each) of an MXFP4 block, times 16 tokens of FP16 activations split into even / odd elements
SYCL_ESIMD_FUNCTION inline esimd::simd<float, 128> dp32(esimd::simd<uint8_t, 128> nb, esimd::simd<sycl::half, 256> be, esimd::simd<sycl::half, 256> bo) {
    esimd::simd<uint16_t, 128> b16 = nb;
    esimd::simd<uint32_t, 64> b = b16.template bit_cast_view<uint32_t>().read();
    esimd::simd<uint32_t, 64> lo = ((b & 0x00070007u) << 9) | ((b & 0x00080008u) << 12);
    esimd::simd<uint32_t, 64> hi = ((b & 0x00700070u) << 5) | ((b & 0x00800080u) << 8);
    esimd::simd<float, 128> c = xmx::dpas<8, 8, float>(be, lo.template bit_cast_view<sycl::half>().read());
    return xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c, bo, hi.template bit_cast_view<sycl::half>().read());
}
template <int N>
SYCL_ESIMD_FUNCTION inline esimd::simd<float, N> scale_of(esimd::simd<uint8_t, N> s) {
    esimd::simd<uint32_t, N> e = s;
    esimd::simd<uint32_t, N> b = (e + 14u) << 23;
    b.merge(esimd::simd<uint32_t, N>(0u), e == 0u);
    return b.template bit_cast_view<float>().read();
}
}  // namespace xf

// z_vnni [24][512] -> h_vnni [u][64][512]. One thread: 8*RB hidden rows over the whole K = 768 (no SLM, no barrier).
template <int RB, int MBLK, int G>
sycl::event expert_up_fast(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, int maxU, const sycl::half* z_vnni,
                           sycl::half* h_vnni, float clamp = 16.f, ExpertHalfLayout L = {}) {
    using namespace xf;
    constexpr int N = kHalfHidden, KB = kLatent / 32, C2 = kLatent / 128, ROWS = RB * 8, NT = N / ROWS;
    return q.parallel_for(sycl::nd_range<1>(size_t(maxU) * NT, 8), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int g = int(it.get_global_id(0)), u = g / NT, n0 = (g % NT) * ROWS;
        const uint8_t* base = u_slots[u];
        if (u >= *u_n) return;
        xes::config_2d_mem_access<uint8_t, 64, 8, 1> w(base + L.w1, 383u, uint32_t(N - 1), 383u, 0, 0);
        esimd::simd<uint8_t, ROWS * KB> sc = esimd::block_load<uint8_t, ROWS * KB>(base + L.w1_scale + size_t(n0) * KB, esimd::properties{esimd::alignment<16>});
        esimd::simd<float, 128> acc[RB];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) acc[rb] = 0.f;
#pragma unroll
        for (int cg = 0; cg < C2; cg += G) {
            esimd::simd<uint8_t, 512> wt[G * RB];
#pragma unroll
            for (int i = 0; i < G; ++i) {
                w.set_x(uint32_t((cg + i) * 64));
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    w.set_y(uint32_t(n0 + rb * 8));
                    wt[i * RB + rb] = xes::lsc_load_2d<uint8_t, 64, 8, 1, false, false, esimd::cache_hint::cached, esimd::cache_hint::cached>(w);
                }
            }
#pragma unroll
            for (int i = 0; i < G; ++i)
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int kb = (cg + i) * 4 + p;
                    esimd::simd<sycl::half, 256> be = esimd::block_load<sycl::half, 256>(z_vnni + size_t(kb) * 512, esimd::properties{esimd::alignment<64>});
                    esimd::simd<sycl::half, 256> bo = esimd::block_load<sycl::half, 256>(z_vnni + size_t(kb) * 512 + 256, esimd::properties{esimd::alignment<64>});
                    esimd::simd<float, ROWS> sw = scale_of<ROWS>(sc.template select<ROWS, KB>(kb));
#pragma unroll
                    for (int rb = 0; rb < RB; ++rb) {
                        esimd::simd<int64_t, 16> al = wt[i * RB + rb].template bit_cast_view<int64_t>().template replicate_vs_w_hs<8, 8, 2, 1>(p * 2);
                        esimd::simd<float, 128> c = dp32(al.template bit_cast_view<uint8_t>().read(), be, bo);
                        esimd::simd<float, 8> s8 = sw.template select<8, 1>(rb * 8);
                        acc[rb] += c * s8.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                    }
                }
        }
        const float k2 = 2.f * 1.4426950408889634f / clamp;
        sycl::half* dst = h_vnni + (size_t(u) * (N / 32) + n0 / 32) * 512 + ((n0 % 32) / 8) * 64;
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) {
            esimd::simd<float, 8 * MBLK> xm;
#pragma unroll
            for (int r = 0; r < 8; ++r) xm.template select<MBLK, 1>(r * MBLK) = acc[rb].template select<MBLK, 1>(r * 16);
            esimd::simd<float, 8 * MBLK> e = esimd::exp2(esimd::min(xm * k2, 60.f));
            esimd::simd<float, 8 * MBLK> a = esimd::max(clamp * (1.f - 2.f / (e + 1.f)), 0.f);
            esimd::simd<sycl::half, 8 * MBLK> ah = a * a;
            esimd::simd<sycl::half, 64> oe(0.f), oo(0.f);
#pragma unroll
            for (int gg = 0; gg < 2; ++gg) {
                oe.template select<MBLK, 2>(gg * 32 + 0) = ah.template select<MBLK, 1>((gg * 4 + 0) * MBLK);
                oo.template select<MBLK, 2>(gg * 32 + 0) = ah.template select<MBLK, 1>((gg * 4 + 1) * MBLK);
                oe.template select<MBLK, 2>(gg * 32 + 1) = ah.template select<MBLK, 1>((gg * 4 + 2) * MBLK);
                oo.template select<MBLK, 2>(gg * 32 + 1) = ah.template select<MBLK, 1>((gg * 4 + 3) * MBLK);
            }
            esimd::block_store<sycl::half, 64>(dst + rb * 64, oe, esimd::properties{esimd::alignment<64>});
            esimd::block_store<sycl::half, 64>(dst + rb * 64 + 256, oo, esimd::properties{esimd::alignment<64>});
        }
    });
}

// h_vnni -> y_part [u][tok_stride][768]. KS threads share 8*RB latent rows, each with a contiguous slice of K = 2048.
template <int RB, int KS, int MBLK, int G>
sycl::event expert_down_fast(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, const uint32_t* u_mask, int maxU,
                             const sycl::half* h_vnni, int M, int tok_stride, float* y_part, ExpertHalfLayout L = {}) {
    using namespace xf;
    constexpr int N = kLatent, KB = kHalfHidden / 32, C2 = kHalfHidden / 128, PER = C2 / KS, ROWS = RB * 8, NT = N / ROWS;
    static_assert(C2 % KS == 0 && PER % G == 0);
    return q.parallel_for(sycl::nd_range<1>(size_t(maxU) * NT * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<ROWS * MBLK * KS * sizeof(float)>();
        const int g = int(it.get_group(0)), ks = int(it.get_local_id(0)), u = g / NT, n0 = (g % NT) * ROWS;
        const uint8_t* base = u_slots[u];
        const uint32_t mask = u_mask[u];
        if (u >= *u_n) return;
        const sycl::half* hu = h_vnni + size_t(u) * KB * 512;
        xes::config_2d_mem_access<uint8_t, 64, 8, 1> w(base + L.w2, 1023u, uint32_t(N - 1), 1023u, 0, 0);
        constexpr int SW = PER * 4;  // this thread's scale bytes per row
        xes::config_2d_mem_access<uint8_t, SW, ROWS, 1> s(base + L.w2_scale, uint32_t(KB - 1), uint32_t(N - 1), uint32_t(KB - 1), uint32_t(ks * SW), uint32_t(n0));
        esimd::simd<uint8_t, SW * ROWS> sc = xes::lsc_load_2d<uint8_t, SW, ROWS, 1, false, false, esimd::cache_hint::cached, esimd::cache_hint::cached>(s);
        esimd::simd<float, 128> acc[RB];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) acc[rb] = 0.f;
#pragma unroll
        for (int cg = 0; cg < PER; cg += G) {
            esimd::simd<uint8_t, 512> wt[G * RB];
#pragma unroll
            for (int i = 0; i < G; ++i) {
                w.set_x(uint32_t((ks * PER + cg + i) * 64));
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    w.set_y(uint32_t(n0 + rb * 8));
                    wt[i * RB + rb] = xes::lsc_load_2d<uint8_t, 64, 8, 1, false, false, esimd::cache_hint::cached, esimd::cache_hint::cached>(w);
                }
            }
#pragma unroll
            for (int i = 0; i < G; ++i)
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int kl = (cg + i) * 4 + p, kb = ks * SW + kl;
                    esimd::simd<sycl::half, 256> be = esimd::block_load<sycl::half, 256>(hu + size_t(kb) * 512, esimd::properties{esimd::alignment<64>});
                    esimd::simd<sycl::half, 256> bo = esimd::block_load<sycl::half, 256>(hu + size_t(kb) * 512 + 256, esimd::properties{esimd::alignment<64>});
                    esimd::simd<float, ROWS> sw = scale_of<ROWS>(sc.template select<ROWS, SW>(kl));
#pragma unroll
                    for (int rb = 0; rb < RB; ++rb) {
                        esimd::simd<int64_t, 16> al = wt[i * RB + rb].template bit_cast_view<int64_t>().template replicate_vs_w_hs<8, 8, 2, 1>(p * 2);
                        esimd::simd<float, 128> c = dp32(al.template bit_cast_view<uint8_t>().read(), be, bo);
                        esimd::simd<float, 8> s8 = sw.template select<8, 1>(rb * 8);
                        acc[rb] += c * s8.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                    }
                }
        }
        esimd::simd<float, 8 * MBLK> xm[RB];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb)
#pragma unroll
            for (int r = 0; r < 8; ++r) xm[rb].template select<MBLK, 1>(r * MBLK) = acc[rb].template select<MBLK, 1>(r * 16);
        if constexpr (KS > 1) {
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) esimd::slm_block_store<float, 8 * MBLK>(uint32_t((ks * RB + rb) * 8 * MBLK * 4), xm[rb]);
            esimd::barrier();
            if (ks) return;
#pragma unroll
            for (int rb = 0; rb < RB; ++rb)
#pragma unroll
                for (int j = 1; j < KS; ++j) xm[rb] += esimd::slm_block_load<float, 8 * MBLK>(uint32_t((j * RB + rb) * 8 * MBLK * 4));
        }
        for (int m = 0; m < M; ++m) {
            if (!(mask & (1u << m))) continue;
            esimd::simd<float, ROWS> o;
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) o.template select<8, 1>(rb * 8) = xm[rb].template select<8, MBLK>(m);
            esimd::block_store<float, ROWS>(y_part + (size_t(u) * tok_stride + m) * N + n0, o, esimd::properties{esimd::alignment<4>});
        }
    });
}

// y [M][ldy] = sum over the token's experts of gate * y_part. The gates come 16 at a time and the row loads go out UG experts
// at once (rows of experts the token does not use are masked out, not read into the sum), in expert order: same sum as before.
template <int UG = 8>
sycl::event expert_combine_fast(sycl::queue& q, const float* y_part, const float* u_g, const uint32_t* u_mask, const int32_t* u_n, int M, float* y, int ldy) {
    namespace esimd = sycl::ext::intel::esimd;
    constexpr int N = kLatent, V = 64;
    return q.parallel_for(sycl::nd_range<2>({size_t(M), size_t(N / V)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int m = int(it.get_global_id(0)), c0 = int(it.get_global_id(1)) * V;
        esimd::simd<uint32_t, kTreeMaxU> masks = esimd::block_load<uint32_t, kTreeMaxU>(u_mask, esimd::properties{esimd::alignment<16>});
        const int nu = *u_n;
        int idx[16], n = 0;
        for (int u = 0; u < nu && n < 16; ++u)
            if ((uint32_t(masks[u]) >> m) & 1u) idx[n++] = u;
        esimd::simd<float, V> acc = 0.f;
        for (int b = 0; b < n; b += UG) {
            esimd::simd<float, V> r[UG];
            float g[UG];
#pragma unroll
            for (int i = 0; i < UG; ++i) {
                const int u = idx[b + i < n ? b + i : n - 1];
                r[i] = esimd::block_load<float, V>(y_part + (size_t(u) * kTreeTok + m) * N + c0, esimd::properties{esimd::alignment<16>});
                g[i] = u_g[u * kTreeTok + m];
            }
#pragma unroll
            for (int i = 0; i < UG; ++i)
                if (b + i < n) acc += g[i] * r[i];
        }
        esimd::block_store<float, V>(y + size_t(m) * ldy + c0, acc, esimd::properties{esimd::alignment<16>});
    });
}

}  // namespace nemo::kernels
