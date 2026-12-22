// Output head in two passes: a W4 head screens the vocabulary, the W8 head decides.
//  * gemm_w4a8_fast: W4-g32 weights as native 4-bit DPAS operands (two's complement nibbles, no unpacking), 64-byte-wide 2D blocks,
//    one contiguous K slice per thread, weights bypass the caches (each byte is read once per launch).
//  * argmax_rescore: every row whose W4 logit is within `delta` of the W4 maximum (up to kMaxCand rows) is scored again with the W8 row and
//    the same int8 activations as the full W8 head, and the best of those wins. The answer differs from the full W8 head only if the W4
//    error at the true maximum exceeds delta.
#pragma once
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/sycl.hpp>
#include "kernels/gemm_w8a8_esimd.hpp"

namespace nemo::kernels {

template <int RB, int KS, int G>
sycl::event gemm_w4a8_fast(sycl::queue& q, const uint8_t* s4, const uint16_t* dT, const ActQ8& a, float* y, int ldy, int N) {
    namespace esimd = sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    namespace xes = sycl::ext::intel::experimental::esimd;
    constexpr int ROWS = RB * 8;
    const int KBY = a.K / 2, M = a.M, Mpad = a.Mpad, Np = scales_pad(N);
    const int row_tiles = (N + ROWS - 1) / ROWS, per = KBY / 64 / KS;
    const int8_t* xq = a.q;
    const float* xs = a.s;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(size_t(row_tiles) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<ROWS * 16 * KS * sizeof(float)>();
            const int r0 = int(it.get_group(0)) * ROWS, ks = int(it.get_local_id(0));
            esimd::simd<float, 128> acc[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) acc[rb] = 0.f;
            xes::config_2d_mem_access<int8_t, 64, 8, 1> w(reinterpret_cast<const int8_t*>(s4), uint32_t(KBY - 1), uint32_t(Np - 1), uint32_t(KBY - 1), 0, 0);
            const int c0 = ks * per, c1 = c0 + per;
            for (int cg = c0; cg < c1; cg += G) {
                esimd::simd<int8_t, 512> wt[G * RB];
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    w.set_x(uint32_t((cg + g) * 64));
#pragma unroll
                    for (int rb = 0; rb < RB; ++rb) {
                        w.set_y(uint32_t(r0 + rb * 8));
                        wt[g * RB + rb] = xes::lsc_load_2d<int8_t, 64, 8, 1, false, false, esimd::cache_hint::uncached, esimd::cache_hint::uncached>(w);
                    }
                }
#pragma unroll
                for (int g = 0; g < G; ++g) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int kb = (cg + g) * 4 + j;
                        esimd::simd<float, 16> sx = esimd::block_load<float, 16>(xs + size_t(kb) * Mpad);
                        esimd::simd<int8_t, 512> b = esimd::block_load<int8_t, 512>(xq + size_t(kb) * 512);
                        esimd::simd<sycl::half, ROWS> swh = esimd::block_load<sycl::half, ROWS>(reinterpret_cast<const sycl::half*>(dT) + size_t(kb) * Np + r0);
                        esimd::simd<float, ROWS> sw = swh;
#pragma unroll
                        for (int rb = 0; rb < RB; ++rb) {
                            esimd::simd<int64_t, 16> al = wt[g * RB + rb].template bit_cast_view<int64_t>().template replicate_vs_w_hs<8, 8, 2, 1>(j * 2);
                            esimd::simd<int8_t, 128> an = al.template bit_cast_view<int8_t>();
                            esimd::simd<int32_t, 128> ci = xmx::dpas<8, 8, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s4>(b, an);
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
                const int row = r0 + rb * 8;  // N is a multiple of 8 for every head
                for (int t = 0; t < M; ++t) {
                    esimd::simd<float, 8> o = sum.template select<8, 16>(t);
                    esimd::block_store<float, 8>(y + size_t(t) * ldy + row, o, esimd::properties{esimd::alignment<4>});
                }
            }
        });
    });
}

constexpr int kMaxCand = 2048;
// logits [M][ld] from the W4 head (n = 131072 rows here); qs / d: the W8 head (row-major values and FP16 scales); a: the activations.
// host_keys[m] gets the same key argmax_key_rows would give for the W8 logits. ncand (optional) [M]: rows rescored.
// For sampling: pdelta (device) replaces delta at run time and host_cand [M][kMaxCand] receives every rescored row as (float bits of the W8 logit) << 32 | token.
inline sycl::event argmax_rescore(sycl::queue& q, const float* logits, int n, int ld, const int8_t* qs, const uint16_t* d, const ActQ8& a, float delta, int offset,
                                  uint64_t* host_keys, int32_t* ncand = nullptr, const float* pdelta = nullptr, uint64_t* host_cand = nullptr) {
    namespace esimd = sycl::ext::intel::esimd;
    constexpr int WG = 64, B = 256, MAXC = kMaxCand;
    const int M = a.M, K = a.K, Mpad = a.Mpad, KB = K / 32, nb = n / (WG * B);  // blocks of 256 logits per thread
    const int8_t* xq = a.q;
    const float* xs = a.s;
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        // SLM: [64] maxima | count | [kMaxCand] rows | [K] activations | [KB] scales | [64] keys
        constexpr uint32_t OMX = 0, OCN = 256, OID = 320, OX = OID + MAXC * 4, KMAX = 4096, OS = OX + KMAX, OSC = OS + KMAX / 32 * 4, END = OSC + 512;
        esimd::slm_init<END>();
        const int m = int(it.get_group(0)), lid = int(it.get_local_id(0));
        const float* L = logits + size_t(m) * ld + size_t(lid) * nb * B;
        esimd::simd<float, 16> bm = -1e30f;
        for (int i = 0; i < nb; ++i) {
            esimd::simd<float, B> v = esimd::block_load<float, B>(L + i * B, esimd::properties{esimd::alignment<16>});
            bm[i] = esimd::hmax<float>(v);
        }
        esimd::slm_scalar_store<float>(OMX + lid * 4, esimd::hmax<float>(bm));
        if (lid == 0) esimd::slm_scalar_store<int32_t>(OCN, 0);
        // this token's activations, out of the 16-token VNNI layout
        for (int kb = lid; kb < KB; kb += WG) {
            esimd::simd<int32_t, 128> b = esimd::block_load<int32_t, 128>(reinterpret_cast<const int32_t*>(xq + size_t(kb) * 512));
            esimd::slm_block_store<int32_t, 8>(OX + kb * 32, b.select<8, 16>(m).read());
            esimd::slm_scalar_store<float>(OS + kb * 4, xs[size_t(kb) * Mpad + m]);
        }
        esimd::barrier();
        const float thr = esimd::hmax<float>(esimd::slm_block_load<float, WG>(OMX)) - (pdelta ? *pdelta : delta);
        for (int i = 0; i < nb; ++i) {
            if (float(bm[i]) < thr) continue;
            esimd::simd<float, B> v = esimd::block_load<float, B>(L + i * B, esimd::properties{esimd::alignment<16>});
            for (int s = 0; s < B; s += 32) {
                uint32_t bits = esimd::pack_mask(esimd::simd_mask<32>(v.select<32, 1>(s) >= thr));
                while (bits) {
                    const int j = int(esimd::fbl(bits));
                    bits &= bits - 1;
                    esimd::simd<int32_t, 1> slot = esimd::slm_atomic_update<esimd::atomic_op::inc, int32_t, 1>(esimd::simd<uint32_t, 1>(OCN), esimd::simd_mask<1>(1));
                    const int sl = slot[0];
                    if (sl < MAXC) esimd::slm_scalar_store<int32_t>(OID + sl * 4, (lid * nb + i) * B + s + j);
                }
            }
        }
        esimd::barrier();
        const int cnt = esimd::slm_scalar_load<int32_t>(OCN);
        uint64_t key = 0;
        for (int c = lid; c < cnt && c < MAXC; c += WG) {
            const int row = esimd::slm_scalar_load<int32_t>(OID + c * 4);
            const int8_t* W = qs + size_t(row) * K;
            const sycl::half* D = reinterpret_cast<const sycl::half*>(d) + size_t(row) * KB;
            float score = 0.f;
            for (int kb = 0; kb < KB; kb += 8) {
                esimd::simd<int8_t, 256> w = esimd::block_load<int8_t, 256>(W + kb * 32);
                esimd::simd<int8_t, 256> x = esimd::slm_block_load<int8_t, 256>(OX + kb * 32);
                esimd::simd<sycl::half, 8> swh = esimd::block_load<sycl::half, 8>(D + kb);
                esimd::simd<float, 8> sw = swh;
                esimd::simd<float, 8> sx = esimd::slm_block_load<float, 8>(OS + kb * 4);
                esimd::simd<int32_t, 8> c;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    esimd::simd<int16_t, 32> wi = w.select<32, 1>(j * 32), xi = x.select<32, 1>(j * 32);
                    esimd::simd<int32_t, 32> p = wi * xi;
                    c[j] = esimd::reduce<int32_t>(p, std::plus<>());
                }
                esimd::simd<float, 8> cf = c;
                score += esimd::reduce<float>(esimd::simd<float, 8>(cf * sw * sx), std::plus<>());
            }
            if (host_cand) host_cand[size_t(m) * MAXC + c] = (uint64_t(sycl::bit_cast<uint32_t>(score)) << 32) | uint32_t(row + offset);
            // the usual key: order-preserving bits of the score above, lower row wins ties
            uint32_t u = sycl::bit_cast<uint32_t>(score);
            u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
            const uint64_t ky = (uint64_t(u) << 32) | uint32_t(0x7FFFFFFF - (row + offset));
            if (ky > key) key = ky;
        }
        esimd::slm_scalar_store<uint64_t>(OSC + lid * 8, key);
        esimd::barrier();
        if (lid == 0) {
            uint64_t best = 0;
            esimd::simd<uint64_t, WG> ks = esimd::slm_block_load<uint64_t, WG>(OSC);
            for (int i = 0; i < WG; ++i) {
                const uint64_t v = ks[i];
                if (v > best) best = v;
            }
            host_keys[m] = best;
            if (ncand) ncand[m] = cnt;
        }
    });
}

// Draft argmax over x[0..n) (n = 64 * 512 = 32768 per card) with what the host needs for its softmax probability:
// host_key: the usual key; host_sum: sum_i exp(x_i - max x).
// host_cand / host_n (optional): up to kMaxDraftCand ids whose logit is within kDraftDelta of this card's best, as (logit bits << 32 | id), in no order.
constexpr int kMaxDraftCand = 32;
constexpr float kDraftDelta = 4.6f;  // 1 % of the best
inline sycl::event argmax_sum(sycl::queue& q, const float* x, int n, int offset, uint64_t* host_key, float* host_sum, uint64_t* host_cand = nullptr, int32_t* host_n = nullptr) {
    namespace esimd = sycl::ext::intel::esimd;
    constexpr int WG = 64, B = 128;
    const int nb = n / (WG * B);
    return q.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        constexpr uint32_t OCN = WG * 12;
        esimd::slm_init<WG * 12 + 16>();
        const int lid = int(it.get_local_id(0));
        if (lid == 0) esimd::slm_scalar_store<int32_t>(OCN, 0);
        const float* L = x + size_t(lid) * nb * B;
        constexpr auto AL = esimd::properties{esimd::alignment<16>};
        float best = -1e30f;
        int at = 0;
        for (int i = 0; i < nb; ++i) {
            esimd::simd<float, B> v = esimd::block_load<float, B>(L + i * B, AL);
            const float m = esimd::hmax<float>(v);
            if (m > best) {
                best = m;
                esimd::simd<uint32_t, 4> bits;
#pragma unroll
                for (int k = 0; k < 4; ++k) bits[k] = esimd::pack_mask(esimd::simd_mask<32>(v.select<32, 1>(k * 32) == m));
                int k = 0;
                while (k < 3 && uint32_t(bits[k]) == 0) ++k;
                at = i * B + k * 32 + int(esimd::fbl(uint32_t(bits[k])));
            }
        }
        const int row = lid * nb * B + at;
        uint32_t u = sycl::bit_cast<uint32_t>(best);
        u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        esimd::slm_scalar_store<uint64_t>(uint32_t(lid * 8), (uint64_t(u) << 32) | uint32_t(0x7FFFFFFF - (row + offset)));
        esimd::barrier();
        esimd::simd<uint32_t, 128> k2 = esimd::slm_block_load<uint32_t, 128>(0);
        const uint32_t mu = esimd::hmax<uint32_t>(esimd::simd<uint32_t, 64>(k2.select<64, 2>(1)));
        const float mx = sycl::bit_cast<float>((mu & 0x80000000u) ? (mu & 0x7FFFFFFFu) : ~mu);
        float sum = 0.f;
        for (int i = 0; i < nb; ++i) {
            esimd::simd<float, B> v = esimd::block_load<float, B>(L + i * B, AL);
            sum += esimd::reduce<float>(esimd::simd<float, B>(esimd::exp(esimd::simd<float, B>(v - mx))), std::plus<>());
            if (!host_cand) continue;
            for (int s = 0; s < B; s += 32) {
                uint32_t bits = esimd::pack_mask(esimd::simd_mask<32>(v.select<32, 1>(s) >= mx - kDraftDelta));
                while (bits) {
                    const int j = int(esimd::fbl(bits));
                    bits &= bits - 1;
                    esimd::simd<int32_t, 1> slot = esimd::slm_atomic_update<esimd::atomic_op::inc, int32_t, 1>(esimd::simd<uint32_t, 1>(OCN), esimd::simd_mask<1>(1));
                    const int sl = slot[0];
                    const float val = v[s + j];
                    if (sl < kMaxDraftCand) host_cand[sl] = (uint64_t(sycl::bit_cast<uint32_t>(val)) << 32) | uint32_t(lid * nb * B + i * B + s + j + offset);
                }
            }
        }
        esimd::slm_scalar_store<float>(uint32_t(WG * 8 + lid * 4), sum);
        esimd::barrier();
        if (lid == 0) {
            esimd::simd<uint32_t, 64> hi = k2.select<64, 2>(1), lo = k2.select<64, 2>(0);
            lo.merge(0u, hi != mu);
            *host_key = (uint64_t(mu) << 32) | esimd::hmax<uint32_t>(lo);
            *host_sum = esimd::reduce<float>(esimd::slm_block_load<float, 64>(WG * 8), std::plus<>());
            if (host_n) *host_n = esimd::slm_scalar_load<int32_t>(OCN);
        }
    });
}

}  // namespace nemo::kernels
