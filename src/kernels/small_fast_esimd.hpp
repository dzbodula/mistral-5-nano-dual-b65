// The small per-layer steps, fused: every normalized vector goes straight out as the int8 activations the next matrix reads, and the
// router's top-10, the list of distinct experts and the packed expert input come from one kernel. Same formulas as small_ops.hpp,
// quantize_act_q8, expert_dedupe_tree and expert_pack_act. M <= 16 tokens.
#pragma once
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#include "kernels/gemm_w8a8_esimd.hpp"
#include "kernels/small_ops.hpp"

namespace nemo::kernels {

// Row t, columns [c, c + 64) of v into the DPAS activation layout (ActQ8 with 16-token tiles, TT tiles per block).
SYCL_ESIMD_FUNCTION inline void q8_put64(sycl::ext::intel::esimd::simd<float, 64> v, int8_t* qo, float* so, int c, int t, int TT = 1) {
    namespace esimd = sycl::ext::intel::esimd;
    const int kb = c / 32;
    esimd::simd<int32_t, 16> q;
    esimd::simd<float, 2> sc;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        esimd::simd<float, 32> x = v.select<32, 1>(h * 32);
        const float amax = esimd::hmax<float>(esimd::simd<float, 32>(esimd::abs(x)));
        const float inv = amax > 0.f ? (127.f / amax) : 0.f;
        sc[h] = amax * (1.f / 127.f);
        esimd::simd<float, 32> r = esimd::rnde<float, 32>(esimd::simd<float, 32>(x * inv));
        esimd::simd<int8_t, 32> b = r;
        q.select<8, 1>(h * 8) = b.bit_cast_view<int32_t>().read();
    }
    esimd::simd<uint32_t, 16> off(0u, 64u);
    off.select<8, 1>(8) += uint32_t(TT - 1) * 512u;
    esimd::scatter<int32_t, 16>(reinterpret_cast<int32_t*>(qo + (size_t(kb) * TT + t / 16) * 512 + (t % 16) * 4), off, q);
    esimd::simd<uint32_t, 2> os(0u, 64u * uint32_t(TT));
    esimd::scatter<float, 2>(so + size_t(kb) * 16 * TT + t, os, sc);
}
inline void q8_desc(ActQ8& a, int M, int K) {
    a.M = M;
    a.Mpad = 16;
    a.K = K;
}
// W = true: any number of rows, padded to 64 (wide_prefill_esimd.hpp).
template <bool W>
inline int q8_desc_w(ActQ8& a, int M, int K) {
    a.M = M;
    a.Mpad = W ? (M + 63) / 64 * 64 : 16;
    a.K = K;
    return a.Mpad / 16;
}

// S_k = gamma_k S_k + w_k (u + u2) when u0 is set, then RMSNorm(sum_k r_k S_k) * nw for one or two readers, quantized into a1 / a2.
// x10 (optional) also gets the first one as FP32.
template <bool W = false>
sycl::event wide_step(sycl::queue& q, float* S0, WriteCoef wc, const float* u0, int ldu, const float* u20, ReadCoef r1, const float* nw1, float* x10, ActQ8& a1,
                             bool has2, ReadCoef r2, const float* nw2, ActQ8& a2, int n, float eps, int M) {
    const int TTw = q8_desc_w<W>(a1, M, n);
    if (has2) q8_desc_w<W>(a2, M, n);
    int8_t *q1 = a1.q, *q2 = a2.q;
    float *s1 = a1.s, *s2 = a2.s;
    const int WG = n / 64;  // 48 for n = 3072
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        constexpr auto AL = esimd::properties{esimd::alignment<64>};
        esimd::slm_init<2 * 64 * 4>();
        const int t = int(it.get_group(0)), lid = int(it.get_local_id(0)), c = lid * 64;
        float* S = S0 + size_t(t) * 3 * n + c;
        esimd::simd<float, 64> a = esimd::block_load<float, 64>(S, AL), b = esimd::block_load<float, 64>(S + n, AL), d = esimd::block_load<float, 64>(S + 2 * n, AL);
        esimd::simd<float, 64> w1 = esimd::block_load<float, 64>(nw1 + c, AL), w2;
        if (has2) w2 = esimd::block_load<float, 64>(nw2 + c, AL);
        if (u0) {
            esimd::simd<float, 64> u = esimd::block_load<float, 64>(u0 + size_t(t) * ldu + c, esimd::properties{esimd::alignment<16>});
            if (u20) u += esimd::block_load<float, 64>(u20 + size_t(t) * n + c, AL);
            a = wc.gamma[0] * a + wc.w[0] * u;
            b = wc.gamma[1] * b + wc.w[1] * u;
            d = wc.gamma[2] * d + wc.w[2] * u;
            esimd::block_store<float, 64>(S, a, AL);
            esimd::block_store<float, 64>(S + n, b, AL);
            esimd::block_store<float, 64>(S + 2 * n, d, AL);
        }
        esimd::simd<float, 64> v1 = r1.w[0] * a + r1.w[1] * b + r1.w[2] * d, v2 = 0.f;
        if (has2) v2 = r2.w[0] * a + r2.w[1] * b + r2.w[2] * d;
        esimd::slm_scalar_store<float>(uint32_t(lid * 4), esimd::reduce<float>(esimd::simd<float, 64>(v1 * v1), std::plus<>()));
        esimd::slm_scalar_store<float>(uint32_t(256 + lid * 4), esimd::reduce<float>(esimd::simd<float, 64>(v2 * v2), std::plus<>()));
        esimd::barrier();
        esimd::simd<float, 64> p1 = esimd::slm_block_load<float, 64>(0), p2 = esimd::slm_block_load<float, 64>(256);
        esimd::simd<uint16_t, 64> in = esimd::simd<uint16_t, 64>(0, 1) < uint16_t(WG);
        p1.merge(0.f, in == 0);
        p2.merge(0.f, in == 0);
        const float k1 = esimd::rsqrt(esimd::simd<float, 1>(esimd::reduce<float>(p1, std::plus<>()) / float(n) + eps))[0];
        v1 = v1 * k1 * w1;
        q8_put64(v1, q1, s1, c, t, W ? TTw : 1);
        if (x10) esimd::block_store<float, 64>(x10 + size_t(t) * n + c, v1, AL);
        if (has2) {
            const float k2 = esimd::rsqrt(esimd::simd<float, 1>(esimd::reduce<float>(p2, std::plus<>()) / float(n) + eps))[0];
            v2 = v2 * k2 * w2;
            q8_put64(v2, q2, s2, c, t, W ? TTw : 1);
        }
    });
}

// RMSNorm(x) * w, quantized into a (y0 optional FP32 copy). n <= 4096, a multiple of 64.
template <bool W = false>
sycl::event norm_q8(sycl::queue& q, const float* x0, int ldx, const float* w, float* y0, ActQ8& a, int n, float eps, int M) {
    const int TTw = q8_desc_w<W>(a, M, n);
    int8_t* qo = a.q;
    float* so = a.s;
    const int WG = n / 64;
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        constexpr auto AL = esimd::properties{esimd::alignment<16>};
        esimd::slm_init<64 * 4>();
        const int t = int(it.get_group(0)), lid = int(it.get_local_id(0)), c = lid * 64;
        esimd::simd<float, 64> v = esimd::block_load<float, 64>(x0 + size_t(t) * ldx + c, AL), nw = esimd::block_load<float, 64>(w + c, AL);
        esimd::slm_scalar_store<float>(uint32_t(lid * 4), esimd::reduce<float>(esimd::simd<float, 64>(v * v), std::plus<>()));
        esimd::barrier();
        esimd::simd<float, 64> p = esimd::slm_block_load<float, 64>(0);
        esimd::simd<uint16_t, 64> in = esimd::simd<uint16_t, 64>(0, 1) < uint16_t(WG);
        p.merge(0.f, in == 0);
        const float k = esimd::rsqrt(esimd::simd<float, 1>(esimd::reduce<float>(p, std::plus<>()) / float(n) + eps))[0];
        v = v * k * nw;
        q8_put64(v, qo, so, c, t, W ? TTw : 1);
        if (y0) esimd::block_store<float, 64>(y0 + size_t(t) * n + c, v, AL);
    });
}

// relu(c tanh(x / c))^2, quantized into a. x [M][n], n a multiple of 64.
template <bool W = false>
sycl::event act_q8(sycl::queue& q, const float* x, int n, float clamp, ActQ8& a, int M) {
    const int TTw = q8_desc_w<W>(a, M, n);
    int8_t* qo = a.q;
    float* so = a.s;
    const int per = n / 64;
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * per, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        const int g = int(it.get_global_id(0)), t = g / per, c = (g % per) * 64;
        esimd::simd<float, 64> v = esimd::block_load<float, 64>(x + size_t(t) * n + c, esimd::properties{esimd::alignment<16>});
        esimd::simd<float, 64> z = esimd::max(esimd::simd<float, 64>(v / clamp), esimd::simd<float, 64>(0.f)), z2 = z * z;
        // tanh: series below 0.3 (the exponential form cancels there), 1 - 2 / (e^2z + 1) above
        esimd::simd<float, 64> s = z * (1.f + z2 * (-1.f / 3.f + z2 * (2.f / 15.f + z2 * (-17.f / 315.f + z2 * (62.f / 2835.f - z2 * (1382.f / 155925.f))))));
        esimd::simd<float, 64> e = 1.f - 2.f / (esimd::exp(esimd::simd<float, 64>(2.f * z)) + 1.f);
        s.merge(e, z > 0.3f);
        s *= clamp;
        q8_put64(esimd::simd<float, 64>(s * s), qo, so, c, t, W ? TTw : 1);
    });
}

// Router: s = sigmoid(logits), top-E by s + bias (ties to the lower id), weights s / sum(s) * scale; the distinct experts of all tokens in
// id order with their weights [u][16] and token masks; and the latent inputs z [M][768] packed as expert_pack_act<TOK> does.
template <int E, int TOK>
sycl::event router_fused(sycl::queue& q, const float* logits0, int ld, const float* bias, float scale, const uint8_t* const* slot_table, int32_t* ids0, float* gw0,
                         const uint8_t** slots0, const uint8_t** u_slots, float* u_g, uint32_t* u_mask, int32_t* u_n, sycl::half* zp, int M) {
    constexpr int WG = 16, MAXU = 16 * E;
    return q.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        constexpr uint32_t OB = 0, OM = 64, OS = OM + MAXU * 4, OG = OS + MAXU * 8, END = OG + MAXU * 64;  // bitmap | masks | slots | weights
        esimd::slm_init<END>();
        const int lid = int(it.get_local_id(0));
        // packed expert inputs: 48 tiles of 16 columns
        for (int c = lid; c < 48; c += WG) {
            esimd::simd<sycl::half, TOK * 16> o(0.f);
            for (int m = 0; m < M; ++m) {
                esimd::simd<float, 16> v = esimd::block_load<float, 16>(logits0 + size_t(m) * ld + 512 + c * 16, esimd::properties{esimd::alignment<16>});
                o.template select<16, 1>(m * 16) = esimd::simd<sycl::half, 16>(v);
            }
            esimd::block_store<sycl::half, TOK * 16>(zp + size_t(c) * TOK * 16, o, esimd::properties{esimd::alignment<16>});
        }
        if (lid == 0) esimd::slm_block_store<uint32_t, 16>(OB, esimd::simd<uint32_t, 16>(0u));
        for (int u = lid; u < MAXU; u += WG) esimd::slm_block_store<float, 16>(OG + u * 64, esimd::simd<float, 16>(0.f));
        if (lid < MAXU / 16) esimd::slm_block_store<uint32_t, 16>(OM + lid * 64, esimd::simd<uint32_t, 16>(0u));
        esimd::barrier();
        esimd::simd<uint32_t, 16> id = 0u;
        esimd::simd<float, 16> gw = 0.f;
        if (lid < M) {
            esimd::simd<float, 512> key;
            esimd::simd<float, 16> sel = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                esimd::simd<float, 64> l = esimd::block_load<float, 64>(logits0 + size_t(lid) * ld + i * 64, esimd::properties{esimd::alignment<16>});
                esimd::simd<float, 64> bi = esimd::block_load<float, 64>(bias + i * 64, esimd::properties{esimd::alignment<16>});
                key.template select<64, 1>(i * 64) = 1.f / (1.f + esimd::exp(esimd::simd<float, 64>(-l))) + bi;
            }
            esimd::simd<float, 16> bm;  // maxima of 32 keys each
#pragma unroll
            for (int i = 0; i < 16; ++i) bm[i] = esimd::hmax<float>(esimd::simd<float, 32>(key.template select<32, 1>(i * 32)));
            for (int k = 0; k < E; ++k) {
                const float mx = esimd::hmax<float>(bm);
                const int blk = int(esimd::fbl(esimd::pack_mask(esimd::simd_mask<16>(bm == mx))));
                esimd::simd<float, 32> kv = key.template select<32, 1>(blk * 32);
                const int j = int(esimd::fbl(esimd::pack_mask(esimd::simd_mask<32>(kv == mx))));
                id[k] = uint32_t(blk * 32 + j);
                kv[j] = -1e30f;
                key.template select<32, 1>(blk * 32) = kv;
                bm[blk] = esimd::hmax<float>(kv);
            }
            esimd::simd<float, 16> ls = esimd::gather<float, 16>(logits0 + size_t(lid) * ld, esimd::simd<uint32_t, 16>(id * 4u));
            sel = 1.f / (1.f + esimd::exp(esimd::simd<float, 16>(-ls)));
            esimd::simd<uint16_t, 16> pad = esimd::simd<uint16_t, 16>(0, 1) >= uint16_t(E);
            sel.merge(0.f, pad != 0);
            gw = sel * (scale / esimd::reduce<float>(sel, std::plus<>()));
            esimd::block_store<int32_t, 16>(ids0 + lid * 16, esimd::simd<int32_t, 16>(id), esimd::properties{esimd::alignment<4>});
            esimd::block_store<float, 16>(gw0 + lid * 16, gw, esimd::properties{esimd::alignment<4>});
            esimd::simd<uint32_t, 16> one = 1u;
            esimd::slm_atomic_update<esimd::atomic_op::bit_or, uint32_t, 16>(esimd::simd<uint32_t, 16>((id >> 5) * 4u + OB), esimd::simd<uint32_t, 16>(one << (id & 31u)), pad == 0);
        }
        esimd::barrier();
        esimd::simd<uint32_t, 16> bits = esimd::slm_block_load<uint32_t, 16>(OB), cnt = esimd::cbit(bits), pre = 0u;
        for (int i = 1; i < 16; ++i) pre[i] = uint32_t(pre[i - 1]) + uint32_t(cnt[i - 1]);
        const int nu = int(uint32_t(pre[15]) + uint32_t(cnt[15]));
        if (lid < M) {
            esimd::simd<uint64_t, 16> sl = esimd::gather<uint64_t, 16>(reinterpret_cast<const uint64_t*>(slot_table), esimd::simd<uint32_t, 16>(id * 8u));
            esimd::block_store<uint64_t, 16>(reinterpret_cast<uint64_t*>(slots0 + lid * 16), sl, esimd::properties{esimd::alignment<8>});
            esimd::simd<uint16_t, 16> w = id >> 5;
            esimd::simd<uint32_t, 16> one = 1u, below = (one << (id & 31u)) - 1u;
            esimd::simd<uint32_t, 16> u = pre.iselect(w) + esimd::cbit(esimd::simd<uint32_t, 16>(bits.iselect(w) & below));
            esimd::simd_mask<16> on = esimd::simd<uint16_t, 16>(0, 1) < uint16_t(E);
            esimd::slm_scatter<float, 16>(esimd::simd<uint32_t, 16>(u * 64u + (OG + lid * 4)), gw, on);
            esimd::slm_scatter<uint64_t, 16>(esimd::simd<uint32_t, 16>(u * 8u + OS), sl, on);
            esimd::slm_atomic_update<esimd::atomic_op::bit_or, uint32_t, 16>(esimd::simd<uint32_t, 16>(u * 4u + OM), esimd::simd<uint32_t, 16>(1u << lid), on);
        }
        esimd::barrier();
        for (int u = lid; u < nu; u += WG) esimd::block_store<float, 16>(u_g + size_t(u) * 16, esimd::slm_block_load<float, 16>(OG + u * 64), esimd::properties{esimd::alignment<4>});
        for (int u = lid * 16; u < nu; u += WG * 16) {
            esimd::block_store<uint64_t, 16>(reinterpret_cast<uint64_t*>(u_slots + u), esimd::slm_block_load<uint64_t, 16>(OS + u * 8), esimd::properties{esimd::alignment<8>});
            esimd::block_store<uint32_t, 16>(u_mask + u, esimd::slm_block_load<uint32_t, 16>(OM + u * 4), esimd::properties{esimd::alignment<4>});
        }
        if (lid == 0) *u_n = nu;
    });
}

}  // namespace nemo::kernels
