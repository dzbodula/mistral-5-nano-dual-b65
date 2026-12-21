// Kernels for reading a prompt in large chunks (hundreds of rows per step) on the two-card engine.
//
// A small step reads up to 10 experts per token and layer from memory; 512 rows share the 512 experts of a layer, so each weight is
// read about once per chunk. Everything here keeps the arithmetic of the small-step kernels (same int8 activations, same weights, same
// recurrence), only the grouping of the work changes.
//  * int8 activations: tiles of 16 rows, [kb][tile][512] with scales [kb][Mpad], rows padded to 64 (WidePad) so a thread always owns 4 tiles.
//  * routed experts: (token, expert) pairs are grouped into jobs of up to 16 tokens of one expert, then run by the packed kernels.
//  * GDP: the state rows of a head never mix, so a thread carries its rows through the whole chunk without a barrier.
//  * all-reduce: send and receive are separate kernels, because hundreds of rows do not fit on the card at once and a waiting thread must
//    never keep a sending one from starting.
#pragma once
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>
#include "kernels/expert_packed_esimd.hpp"
#include "kernels/gdp_fast_esimd.hpp"
#include "kernels/gemm_w8a8_esimd.hpp"
#include "kernels/small_fast_esimd.hpp"
#include "kernels/tp_ops.hpp"

namespace nemo::kernels {

constexpr int kWidePad = 64;
template <int G>
inline auto grf() { return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<G>}; }
inline auto big_grf() { return grf<256>(); }
inline void wide_desc(ActQ8& a, int M, int K) {
    a.M = M;
    a.Mpad = (M + kWidePad - 1) / kWidePad * kWidePad;
    a.K = K;
}
inline ActQ8 wide_act_alloc(sycl::queue& q, int max_m, int max_k) { return ActQ8::alloc(q, (max_m + kWidePad - 1) / kWidePad * kWidePad, max_k); }

// y [M][ldy]: rows [r_first, r_first + N) of the matrix (N_total rows in all) times the tokens in a. A thread owns 8*RB rows x 16*TB
// tokens; the THR threads of a work-group sit on one core and share weights and activations in L1. More than about 11 KB of registers
// (RB = TB = 4) spills and runs 4x slower.
template <int RB, int TB, int THR, int GRF>
sycl::event gemm_w8a8_wide_impl(sycl::queue& q, const int8_t* qs, const uint16_t* dT, const ActQ8& a, float* y, int ldy, int N, int r_first, int N_total) {
    namespace esimd = sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    constexpr int ROWS = RB * 8;
    const int K = a.K, KB = K / 32, M = a.M, Mpad = a.Mpad, TT = Mpad / 16, Np = scales_pad(N_total);
    const int rt = (N + ROWS - 1) / ROWS, tg = TT / TB, rs = std::max(1, THR / tg);
    const int8_t* xq = a.q;
    const float* xs = a.s;
    return q.parallel_for(sycl::nd_range<1>(size_t((rt + rs - 1) / rs) * rs * tg, size_t(rs) * tg), grf<GRF>(), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int l = int(it.get_local_id(0)), r_tile = int(it.get_group(0)) * rs + l / tg, t0 = (l % tg) * TB;
        if (r_tile >= rt) return;
        const int o0 = r_tile * ROWS, r0 = r_first + o0;
        esimd::simd<float, 128> acc[RB][TB];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb)
#pragma unroll
            for (int tb = 0; tb < TB; ++tb) acc[rb][tb] = 0.f;
        for (int kb = 0; kb < KB; ++kb) {
            esimd::simd<int8_t, ROWS * 32> W = esimd::load_2d<int8_t, 32, ROWS>(qs, unsigned(K - 1), unsigned(Np - 1), unsigned(K - 1), kb * 32, r0);
            esimd::simd<int8_t, 512> b[TB];
#pragma unroll
            for (int tb = 0; tb < TB; ++tb) b[tb] = esimd::block_load<int8_t, 512>(xq + (size_t(kb) * TT + t0 + tb) * 512, esimd::properties{esimd::alignment<64>});
            esimd::simd<float, TB * 16> sx = esimd::block_load<float, TB * 16>(xs + size_t(kb) * Mpad + t0 * 16, esimd::properties{esimd::alignment<64>});
            esimd::simd<sycl::half, ROWS> swh = esimd::block_load<sycl::half, ROWS>(reinterpret_cast<const sycl::half*>(dT) + size_t(kb) * Np + r0, esimd::properties{esimd::alignment<8>});
            esimd::simd<float, ROWS> sw = swh;
#pragma unroll
            for (int rb = 0; rb < RB; ++rb)
#pragma unroll
                for (int tb = 0; tb < TB; ++tb) {
                    esimd::simd<float, 128> cf = xmx::dpas<8, 8, int32_t>(b[tb], esimd::simd<int8_t, 256>(W.template select<256, 1>(rb * 256)));
                    esimd::simd<float, 16> s16 = sx.template select<16, 1>(tb * 16);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        esimd::simd<float, 16> sr = s16 * float(sw[rb * 8 + r]);
                        acc[rb][tb].template select<16, 1>(r * 16) += cf.template select<16, 1>(r * 16) * sr;
                    }
                }
        }
#pragma unroll
        for (int tb = 0; tb < TB; ++tb)
            for (int t = 0; t < 16; ++t) {
                const int tok = (t0 + tb) * 16 + t;
                if (tok >= M) break;
                esimd::simd<float, ROWS> o;
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) o.template select<8, 1>(rb * 8) = acc[rb][tb].template select<8, 16>(t);
                float* dst = y + size_t(tok) * ldy + o0;
                if (o0 + ROWS <= N) esimd::block_store<float, ROWS>(dst, o, esimd::properties{esimd::alignment<4>});
                else
                    for (int r = 0; r < ROWS && o0 + r < N; ++r) dst[r] = o[r];
            }
    });
}
inline sycl::event gemm_w8a8_wide(sycl::queue& q, const int8_t* qs, const uint16_t* dT, const ActQ8& a, float* y, int ldy, int N, int r_first = 0, int N_total = 0) {
    if (!N_total) N_total = N;
    if (int64_t(N) * a.Mpad >= int64_t(4096) * 512) return gemm_w8a8_wide_impl<4, 2, 32, 256>(q, qs, dT, a, y, ldy, N, r_first, N_total);
    return gemm_w8a8_wide_impl<2, 2, 64, 128>(q, qs, dT, a, y, ldy, N, r_first, N_total);  // few rows: more, smaller threads
}

// x [M][ldx] quantized into a, n a multiple of 64.
inline sycl::event quant_wide(sycl::queue& q, const float* x, int ldx, int n, ActQ8& a, int M) {
    wide_desc(a, M, n);
    int8_t* qo = a.q;
    float* so = a.s;
    const int per = n / 64, TT = a.Mpad / 16;
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * per, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        const int g = int(it.get_global_id(0)), t = g / per, c = (g % per) * 64;
        q8_put64(esimd::block_load<float, 64>(x + size_t(t) * ldx + c, esimd::properties{esimd::alignment<16>}), qo, so, c, t, TT);
    });
}

// ---- routed experts -------------------------------------------------------------------------------------------------------------------
struct WideMoe {
    static constexpr int TOK = 16;
    int J = 0, slice = 0;                    // most jobs per chunk, jobs per up/down pass
    int32_t *ids = nullptr, *n = nullptr;    // [P][16], [1] jobs in use
    float* gw = nullptr;                     // [P][16]
    int32_t *tok = nullptr, *pair = nullptr; // [J][16]: the token of each job row (-1: none), its row in yp (t * E + e)
    const uint8_t** slot = nullptr;          // [J]
    sycl::half *zp = nullptr, *hp = nullptr; // [J][48][16][16], [slice][128][16][16]
    float* yp = nullptr;                     // [P * E][768]
    static int jobs(int M, int E) { return std::min(M * E, 512 + M * E / TOK); }
};

// Per token: s = sigmoid(logits), top-E by s + bias (ties to the lower id), weights s / sum(s) * scale. Same rule as router_fused.
template <int E>
sycl::event router_wide(sycl::queue& q, const float* logits0, int ld, const float* bias, float scale, int32_t* ids0, float* gw0, int M) {
    return q.parallel_for(sycl::nd_range<1>(size_t(M), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        const int m = int(it.get_global_id(0));
        esimd::simd<float, 512> key;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            esimd::simd<float, 64> l = esimd::block_load<float, 64>(logits0 + size_t(m) * ld + i * 64, esimd::properties{esimd::alignment<16>});
            esimd::simd<float, 64> bi = esimd::block_load<float, 64>(bias + i * 64, esimd::properties{esimd::alignment<16>});
            key.template select<64, 1>(i * 64) = 1.f / (1.f + esimd::exp(esimd::simd<float, 64>(-l))) + bi;
        }
        esimd::simd<float, 16> bm;
#pragma unroll
        for (int i = 0; i < 16; ++i) bm[i] = esimd::hmax<float>(esimd::simd<float, 32>(key.template select<32, 1>(i * 32)));
        esimd::simd<uint32_t, 16> id = 0u;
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
        esimd::simd<float, 16> ls = esimd::gather<float, 16>(logits0 + size_t(m) * ld, esimd::simd<uint32_t, 16>(id * 4u));
        esimd::simd<float, 16> sel = 1.f / (1.f + esimd::exp(esimd::simd<float, 16>(-ls)));
        esimd::simd<uint16_t, 16> pad = esimd::simd<uint16_t, 16>(0, 1) >= uint16_t(E);
        sel.merge(0.f, pad != 0);
        esimd::block_store<int32_t, 16>(ids0 + size_t(m) * 16, esimd::simd<int32_t, 16>(id), esimd::properties{esimd::alignment<4>});
        esimd::block_store<float, 16>(gw0 + size_t(m) * 16, esimd::simd<float, 16>(sel * (scale / esimd::reduce<float>(sel, std::plus<>()))), esimd::properties{esimd::alignment<4>});
    });
}

// Groups the M * E (token, expert) pairs into jobs: up to 16 tokens of one expert, experts in id order.
inline sycl::event moe_jobs(sycl::queue& q, const WideMoe& s, const uint8_t* const* slot_table, int M, int E) {
    constexpr int NE = 512, T = WideMoe::TOK;
    const int32_t* ids = s.ids;
    int32_t *tok = s.tok, *pair = s.pair, *n = s.n;
    const uint8_t** slot = s.slot;
    const int Jm = WideMoe::jobs(M, E), pairs = M * E;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> cnt(sycl::range<1>(NE), h), fill(sycl::range<1>(NE), h);
        h.parallel_for(sycl::nd_range<1>(NE, NE), [=](sycl::nd_item<1> it) {
            const int e = int(it.get_local_id(0));
            const auto g = it.get_group();
            using at = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
            cnt[e] = 0;
            fill[e] = 0;
            for (int r = e; r < Jm * T; r += NE) tok[r] = -1;
            sycl::group_barrier(g);
            for (int p = e; p < pairs; p += NE) at(cnt[ids[(p / E) * 16 + p % E]]).fetch_add(1);
            sycl::group_barrier(g);
            const int nj = (cnt[e] + T - 1) / T, off = sycl::exclusive_scan_over_group(g, nj, sycl::plus<int>());
            for (int j = 0; j < nj; ++j) slot[off + j] = slot_table[e];
            if (e == NE - 1) *n = off + nj;
            sycl::group_barrier(g);
            cnt[e] = off;
            sycl::group_barrier(g);
            for (int p = e; p < pairs; p += NE) {
                const int ex = ids[(p / E) * 16 + p % E], r = cnt[ex] * T + at(fill[ex]).fetch_add(1);
                tok[r] = p / E;
                pair[r] = p;
            }
        });
    });
}

// Latent inputs z [M][ldz] gathered per job into the packed layout of expert_up_pk (TOK = 16).
inline sycl::event pack_jobs(sycl::queue& q, const WideMoe& s, const float* z, int ldz, int Jm) {
    const int32_t *tok = s.tok, *n = s.n;
    sycl::half* zp = s.zp;
    return q.parallel_for(sycl::nd_range<1>(size_t(Jm) * 3, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        const int g = int(it.get_global_id(0)), j = g / 3, c0 = (g % 3) * 16;  // 16 of the 48 column tiles
        if (j >= *n) return;
        esimd::simd<int32_t, 16> t = esimd::block_load<int32_t, 16>(tok + size_t(j) * 16, esimd::properties{esimd::alignment<4>});
        for (int c = c0; c < c0 + 16; c += 4) {
            esimd::simd<sycl::half, 256> o[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = sycl::half(0.f);
            for (int m = 0; m < 16; ++m) {
                const int tm = t[m];
                if (tm < 0) break;
                esimd::simd<sycl::half, 64> v = esimd::block_load<float, 64>(z + size_t(tm) * ldz + c * 16, esimd::properties{esimd::alignment<16>});
#pragma unroll
                for (int i = 0; i < 4; ++i) o[i].select<16, 1>(m * 16) = v.select<16, 1>(i * 16);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) esimd::block_store<sycl::half, 256>(zp + (size_t(j) * 48 + c + i) * 256, o[i], esimd::properties{esimd::alignment<16>});
        }
    });
}

// y [M][ldy] = sum over the token's E experts of gw * yp.
template <int E>
sycl::event combine_wide(sycl::queue& q, const WideMoe& s, float* y, int ldy, int M) {
    const float *yp = s.yp, *gw = s.gw;
    constexpr int V = 64;
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * (kLatent / V), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        const int g = int(it.get_global_id(0)), m = g / (kLatent / V), c = (g % (kLatent / V)) * V;
        esimd::simd<float, 16> w = esimd::block_load<float, 16>(gw + size_t(m) * 16, esimd::properties{esimd::alignment<16>});
        esimd::simd<float, V> r[E], acc = 0.f;
#pragma unroll
        for (int e = 0; e < E; ++e) r[e] = esimd::block_load<float, V>(yp + (size_t(m) * E + e) * kLatent + c, esimd::properties{esimd::alignment<16>});
#pragma unroll
        for (int e = 0; e < E; ++e) acc += float(w[e]) * r[e];
        esimd::block_store<float, V>(y + size_t(m) * ldy + c, acc, esimd::properties{esimd::alignment<16>});
    });
}

// ---- GDP ------------------------------------------------------------------------------------------------------------------------------
struct WideGdp {
    static constexpr int kQkv = 704, kSc = 8;  // q[128] k[3][128] v[3][64]; beta[3] alpha, 1/norm of q k0 k1 k2
    int P = 0;
    float *qkv = nullptr, *sc = nullptr, *o = nullptr;  // [NH][P][704], [NH][P][8], [NH][P][64]
};

// Replays the pending tokens of a small step into the base state and moves the convolution history up, so *apply can restart at 0.
template <int NH>
void gdp_flush(sycl::queue& q, float* state, float* xlog, const float* ulog, const int32_t* apply) {
    namespace esimd = sycl::ext::intel::esimd;
    constexpr int R = 2, DK = gdp::kDk, WG = gdp::kDv / R, C = gdp::Layout<NH>::kConvChannels;
    q.parallel_for(sycl::nd_range<1>(size_t(NH) * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int head = int(it.get_group(0)), lid = int(it.get_local_id(0)), na = *apply;
        constexpr auto AL = esimd::properties{esimd::alignment<16>};
        const float* U = ulog + size_t(head) * kGdpLogTok * kGdpLogFloats;
        float* S0 = state + size_t(head) * gdp::kDv * DK + size_t(lid) * R * DK;
        esimd::simd<float, DK> s[R];
#pragma unroll
        for (int r = 0; r < R; ++r) s[r] = esimd::block_load<float, DK>(S0 + r * DK, AL);
        for (int a = 0; a < na; ++a) {
            const float* L = U + size_t(a) * kGdpLogFloats;
            const float alpha = L[0];
#pragma unroll
            for (int r = 0; r < R; ++r) s[r] *= alpha;
#pragma unroll
            for (int j = 0; j < gdp::kSteps; ++j) {
                esimd::simd<float, DK> k = esimd::block_load<float, DK>(L + 256 + j * DK, AL);
                esimd::simd<float, R> cf = esimd::block_load<float, R>(L + 64 + j * 64 + lid * R, esimd::properties{esimd::alignment<8>});
#pragma unroll
                for (int r = 0; r < R; ++r) s[r] += float(cf[r]) * k;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) esimd::block_store<float, DK>(S0 + r * DK, s[r], AL);
    });
    q.parallel_for(sycl::nd_range<1>(size_t(C / 64), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int c = int(it.get_global_id(0)) * 64, na = *apply;
        for (int i = 0; i < 3; ++i) {
            esimd::simd<float, 64> v = esimd::block_load<float, 64>(xlog + size_t(na + i) * C + c, esimd::properties{esimd::alignment<16>});
            esimd::block_store<float, 64>(xlog + size_t(i) * C + c, v, esimd::properties{esimd::alignment<16>});
        }
    });
}

// Convolution + SiLU + norms of T tokens. Threads: (head, part, block of 16 tokens); parts 0..3 are q k0 k1 k2, 4 the three v, 5 the scalars.
template <int NH>
sycl::event gdp_prep_wide(sycl::queue& q, const float* proj, int ld, const float* xlog, const gdp::SmallParams p, const WideGdp& w, int T) {
    namespace esimd = sycl::ext::intel::esimd;
    using Lay = gdp::Layout<NH>;
    constexpr int TB = 16, DK = gdp::kDk, C = Lay::kConvChannels, CH = 64;
    const int nb = (T + TB - 1) / TB, P = w.P;
    float *qkv = w.qkv, *sco = w.sc;
    return q.parallel_for(sycl::nd_range<1>(size_t(nb) * NH * 6, 1), big_grf(), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        constexpr auto AL = esimd::properties{esimd::alignment<16>};
        const int g = int(it.get_global_id(0)), part = g % 6, head = (g / 6) % NH, t0 = g / 6 / NH * TB, nt = T - t0 < TB ? T - t0 : TB;
        float* sc = sco + (size_t(head) * P + t0) * WideGdp::kSc;
        if (part == 5) {
            const float ea = esimd::exp(esimd::block_load<float, 1>(p.a_log + head, esimd::properties{esimd::alignment<4>}))[0], db = p.dt_bias[head];
            for (int t = 0; t < nt; ++t) {
                const float* P0 = proj + size_t(t0 + t) * ld;
                esimd::simd<float, 4> o;
                esimd::simd<float, 3> b = esimd::block_load<float, 3>(P0 + Lay::kOffBeta + head * gdp::kSteps, esimd::properties{esimd::alignment<4>});
                const float dl = P0[Lay::kOffDecay + head] + db;
                const float ed = esimd::exp(esimd::simd<float, 1>(dl < 20.f ? dl : 20.f))[0];
                const float lp = ed < 0.02f ? ed * (1.f - ed * (0.5f - ed * (1.f / 3.f - ed * 0.25f))) : float(esimd::log(esimd::simd<float, 1>(1.f + ed))[0]);  // log1p
                o.select<3, 1>(0) = 1.f / (1.f + esimd::exp(esimd::simd<float, 3>(-b)));
                o[3] = esimd::exp(esimd::simd<float, 1>(-ea * (dl > 20.f ? dl : lp)))[0];
                esimd::block_store<float, 4>(sc + t * WideGdp::kSc, o, AL);
            }
            return;
        }
        const bool qk = part < 4;
        const int gc0 = part == 0 ? head * DK : (qk ? Lay::kOffK + (head * gdp::kSteps + part - 1) * DK : Lay::kOffV + head * gdp::kSteps * gdp::kDv);
        const int so = qk ? DK * part : 512;
        esimd::simd<float, TB> sq = 0.f;
        for (int c = 0; c < (qk ? 128 : 192); c += CH) {
            const int gc = gc0 + c;
            esimd::simd<float, CH> X[3 + TB];
#pragma unroll
            for (int i = 0; i < 3 + TB; ++i) {
                const int t = t0 + i - 3;
                X[i] = esimd::block_load<float, CH>(t < 0 ? xlog + size_t(t + 3) * C + gc : proj + size_t(t < T ? t : T - 1) * ld + gc, AL);
            }
            esimd::simd<float, CH * 4> cw = esimd::block_load<float, CH * 4>(p.conv_w + size_t(gc) * gdp::kConv, AL);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                esimd::simd<float, CH> y = cw.template select<CH, 4>(0) * X[t];
                y += cw.template select<CH, 4>(1) * X[t + 1];
                y += cw.template select<CH, 4>(2) * X[t + 2];
                y += cw.template select<CH, 4>(3) * X[t + 3];
                esimd::simd<float, CH> a = y / (1.f + esimd::exp(esimd::simd<float, CH>(-y)));
                if (qk) sq[t] += esimd::reduce<float>(esimd::simd<float, CH>(a * a), std::plus<>());
                if (t < nt) esimd::block_store<float, CH>(qkv + (size_t(head) * P + t0 + t) * WideGdp::kQkv + so + c, a, AL);
            }
        }
        if (qk) {
            esimd::simd<float, TB> rn = esimd::rsqrt(esimd::simd<float, TB>(sq + gdp::kL2Eps));
            if (part == 0) rn *= gdp::kQScale;
            esimd::simd<uint32_t, TB> off(0u, WideGdp::kSc * 4u);
            esimd::simd_mask<TB> on = esimd::simd<int32_t, TB>(0, 1) < nt;
            esimd::scatter<float, TB>(sc + 4 + part, off, rn, on);
        }
    });
}

// The recurrence over T tokens: every thread owns R state rows of one head from the first token to the last.
template <int NH, int R = 2, int TB = 2, int WG = 8, int GRF = 256>
sycl::event gdp_scan_wide(sycl::queue& q, float* state, const WideGdp& w, int T) {
    namespace esimd = sycl::ext::intel::esimd;
    constexpr int DK = gdp::kDk, TPH = gdp::kDv / R;
    const int P = w.P; const float *qkv = w.qkv, *sc0 = w.sc; float* o0 = w.o;
    return q.parallel_for(sycl::nd_range<1>(size_t(NH) * TPH, WG), grf<GRF>(), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        constexpr auto AL = esimd::properties{esimd::alignment<16>}; constexpr auto A4 = esimd::properties{esimd::alignment<4>};
        const int g = int(it.get_global_id(0)), head = g / TPH, row = (g % TPH) * R;
        float* S0 = state + (size_t(head) * gdp::kDv + row) * DK;
        esimd::simd<float, DK> s[R];
#pragma unroll
        for (int r = 0; r < R; ++r) s[r] = esimd::block_load<float, DK>(S0 + r * DK, AL);
        for (int t0 = 0; t0 < T; t0 += TB) {
            const float* X = qkv + (size_t(head) * P + t0) * WideGdp::kQkv;
            esimd::simd<float, DK * 4> v[TB]; esimd::simd<float, R> vj[TB][3];
#pragma unroll
            for (int t = 0; t < TB; ++t) {
#pragma unroll
                for (int j = 0; j < 4; ++j) v[t].template select<DK, 1>(j * DK) = esimd::block_load<float, DK>(X + t * WideGdp::kQkv + j * DK, AL);
#pragma unroll
                for (int j = 0; j < 3; ++j) vj[t][j] = esimd::block_load<float, R>(X + t * WideGdp::kQkv + 512 + j * 64 + row, A4);
            }
            esimd::simd<float, TB * 8> sc = esimd::block_load<float, TB * 8>(sc0 + (size_t(head) * P + t0) * WideGdp::kSc, AL);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (t0 + t >= T) break;
                const float alpha = sc[t * 8 + 3];
#pragma unroll
                for (int r = 0; r < R; ++r) s[r] *= alpha;
#pragma unroll
                for (int j = 0; j < gdp::kSteps; ++j) {
                    const float rn = sc[t * 8 + 5 + j], beta = sc[t * 8 + j];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        esimd::simd<float, 64> d = s[r].template select<64, 1>(0) * v[t].template select<64, 1>((1 + j) * DK);
                        d += s[r].template select<64, 1>(64) * v[t].template select<64, 1>((1 + j) * DK + 64);
                        const float cf = beta * (float(vj[t][j][r]) - rn * esimd::reduce<float>(d, std::plus<>())) * rn;
                        s[r] += cf * v[t].template select<DK, 1>((1 + j) * DK);
                    }
                }
                esimd::simd<float, R> o;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    esimd::simd<float, 64> d = s[r].template select<64, 1>(0) * v[t].template select<64, 1>(0);
                    d += s[r].template select<64, 1>(64) * v[t].template select<64, 1>(64);
                    o[r] = float(sc[t * 8 + 4]) * esimd::reduce<float>(d, std::plus<>());
                }
                esimd::block_store<float, R>(o0 + (size_t(head) * P + t0 + t) * 64 + row, o, A4);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) esimd::block_store<float, DK>(S0 + r * DK, s[r], AL);
    });
}

// o * silu(gate), RMSNorm per head, int8 activations of the output matrix; then the last three inputs become the convolution history (T >= 3).
template <int NH>
sycl::event gdp_post_wide(sycl::queue& q, const float* proj, int ld, float* xlog, const gdp::SmallParams p, const WideGdp& w, ActQ8& a, int T) {
    namespace esimd = sycl::ext::intel::esimd;
    using Lay = gdp::Layout<NH>;
    constexpr int C = Lay::kConvChannels;
    wide_desc(a, T, Lay::kGate);
    const int P = w.P, TT = a.Mpad / 16;
    const float* o0 = w.o;
    int8_t* qo = a.q;
    float* so = a.s;
    auto e = q.parallel_for(sycl::nd_range<1>(size_t(T) * NH, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        constexpr auto AL = esimd::properties{esimd::alignment<16>};
        const int g = int(it.get_global_id(0)), t = g / NH, head = g % NH;
        esimd::simd<float, 64> o = esimd::block_load<float, 64>(o0 + (size_t(head) * P + t) * 64, AL);
        esimd::simd<float, 64> gt = esimd::block_load<float, 64>(proj + size_t(t) * ld + Lay::kOffGate + head * gdp::kDv, AL);
        esimd::simd<float, 64> nw = esimd::block_load<float, 64>(p.o_norm + head * gdp::kDv, AL);
        o *= gt / (1.f + esimd::exp(esimd::simd<float, 64>(-gt)));
        const float rn = esimd::rsqrt(esimd::simd<float, 1>(esimd::reduce<float>(esimd::simd<float, 64>(o * o), std::plus<>()) / gdp::kDv + gdp::kNormEps))[0];
        q8_put64(esimd::simd<float, 64>(o * rn * nw), qo, so, head * gdp::kDv, t, TT);
    });
    q.parallel_for(sycl::nd_range<1>(size_t(C / 64) * 3, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int g = int(it.get_global_id(0)), i = g % 3, c = g / 3 * 64;
        esimd::simd<float, 64> v = esimd::block_load<float, 64>(proj + size_t(T - 3 + i) * ld + c, esimd::properties{esimd::alignment<16>});
        esimd::block_store<float, 64>(xlog + size_t(i) * C + c, v, esimd::properties{esimd::alignment<16>});
    });
    return e;
}

// ---- all-reduce -----------------------------------------------------------------------------------------------------------------------
// The mailbox protocol of allreduce2_mail (BF16 words, a word that equals kMailEmpty has not arrived) as two kernels.
inline sycl::event mail_send_wide(sycl::queue& q, const float* x, int n, int ld, int M, uint32_t* peer_inbox) {
    constexpr int COLS = 256, W = COLS / 2;
    const int chunks = n / COLS;
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * chunks, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        using bf16 = sycl::ext::oneapi::bfloat16;
        const int g = int(it.get_global_id(0)), r = g / chunks, c = g % chunks;
        esimd::simd<bf16, COLS> mb = esimd::block_load<float, COLS>(x + size_t(r) * ld + c * COLS, esimd::properties{esimd::alignment<16>});
        esimd::simd<uint32_t, W> w = mb.bit_cast_view<uint32_t>().read();
        w.merge(esimd::simd<uint32_t, W>(tp::kNanPair), w == tp::kMailEmpty);
        esimd::block_store<uint32_t, W>(peer_inbox + size_t(g) * W, w,
                                        esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<64>});
    });
}
inline sycl::event mail_recv_wide(sycl::queue& q, float* x, int n, int ld, int M, uint32_t* my_inbox, int32_t* err, uint64_t wait_cycles = 2000000000ull) {
    constexpr int COLS = 256, W = COLS / 2;
    const int chunks = n / COLS;
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * chunks, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        using bf16 = sycl::ext::oneapi::bfloat16;
        constexpr auto UC = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<64>};
        const int g = int(it.get_global_id(0)), r = g / chunks, c = g % chunks;
        float* xp = x + size_t(r) * ld + c * COLS;
        uint32_t* in = my_inbox + size_t(g) * W;
        esimd::simd<bf16, COLS> mb = esimd::block_load<float, COLS>(xp, esimd::properties{esimd::alignment<16>});  // both cards add the same two rounded numbers
        esimd::simd<float, COLS> mine = mb;
        esimd::simd<uint32_t, W> got = esimd::block_load<uint32_t, W>(in, UC);
        bool ok = !(got == tp::kMailEmpty).any();
        if (!ok) {
            const uint64_t t0 = esimd::rdtsc();
            while (!ok) {
                esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
                got = esimd::block_load<uint32_t, W>(in, UC);
                ok = !(got == tp::kMailEmpty).any();
                if (!ok && esimd::rdtsc() - t0 > wait_cycles) break;
            }
        }
        if (!ok) {
            esimd::simd<int32_t, 16> one(1);
            esimd::block_store<int32_t, 16>(err, one, UC);
            got = tp::kNanPair;
        }
        esimd::block_store<uint32_t, W>(in, esimd::simd<uint32_t, W>(tp::kMailEmpty), UC);
        esimd::simd<float, COLS> sum = mine + esimd::simd<float, COLS>(got.bit_cast_view<bf16>().read());
        esimd::block_store<float, COLS>(xp, sum, esimd::properties{esimd::alignment<16>});
    });
}

}  // namespace nemo::kernels
