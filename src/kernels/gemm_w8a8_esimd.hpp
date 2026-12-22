// Modified 2026 by dzbodula from NemoChonkXe2 (see NOTICE).
// Batched (prefill / multi-token) W8A8 GEMM on XMX: Y[M][N] = X[M][K] * W[N][K]^T.
//
// Weights: the W8 repack int8 qs [N][K] (unchanged) + its FP16 scales transposed to
// dT [K/32][Npad] (Npad = N rounded up to 32; see transpose_scales).
// Activations: quantized per token per 32-block to int8 with an FP32 absmax scale
// (quantize_act_q8), stored directly in the DPAS B-operand (VNNI) order.
//
// One 32-wide K block = one integer DPAS (systolic depth 8 x 4 int8 per dword):
//   C[8 rows][16 tokens] (int32) = W[8 rows][32] . Xq[32][16 tokens]
//   acc += float(C) * sw[row][kb] * sx[token][kb]
// W is operand A (8 consecutive rows = its natural row-major layout, no transpose); the
// activations are operand B (16 tokens = the execution width).
//
// Each thread computes an (RB*8 rows) x (TB*16 tokens) tile over the full K; consecutive
// threads share rows (token tiles vary fastest) so repeated weight reads hit L1/L2.
// Requirements: K % 32 == 0, K >= 64 (2D block pitch), ldy % 4 == 0. Any N, any M.
// Weight tiles use 2D block loads of whole ROWS-row tiles: qs must be allocated (and zero
// padded) to scales_pad(N) rows. The surface-height clamp is NOT relied on: on BMG an
// out-of-bounds tile read faulted (CAT error) depending on the allocation layout.
#pragma once

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

namespace nemo::kernels {

// Quantized activations: q holds, for k-block kb and token tile tt (16 tokens), 512 bytes at
// ((kb * TT + tt) * 512) in VNNI order [kg 8][t 16][4] (kg = k/4 within the block);
// s [kb][Mpad] FP32 scales. Padding tokens (t >= M) are zero with scale 0.
inline int scales_pad(int N) { return (N + 31) / 32 * 32; }

// Host: d [N][KB] FP16 bits -> dT [KB][Npad] (zero padded).
inline std::vector<uint16_t> transpose_scales(const uint16_t* d, int N, int K) {
    const int KB = K / 32, Np = scales_pad(N);
    std::vector<uint16_t> t(size_t(KB) * Np, 0);
    for (int n = 0; n < N; ++n)
        for (int b = 0; b < KB; ++b) t[size_t(b) * Np + n] = d[size_t(n) * KB + b];
    return t;
}

struct ActQ8 {
    int8_t* q = nullptr;
    float* s = nullptr;
    int M = 0, Mpad = 0, K = 0;
    static int pad(int M) { return (M + 15) / 16 * 16; }
    static ActQ8 alloc(sycl::queue& q, int max_m, int max_k) {
        ActQ8 a;
        const int mp = pad(max_m);
        a.q = sycl::malloc_device<int8_t>(size_t(mp) * max_k, q);
        a.s = sycl::malloc_device<float>(size_t(mp) * (max_k / 32), q);
        return a;
    }
    void free(sycl::queue& q) {
        if (this->q) sycl::free(this->q, q);
        if (s) sycl::free(s, q);
    }
};

// x [M][ldx] FP32 (row t at x + t*ldx), first K columns used. Sets a.M/Mpad/K.
// With rowmap: output row t takes input row rowmap[t] (< 0 = zero row); M = output rows.
inline sycl::event quantize_act_q8(sycl::queue& q, const float* x, int ldx, int M, int K, ActQ8& a,
                                   const std::vector<sycl::event>& deps = {}, const int32_t* rowmap = nullptr) {
    a.M = M;
    a.Mpad = ActQ8::pad(M);
    a.K = K;
    const int Mpad = a.Mpad, KB = K / 32, TT = Mpad / 16;
    int8_t* qo = a.q;
    float* so = a.s;
    if (!rowmap && M <= 16 && deps.empty()) {
        return q.parallel_for(sycl::nd_range<1>(size_t(KB), (KB % 8 == 0) ? 8 : 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace esimd = sycl::ext::intel::esimd;
            const int kb = int(it.get_global_id(0));
            esimd::simd<int8_t, 512> out(0);
            esimd::simd<float, 16> sc(0.f);
            for (int t = 0; t < M; ++t) {
                esimd::simd<float, 32> v = esimd::block_load<float, 32>(x + size_t(t) * ldx + kb * 32, esimd::properties{esimd::alignment<16>});
                const float amax = esimd::hmax<float>(esimd::abs(v));
                const float inv = amax > 0.f ? (127.f / amax) : 0.f;
                sc[t] = amax * (1.f / 127.f);
                esimd::simd<float, 32> rv = esimd::rnde<float, 32>(v * inv);
                esimd::simd<int8_t, 32> qv = rv;
                esimd::simd<int32_t, 8> q32 = qv.template bit_cast_view<int32_t>().read();
                auto out32 = out.template bit_cast_view<int32_t>();
                out32.template select<8, 16>(t) = q32;
            }
            esimd::block_store<int8_t, 512>(qo + size_t(kb) * 512, out, esimd::properties{esimd::alignment<64>});
            esimd::block_store<float, 16>(so + size_t(kb) * 16, sc, esimd::properties{esimd::alignment<64>});
        });
    }
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::range<2>(size_t(KB), size_t(Mpad)), [=](sycl::id<2> id) {
            const int kb = int(id[0]), t = int(id[1]);
            const int src = t < M ? (rowmap ? rowmap[t] : t) : -1;
            float v[32];
            float amax = 0.f;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                v[i] = src >= 0 ? x[size_t(src) * ldx + kb * 32 + i] : 0.f;
                amax = sycl::fmax(amax, sycl::fabs(v[i]));
            }
            const float s = amax / 127.f;
            const float inv = amax > 0.f ? 127.f / amax : 0.f;
            so[size_t(kb) * Mpad + t] = s;
            int8_t* dst = qo + (size_t(kb) * TT + t / 16) * 512 + (t % 16) * 4;
#pragma unroll
            for (int kg = 0; kg < 8; ++kg) {
                uint32_t packed = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int qv = int(sycl::rint(v[kg * 4 + j] * inv));
                    packed |= uint32_t(uint8_t(int8_t(qv))) << (8 * j);
                }
                *reinterpret_cast<uint32_t*>(dst + kg * 64) = packed;
            }
        });
    });
}

// y [M][ldy] FP32: rows t < M, columns [0, N).
template <int RB = 4, int TB = 2>
sycl::event gemm_w8a8(sycl::queue& q, const int8_t* qs, const uint16_t* dT, const ActQ8& a, float* y, int ldy, int N,
                      const std::vector<sycl::event>& deps = {}) {
    constexpr int ROWS = RB * 8, TOK = TB * 16;
    const int K = a.K, KB = K / 32, M = a.M, Mpad = a.Mpad, TT = Mpad / 16, Np = scales_pad(N);
    const int row_tiles = (N + ROWS - 1) / ROWS;
    const int tok_tiles = (Mpad + TOK - 1) / TOK;
    const int8_t* xq = a.q;
    const float* xs = a.s;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        // explicit nd_range + bounds check (no runtime range rounding for this ESIMD kernel)
        constexpr int WG = 8;
        const int total = row_tiles * tok_tiles;
        const size_t groups = size_t(total + WG - 1) / WG;
        h.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace esimd = sycl::ext::intel::esimd;
            namespace xmx = sycl::ext::intel::esimd::xmx;
            const int tid = int(it.get_global_id(0));
            if (tid >= total) return;
            const int n0 = (tid / tok_tiles) * ROWS;
            const int tt0 = (tid % tok_tiles) * TB;  // first 16-token tile
            esimd::simd<float, 128> acc[RB][TB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb)
#pragma unroll
                for (int tb = 0; tb < TB; ++tb) acc[rb][tb] = 0.f;
            // rows past N are clamped for loads; their results are not stored
            for (int kb = 0; kb < KB; ++kb) {
                esimd::simd<int8_t, 512> B[TB];
                esimd::simd<float, 16> sx[TB];
#pragma unroll
                for (int tb = 0; tb < TB; ++tb) {
                    const int tt = (tt0 + tb < TT ? tt0 + tb : TT - 1);
                    B[tb] = esimd::block_load<int8_t, 512>(xq + (size_t(kb) * TT + tt) * 512, esimd::properties{esimd::alignment<64>});
                    sx[tb] = esimd::block_load<float, 16>(xs + size_t(kb) * Mpad + tt * 16, esimd::properties{esimd::alignment<64>});
                    if (tt0 + tb >= TT) sx[tb] = 0.f;
                }
                // ROWS x 32 bytes of weights in one 2D block load; ROWS scales in one block load
                esimd::simd<int8_t, ROWS * 32> Wt = esimd::load_2d<int8_t, 32, ROWS>(
                    qs, unsigned(K - 1), unsigned(N - 1), unsigned(K - 1), kb * 32, n0);
                const esimd::simd<sycl::half, ROWS> swh = esimd::block_load<sycl::half, ROWS>(
                    reinterpret_cast<const sycl::half*>(dT) + size_t(kb) * Np + n0, esimd::properties{esimd::alignment<16>});
                esimd::simd<float, ROWS> sw = swh;
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    esimd::simd<int8_t, 256> A = Wt.template select<256, 1>(rb * 256);
#pragma unroll
                    for (int tb = 0; tb < TB; ++tb) {
                        const esimd::simd<int, 128> C =
                            xmx::dpas<8, 8, int, int, int8_t, int8_t>(esimd::simd<int, 128>(0), B[tb], A);
                        esimd::simd<float, 128> Cf = C;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float swr = sw[rb * 8 + r];
                            acc[rb][tb].template select<16, 1>(r * 16) += Cf.template select<16, 1>(r * 16) * (sx[tb] * swr);
                        }
                    }
                }
            }
            // store: for each token, ROWS consecutive outputs
#pragma unroll
            for (int tb = 0; tb < TB; ++tb) {
#pragma unroll
                for (int t = 0; t < 16; ++t) {
                    const int tok = (tt0 + tb) * 16 + t;
                    if (tok >= M) continue;
                    esimd::simd<float, ROWS> out;
#pragma unroll
                    for (int rb = 0; rb < RB; ++rb) out.template select<8, 1>(rb * 8) = acc[rb][tb].template select<8, 16>(t);
                    float* dst = y + size_t(tok) * ldy + n0;
                    if (n0 + ROWS <= N) {
                        esimd::block_store<float, ROWS>(dst, out, esimd::properties{esimd::alignment<16>});
                    } else {
                        for (int r = 0; r < ROWS && n0 + r < N; ++r) dst[r] = out[r];
                    }
                }
            }
        });
    });
}

// Small-batch variant (M <= 16, one token tile): split-K. A work-group of S threads owns RB*8 rows;
// thread s takes the K blocks s, s+S, ...; partial tiles meet in SLM and each thread reduces and
// stores RB*128/S of the outputs. Gives the small multi-session decode batches enough threads
// (gemm_w8a8 runs one thread per row tile over the full K, ~256 threads for N = 4096).
template <int RB = 2, int S = 8>
sycl::event gemm_w8a8_sk(sycl::queue& q, const int8_t* qs, const uint16_t* dT, const ActQ8& a, float* y, int ldy, int N,
                         const std::vector<sycl::event>& deps = {}) {
    constexpr int ROWS = RB * 8, E = RB * 128, EP = E / S;
    static_assert(E % S == 0 && EP % 8 == 0, "split");
    const int K = a.K, KB = K / 32, M = a.M, Mpad = a.Mpad, Np = scales_pad(N);
    const int row_tiles = (N + ROWS - 1) / ROWS;
    const int8_t* xq = a.q;
    const float* xs = a.s;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>(size_t(row_tiles) * S, S), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace esimd = sycl::ext::intel::esimd;
            namespace xmx = sycl::ext::intel::esimd::xmx;
            esimd::slm_init<S * E * sizeof(float)>();
            const int sid = int(it.get_local_id(0));
            const int n0 = int(it.get_group(0)) * ROWS;
            esimd::simd<float, 128> acc[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) acc[rb] = 0.f;
            for (int kb = sid; kb < KB; kb += S) {
                const esimd::simd<int8_t, 512> B = esimd::block_load<int8_t, 512>(xq + size_t(kb) * 512, esimd::properties{esimd::alignment<64>});
                const esimd::simd<float, 16> sx = esimd::block_load<float, 16>(xs + size_t(kb) * Mpad, esimd::properties{esimd::alignment<64>});
                esimd::simd<int8_t, ROWS * 32> Wt = esimd::load_2d<int8_t, 32, ROWS>(qs, unsigned(K - 1), unsigned(N - 1), unsigned(K - 1), kb * 32, n0);
                const esimd::simd<sycl::half, ROWS> swh = esimd::block_load<sycl::half, ROWS>(
                    reinterpret_cast<const sycl::half*>(dT) + size_t(kb) * Np + n0, esimd::properties{esimd::alignment<16>});
                esimd::simd<float, ROWS> sw = swh;
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    esimd::simd<int8_t, 256> A = Wt.template select<256, 1>(rb * 256);
                    const esimd::simd<int, 128> C = xmx::dpas<8, 8, int, int, int8_t, int8_t>(esimd::simd<int, 128>(0), B, A);
                    esimd::simd<float, 128> Cf = C;
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                        acc[rb].template select<16, 1>(r * 16) += Cf.template select<16, 1>(r * 16) * (sx * float(sw[rb * 8 + r]));
                }
            }
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) esimd::slm_block_store<float, 128>(uint32_t((sid * E + rb * 128) * sizeof(float)), acc[rb]);
            esimd::barrier();
            const int e0 = sid * EP;
            esimd::simd<float, EP> v = 0.f;
#pragma unroll
            for (int i = 0; i < S; ++i) v += esimd::slm_block_load<float, EP>(uint32_t((i * E + e0) * sizeof(float)));
#pragma unroll
            for (int i = 0; i < EP; ++i) {  // element e = rb * 128 + r * 16 + t -> y[t][n0 + rb * 8 + r]
                const int e = e0 + i, t = e % 16, row = n0 + (e / 128) * 8 + (e % 128) / 16;
                if (t < M && row < N) y[size_t(t) * ldy + row] = v[i];
            }
        });
    });
}


// K-split XMX DPAS W8A8 GEMM (1D block loads, optimal for K=768 on B65: 302 GB/s at M=4).
template <int RB = 2, int KS = 4>
sycl::event gemm_w8a8_ks1d(sycl::queue& q, const int8_t* qs, const uint16_t* dT, const ActQ8& a, float* y, int ldy, int N) {
    namespace esimd = sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    constexpr int ROWS = RB * 8;
    const int K = a.K, KB = K / 32, M = a.M, Mpad = a.Mpad, TT = Mpad / 16, Np = scales_pad(N);
    const int row_tiles = (N + ROWS - 1) / ROWS;
    const int8_t* xq = a.q;
    const float* xs = a.s;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(size_t(row_tiles) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<ROWS * 16 * KS * sizeof(float)>();
            const int rt = int(it.get_group(0));
            const int ks = int(it.get_local_id(0));
            const int r0 = rt * ROWS;
            esimd::simd<float, 128> acc[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) acc[rb] = 0.f;
            for (int kb = ks; kb < KB; kb += KS) {
                esimd::simd<float, 16> s_x = esimd::block_load<float, 16>(xs + size_t(kb) * Mpad);
                esimd::simd<int8_t, 512> b_in = esimd::block_load<int8_t, 512>(xq + (size_t(kb) * TT) * 512);
                esimd::simd<sycl::half, ROWS> s_wh = esimd::block_load<sycl::half, ROWS>(
                    reinterpret_cast<const sycl::half*>(dT) + size_t(kb) * Np + r0);
                esimd::simd<float, ROWS> s_w = s_wh;
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    esimd::simd<int8_t, 256> a_in;
                    const int base_r = r0 + rb * 8;
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                        a_in.template select<32, 1>(r * 32) =
                            esimd::block_load<int8_t, 32>(qs + size_t(base_r + r) * K + kb * 32, esimd::properties{esimd::alignment<16>});
                    esimd::simd<int32_t, 128> c32 = xmx::dpas<8, 8, int32_t>(b_in, a_in);
                    esimd::simd<float, 128> cf = c32;
                    esimd::simd<float, 8> sw8 = s_w.template select<8, 1>(rb * 8);
                    acc[rb] += cf * (sw8.template replicate_vs_w_hs<8, 1, 16, 0>(0) * s_x.template replicate<8>());
                }
            }
#pragma unroll
            for (int rb = 0; rb < RB; ++rb)
                esimd::slm_block_store<float, 128>(uint32_t(((ks * RB + rb) * 128) * sizeof(float)), acc[rb]);
            esimd::barrier();
            for (int rb = ks; rb < RB; rb += KS) {
                esimd::simd<float, 128> sum = esimd::slm_block_load<float, 128>(uint32_t((rb * 128) * sizeof(float)));
#pragma unroll
                for (int k = 1; k < KS; ++k)
                    sum += esimd::slm_block_load<float, 128>(uint32_t(((k * RB + rb) * 128) * sizeof(float)));
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = r0 + rb * 8 + r;
                    if (row < N) {
                        for (int t = 0; t < M; ++t) y[size_t(t) * ldy + row] = sum[r * 16 + t];
                    }
                }
            }
        });
    });
}

// K-split XMX DPAS W8A8 GEMM with 2D block loads (verified 421..602 GB/s on Arc Pro B65 at M=4..16!).
template <int RB = 2, int KS = 4>
sycl::event gemm_w8a8_ks2d(sycl::queue& q, const int8_t* qs, const uint16_t* dT, const ActQ8& a, float* y, int ldy, int N) {
    namespace esimd = sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    namespace xes = sycl::ext::intel::experimental::esimd;
    constexpr int ROWS = RB * 8;
    const int K = a.K, KB = K / 32, M = a.M, Mpad = a.Mpad, TT = Mpad / 16, Np = scales_pad(N);
    const int row_tiles = (N + ROWS - 1) / ROWS;
    const int8_t* xq = a.q;
    const float* xs = a.s;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(size_t(row_tiles) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<ROWS * 16 * KS * sizeof(float)>();
            const int rt = int(it.get_group(0));
            const int ks = int(it.get_local_id(0));
            const int r0 = rt * ROWS;
            esimd::simd<float, 128> acc[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) acc[rb] = 0.f;
            xes::config_2d_mem_access<int8_t, 32, 8, 1> w_cfg(qs, uint32_t(K - 1), uint32_t(Np - 1), uint32_t(K - 1), 0, 0);
            for (int kb = ks; kb < KB; kb += KS) {
                esimd::simd<float, 16> s_x = esimd::block_load<float, 16>(xs + size_t(kb) * Mpad);
                esimd::simd<int8_t, 512> b_in = esimd::block_load<int8_t, 512>(xq + (size_t(kb) * TT) * 512);
                esimd::simd<sycl::half, ROWS> s_wh = esimd::block_load<sycl::half, ROWS>(
                    reinterpret_cast<const sycl::half*>(dT) + size_t(kb) * Np + r0);
                esimd::simd<float, ROWS> s_w = s_wh;
                w_cfg.set_x(uint32_t(kb * 32));
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    w_cfg.set_y(uint32_t(r0 + rb * 8));
                    esimd::simd<int8_t, 256> a_in = xes::lsc_load_2d<int8_t, 32, 8, 1>(w_cfg);
                    esimd::simd<int32_t, 128> c32 = xmx::dpas<8, 8, int32_t>(b_in, a_in);
                    esimd::simd<float, 128> cf = c32;
                    esimd::simd<float, 8> sw8 = s_w.template select<8, 1>(rb * 8);
                    acc[rb] += cf * (sw8.template replicate_vs_w_hs<8, 1, 16, 0>(0) * s_x.template replicate<8>());
                }
            }
#pragma unroll
            for (int rb = 0; rb < RB; ++rb)
                esimd::slm_block_store<float, 128>(uint32_t(((ks * RB + rb) * 128) * sizeof(float)), acc[rb]);
            esimd::barrier();
            for (int rb = ks; rb < RB; rb += KS) {
                esimd::simd<float, 128> sum = esimd::slm_block_load<float, 128>(uint32_t((rb * 128) * sizeof(float)));
#pragma unroll
                for (int k = 1; k < KS; ++k)
                    sum += esimd::slm_block_load<float, 128>(uint32_t(((k * RB + rb) * 128) * sizeof(float)));
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = r0 + rb * 8 + r;
                    if (row < N) {
                        for (int t = 0; t < M; ++t) y[size_t(t) * ldy + row] = sum[r * 16 + t];
                    }
                }
            }
        });
    });
}


// K-split XMX DPAS W4A8 GEMM (1D loads, optimal for K=768 W4-g32 on B65, supports M=2..16).
template <int RB = 2, int KS = 4>
sycl::event gemm_w4a8_ks1d(sycl::queue& q, const uint8_t* q4, const uint16_t* dT, const ActQ8& a, float* y, int ldy, int N) {
    namespace esimd = sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    constexpr int ROWS = RB * 8;
    const int K = a.K, KB = K / 32, M = a.M, Mpad = a.Mpad, TT = Mpad / 16, Np = scales_pad(N);
    const int row_tiles = (N + ROWS - 1) / ROWS;
    const int8_t* xq = a.q;
    const float* xs = a.s;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(size_t(row_tiles) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<ROWS * 16 * KS * sizeof(float)>();
            const int rt = int(it.get_group(0));
            const int ks = int(it.get_local_id(0));
            const int r0 = rt * ROWS;
            esimd::simd<float, 128> acc[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) acc[rb] = 0.f;
            for (int kb = ks; kb < KB; kb += KS) {
                esimd::simd<float, 16> s_x = esimd::block_load<float, 16>(xs + size_t(kb) * Mpad);
                esimd::simd<int8_t, 512> b_in = esimd::block_load<int8_t, 512>(xq + (size_t(kb) * TT) * 512);
                esimd::simd<sycl::half, ROWS> s_wh = esimd::block_load<sycl::half, ROWS>(
                    reinterpret_cast<const sycl::half*>(dT) + size_t(kb) * Np + r0);
                esimd::simd<float, ROWS> s_w = s_wh;
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    esimd::simd<uint8_t, 128> pk;
                    const int base_r = r0 + rb * 8;
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                        pk.template select<16, 1>(r * 16) =
                            esimd::block_load<uint8_t, 16>(q4 + size_t(base_r + r) * (K / 2) + kb * 16, esimd::properties{esimd::alignment<16>});
                    esimd::simd<int8_t, 256> a_in;
                    a_in.template select<128, 2>(0) = esimd::simd<int8_t, 128>(pk & uint8_t(0x0F)) - int8_t(8);
                    a_in.template select<128, 2>(1) = esimd::simd<int8_t, 128>(pk >> 4) - int8_t(8);
                    esimd::simd<int32_t, 128> c32 = xmx::dpas<8, 8, int32_t>(b_in, a_in);
                    esimd::simd<float, 128> cf = c32;
                    esimd::simd<float, 8> sw8 = s_w.template select<8, 1>(rb * 8);
                    acc[rb] += cf * (sw8.template replicate_vs_w_hs<8, 1, 16, 0>(0) * s_x.template replicate<8>());
                }
            }
#pragma unroll
            for (int rb = 0; rb < RB; ++rb)
                esimd::slm_block_store<float, 128>(uint32_t(((ks * RB + rb) * 128) * sizeof(float)), acc[rb]);
            esimd::barrier();
            for (int rb = ks; rb < RB; rb += KS) {
                esimd::simd<float, 128> sum = esimd::slm_block_load<float, 128>(uint32_t((rb * 128) * sizeof(float)));
#pragma unroll
                for (int k = 1; k < KS; ++k)
                    sum += esimd::slm_block_load<float, 128>(uint32_t(((k * RB + rb) * 128) * sizeof(float)));
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = r0 + rb * 8 + r;
                    if (row < N) {
                        for (int t = 0; t < M; ++t) y[size_t(t) * ldy + row] = sum[r * 16 + t];
                    }
                }
            }
        });
    });
}

// K-split XMX DPAS W4A8 GEMM with 2D block loads (half the bytes of W8, supports M=2..16!).
template <int RB = 2, int KS = 4>
sycl::event gemm_w4a8_ks2d(sycl::queue& q, const uint8_t* q4, const uint16_t* dT, const ActQ8& a, float* y, int ldy, int N) {
    namespace esimd = sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    namespace xes = sycl::ext::intel::experimental::esimd;
    constexpr int ROWS = RB * 8;
    const int K = a.K, KB = K / 32, M = a.M, Mpad = a.Mpad, TT = Mpad / 16, Np = scales_pad(N);
    const int row_tiles = (N + ROWS - 1) / ROWS;
    const int8_t* xq = a.q;
    const float* xs = a.s;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(size_t(row_tiles) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<ROWS * 16 * KS * sizeof(float)>();
            const int rt = int(it.get_group(0));
            const int ks = int(it.get_local_id(0));
            const int r0 = rt * ROWS;
            esimd::simd<float, 128> acc[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) acc[rb] = 0.f;
            xes::config_2d_mem_access<uint8_t, 16, 8, 1> w_cfg(q4, uint32_t(K / 2 - 1), uint32_t(Np - 1), uint32_t(K / 2 - 1), 0, 0);
            for (int kb = ks; kb < KB; kb += KS) {
                esimd::simd<float, 16> s_x = esimd::block_load<float, 16>(xs + size_t(kb) * Mpad);
                esimd::simd<int8_t, 512> b_in = esimd::block_load<int8_t, 512>(xq + (size_t(kb) * TT) * 512);
                esimd::simd<sycl::half, ROWS> s_wh = esimd::block_load<sycl::half, ROWS>(
                    reinterpret_cast<const sycl::half*>(dT) + size_t(kb) * Np + r0);
                esimd::simd<float, ROWS> s_w = s_wh;
                w_cfg.set_x(uint32_t(kb * 16));
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    w_cfg.set_y(uint32_t(r0 + rb * 8));
                    esimd::simd<uint8_t, 128> pk = xes::lsc_load_2d<uint8_t, 16, 8, 1>(w_cfg);
                    esimd::simd<int8_t, 256> a_in;
                    a_in.template select<128, 2>(0) = esimd::simd<int8_t, 128>(pk & uint8_t(0x0F)) - int8_t(8);
                    a_in.template select<128, 2>(1) = esimd::simd<int8_t, 128>(pk >> 4) - int8_t(8);
                    esimd::simd<int32_t, 128> c32 = xmx::dpas<8, 8, int32_t>(b_in, a_in);
                    esimd::simd<float, 128> cf = c32;
                    esimd::simd<float, 8> sw8 = s_w.template select<8, 1>(rb * 8);
                    acc[rb] += cf * (sw8.template replicate_vs_w_hs<8, 1, 16, 0>(0) * s_x.template replicate<8>());
                }
            }
#pragma unroll
            for (int rb = 0; rb < RB; ++rb)
                esimd::slm_block_store<float, 128>(uint32_t(((ks * RB + rb) * 128) * sizeof(float)), acc[rb]);
            esimd::barrier();
            for (int rb = ks; rb < RB; rb += KS) {
                esimd::simd<float, 128> sum = esimd::slm_block_load<float, 128>(uint32_t((rb * 128) * sizeof(float)));
#pragma unroll
                for (int k = 1; k < KS; ++k)
                    sum += esimd::slm_block_load<float, 128>(uint32_t(((k * RB + rb) * 128) * sizeof(float)));
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = r0 + rb * 8 + r;
                    if (row < N) {
                        for (int t = 0; t < M; ++t) y[size_t(t) * ldy + row] = sum[r * 16 + t];
                    }
                }
            }
        });
    });
}


// 32-byte double-KB 2D-load K-split XMX DPAS W4A8 GEMM (verified +20..+32% faster on Arc Pro B65!).
template <int RB = 2, int KS = 4>
sycl::event gemm_w4a8_ks2d_32(sycl::queue& q, const uint8_t* q4, const uint16_t* dT, const ActQ8& a, float* y, int ldy, int N) {
    namespace esimd = sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    namespace xes = sycl::ext::intel::experimental::esimd;
    constexpr int ROWS = RB * 8;
    const int K = a.K, KB2 = K / 64, M = a.M, Mpad = a.Mpad, TT = Mpad / 16, Np = scales_pad(N);
    const int row_tiles = (N + ROWS - 1) / ROWS;
    const int8_t* xq = a.q;
    const float* xs = a.s;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(size_t(row_tiles) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<ROWS * 16 * KS * sizeof(float)>();
            const int rt = int(it.get_group(0));
            const int ks = int(it.get_local_id(0));
            const int r0 = rt * ROWS;
            esimd::simd<float, 128> acc[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) acc[rb] = 0.f;
            xes::config_2d_mem_access<uint8_t, 32, 8, 1> w_cfg(q4, uint32_t(K / 2 - 1), uint32_t(Np - 1), uint32_t(K / 2 - 1), 0, 0);
            for (int kb2 = ks; kb2 < KB2; kb2 += KS) {
                const int kb0 = kb2 * 2, kb1 = kb0 + 1;
                esimd::simd<float, 16> s_x0 = esimd::block_load<float, 16>(xs + size_t(kb0) * Mpad);
                esimd::simd<float, 16> s_x1 = esimd::block_load<float, 16>(xs + size_t(kb1) * Mpad);
                esimd::simd<int8_t, 512> b0 = esimd::block_load<int8_t, 512>(xq + (size_t(kb0) * TT) * 512);
                esimd::simd<int8_t, 512> b1 = esimd::block_load<int8_t, 512>(xq + (size_t(kb1) * TT) * 512);
                esimd::simd<sycl::half, ROWS> s_wh0 = esimd::block_load<sycl::half, ROWS>(reinterpret_cast<const sycl::half*>(dT) + size_t(kb0) * Np + r0);
                esimd::simd<sycl::half, ROWS> s_wh1 = esimd::block_load<sycl::half, ROWS>(reinterpret_cast<const sycl::half*>(dT) + size_t(kb1) * Np + r0);
                esimd::simd<float, ROWS> s_w0 = s_wh0, s_w1 = s_wh1;
                w_cfg.set_x(uint32_t(kb2 * 32));
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    w_cfg.set_y(uint32_t(r0 + rb * 8));
                    esimd::simd<uint8_t, 256> pk = xes::lsc_load_2d<uint8_t, 32, 8, 1>(w_cfg);
                    esimd::simd<uint8_t, 128> pk0, pk1;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        pk0.template select<16, 1>(r * 16) = pk.template select<16, 1>(r * 32);
                        pk1.template select<16, 1>(r * 16) = pk.template select<16, 1>(r * 32 + 16);
                    }
                    esimd::simd<int8_t, 256> a0, a1;
                    a0.template select<128, 2>(0) = esimd::simd<int8_t, 128>(pk0 & uint8_t(0x0F)) - int8_t(8);
                    a0.template select<128, 2>(1) = esimd::simd<int8_t, 128>(pk0 >> 4) - int8_t(8);
                    a1.template select<128, 2>(0) = esimd::simd<int8_t, 128>(pk1 & uint8_t(0x0F)) - int8_t(8);
                    a1.template select<128, 2>(1) = esimd::simd<int8_t, 128>(pk1 >> 4) - int8_t(8);
                    esimd::simd<float, 128> c0 = xmx::dpas<8, 8, int32_t>(b0, a0);
                    esimd::simd<float, 128> c1 = xmx::dpas<8, 8, int32_t>(b1, a1);
                    esimd::simd<float, 8> sw0 = s_w0.template select<8, 1>(rb * 8);
                    esimd::simd<float, 8> sw1 = s_w1.template select<8, 1>(rb * 8);
                    acc[rb] += c0 * (sw0.template replicate_vs_w_hs<8, 1, 16, 0>(0) * s_x0.template replicate<8>());
                    acc[rb] += c1 * (sw1.template replicate_vs_w_hs<8, 1, 16, 0>(0) * s_x1.template replicate<8>());
                }
            }
#pragma unroll
            for (int rb = 0; rb < RB; ++rb)
                esimd::slm_block_store<float, 128>(uint32_t(((ks * RB + rb) * 128) * sizeof(float)), acc[rb]);
            esimd::barrier();
            for (int rb = ks; rb < RB; rb += KS) {
                esimd::simd<float, 128> sum = esimd::slm_block_load<float, 128>(uint32_t((rb * 128) * sizeof(float)));
#pragma unroll
                for (int k = 1; k < KS; ++k)
                    sum += esimd::slm_block_load<float, 128>(uint32_t(((k * RB + rb) * 128) * sizeof(float)));
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = r0 + rb * 8 + r;
                    if (row < N) {
                        for (int t = 0; t < M; ++t) y[size_t(t) * ldy + row] = sum[r * 16 + t];
                    }
                }
            }
        });
    });
}

}  // namespace nemo::kernels
