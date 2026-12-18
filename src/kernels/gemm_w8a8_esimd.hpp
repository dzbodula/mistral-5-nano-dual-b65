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

}  // namespace nemo::kernels
