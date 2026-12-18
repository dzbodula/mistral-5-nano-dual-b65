// Batched 16-bit GEMM on XMX: Y[M][N] = X[M][K] * W[N][K]^T, FP32 accumulation.
// For compute-bound phases where W8A8's int8 activation rounding is too lossy (the vision tower:
// vs llama.cpp's F32 mmproj, W8A8 left 3.1% median token error, BF16 activations 1.2%, FP32
// activations 0.07%; FP16 activations with a per-row power-of-2 scale are used here).
//
// W: 16-bit rows (FP16 by default, from the checkpoint's BF16), zero padded to a multiple of 32
// rows (2D block loads read whole tiles; see gemm_w8a8_esimd.hpp). DPAS operand A = 8 rows x 16 K.
// X: packed by pack_act_f16 into the DPAS operand B (VNNI) layout: for K block kb (16) and token
// tile tt (16 tokens), 256 values at (kb * TT + tt) * 256, ordered [k/2 (8)][token (16)][k%2];
// row t is multiplied by 2^-e_t (absmax <= 2^14, no FP16 overflow) and the epilogue applies 2^e_t.
// Padding tokens are zero. Requirements: K % 16 == 0, K >= 32, ldy % 4 == 0.
#pragma once

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>

#include "kernels/gemm_w8a8_esimd.hpp"  // scales_pad
#include <type_traits>
#include <vector>

namespace nemo::kernels {

struct ActBF16 {
    uint16_t* q = nullptr;
    float* s = nullptr;  // [Mpad] row scale (FP16 path)
    int M = 0, Mpad = 0, K = 0;
    static int pad(int M) { return (M + 15) / 16 * 16; }
    static ActBF16 alloc(sycl::queue& q, int max_m, int max_k) {
        ActBF16 a;
        a.q = sycl::malloc_device<uint16_t>(size_t(pad(max_m)) * max_k, q);
        a.s = sycl::malloc_device<float>(size_t(pad(max_m)), q);
        return a;
    }
    void free(sycl::queue& q) {
        if (this->q) sycl::free(this->q, q);
        if (s) sycl::free(s, q);
    }
};

// FP16 path: one work-group per row; scale row t by 2^-e (e = max(0, exponent(absmax) - 14)).
inline sycl::event pack_act_f16(sycl::queue& q, const float* x, int ldx, int M, int K, ActBF16& a) {
    a.M = M;
    a.Mpad = ActBF16::pad(M);
    a.K = K;
    const int TT = a.Mpad / 16;
    uint16_t* o = a.q;
    float* so = a.s;
    constexpr int WG = 256;
    return q.parallel_for(sycl::nd_range<1>(size_t(a.Mpad) * WG, WG), [=](sycl::nd_item<1> it) {
        const int t = int(it.get_group(0)), l = int(it.get_local_id(0));
        const float* row = x + size_t(t) * ldx;
        float am = 0.f;
        if (t < M)
            for (int k = l; k < K; k += WG) am = sycl::fmax(am, sycl::fabs(row[k]));
        am = sycl::reduce_over_group(it.get_group(), am, sycl::maximum<float>());
        int e = 0;
        if (am > 16384.f) e = sycl::ilogb(am) - 13;
        const float inv = sycl::ldexp(1.f, -e);
        if (l == 0) so[t] = sycl::ldexp(1.f, e);
        for (int k = 2 * l; k < K; k += 2 * WG) {
            const float v0 = t < M ? row[k] * inv : 0.f, v1 = t < M ? row[k + 1] * inv : 0.f;
            const int kb = k / 16, kp = (k % 16) / 2;
            const uint32_t packed = uint32_t(sycl::bit_cast<uint16_t>(sycl::half(v0))) | (uint32_t(sycl::bit_cast<uint16_t>(sycl::half(v1))) << 16);
            *reinterpret_cast<uint32_t*>(o + (size_t(kb) * TT + t / 16) * 256 + (kp * 16 + t % 16) * 2) = packed;
        }
    });
}

inline uint16_t bf16_rne(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// x [M][ldx] FP32 (first K columns) -> a (BF16, operand-B layout). Sets a.M/Mpad/K.
inline sycl::event pack_act_bf16(sycl::queue& q, const float* x, int ldx, int M, int K, ActBF16& a) {
    a.M = M;
    a.Mpad = ActBF16::pad(M);
    a.K = K;
    const int Mpad = a.Mpad, TT = Mpad / 16;
    uint16_t* o = a.q;
    return q.parallel_for(sycl::range<2>(size_t(K / 2), size_t(Mpad)), [=](sycl::id<2> id) {
        const int k = int(id[0]) * 2, t = int(id[1]);
        float v0 = 0.f, v1 = 0.f;
        if (t < M) {
            v0 = x[size_t(t) * ldx + k];
            v1 = x[size_t(t) * ldx + k + 1];
        }
        const int kb = k / 16, kp = (k % 16) / 2;
        const uint32_t packed = uint32_t(bf16_rne(v0)) | (uint32_t(bf16_rne(v1)) << 16);
        *reinterpret_cast<uint32_t*>(o + (size_t(kb) * TT + t / 16) * 256 + (kp * 16 + t % 16) * 2) = packed;
    });
}

// y [M][ldy] FP32: rows t < M, columns [0, N). W has scales_pad(N) rows (zero padded).
template <int RB = 4, int TB = 2, bool F16 = false>
sycl::event gemm_bf16(sycl::queue& q, const uint16_t* W, const ActBF16& a, float* y, int ldy, int N) {
    constexpr int ROWS = RB * 8;
    const int K = a.K, KB = K / 16, M = a.M, TT = a.Mpad / 16;
    const int Np = (N + 31) / 32 * 32;
    const int row_tiles = (N + ROWS - 1) / ROWS;
    const int tok_tiles = (TT + TB - 1) / TB;
    const uint16_t* xb = a.q;
    const float* xs = a.s;
    constexpr int WG = 8;
    const int total = row_tiles * tok_tiles;
    const size_t groups = size_t(total + WG - 1) / WG;
    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;
    syclex::properties props{intelex::grf_size<256>};
    return q.submit([&](sycl::handler& h) {
        syclex::nd_launch(h, syclex::launch_config(sycl::nd_range<1>(groups * WG, WG), props), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace esimd = sycl::ext::intel::esimd;
            namespace xmx = sycl::ext::intel::esimd::xmx;
            using bf16 = std::conditional_t<F16, sycl::half, sycl::ext::oneapi::bfloat16>;
            const int tid = int(it.get_global_id(0));
            if (tid >= total) return;
            const int n0 = (tid / tok_tiles) * ROWS;
            const int tt0 = (tid % tok_tiles) * TB;
            esimd::simd<float, 128> acc[RB][TB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb)
#pragma unroll
                for (int tb = 0; tb < TB; ++tb) acc[rb][tb] = 0.f;
            for (int kb = 0; kb < KB; ++kb) {
                esimd::simd<uint16_t, 256> B[TB];
#pragma unroll
                for (int tb = 0; tb < TB; ++tb) {
                    const int tt = tt0 + tb < TT ? tt0 + tb : TT - 1;
                    B[tb] = esimd::block_load<uint16_t, 256>(xb + (size_t(kb) * TT + tt) * 256, esimd::properties{esimd::alignment<64>});
                }
                esimd::simd<uint16_t, ROWS * 16> Wt = esimd::load_2d<uint16_t, 16, ROWS>(
                    W, unsigned(2 * K - 1), unsigned(Np - 1), unsigned(2 * K - 1), kb * 16, n0);
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    esimd::simd<uint16_t, 128> A = Wt.template select<128, 1>(rb * 128);
#pragma unroll
                    for (int tb = 0; tb < TB; ++tb)
                        acc[rb][tb] = xmx::dpas<8, 8, float, float, bf16, bf16>(
                            acc[rb][tb], esimd::simd<bf16, 256>(B[tb].template bit_cast_view<bf16>()),
                            esimd::simd<bf16, 128>(A.template bit_cast_view<bf16>()));
                }
            }
#pragma unroll
            for (int tb = 0; tb < TB; ++tb) {
#pragma unroll
                for (int t = 0; t < 16; ++t) {
                    const int tok = (tt0 + tb) * 16 + t;
                    if (tok >= M) continue;
                    esimd::simd<float, ROWS> out;
#pragma unroll
                    for (int rb = 0; rb < RB; ++rb) out.template select<8, 1>(rb * 8) = acc[rb][tb].template select<8, 16>(t);
                    if constexpr (F16) out *= xs[tok];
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

}  // namespace nemo::kernels

namespace nemo::kernels {
// W8-free 16-bit GEMM with FP16 weights and row-scaled FP16 activations (see top).
template <int RB = 4, int TB = 2>
sycl::event gemm_f16(sycl::queue& q, const uint16_t* W, const ActBF16& a, float* y, int ldy, int N) {
    return gemm_bf16<RB, TB, true>(q, W, a, y, ldy, N);
}
// Small-batch W8 GEMM with FP16 activations (multi-session decode, M <= 16): Y[M][N] = X . W^T.
// W8 weights (int8 qs [N][K] + transposed FP16 scales dT, as gemm_w8a8) are converted to FP16 in
// registers (exact for |q| <= 127); activations come from pack_act_f16 (row-scaled FP16, one token
// tile); FP16 DPAS with FP32 accumulation, weight scale per 32-block applied per block, row scale at
// the store. Split-K over S threads like gemm_w8a8_sk. Near-FP32-activation numerics (int8
// activations add ~0.5% per output), so a session's results barely depend on the batch size.
template <int RB = 2, int S = 8>
sycl::event gemm_w8f16_sk(sycl::queue& q, const int8_t* qs, const uint16_t* dT, const ActBF16& a, float* y, int ldy, int N) {
    constexpr int ROWS = RB * 8, E = RB * 128, EP = E / S;
    static_assert(E % S == 0, "split");
    const int K = a.K, KB = K / 32, M = a.M, Np = scales_pad(N);
    const int row_tiles = (N + ROWS - 1) / ROWS;
    const uint16_t* xq = a.q;
    const float* xs = a.s;
    return q.submit([&](sycl::handler& h) {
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
                const esimd::simd<sycl::half, 256> B0 = esimd::block_load<sycl::half, 256>(
                    reinterpret_cast<const sycl::half*>(xq) + size_t(2 * kb) * 256, esimd::properties{esimd::alignment<64>});
                const esimd::simd<sycl::half, 256> B1 = esimd::block_load<sycl::half, 256>(
                    reinterpret_cast<const sycl::half*>(xq) + size_t(2 * kb + 1) * 256, esimd::properties{esimd::alignment<64>});
                esimd::simd<int8_t, ROWS * 32> Wt = esimd::load_2d<int8_t, 32, ROWS>(qs, unsigned(K - 1), unsigned(N - 1), unsigned(K - 1), kb * 32, n0);
                const esimd::simd<sycl::half, ROWS> swh = esimd::block_load<sycl::half, ROWS>(
                    reinterpret_cast<const sycl::half*>(dT) + size_t(kb) * Np + n0, esimd::properties{esimd::alignment<16>});
                esimd::simd<float, ROWS> sw = swh;
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    auto w2 = Wt.template bit_cast_view<int8_t, ROWS, 32>();
                    const esimd::simd<int8_t, 128> a0 = w2.template select<8, 1, 16, 1>(rb * 8, 0);
                    const esimd::simd<int8_t, 128> a1 = w2.template select<8, 1, 16, 1>(rb * 8, 16);
                    const esimd::simd<sycl::half, 128> A0 = a0, A1 = a1;
                    esimd::simd<float, 128> C = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(esimd::simd<float, 128>(0.f), B0, A0);
                    C = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(C, B1, A1);
#pragma unroll
                    for (int r = 0; r < 8; ++r) acc[rb].template select<16, 1>(r * 16) += C.template select<16, 1>(r * 16) * float(sw[rb * 8 + r]);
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
                if (t < M && row < N) y[size_t(t) * ldy + row] = v[i] * xs[t];
            }
        });
    });
}

}  // namespace nemo::kernels
