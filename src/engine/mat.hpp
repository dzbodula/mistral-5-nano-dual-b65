// Modified 2026 by dzbodula from NemoChonkXe2 (see NOTICE).
// Dense weight matrix on one GPU (BF16, W8, or W4-g32) with B65-tuned GEMV / few-token XMX / batched entry points.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstdlib>

#include "kernels/gemm_fast_esimd.hpp"
#include "kernels/gemm_w8a8_esimd.hpp"
#include "kernels/gemv_bf16_esimd.hpp"
#include "kernels/gemv_mt_esimd.hpp"
#include "kernels/gemv_w8_esimd.hpp"
#include "kernels/lm_fast_esimd.hpp"

namespace nemo {

namespace k = nemo::kernels;

// Kernels rewritten for the B65 (gemm_fast, packed experts); M5_OLD=1 in the environment runs the previous ones for A/B.
inline bool m5_fast() {
    static const bool f = std::getenv("M5_OLD") == nullptr;
    return f;
}

struct Mat {
    const uint16_t* bf16 = nullptr;
    const uint16_t* f16 = nullptr;  // FP16 rows padded to 32 (vision tower, gemm_f16 only)
    const int8_t* qs = nullptr;
    const uint8_t* q4 = nullptr;    // W4-g32 packed nibbles
    const uint8_t* s4 = nullptr;    // W4-g32 as two's complement nibbles, native DPAS operands (output heads, gemm_w4a8_fast; scales in dT)
    const uint16_t* d = nullptr;
    const uint16_t* dT = nullptr;   // W8 scales transposed [K/32][Npad] for XMX DPAS GEMM
    int N = 0, K = 0;

    sycl::event gemv(sycl::queue& q, const float* x, float* y) const {
        if (q4) return k::gemv_w4_mt(q, q4, d, x, K, y, N, N, K, 1);
        if (qs) {
            // Tuned for 20-Xe-core Arc Pro B65 (verified on real hardware: +22%..+67% GB/s)
            if (K == 768 || (K == 2048) || (K == 3072 && N <= 4096))
                return k::gemv_w8<4, 6, 128>(q, qs, d, x, y, N, K);
            if (K % 256 == 0 && (K / 256) % 6 == 0)
                return k::gemv_w8<2, 6, 256>(q, qs, d, x, y, N, K);
            return k::gemv_w8<2, 8>(q, qs, d, x, y, N, K);
        }
        return k::gemv_bf16<4, 8>(q, bf16, x, y, N, K);
    }

    // Few tokens (M <= 6), FP32 activations x [M][K]: weights read once.
    sycl::event mm(sycl::queue& q, const float* x, int M, float* y, int ldy) const {
        if (q4) return k::gemv_w4_mt(q, q4, d, x, K, y, ldy, N, K, M);
        if (qs) return k::gemv_w8_mt(q, qs, d, x, K, y, ldy, N, K, M);
        return k::gemv_bf16_mt(q, bf16, x, K, y, ldy, N, K, M);
    }

    // W4 output head (s4), any M <= 16.
    sycl::event head4(sycl::queue& q, const k::ActQ8& a, float* y, int ldy) const { return k::gemm_w4a8_fast<2, 6, 1>(q, s4, dT, a, y, ldy, N); }

    // Few tokens (2 <= M <= 16) via K-split XMX DPAS (W8 or 32B double-KB W4-g32, tuned on Arc Pro B65!).
    sycl::event mm_xmx(sycl::queue& q, const k::ActQ8& a, float* y, int ldy) const {
        if (q4) {
            if (K == 768) return k::gemm_w4a8_ks1d<2, 4>(q, q4, dT, a, y, ldy, N);
            if (N >= 65536) return k::gemm_w4a8_ks2d_32<2, 4>(q, q4, dT, a, y, ldy, N);
            if (N <= 2048 && K >= 3072) return k::gemm_w4a8_ks2d_32<2, 4>(q, q4, dT, a, y, ldy, N);
            return k::gemm_w4a8_ks2d_32<2, 8>(q, q4, dT, a, y, ldy, N);
        }
        if (m5_fast() && a.Mpad == 16) {
            if (K == 768) return k::gemm_w8a8_fast<2, 6, 2, 0, 2>(q, qs, dT, a, y, ldy, N);
            if (K == 2048) return k::gemm_w8a8_fast<2, 4, 2, 0, 0>(q, qs, dT, a, y, ldy, N);
            if (K >= 6144 && K % 1024 == 0) return k::gemm_w8a8_fast<1, 16, 1, 0, 2>(q, qs, dT, a, y, ldy, N);
            if (K >= 3072 && K % 512 == 0) return k::gemm_w8a8_fast<1, 8, 1, 0, 2>(q, qs, dT, a, y, ldy, N);
        }
        if (K == 768) return k::gemm_w8a8_ks1d<2, 4>(q, qs, dT, a, y, ldy, N);
        if (K >= 3072) return k::gemm_w8a8_ks2d<2, 8>(q, qs, dT, a, y, ldy, N);
        return k::gemm_w8a8_ks2d<2, 4>(q, qs, dT, a, y, ldy, N);
    }

    // Batched: y[t][0..N) (row stride ldy) for the a.M tokens quantized in a. W8 only.
    sycl::event gemm(sycl::queue& q, const k::ActQ8& a, float* y, int ldy) const {
        return k::gemm_w8a8<2, 2>(q, qs, dT, a, y, ldy, N);
    }
};

}  // namespace nemo
