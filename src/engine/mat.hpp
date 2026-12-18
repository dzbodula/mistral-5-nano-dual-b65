// Dense weight matrix on one GPU (BF16 or W8) with its GEMV / few-token / batched entry points.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

#include "kernels/gemm_w8a8_esimd.hpp"
#include "kernels/gemv_bf16_esimd.hpp"
#include "kernels/gemv_mt_esimd.hpp"
#include "kernels/gemv_w8_esimd.hpp"

namespace nemo {

namespace k = nemo::kernels;

// A dense weight matrix on one GPU, BF16 or W8.
struct Mat {
    const uint16_t* bf16 = nullptr;
    const uint16_t* f16 = nullptr;  // FP16 rows padded to 32 (vision tower, gemm_f16 only)
    const int8_t* qs = nullptr;
    const uint16_t* d = nullptr;
    const uint16_t* dT = nullptr;  // W8 scales transposed [K/32][Npad] for the batched GEMM
    int N = 0, K = 0;
    sycl::event gemv(sycl::queue& q, const float* x, float* y) const {
        if (qs) return k::gemv_w8<2, 8>(q, qs, d, x, y, N, K);
        return k::gemv_bf16<4, 8>(q, bf16, x, y, N, K);
    }
    // Few tokens (M <= 4), FP32 activations x [M][K]: weights read once, decode-like numerics.
    sycl::event mm(sycl::queue& q, const float* x, int M, float* y, int ldy) const {
        if (qs) return k::gemv_w8_mt(q, qs, d, x, K, y, ldy, N, K, M);
        return k::gemv_bf16_mt(q, bf16, x, K, y, ldy, N, K, M);
    }
    // Batched: y[t][0..N) (row stride ldy) for the a.M tokens quantized in a. W8 only.
    sycl::event gemm(sycl::queue& q, const k::ActQ8& a, float* y, int ldy) const {
        return k::gemm_w8a8<2, 2>(q, qs, dT, a, y, ldy, N);
    }
};

}  // namespace nemo
