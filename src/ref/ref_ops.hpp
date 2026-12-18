// FP32 CPU reference operators (correctness oracle for the GPU kernels).
// Slow and simple on purpose: double accumulation where cheap, no SIMD tricks.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace nemo::ref {

inline float bf16_to_f32(uint16_t v) {
    uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {  // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return uint16_t(u >> 16);
}

inline float e8m0_to_f32(uint8_t s) { return std::ldexp(1.0f, int(s) - 127); }

inline float e2m1_to_f32(uint8_t code) {
    static const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float v = mag[code & 7];
    return (code & 8) ? -v : v;
}

// relu(c * tanh(x / c))^2
inline float clamped_relu2(float x, float c = 16.f) {
    const float t = c * std::tanh(x / c);
    return t > 0.f ? t * t : 0.f;
}

template <typename F>
void parallel_rows(int64_t rows, F&& f) {
    const unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nt; ++t)
        th.emplace_back([&, t] {
            for (int64_t r = t; r < rows; r += nt) f(r);
        });
    for (auto& x : th) x.join();
}

// y[r] = sum_k W[r,k] * x[k], W row-major BF16 [rows, cols].
inline void gemv_bf16(const uint16_t* W, const float* x, float* y, int64_t rows, int64_t cols) {
    parallel_rows(rows, [&](int64_t r) {
        double acc = 0;
        const uint16_t* w = W + r * cols;
        for (int64_t k = 0; k < cols; ++k) acc += double(bf16_to_f32(w[k])) * x[k];
        y[r] = float(acc);
    });
}

// y[r] = sum_k W[r,k] * x[k], W MXFP4: packed [rows, cols/2] (low nibble = even k), scales [rows, cols/32].
inline void gemv_mxfp4(const uint8_t* packed, const uint8_t* scales, const float* x, float* y, int64_t rows, int64_t cols) {
    parallel_rows(rows, [&](int64_t r) {
        double acc = 0;
        const uint8_t* p = packed + r * (cols / 2);
        const uint8_t* s = scales + r * (cols / 32);
        for (int64_t b = 0; b < cols / 32; ++b) {
            double blk = 0;
            for (int i = 0; i < 16; ++i) {
                const uint8_t byte = p[b * 16 + i];
                blk += double(e2m1_to_f32(byte & 0xF)) * x[b * 32 + 2 * i];
                blk += double(e2m1_to_f32(byte >> 4)) * x[b * 32 + 2 * i + 1];
            }
            acc += blk * e8m0_to_f32(s[b]);
        }
        y[r] = float(acc);
    });
}

}  // namespace nemo::ref
