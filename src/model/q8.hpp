// W8 repack (Q8_0-style): int8 weights + one FP16 scale per 32 consecutive inputs.
// Stored as two arrays per matrix: qs [N][K] int8, d [N][K/32] FP16 (as raw uint16 bits).
// 1.0625 bytes per weight. Lossy vs BF16 (rms ~0.3-0.5% per weight), but closer to BF16
// than the reference's online FP8-E4M3 path.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace nemo::q8 {

inline uint16_t f32_to_f16(float f) {  // round to nearest even, no NaN handling needed here
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    x &= 0x7FFFFFFFu;
    if (x >= 0x47800000u) return uint16_t(sign | 0x7C00u);  // overflow -> inf
    if (x < 0x38800000u) {                                  // subnormal / zero
        float a;
        std::memcpy(&a, &x, 4);
        return uint16_t(sign | uint32_t(std::nearbyint(a * 16777216.f)));  // a / 2^-24
    }
    const uint32_t mant = x & 0x7FFFFFu;
    uint32_t h = ((x >> 23) - 112u) << 10 | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return uint16_t(sign | h);
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1F, m = h & 0x3FF;
    float f;
    if (e == 0) {
        f = std::ldexp(float(m), -24);
    } else if (e == 31) {
        f = INFINITY;
    } else {
        const uint32_t x = ((e + 112u) << 23) | (m << 13);
        std::memcpy(&f, &x, 4);
    }
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u |= sign;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Q8Matrix {
    int N = 0, K = 0;
    std::vector<int8_t> qs;
    std::vector<uint16_t> d;
    size_t bytes() const { return qs.size() + d.size() * 2; }
};

// Quantize a BF16 [N][K] matrix (K % 32 == 0).
inline Q8Matrix quantize_bf16(const uint16_t* W, int N, int K, int threads = 16) {
    Q8Matrix m;
    m.N = N;
    m.K = K;
    m.qs.resize(size_t(N) * K);
    m.d.resize(size_t(N) * K / 32);
    auto work = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r)
            for (int b = 0; b < K / 32; ++b) {
                float v[32], amax = 0.f;
                for (int i = 0; i < 32; ++i) {
                    const uint32_t u = uint32_t(W[size_t(r) * K + b * 32 + i]) << 16;
                    std::memcpy(&v[i], &u, 4);
                    amax = std::fmax(amax, std::fabs(v[i]));
                }
                const uint16_t dh = f32_to_f16(amax / 127.f);
                const float dd = f16_to_f32(dh);
                const float inv = dd > 0.f ? 1.f / dd : 0.f;
                m.d[size_t(r) * (K / 32) + b] = dh;
                for (int i = 0; i < 32; ++i) {
                    int q = int(std::nearbyint(v[i] * inv));
                    q = q > 127 ? 127 : (q < -127 ? -127 : q);
                    m.qs[size_t(r) * K + b * 32 + i] = int8_t(q);
                }
            }
    };
    std::vector<std::thread> ts;
    const int per = (N + threads - 1) / threads;
    for (int t = 0; t < threads; ++t) {
        const int r0 = t * per, r1 = std::min(N, r0 + per);
        if (r0 < r1) ts.emplace_back(work, r0, r1);
    }
    for (auto& t : ts) t.join();
    return m;
}

}  // namespace nemo::q8
