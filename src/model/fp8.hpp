// FP8 E4M3 (e4m3fn: bias 7, max 448, subnormal step 2^-9) round-to-nearest-even,
// integer-only so it is exact under fast-math, usable on host and device.
// Used to emulate the reference's FP8 path (vLLM: weights FP8 with the checkpoint's
// 1x32 UE8M0 qscale, activations dynamically quantized per 32-block with UE8M0 scales).
#pragma once

#include <cstdint>
#include <cstring>

namespace nemo::fp8 {

inline uint32_t f2u(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
inline float u2f(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Nearest E4M3 value of v (saturating to +-448), returned as float.
inline float e4m3_round(float v) {
    const uint32_t u0 = f2u(v);
    const uint32_t sign = u0 & 0x80000000u;
    uint32_t a = u0 & 0x7FFFFFFFu;
    if (a >= 0x43E00000u) return u2f(sign | 0x43E00000u);  // |v| >= 448 (or NaN/inf) -> 448
    const int e = int(a >> 23) - 127;
    if (e < -10) return u2f(sign);                           // < 2^-10: rounds to 0
    if (e == -10) return u2f(sign | (a > 0x3A800000u ? 0x3B000000u : 0u));  // (2^-10, 2^-9) -> 2^-9; tie -> 0
    const int drop = 20 + (e < -6 ? -6 - e : 0);             // mantissa bits below the E4M3 grid (<= 23)
    const uint32_t lsb = drop == 23 ? 1u : (a >> drop) & 1u;  // at drop 23 the kept bit is the implicit 1
    const uint32_t half = (1u << (drop - 1)) - 1u + lsb;
    a = (a + half) & ~((1u << drop) - 1u);
    if (a > 0x43E00000u) a = 0x43E00000u;
    return u2f(sign | a);
}

// UE8M0 scale for a block with absolute maximum amax: 2^ceil(log2(max(amax,1e-10)/448)).
inline float ue8m0_scale(float amax) {
    float s = (amax > 1e-10f ? amax : 1e-10f) / 448.f;
    uint32_t u = f2u(s);
    if (u & 0x7FFFFFu) u = (u & 0x7F800000u) + 0x00800000u;  // round up to the next power of two
    return u2f(u);
}

}  // namespace nemo::fp8
