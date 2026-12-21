// MXFP4 half-experts in a DPAS-ready order ("packed"): the weights are operand B (16 output rows x 32 inputs per 256 bytes, one
// 1D load), the tokens are the repeat count. Compared with weights-as-A (which always computes 16 token columns) a token costs one
// DPAS row, the activations of a K block are TOK * 64 bytes, and nothing is transposed. Bit-exact weights, same slot size:
//   w1: [128 tiles of 16 rows] { scale[24][16] u8, w[24][128] u16 }     w2: [48 tiles] { scale[64][16] u8, w[64][128] u16 }
// Word i of a block (j = i / 32, n = (i % 32) / 2, b = i % 2) holds nibbles k = 2j+b, 8+2j+b, 16+2j+b, 24+2j+b of row n.
// Activations: [kb][2][TOK][16] FP16 (halves k < 16 and k >= 16 of the block); the up kernel writes the down kernel's layout as is.
#pragma once
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/sycl.hpp>
#include "kernels/mxfp4_expert_esimd.hpp"

namespace nemo::kernels {

namespace pk {
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
// CP 0: driver default, 1: weights bypass L1, 2: weights bypass L1 and L2 (they are read once per launch)
template <int CP, class T, int N>
SYCL_ESIMD_FUNCTION inline esimd::simd<T, N> loadw(const T* p) {
    using esimd::cache_hint;
    if constexpr (CP == 1) return esimd::block_load<T, N>(p, esimd::properties{esimd::cache_hint_L1<cache_hint::uncached>, esimd::cache_hint_L2<cache_hint::cached>, esimd::alignment<64>});
    else if constexpr (CP == 2) return esimd::block_load<T, N>(p, esimd::properties{esimd::cache_hint_L1<cache_hint::uncached>, esimd::cache_hint_L2<cache_hint::uncached>, esimd::alignment<64>});
    else return esimd::block_load<T, N>(p, esimd::properties{esimd::alignment<64>});
}
template <int CP, class T, int N>
SYCL_ESIMD_FUNCTION inline esimd::simd<T, N> loada(const T* p) {
    using esimd::cache_hint;
    if constexpr (CP == 0) return esimd::block_load<T, N>(p, esimd::properties{esimd::alignment<64>});
    else return esimd::block_load<T, N>(p, esimd::properties{esimd::cache_hint_L1<cache_hint::cached>, esimd::cache_hint_L2<cache_hint::cached>, esimd::alignment<64>});
}
constexpr uint32_t kUpTile = 24 * 16 + 24 * 256, kDownTile = 64 * 16 + 64 * 256, kW2 = 128 * kUpTile;
static_assert(kW2 == 835584 && kW2 + 48 * kDownTile == 1671168);

// C [TOK][16] = A [TOK][32] . W [32][16] for one 256-byte block
template <int RC, int NG>
SYCL_ESIMD_FUNCTION inline esimd::simd<float, RC * NG * 16> block(esimd::simd<int16_t, 128> w, esimd::simd<sycl::half, RC * NG * 32> a) {
    esimd::simd<int16_t, 256> b0, b1;
    const int16_t mask = int16_t(0x8E00);
    b0.template select<128, 1>(0) = ((esimd::simd<int16_t, 128>(w << 12)) >> 3) & mask;
    b0.template select<128, 1>(128) = ((esimd::simd<int16_t, 128>(w << 8)) >> 3) & mask;
    b1.template select<128, 1>(0) = ((esimd::simd<int16_t, 128>(w << 4)) >> 3) & mask;
    b1.template select<128, 1>(128) = (w >> 3) & mask;
    esimd::simd<float, RC * NG * 16> c;
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        esimd::simd<float, RC * 16> t = xmx::dpas<8, RC, float>(b0.template bit_cast_view<sycl::half>().read(), a.template select<RC * 16, 1>(g * RC * 16).read());
        c.template select<RC * 16, 1>(g * RC * 16) =
            xmx::dpas<8, RC, float, float, sycl::half, sycl::half>(t, b1.template bit_cast_view<sycl::half>().read(), a.template select<RC * 16, 1>((NG + g) * RC * 16).read());
    }
    return c;
}
SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> scale16(esimd::simd<uint8_t, 16> s) {
    esimd::simd<uint32_t, 16> e = s;
    esimd::simd<uint32_t, 16> b = (e + 14u) << 23;
    return b.template bit_cast_view<float>().read();
}
}  // namespace pk

// Re-order one half-expert slot (ExpertHalfLayout in src) into the packed order at dst (not in place).
inline sycl::event expert_pack_slot(sycl::queue& q, const uint8_t* src, uint8_t* dst, ExpertHalfLayout L = {}) {
    return q.parallel_for(sycl::range<2>(128 + 48, 64), [=](sycl::id<2> id) {
        const bool up = id[0] < 128;
        const int t = up ? int(id[0]) : int(id[0]) - 128, kb = int(id[1]), KB = up ? 24 : 64;
        if (kb >= KB) return;
        const uint8_t* w = src + (up ? L.w1 : L.w2);
        const uint8_t* s = src + (up ? L.w1_scale : L.w2_scale);
        uint8_t* d = dst + (up ? size_t(t) * pk::kUpTile : pk::kW2 + size_t(t) * pk::kDownTile);
        for (int n = 0; n < 16; ++n) d[kb * 16 + n] = s[size_t(t * 16 + n) * KB + kb];
        uint16_t* o = reinterpret_cast<uint16_t*>(d + KB * 16) + size_t(kb) * 128;
        for (int i = 0; i < 128; ++i) {
            const int j = i / 32, n = (i % 32) / 2, b = i % 2;
            const uint8_t* row = w + size_t(t * 16 + n) * (KB * 16) + kb * 16;
            uint32_t v = 0;
            for (int p = 0; p < 4; ++p) {
                const int k = 8 * p + 2 * j + b;
                v |= uint32_t((row[k / 2] >> (4 * (k & 1))) & 15) << (4 * p);
            }
            o[i] = uint16_t(v);
        }
    });
}

// z [M][ldz] FP32 -> [24][2][TOK][16] FP16, zero rows for m >= M
template <int TOK>
sycl::event expert_pack_act(sycl::queue& q, const float* z, int ldz, int M, sycl::half* zp) {
    return q.parallel_for(sycl::nd_range<1>(48, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        const int c = int(it.get_global_id(0));
        esimd::simd<sycl::half, TOK * 16> o(0.f);
        for (int m = 0; m < M; ++m) {
            esimd::simd<float, 16> v = esimd::block_load<float, 16>(z + size_t(m) * ldz + c * 16, esimd::properties{esimd::alignment<4>});
            o.template select<16, 1>(m * 16) = esimd::simd<sycl::half, 16>(v);
        }
        esimd::block_store<sycl::half, TOK * 16>(zp + size_t(c) * TOK * 16, o, esimd::properties{esimd::alignment<16>});
    });
}

// hidden [u][64][2][TOK][16] FP16. One thread: T tiles of 16 hidden rows over all of K = 768, G 512-byte loads in flight per tile.
template <int RC, int NG, int T, int G, int CP = 0>
sycl::event expert_up_pk(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, int maxU, const sycl::half* zp0, sycl::half* hp, float clamp = 16.f, int u0 = 0, size_t zst = 0) {
    using namespace pk;
    constexpr int TOK = RC * NG, NT = 128 / T;
    static_assert(12 % G == 0);
    return q.parallel_for(sycl::nd_range<1>(size_t(maxU) * NT, 8), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int g = int(it.get_global_id(0)), u = g / NT, t0 = (g % NT) * T;  // u0, zst: experts [u0, u0 + maxU) with their own activations each
        const uint8_t* base = u_slots[u0 + u] + size_t(t0) * kUpTile;
        if (u0 + u >= *u_n) return;
        const sycl::half* zp = zp0 + size_t(u0 + u) * zst;
        esimd::simd<uint8_t, 384> sc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) sc[t] = esimd::block_load<uint8_t, 384>(base + t * kUpTile, esimd::properties{esimd::alignment<64>});
        esimd::simd<float, TOK * 16> acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.f;
#pragma unroll
        for (int c = 0; c < 12; c += G) {
            esimd::simd<int16_t, 256> w[G * T];
#pragma unroll
            for (int i = 0; i < G; ++i)
#pragma unroll
                for (int t = 0; t < T; ++t)
                    w[i * T + t] = loadw<CP, int16_t, 256>(reinterpret_cast<const int16_t*>(base + t * kUpTile + 384) + size_t(c + i) * 256);
#pragma unroll
            for (int i = 0; i < G; ++i)
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int kb = (c + i) * 2 + p;
                    esimd::simd<sycl::half, TOK * 32> a = loada<CP, sycl::half, TOK * 32>(zp + size_t(kb) * TOK * 32);
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        esimd::simd<float, TOK * 16> r = block<RC, NG>(w[i * T + t].template select<128, 1>(p * 128).read(), a);
                        esimd::simd<float, 16> s = scale16(sc[t].template select<16, 1>(kb * 16).read());
                        acc[t] += r * s.template replicate<TOK>();
                    }
                }
        }
        const float k2 = 2.f * 1.4426950408889634f / clamp;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            esimd::simd<float, TOK * 16> e = esimd::exp2(esimd::min(acc[t] * k2, 60.f));
            esimd::simd<float, TOK * 16> a = esimd::max(clamp * (1.f - 2.f / (e + 1.f)), 0.f);
            esimd::simd<sycl::half, TOK * 16> ah = a * a;
            esimd::block_store<sycl::half, TOK * 16>(hp + (size_t(u) * 128 + t0 + t) * TOK * 16, ah, esimd::properties{esimd::alignment<16>});
        }
    });
}

// y_part [u][tok_stride][768] for the tokens in u_mask. KS threads split K = 2048 of T tiles of 16 latent rows.
// With pair (JOBS): row m of expert u goes to y_part row pair[u * TOK + m] if tok[u * TOK + m] >= 0; experts [u0, u0 + maxU).
template <int RC, int NG, int T, int KS, int G, int CP = 0, bool JOBS = false>
sycl::event expert_down_pk(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, const uint32_t* u_mask, int maxU, const sycl::half* hp, int M,
                           int tok_stride, float* y_part, int u0 = 0, const int32_t* tok = nullptr, const int32_t* pair = nullptr) {
    using namespace pk;
    constexpr int TOK = RC * NG, NT = 48 / T, PER = 32 / KS;
    static_assert(PER % G == 0);
    return q.parallel_for(sycl::nd_range<1>(size_t(maxU) * NT * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<KS * T * TOK * 16 * sizeof(float)>();
        const int g = int(it.get_group(0)), ks = int(it.get_local_id(0)), u = g / NT, t0 = (g % NT) * T;
        const uint8_t* base = u_slots[u0 + u] + kW2 + size_t(t0) * kDownTile;
        uint32_t mask = 0;
        if constexpr (!JOBS) mask = u_mask[u];
        if (u0 + u >= *u_n) return;
        const sycl::half* hu = hp + size_t(u) * 128 * TOK * 16;
        constexpr int SB = PER * 32;  // this thread's scale bytes per tile
        esimd::simd<uint8_t, SB> sc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) sc[t] = esimd::block_load<uint8_t, SB>(base + t * kDownTile + ks * SB, esimd::properties{esimd::alignment<16>});
        esimd::simd<float, TOK * 16> acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.f;
#pragma unroll
        for (int c = 0; c < PER; c += G) {
            esimd::simd<int16_t, 256> w[G * T];
#pragma unroll
            for (int i = 0; i < G; ++i)
#pragma unroll
                for (int t = 0; t < T; ++t)
                    w[i * T + t] = loadw<CP, int16_t, 256>(reinterpret_cast<const int16_t*>(base + t * kDownTile + 1024) + size_t(ks * PER + c + i) * 256);
#pragma unroll
            for (int i = 0; i < G; ++i)
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int kl = (c + i) * 2 + p, kb = ks * PER * 2 + kl;
                    esimd::simd<sycl::half, TOK * 32> a = loada<CP, sycl::half, TOK * 32>(hu + size_t(kb) * TOK * 32);
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        esimd::simd<float, TOK * 16> r = block<RC, NG>(w[i * T + t].template select<128, 1>(p * 128).read(), a);
                        esimd::simd<float, 16> s = scale16(sc[t].template select<16, 1>(kl * 16).read());
                        acc[t] += r * s.template replicate<TOK>();
                    }
                }
        }
        if constexpr (KS > 1) {
#pragma unroll
            for (int t = 0; t < T; ++t)
#pragma unroll
                for (int g2 = 0; g2 < NG; ++g2)
                    esimd::slm_block_store<float, RC * 16>(uint32_t(((ks * T + t) * NG + g2) * RC * 64), acc[t].template select<RC * 16, 1>(g2 * RC * 16).read());
            esimd::barrier();
            if (ks) return;
#pragma unroll
            for (int t = 0; t < T; ++t)
#pragma unroll
                for (int j = 1; j < KS; ++j)
#pragma unroll
                    for (int g2 = 0; g2 < NG; ++g2)
                        acc[t].template select<RC * 16, 1>(g2 * RC * 16) += esimd::slm_block_load<float, RC * 16>(uint32_t(((j * T + t) * NG + g2) * RC * 64));
        }
        if constexpr (JOBS) {
            esimd::simd<int32_t, TOK> tk = esimd::block_load<int32_t, TOK>(tok + size_t(u0 + u) * TOK, esimd::properties{esimd::alignment<4>});
            esimd::simd<int32_t, TOK> pr = esimd::block_load<int32_t, TOK>(pair + size_t(u0 + u) * TOK, esimd::properties{esimd::alignment<4>});
            for (int m = 0; m < TOK; ++m) {
                if (int(tk[m]) < 0) break;
                esimd::simd<float, T * 16> o;
#pragma unroll
                for (int t = 0; t < T; ++t) o.template select<16, 1>(t * 16) = acc[t].template select<16, 1>(m * 16);
                esimd::block_store<float, T * 16>(y_part + size_t(int(pr[m])) * kLatent + t0 * 16, o, esimd::properties{esimd::alignment<64>});
            }
            return;
        }
        for (int m = 0; m < M; ++m) {
            if (!(mask & (1u << m))) continue;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                esimd::simd<float, 16> o = acc[t].template select<16, 1>(m * 16);
                esimd::block_store<float, 16>(y_part + (size_t(u) * tok_stride + m) * kLatent + (t0 + t) * 16, o, esimd::properties{esimd::alignment<64>});
            }
        }
    });
}

// One token: y [768] = sum over its E experts of gw[e] * y_part[e][768].
inline sycl::event expert_combine_m1(sycl::queue& q, const float* y_part, const float* gw, int E, float* y) {
    namespace esimd = sycl::ext::intel::esimd;
    constexpr int V = 64;
    return q.parallel_for(sycl::nd_range<1>(size_t(kLatent / V), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int c0 = int(it.get_global_id(0)) * V;
        esimd::simd<float, 16> g = esimd::block_load<float, 16>(gw, esimd::properties{esimd::alignment<16>});
        esimd::simd<float, V> r[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) r[e] = esimd::block_load<float, V>(y_part + size_t(e < E ? e : 0) * kLatent + c0, esimd::properties{esimd::alignment<16>});
        esimd::simd<float, V> acc = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e)
            if (e < E) acc += float(g[e]) * r[e];
        esimd::block_store<float, V>(y + c0, acc, esimd::properties{esimd::alignment<16>});
    });
}

}  // namespace nemo::kernels
