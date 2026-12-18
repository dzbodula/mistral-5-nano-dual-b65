// Routed-expert FFN for batch-1 decode, MXFP4 weights dequantized in registers.
//
// Each expert slot is the on-disk byte image (see ExpertLayout):
//   w1 [4096 x 768] MXFP4 (packed 4096x384, scales 4096x24)  : latent 768 -> 4096
//   w2 [768 x 4096] MXFP4 (packed 768x2048, scales 768x128)  : 4096 -> 768
// slots[e] may point to VRAM (expert cache hit) or to pinned host USM (zero-copy
// cold read over PCIe): the kernels do not care.
//
// Stage 1: h[e][j] = act( sum_k w1_e[j,k] z[k] ),  act(x) = relu(16 tanh(x/16))^2
// Stage 2: y[i]    = sum_e gate[e] * sum_j w2_e[i,j] h[e][j]
//
// MXFP4 decode trick: an E2M1 code c (sign bit 3, magnitude bits 0-2) placed as
// FP16 bits ((c&7)<<9)|((c&8)<<12) equals value(c) * 2^-14 exactly (including the
// 0.5 subnormal), so the block scale 2^(s-127) is applied as 2^(s-127+14).
#pragma once

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>

namespace nemo::kernels {

struct ExpertSlotLayout {
    uint32_t w1 = 0, w1_scale = 1572864, w2 = 1671168, w2_scale = 3244032;
};
constexpr int kLatent = 768;
constexpr int kExpertHidden = 4096;

namespace detail {
namespace esimd = sycl::ext::intel::esimd;

// Dot of 128 MXFP4 values (64 packed bytes, 4 scale bytes) with 128 FP32 activations.
// Returns per-lane partial products (64 lanes) already multiplied by the block scales.
ESIMD_INLINE esimd::simd<float, 64> mxfp4_dot128(esimd::simd<uint8_t, 64> packed, esimd::simd<uint8_t, 4> sc8,
                                                 esimd::simd<float, 128> xv) {
    esimd::simd<uint16_t, 64> b = packed;
    esimd::simd<uint16_t, 64> lo = ((b & 0x7) << 9) | ((b & 0x8) << 12);
    esimd::simd<uint16_t, 64> hi = (((b >> 4) & 0x7) << 9) | (((b >> 4) & 0x8) << 12);
    esimd::simd<float, 64> flo = lo.template bit_cast_view<sycl::half>().read();
    esimd::simd<float, 64> fhi = hi.template bit_cast_view<sycl::half>().read();
    esimd::simd<float, 64> xe = xv.template select<64, 2>(0);
    esimd::simd<float, 64> xo = xv.template select<64, 2>(1);
    esimd::simd<float, 64> prod = flo * xe + fhi * xo;  // lanes 16j..16j+15 belong to block j
    esimd::simd<uint32_t, 4> s32 = sc8;
    s32 = (s32 + 14) << 23;  // 2^(s-127) * 2^14 as FP32 bits
    esimd::simd<float, 4> scf = s32.template bit_cast_view<float>().read();
    esimd::simd<float, 64> scv = scf.template replicate_vs_w_hs<4, 1, 16, 0>(0);
    return prod * scv;
}

ESIMD_INLINE float clamped_relu2(float v) {
    // relu(16 tanh(v/16))^2 with tanh(a) = 1 - 2/(exp(2a)+1)
    const float a = v * (1.0f / 16.0f);
    const float e = esimd::exp(esimd::simd<float, 1>(2.0f * a))[0];
    const float t = 16.0f * (1.0f - 2.0f / (e + 1.0f));
    return t > 0.f ? t * t : 0.f;
}

// v2: NB packed bytes (2*NB values) per call, products in FP16 (2x ALU rate on Xe2),
// block scales applied in FP32. Precision: activations rounded to FP16 (rel 2^-11),
// still far tighter than the reference's FP8 activation quantization.
template <int NB>
ESIMD_INLINE esimd::simd<float, NB> mxfp4_dot_h(esimd::simd<uint8_t, NB> packed, esimd::simd<uint8_t, NB / 16> sc8,
                                                esimd::simd<sycl::half, 2 * NB> xh) {
    esimd::simd<uint16_t, NB> b = packed;
    esimd::simd<uint16_t, NB> lo = ((b & 0x7) << 9) | ((b & 0x8) << 12);
    esimd::simd<uint16_t, NB> hi = ((b & 0x70) << 5) | ((b & 0x80) << 8);
    esimd::simd<sycl::half, NB> ph = lo.template bit_cast_view<sycl::half>().read() * xh.template select<NB, 2>(0) +
                                     hi.template bit_cast_view<sycl::half>().read() * xh.template select<NB, 2>(1);
    esimd::simd<float, NB> pf = ph;
    esimd::simd<uint32_t, NB / 16> s32 = sc8;
    s32 = (s32 + 14) << 23;
    esimd::simd<float, NB / 16> scf = s32.template bit_cast_view<float>().read();
    return pf * scf.template replicate_vs_w_hs<NB / 16, 1, 16, 0>(0);
}

// v3 decode: 32-bit lanes (4 packed bytes) produce 2 FP16 weights per op. Same per-byte FP16
// pairing as mxfp4_dot_h; returns NB/2 partial sums (lanes 8j..8j+7 belong to block j).
template <int NB>
ESIMD_INLINE esimd::simd<float, NB / 2> mxfp4_dot_h32(esimd::simd<uint8_t, NB> packed, esimd::simd<uint8_t, NB / 16> sc8,
                                                       esimd::simd<sycl::half, 2 * NB> xh) {
    const esimd::simd<uint32_t, NB / 4> w = packed.template bit_cast_view<uint32_t>().read();
    const esimd::simd<uint32_t, NB / 4> w8 = w >> 8;
    esimd::simd<uint32_t, NB / 4> lo02 = ((w & 0x00070007u) << 9) | ((w & 0x00080008u) << 12);
    esimd::simd<uint32_t, NB / 4> hi02 = ((w & 0x00700070u) << 5) | ((w & 0x00800080u) << 8);
    esimd::simd<uint32_t, NB / 4> lo13 = ((w8 & 0x00070007u) << 9) | ((w8 & 0x00080008u) << 12);
    esimd::simd<uint32_t, NB / 4> hi13 = ((w8 & 0x00700070u) << 5) | ((w8 & 0x00800080u) << 8);
    // half lane k of lo02/hi02/lo13/hi13 <-> x[4k], x[4k+1], x[4k+2], x[4k+3]
    esimd::simd<sycl::half, NB / 2> pa = lo02.template bit_cast_view<sycl::half>().read() * xh.template select<NB / 2, 4>(0) +
                                         hi02.template bit_cast_view<sycl::half>().read() * xh.template select<NB / 2, 4>(1);
    esimd::simd<sycl::half, NB / 2> pb = lo13.template bit_cast_view<sycl::half>().read() * xh.template select<NB / 2, 4>(2) +
                                         hi13.template bit_cast_view<sycl::half>().read() * xh.template select<NB / 2, 4>(3);
    esimd::simd<float, NB / 2> pf = esimd::simd<float, NB / 2>(pa) + esimd::simd<float, NB / 2>(pb);
    esimd::simd<uint32_t, NB / 16> s32 = sc8;
    s32 = (s32 + 14) << 23;
    esimd::simd<float, NB / 16> scf = s32.template bit_cast_view<float>().read();
    return pf * scf.template replicate_vs_w_hs<NB / 16, 1, 8, 0>(0);
}

// Bandwidth probe only (wrong math): no nibble decode.
template <int NB>
ESIMD_INLINE esimd::simd<float, NB> mxfp4_fake(esimd::simd<uint8_t, NB> packed, esimd::simd<sycl::half, 2 * NB> xh) {
    esimd::simd<sycl::half, NB> w = packed;
    esimd::simd<sycl::half, NB> ph = w * xh.template select<NB, 2>(0);
    return esimd::simd<float, NB>(ph);
}

}  // namespace detail

// ---- v2 kernels ------------------------------------------------------------

// Stage 1 v2: z FP32 [768]; h written as FP16 [E][4096] for stage 2.
template <int ROWS = 4>
sycl::event expert_up_mxfp4_v2(sycl::queue& q, const uint8_t* const* slots, int n_experts, const float* z, sycl::half* h,
                               ExpertSlotLayout L = {}, const std::vector<sycl::event>& deps = {}) {
    constexpr int K = kLatent, N = kExpertHidden;
    const int groups_per_expert = N / ROWS;
    return q.submit([&](sycl::handler& cgh) {
        cgh.depends_on(deps);
        cgh.parallel_for(sycl::nd_range<1>(size_t(groups_per_expert) * n_experts, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace esimd = sycl::ext::intel::esimd;
            const int gid = int(it.get_global_id(0));
            const int e = gid / groups_per_expert;
            const int r0 = (gid % groups_per_expert) * ROWS;
            const uint8_t* slot = slots[e];
            const uint8_t* wp = slot + L.w1 + size_t(r0) * (K / 2);
            const uint8_t* ws = slot + L.w1_scale + size_t(r0) * (K / 32);
            // Whole latent vector in registers as FP16 (768 halves = 24 GRFs).
            esimd::simd<sycl::half, K> xh;
#pragma unroll
            for (int c = 0; c < K / 256; ++c)
                xh.template select<256, 1>(c * 256) =
                    esimd::block_load<float, 256>(z + c * 256, esimd::properties{esimd::alignment<16>});
            // Scales of all ROWS rows are contiguous: ROWS*24 bytes.
            esimd::simd<uint8_t, ROWS * 24> sc = esimd::block_load<uint8_t, ROWS * 24>(ws, esimd::properties{esimd::alignment<16>});
            esimd::simd<float, ROWS> out;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                esimd::simd<float, 128> acc = 0.f;
#pragma unroll
                for (int c = 0; c < K / 256; ++c) {
                    const esimd::simd<uint8_t, 128> p = esimd::block_load<uint8_t, 128>(
                        wp + r * (K / 2) + c * 128, esimd::properties{esimd::alignment<16>});
                    acc += detail::mxfp4_dot_h<128>(p, sc.template select<8, 1>(r * 24 + c * 8),
                                                    xh.template select<256, 1>(c * 256));
                }
                out[r] = detail::clamped_relu2(esimd::reduce<float>(acc, std::plus<>()));
            }
            esimd::simd<sycl::half, ROWS> outh = out;
            esimd::block_store<sycl::half, ROWS>(h + size_t(e) * N + r0, outh);
        });
    });
}

// Stage 2 v2: h FP16 [E][4096]. One thread per (ROWS rows, expert); SLM reduction over experts.
template <int ROWS = 2, int MAXE = 16>
sycl::event expert_down_mxfp4_v2(sycl::queue& q, const uint8_t* const* slots, int n_experts, const sycl::half* h,
                                 const float* gate, float* y, ExpertSlotLayout L = {}, const std::vector<sycl::event>& deps = {}) {
    constexpr int K = kExpertHidden, N = kLatent;
    const int groups = N / ROWS;
    return q.submit([&](sycl::handler& cgh) {
        cgh.depends_on(deps);
        cgh.parallel_for(sycl::nd_range<1>(size_t(groups) * n_experts, size_t(n_experts)), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace esimd = sycl::ext::intel::esimd;
            esimd::slm_init<ROWS * MAXE * sizeof(float)>();
            const int e = int(it.get_local_id(0));
            const int r0 = int(it.get_group(0)) * ROWS;
            const uint8_t* slot = slots[e];
            const uint8_t* wp = slot + L.w2 + size_t(r0) * (K / 2);
            const uint8_t* ws = slot + L.w2_scale + size_t(r0) * (K / 32);
            const sycl::half* he = h + size_t(e) * K;
            esimd::simd<float, 128> acc[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
            const int nc = slot ? K / 256 : 0;  // null slot = CPU-computed expert: contributes 0
#pragma unroll 2
            for (int c = 0; c < nc; ++c) {
                const esimd::simd<sycl::half, 256> xh = esimd::block_load<sycl::half, 256>(he + c * 256, esimd::properties{esimd::alignment<16>});
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const esimd::simd<uint8_t, 128> p = esimd::block_load<uint8_t, 128>(
                        wp + r * (K / 2) + c * 128, esimd::properties{esimd::alignment<16>});
                    const esimd::simd<uint8_t, 8> s = esimd::block_load<uint8_t, 8>(
                        ws + r * (K / 32) + c * 8, esimd::properties{esimd::alignment<8>});
                    acc[r] += detail::mxfp4_dot_h<128>(p, s, xh);
                }
            }
            const float g = gate[e];
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
                esimd::slm_scalar_store<float>(uint32_t((r * MAXE + e) * sizeof(float)), g * esimd::reduce<float>(acc[r], std::plus<>()));
            esimd::barrier();
            if (e == 0) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    esimd::simd<float, MAXE> v = esimd::slm_block_load<float, MAXE>(uint32_t(r * MAXE * sizeof(float)));
                    float s = 0.f;
                    for (int k = 0; k < n_experts; ++k) s += v[k];
                    y[r0 + r] = s;
                }
            }
        });
    });
}

// ---- v3 kernels: K split over S threads of a work-group, R rows per thread ----------
// v2 re-reads the whole input vector per thread (3 KB z per 1.5 KB of up weights, 8 KB h per
// 8 KB of down weights); here each thread reads only its K/S slice of it.

// Up v3: thread (expert e, R-row block, split s); work-group = the S splits of one row block.
template <int R = 8, int S = 3, int D32 = 0>
sycl::event expert_up_mxfp4_v3(sycl::queue& q, const uint8_t* const* slots, int n_experts, const float* z, sycl::half* h,
                               ExpertSlotLayout L = {}, const std::vector<sycl::event>& deps = {}) {
    constexpr int K = kLatent, N = kExpertHidden, KS = K / S;
    static_assert(K % S == 0 && KS % 256 == 0, "split must be a multiple of 256");
    const int blocks = N / R;
    return q.submit([&](sycl::handler& cgh) {
        cgh.depends_on(deps);
        cgh.parallel_for(sycl::nd_range<1>(size_t(blocks) * n_experts * S, S), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace esimd = sycl::ext::intel::esimd;
            esimd::slm_init<R * S * sizeof(float)>();
            const int g = int(it.get_group(0));
            const int sidx = int(it.get_local_id(0));
            const int e = g / blocks;
            const int r0 = (g % blocks) * R;
            const uint8_t* slot = slots[e];
            if (!slot) return;  // CPU-computed expert (whole work-group exits together)
            const uint8_t* wp = slot + L.w1 + size_t(r0) * (K / 2) + sidx * (KS / 2);
            const uint8_t* ws = slot + L.w1_scale + size_t(r0) * (K / 32);
            esimd::simd<sycl::half, KS> xh;
#pragma unroll
            for (int c = 0; c < KS / 256; ++c)
                xh.template select<256, 1>(c * 256) =
                    esimd::block_load<float, 256>(z + sidx * KS + c * 256, esimd::properties{esimd::alignment<16>});
            esimd::simd<uint8_t, R * 24> sc = esimd::block_load<uint8_t, R * 24>(ws, esimd::properties{esimd::alignment<16>});
            esimd::simd<float, R> part;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                esimd::simd<float, D32 == 1 ? 64 : 128> acc = 0.f;
#pragma unroll
                for (int c = 0; c < KS / 256; ++c) {
                    const esimd::simd<uint8_t, 128> p =
                        esimd::block_load<uint8_t, 128>(wp + r * (K / 2) + c * 128, esimd::properties{esimd::alignment<16>});
                    if constexpr (D32 == 2)
                        acc += detail::mxfp4_fake<128>(p, xh.template select<256, 1>(c * 256));
                    else if constexpr (D32 == 1)
                        acc += detail::mxfp4_dot_h32<128>(p, sc.template select<8, 1>(r * 24 + sidx * (KS / 32) + c * 8),
                                                          xh.template select<256, 1>(c * 256));
                    else
                        acc += detail::mxfp4_dot_h<128>(p, sc.template select<8, 1>(r * 24 + sidx * (KS / 32) + c * 8),
                                                        xh.template select<256, 1>(c * 256));
                }
                part[r] = esimd::reduce<float>(acc, std::plus<>());
            }
            if constexpr (S == 1) {
                esimd::simd<float, R> out;
#pragma unroll
                for (int r = 0; r < R; ++r) out[r] = detail::clamped_relu2(part[r]);
                esimd::simd<sycl::half, R> outh = out;
                esimd::block_store<sycl::half, R>(h + size_t(e) * N + r0, outh);
            } else {
                esimd::slm_block_store<float, R>(uint32_t(sidx * R * sizeof(float)), part);
                esimd::barrier();
                if (sidx == 0) {
                    esimd::simd<float, R> sum = part;
#pragma unroll
                    for (int k = 1; k < S; ++k) sum += esimd::slm_block_load<float, R>(uint32_t(k * R * sizeof(float)));
                    esimd::simd<float, R> out;
#pragma unroll
                    for (int r = 0; r < R; ++r) out[r] = detail::clamped_relu2(sum[r]);
                    esimd::simd<sycl::half, R> outh = out;
                    esimd::block_store<sycl::half, R>(h + size_t(e) * N + r0, outh);
                }
            }
        });
    });
}

// Down v3: thread (expert e, split s) of an R-row block; work-group = all n_experts * S threads
// of the block; SLM reduction over experts and splits.
template <int R = 4, int S = 4, int D32 = 0, int MAXE = 16>
sycl::event expert_down_mxfp4_v3(sycl::queue& q, const uint8_t* const* slots, int n_experts, const sycl::half* h,
                                 const float* gate, float* y, ExpertSlotLayout L = {}, const std::vector<sycl::event>& deps = {}) {
    constexpr int K = kExpertHidden, N = kLatent, KS = K / S;
    static_assert(KS % 256 == 0, "split must be a multiple of 256");
    const int groups = N / R;
    return q.submit([&](sycl::handler& cgh) {
        cgh.depends_on(deps);
        cgh.parallel_for(sycl::nd_range<1>(size_t(groups) * n_experts * S, size_t(n_experts) * S), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace esimd = sycl::ext::intel::esimd;
            constexpr int W = MAXE * S;
            esimd::slm_init<R * W * sizeof(float)>();
            const int lid = int(it.get_local_id(0));
            const int e = lid / S, sidx = lid % S;
            const int r0 = int(it.get_group(0)) * R;
            const uint8_t* slot = slots[e];
            const uint8_t* wp = slot + L.w2 + size_t(r0) * (K / 2) + sidx * (KS / 2);
            const uint8_t* ws = slot + L.w2_scale + size_t(r0) * (K / 32) + sidx * (KS / 32);
            const sycl::half* he = h + size_t(e) * K + sidx * KS;
            esimd::simd<float, D32 == 1 ? 64 : 128> acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll
            for (int c = 0; c < KS / 256; ++c) {
                const esimd::simd<sycl::half, 256> xh = esimd::block_load<sycl::half, 256>(he + c * 256, esimd::properties{esimd::alignment<16>});
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const esimd::simd<uint8_t, 128> p =
                        esimd::block_load<uint8_t, 128>(wp + r * (K / 2) + c * 128, esimd::properties{esimd::alignment<16>});
                    const esimd::simd<uint8_t, 8> sv =
                        esimd::block_load<uint8_t, 8>(ws + r * (K / 32) + c * 8, esimd::properties{esimd::alignment<8>});
                    if constexpr (D32 == 2)
                        acc[r] += detail::mxfp4_fake<128>(p, xh) + esimd::simd<float, 128>(sv[0]);
                    else if constexpr (D32 == 1)
                        acc[r] += detail::mxfp4_dot_h32<128>(p, sv, xh);
                    else
                        acc[r] += detail::mxfp4_dot_h<128>(p, sv, xh);
                }
            }
            const float g = gate[e];
#pragma unroll
            for (int r = 0; r < R; ++r)
                esimd::slm_scalar_store<float>(uint32_t((r * W + lid) * sizeof(float)), g * esimd::reduce<float>(acc[r], std::plus<>()));
            esimd::barrier();
            if (lid < R) {
                const int nt = n_experts * S;
                esimd::simd<float, W> v = esimd::slm_block_load<float, W>(uint32_t(lid * W * sizeof(float)));
                float s2 = 0.f;
                for (int k = 0; k < nt; ++k) s2 += v[k];
                y[r0 + lid] = s2;
            }
        });
    });
}

// ---- multi-token (M <= 4) kernels over the unique experts of the tokens ----------
// Speculative verification: tokens often share experts; each unique expert's weights are
// read once for every token routed to it. Same arithmetic as the v2 kernels per token.
constexpr int kMtTok = 4, kMtMaxU = kMtTok * 10;

// ids/gw/slots: per token rows of 16 (first E used). Writes the unique experts (first-seen
// order): u_slots[u], u_g[u][m] = gate of token m (0 = not routed), *u_n.
inline sycl::event expert_dedupe(sycl::queue& q, const int32_t* ids, const float* gw, const uint8_t* const* slots, int M, int E,
                                 const uint8_t** u_slots, float* u_g, int32_t* u_n) {
    return q.single_task([=]() {
        int n = 0;
        int uid[kMtMaxU];
        for (int i = 0; i < kMtMaxU * kMtTok; ++i) u_g[i] = 0.f;
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < E; ++k) {
                const int e = ids[m * 16 + k];
                int u = 0;
                while (u < n && uid[u] != e) ++u;
                if (u == n) {
                    uid[n] = e;
                    u_slots[n] = slots[m * 16 + k];
                    ++n;
                }
                u_g[u * kMtTok + m] = gw[m * 16 + k];
            }
        *u_n = n;
    });
}

// Up: h[u][m][4096] (FP16) = act(W1_u z_m) for tokens m routed to u. z rows ldz apart.
template <int ROWS = 4>
sycl::event expert_up_mxfp4_mt(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, int maxU, const float* z, int ldz,
                               const float* u_g, int M, sycl::half* h, ExpertSlotLayout L = {}) {
    constexpr int K = kLatent, N = kExpertHidden;
    const int groups_per_expert = N / ROWS;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(size_t(groups_per_expert) * maxU, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace esimd = sycl::ext::intel::esimd;
            const int gid = int(it.get_global_id(0));
            const int u = gid / groups_per_expert;
            if (u >= *u_n) return;
            const int r0 = (gid % groups_per_expert) * ROWS;
            const uint8_t* slot = u_slots[u];
            const uint8_t* wp = slot + L.w1 + size_t(r0) * (K / 2);
            const uint8_t* ws = slot + L.w1_scale + size_t(r0) * (K / 32);
            esimd::simd<uint8_t, ROWS * 24> sc = esimd::block_load<uint8_t, ROWS * 24>(ws, esimd::properties{esimd::alignment<16>});
            esimd::simd<uint8_t, ROWS * (K / 2)> pk;
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
#pragma unroll
                for (int c = 0; c < K / 256; ++c)
                    pk.template select<128, 1>(r * (K / 2) + c * 128) =
                        esimd::block_load<uint8_t, 128>(wp + r * (K / 2) + c * 128, esimd::properties{esimd::alignment<16>});
            for (int m = 0; m < M; ++m) {
                if (u_g[u * kMtTok + m] == 0.f) continue;
                esimd::simd<sycl::half, K> xh;
#pragma unroll
                for (int c = 0; c < K / 256; ++c)
                    xh.template select<256, 1>(c * 256) =
                        esimd::block_load<float, 256>(z + size_t(m) * ldz + c * 256, esimd::properties{esimd::alignment<16>});
                esimd::simd<float, ROWS> out;
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    esimd::simd<float, 128> acc = 0.f;
#pragma unroll
                    for (int c = 0; c < K / 256; ++c)
                        acc += detail::mxfp4_dot_h<128>(pk.template select<128, 1>(r * (K / 2) + c * 128),
                                                        sc.template select<8, 1>(r * 24 + c * 8), xh.template select<256, 1>(c * 256));
                    out[r] = detail::clamped_relu2(esimd::reduce<float>(acc, std::plus<>()));
                }
                esimd::simd<sycl::half, ROWS> outh = out;
                esimd::block_store<sycl::half, ROWS>(h + (size_t(u) * kMtTok + m) * N + r0, outh);
            }
        });
    });
}

// Down: y[m][768] = sum_u g[u][m] W2_u h[u][m]. One thread per (ROWS rows, unique expert);
// SLM reduction over the experts per token.
template <int ROWS = 2>
sycl::event expert_down_mxfp4_mt(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, int maxU, const sycl::half* h,
                                 const float* u_g, int M, float* y, int ldy, ExpertSlotLayout L = {}) {
    constexpr int K = kExpertHidden, N = kLatent, MT = kMtTok, MAXU = kMtMaxU;
    const int groups = N / ROWS;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(size_t(groups) * maxU, size_t(maxU)), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace esimd = sycl::ext::intel::esimd;
            esimd::slm_init<ROWS * MT * MAXU * sizeof(float)>();
            const int u = int(it.get_local_id(0));
            const int r0 = int(it.get_group(0)) * ROWS;
            const int nu = *u_n;
            esimd::simd<float, 128> acc[ROWS][MT];
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;
            float g[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) g[m] = (u < nu && m < M) ? u_g[u * MT + m] : 0.f;
            if (u < nu) {
                const uint8_t* slot = u_slots[u];
                const uint8_t* wp = slot + L.w2 + size_t(r0) * (K / 2);
                const uint8_t* ws = slot + L.w2_scale + size_t(r0) * (K / 32);
                for (int c = 0; c < K / 256; ++c) {
                    esimd::simd<uint8_t, 128> p[ROWS];
                    esimd::simd<uint8_t, 8> sv[ROWS];
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        p[r] = esimd::block_load<uint8_t, 128>(wp + r * (K / 2) + c * 128, esimd::properties{esimd::alignment<16>});
                        sv[r] = esimd::block_load<uint8_t, 8>(ws + r * (K / 32) + c * 8, esimd::properties{esimd::alignment<8>});
                    }
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (g[m] == 0.f) continue;
                        const esimd::simd<sycl::half, 256> xh = esimd::block_load<sycl::half, 256>(
                            h + (size_t(u) * MT + m) * K + c * 256, esimd::properties{esimd::alignment<16>});
#pragma unroll
                        for (int r = 0; r < ROWS; ++r) acc[r][m] += detail::mxfp4_dot_h<128>(p[r], sv[r], xh);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
#pragma unroll
                for (int m = 0; m < MT; ++m)
                    esimd::slm_scalar_store<float>(uint32_t(((r * MT + m) * MAXU + u) * sizeof(float)),
                                                   g[m] * esimd::reduce<float>(acc[r][m], std::plus<>()));
            esimd::barrier();
            if (u < ROWS * MT) {
                const int r = u / MT, m = u % MT;
                if (m < M) {
                    esimd::simd<float, MAXU> v = esimd::slm_block_load<float, MAXU>(uint32_t((r * MT + m) * MAXU * sizeof(float)));
                    float s2 = 0.f;
                    for (int k = 0; k < nu; ++k) s2 += v[k];
                    y[size_t(m) * ldy + r0 + r] = s2;
                }
            }
        });
    });
}

// ---- v1 kernels (FP32 math, kept as the precision baseline) ------------------

// Stage 1. z: [768] FP32 latent input (shared by all experts). h: [E][4096] FP32 out.
// One thread computes ROWS rows of one expert over the full K=768.
template <int ROWS = 4>
sycl::event expert_up_mxfp4(sycl::queue& q, const uint8_t* const* slots, int n_experts, const float* z, float* h,
                            ExpertSlotLayout L = {}, const std::vector<sycl::event>& deps = {}) {
    constexpr int K = kLatent, N = kExpertHidden;
    const int groups_per_expert = N / ROWS;
    return q.submit([&](sycl::handler& cgh) {
        cgh.depends_on(deps);
        cgh.parallel_for(sycl::nd_range<1>(size_t(groups_per_expert) * n_experts, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace esimd = sycl::ext::intel::esimd;
            const int gid = int(it.get_global_id(0));
            const int e = gid / groups_per_expert;
            const int r0 = (gid % groups_per_expert) * ROWS;
            const uint8_t* slot = slots[e];
            const uint8_t* wp = slot + L.w1;
            const uint8_t* ws = slot + L.w1_scale;
            esimd::simd<float, 64> acc[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
            for (int c = 0; c < K / 128; ++c) {
                const esimd::simd<float, 128> xv = esimd::block_load<float, 128>(z + c * 128, esimd::properties{esimd::alignment<16>});
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const size_t row = size_t(r0 + r);
                    const esimd::simd<uint8_t, 64> p = esimd::block_load<uint8_t, 64>(
                        wp + row * (K / 2) + c * 64, esimd::properties{esimd::alignment<16>});
                    const esimd::simd<uint8_t, 4> s = esimd::block_load<uint8_t, 4>(
                        ws + row * (K / 32) + c * 4, esimd::properties{esimd::alignment<4>});
                    acc[r] += detail::mxfp4_dot128(p, s, xv);
                }
            }
            esimd::simd<float, ROWS> out;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) out[r] = detail::clamped_relu2(esimd::reduce<float>(acc[r], std::plus<>()));
            esimd::block_store<float, ROWS>(h + size_t(e) * N + r0, out);
        });
    });
}

// Stage 2. h: [E][4096] FP32, gate: [E] routing weights, y: [768] FP32 out (overwritten).
// Work-group = one thread per expert (E <= 16) for ROWS rows; SLM reduction over experts.
template <int ROWS = 2, int MAXE = 16>
sycl::event expert_down_mxfp4(sycl::queue& q, const uint8_t* const* slots, int n_experts, const float* h,
                              const float* gate, float* y, ExpertSlotLayout L = {}, const std::vector<sycl::event>& deps = {}) {
    constexpr int K = kExpertHidden, N = kLatent;
    const int groups = N / ROWS;
    return q.submit([&](sycl::handler& cgh) {
        cgh.depends_on(deps);
        cgh.parallel_for(sycl::nd_range<1>(size_t(groups) * n_experts, size_t(n_experts)), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace esimd = sycl::ext::intel::esimd;
            esimd::slm_init<ROWS * MAXE * sizeof(float)>();
            const int e = int(it.get_local_id(0));
            const int r0 = int(it.get_group(0)) * ROWS;
            const uint8_t* slot = slots[e];
            const uint8_t* wp = slot + L.w2;
            const uint8_t* ws = slot + L.w2_scale;
            const float* he = h + size_t(e) * K;
            esimd::simd<float, 64> acc[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
            for (int c = 0; c < K / 128; ++c) {
                const esimd::simd<float, 128> xv = esimd::block_load<float, 128>(he + c * 128, esimd::properties{esimd::alignment<16>});
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const size_t row = size_t(r0 + r);
                    const esimd::simd<uint8_t, 64> p = esimd::block_load<uint8_t, 64>(
                        wp + row * (K / 2) + c * 64, esimd::properties{esimd::alignment<16>});
                    const esimd::simd<uint8_t, 4> s = esimd::block_load<uint8_t, 4>(
                        ws + row * (K / 32) + c * 4, esimd::properties{esimd::alignment<4>});
                    acc[r] += detail::mxfp4_dot128(p, s, xv);
                }
            }
            const float g = gate[e];
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
                esimd::slm_scalar_store<float>(uint32_t((r * MAXE + e) * sizeof(float)), g * esimd::reduce<float>(acc[r], std::plus<>()));
            esimd::barrier();
            if (e == 0) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    esimd::simd<float, MAXE> v = esimd::slm_block_load<float, MAXE>(uint32_t(r * MAXE * sizeof(float)));
                    float s = 0.f;
                    for (int k = 0; k < n_experts; ++k) s += v[k];
                    y[r0 + r] = s;
                }
            }
        });
    });
}

// Decode join with the CPU cold-expert path, fused with the routed-expert RMSNorm (n = 768):
// if *nmiss > 0, one thread polls the pinned host flag *done until it equals *seq (bounded), then
// x += cpu_y; y = RMSNorm(x) * w. A timeout sets *err = 1 and proceeds without the CPU part.
// Coherence on BMG (nemo_hostsync): host memory written by the CPU must be read with uncached LSC
// loads (L1 + L3 bypass), and the polling load's address depends on the previous load so the
// compiler cannot hoist it. SYCL system-scope atomic loads return stale lines. done, seq and nmiss
// must each be readable as 16 ints (64 B).
// M rows (batched decode): row t reads x/cpu_y/y + t*768 and nmiss + t*16; one done flag per job.
inline sycl::event rmsnorm_join(sycl::queue& q, const float* x0, const float* cpu_y0, const int32_t* done, const int32_t* seq,
                                const int32_t* nmiss0, int32_t* err, const float* w, float* y0, float eps, int M = 1) {
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * 48, 48), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const size_t row = it.get_group(0);
        const float* x = x0 + row * 768;
        const float* cpu_y = cpu_y0 + row * 768;
        const int32_t* nmiss = nmiss0 + row * 16;
        float* y = y0 + row * 768;
        namespace esimd = sycl::ext::intel::esimd;
        constexpr auto UC = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<64>};
        esimd::slm_init<48 * 4 + 64>();
        const int l = int(it.get_local_id(0));
        if (l == 0) {
            int add = 0;
            const esimd::simd<int32_t, 16> nm = esimd::block_load<int32_t, 16>(nmiss, esimd::properties{esimd::alignment<64>});
            if (nm[0] > 0) {
                const esimd::simd<int32_t, 16> sq = esimd::block_load<int32_t, 16>(seq, esimd::properties{esimd::alignment<64>});
                const int32_t want = sq[0];
                int dep = 0;
                for (int k = 0; k < (1 << 20); ++k) {
                    const esimd::simd<int32_t, 16> c = esimd::block_load<int32_t, 16>(done + dep, UC);
                    if (c[0] == want) {
                        add = 1;
                        break;
                    }
                    dep = c[0] == int32_t(0x80000001) ? 16 : 0;  // never true; keeps the load in the loop
                }
                if (!add) {
                    esimd::simd<int32_t, 16> one = 1;
                    esimd::block_store<int32_t, 16>(err, one);
                }
            }
            esimd::slm_scalar_store<int>(48 * 4, add);
        }
        esimd::barrier();
        const int add = esimd::slm_scalar_load<int>(48 * 4);
        esimd::simd<float, 16> v = esimd::block_load<float, 16>(x + l * 16, esimd::properties{esimd::alignment<64>});
        if (add) v += esimd::block_load<float, 16>(cpu_y + l * 16, UC);
        esimd::slm_scalar_store<float>(uint32_t(l * 4), esimd::reduce<float>(v * v, std::plus<>()));
        esimd::barrier();
        const esimd::simd<float, 48> all = esimd::slm_block_load<float, 48>(0);
        const float r = 1.f / sycl::sqrt(esimd::reduce<float>(all, std::plus<>()) / 768.f + eps);
        const esimd::simd<float, 16> wv = esimd::block_load<float, 16>(w + l * 16, esimd::properties{esimd::alignment<64>});
        esimd::block_store<float, 16>(y + l * 16, v * r * wv, esimd::properties{esimd::alignment<64>});
    });
}

}  // namespace nemo::kernels
