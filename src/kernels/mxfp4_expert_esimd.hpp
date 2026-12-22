// Modified 2026 by dzbodula from NemoChonkXe2 (see NOTICE).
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
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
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
constexpr int kMtTok = 6, kMtMaxU = kMtTok * 10;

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


// Local-only TP2 dedupe: skips peer experts (slots[m*16+k] == nullptr) so each GPU only
// runs its own unique experts across M tokens (~10-14 unique experts instead of 25-40!).
inline sycl::event expert_dedupe_tp(sycl::queue& q, const int32_t* ids, const float* gw, const uint8_t* const* slots, int M, int E,
                                    const uint8_t** u_slots, float* u_g, int32_t* u_n) {
    return q.single_task([=]() {
        int n = 0;
        int uid[kMtMaxU];
        for (int i = 0; i < kMtMaxU * kMtTok; ++i) u_g[i] = 0.f;
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < E; ++k) {
                const uint8_t* sl = slots[m * 16 + k];
                if (!sl) continue;
                const int e = ids[m * 16 + k];
                int u = 0;
                while (u < n && uid[u] != e) ++u;
                if (u == n) {
                    uid[n] = e;
                    u_slots[n] = sl;
                    ++n;
                }
                u_g[u * kMtTok + m] = gw[m * 16 + k];
            }
        *u_n = n;
    });
}

// Fast v3 multi-token Up using mxfp4_dot_h32 (2x faster decode instructions than mxfp4_dot_h).
template <int ROWS = 4>
sycl::event expert_up_mxfp4_mt_v3(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, int maxU, const float* z, int ldz,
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
            if (!slot) return;
            const uint8_t* wp = slot + L.w1 + size_t(r0) * (K / 2);
            const uint8_t* ws = slot + L.w1_scale + size_t(r0) * (K / 32);
            esimd::simd<uint8_t, ROWS * 24> sc = esimd::block_load<uint8_t, ROWS * 24>(ws, esimd::properties{esimd::alignment<16>});
            // Accumulate across K chunks, loading each packed weight chunk once for all active tokens m (0 register spills!).
            esimd::simd<float, ROWS> part[kMtTok];
#pragma unroll
            for (int m = 0; m < kMtTok; ++m) part[m] = 0.f;
            float gm[kMtTok];
#pragma unroll
            for (int m = 0; m < kMtTok; ++m) gm[m] = (m < M) ? u_g[u * kMtTok + m] : 0.f;
            for (int c = 0; c < K / 256; ++c) {
                esimd::simd<sycl::half, 256> xh[kMtTok];
                for (int m = 0; m < M; ++m) {
                    if (gm[m] == 0.f) continue;
                    xh[m] = esimd::block_load<float, 256>(z + size_t(m) * ldz + c * 256, esimd::properties{esimd::alignment<16>});
                }
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const esimd::simd<uint8_t, 128> pk =
                        esimd::block_load<uint8_t, 128>(wp + r * (K / 2) + c * 128, esimd::properties{esimd::alignment<16>});
                    const esimd::simd<uint8_t, 8> sv = sc.template select<8, 1>(r * 24 + c * 8);
                    for (int m = 0; m < M; ++m) {
                        if (gm[m] == 0.f) continue;
                        part[m][r] += esimd::reduce<float>(detail::mxfp4_dot_h32<128>(pk, sv, xh[m]), std::plus<>());
                    }
                }
            }
            for (int m = 0; m < M; ++m) {
                if (gm[m] == 0.f) continue;
                esimd::simd<float, ROWS> out;
#pragma unroll
                for (int r = 0; r < ROWS; ++r) out[r] = detail::clamped_relu2(part[m][r]);
                esimd::simd<sycl::half, ROWS> outh = out;
                esimd::block_store<sycl::half, ROWS>(h + (size_t(u) * kMtTok + m) * N + r0, outh);
            }
        });
    });
}

// Fast v3 multi-token Down using mxfp4_dot_h32.
template <int ROWS = 2>
sycl::event expert_down_mxfp4_mt_v3(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, int maxU, const sycl::half* h,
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
            esimd::simd<float, 64> acc[ROWS][MT];
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;
            float g[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) g[m] = (u < nu && m < M) ? u_g[u * MT + m] : 0.f;
            if (u < nu) {
                const uint8_t* slot = u_slots[u];
                if (slot) {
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
                            for (int r = 0; r < ROWS; ++r) acc[r][m] += detail::mxfp4_dot_h32<128>(p[r], sv[r], xh);
                        }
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
                    float s2 = 0.f;
                    for (int k = 0; k < nu; ++k)
                        s2 += esimd::slm_scalar_load<float>(uint32_t(((r * MT + m) * MAXU + k) * sizeof(float)));
                    y[size_t(m) * ldy + r0 + r] = s2;
                }
            }
        });
    });
}


// ---- TP2 Half-Expert MXFP4 kernels (kHalfHidden = 2048 per GPU -> 0% EP2 imbalance!) ----
constexpr int kHalfHidden = 2048;
constexpr size_t kHalfExpertBytes = 1671168;
struct ExpertHalfLayout {
    uint32_t w1 = 0, w1_scale = 786432, w2 = 835584, w2_scale = 1622016;
};

// Deduplicate all M*E routed experts (every expert is local in TP2 half-expert sharding!)
// Also builds bitmask u_mask[u] of active tokens m.
inline sycl::event expert_dedupe_mask(sycl::queue& q, const int32_t* ids, const float* gw, const uint8_t* const* slots, int M, int E,
                                      const uint8_t** u_slots, float* u_g, uint32_t* u_mask, int32_t* u_n) {
    return q.single_task([=]() {
        int n = 0;
        int uid[kMtMaxU];
        for (int i = 0; i < kMtMaxU * kMtTok; ++i) u_g[i] = 0.f;
        for (int i = 0; i < kMtMaxU; ++i) u_mask[i] = 0u;
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < E; ++k) {
                const uint8_t* sl = slots[m * 16 + k];
                if (!sl) continue;
                const int e = ids[m * 16 + k];
                int u = 0;
                while (u < n && uid[u] != e) ++u;
                if (u == n) {
                    uid[n] = e;
                    u_slots[n] = sl;
                    ++n;
                }
                u_g[u * kMtTok + m] = gw[m * 16 + k];
                u_mask[u] |= (1u << m);
            }
        *u_n = n;
    });
}

// M=1 Half-Expert Up: N=2048, K=768, R=16, S=3 (KS=256), mxfp4_dot_h32
template <int R = 16, int S = 3>
sycl::event expert_up_half_v3(sycl::queue& q, const uint8_t* const* slots, int n_experts, const float* z, sycl::half* h,
                              ExpertHalfLayout L = {}) {
    constexpr int K = kLatent, N = kHalfHidden, KS = K / S;
    const int blocks = N / R;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(size_t(blocks) * n_experts * S, S), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace esimd = sycl::ext::intel::esimd;
            esimd::slm_init<R * S * sizeof(float)>();
            const int g = int(it.get_group(0));
            const int sidx = int(it.get_local_id(0));
            const int e = g / blocks;
            const int r0 = (g % blocks) * R;
            const uint8_t* slot = slots[e];
            const uint8_t* wp = slot + L.w1 + size_t(r0) * (K / 2) + sidx * (KS / 2);
            const uint8_t* ws = slot + L.w1_scale + size_t(r0) * (K / 32);
            esimd::simd<sycl::half, KS> xh = esimd::block_load<float, KS>(z + sidx * KS, esimd::properties{esimd::alignment<16>});
            esimd::simd<uint8_t, R * 24> sc = esimd::block_load<uint8_t, R * 24>(ws, esimd::properties{esimd::alignment<16>});
            esimd::simd<float, R> part;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const esimd::simd<uint8_t, 128> p = esimd::block_load<uint8_t, 128>(wp + r * (K / 2), esimd::properties{esimd::alignment<16>});
                part[r] = esimd::reduce<float>(detail::mxfp4_dot_h32<128>(p, sc.template select<8, 1>(r * 24 + sidx * 8), xh), std::plus<>());
            }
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
        });
    });
}

// M=1 Half-Expert Down: N=768, K=2048, R=4, S=4 (KS=512), mxfp4_dot_h32
template <int R = 4, int S = 4, int MAXE = 16>
sycl::event expert_down_half_v3(sycl::queue& q, const uint8_t* const* slots, int n_experts, const sycl::half* h,
                                const float* gate, float* y, ExpertHalfLayout L = {}) {
    constexpr int K = kHalfHidden, N = kLatent, KS = K / S;
    const int groups = N / R;
    return q.submit([&](sycl::handler& cgh) {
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
            esimd::simd<float, 64> acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll
            for (int c = 0; c < KS / 256; ++c) {
                const esimd::simd<sycl::half, 256> xh = esimd::block_load<sycl::half, 256>(he + c * 256, esimd::properties{esimd::alignment<16>});
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const esimd::simd<uint8_t, 128> p = esimd::block_load<uint8_t, 128>(wp + r * (K / 2) + c * 128, esimd::properties{esimd::alignment<16>});
                    const esimd::simd<uint8_t, 8> sv = esimd::block_load<uint8_t, 8>(ws + r * (K / 32) + c * 8, esimd::properties{esimd::alignment<8>});
                    acc[r] += detail::mxfp4_dot_h32<128>(p, sv, xh);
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

// Multi-token Deduplicated Half-Expert Up (single barrier across all active tokens m!)
template <int R = 8, int S = 3>
sycl::event expert_up_half_mt(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, const uint32_t* u_mask,
                              int maxU, const float* z, int ldz, int M, sycl::half* h, ExpertHalfLayout L = {}) {
    constexpr int K = kLatent, N = kHalfHidden, KS = K / S;
    const int blocks = N / R;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(size_t(blocks) * maxU * S, S), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace esimd = sycl::ext::intel::esimd;
            esimd::slm_init<kMtTok * R * S * sizeof(float)>();
            const int g = int(it.get_group(0));
            const int sidx = int(it.get_local_id(0));
            const int u = g / blocks;
            if (u >= *u_n) return;
            const int r0 = (g % blocks) * R;
            const uint32_t mask = u_mask[u];
            const uint8_t* slot = u_slots[u];
            const uint8_t* wp = slot + L.w1 + size_t(r0) * (K / 2) + sidx * (KS / 2);
            const uint8_t* ws = slot + L.w1_scale + size_t(r0) * (K / 32);
            esimd::simd<uint8_t, R * 24> sc = esimd::block_load<uint8_t, R * 24>(ws, esimd::properties{esimd::alignment<16>});
            esimd::simd<uint8_t, 128> pk[R];
#pragma unroll
            for (int r = 0; r < R; ++r)
                pk[r] = esimd::block_load<uint8_t, 128>(wp + r * (K / 2), esimd::properties{esimd::alignment<16>});
            for (int m = 0; m < M; ++m) {
                if (!(mask & (1u << m))) continue;
                const esimd::simd<sycl::half, KS> xh =
                    esimd::block_load<float, KS>(z + size_t(m) * ldz + sidx * KS, esimd::properties{esimd::alignment<16>});
                esimd::simd<float, R> part;
#pragma unroll
                for (int r = 0; r < R; ++r)
                    part[r] = esimd::reduce<float>(detail::mxfp4_dot_h32<128>(pk[r], sc.template select<8, 1>(r * 24 + sidx * 8), xh), std::plus<>());
                esimd::slm_block_store<float, R>(uint32_t(((m * S + sidx) * R) * sizeof(float)), part);
            }
            esimd::barrier();
            if (sidx == 0) {
                for (int m = 0; m < M; ++m) {
                    if (!(mask & (1u << m))) continue;
                    esimd::simd<float, R> sum = esimd::slm_block_load<float, R>(uint32_t((m * S * R) * sizeof(float)));
#pragma unroll
                    for (int k = 1; k < S; ++k)
                        sum += esimd::slm_block_load<float, R>(uint32_t(((m * S + k) * R) * sizeof(float)));
                    esimd::simd<float, R> out;
#pragma unroll
                    for (int r = 0; r < R; ++r) out[r] = detail::clamped_relu2(sum[r]);
                    esimd::simd<sycl::half, R> outh = out;
                    esimd::block_store<sycl::half, R>(h + (size_t(u) * kMtTok + m) * N + r0, outh);
                }
            }
        });
    });
}

// Multi-token Deduplicated Half-Expert Down Stage 2A (single barrier across all active tokens m!)
template <int R = 4, int S = 4>
sycl::event expert_down_half_part(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, const uint32_t* u_mask,
                                  int maxU, const sycl::half* h, int M, float* y_part, ExpertHalfLayout L = {}) {
    constexpr int K = kHalfHidden, N = kLatent, KS = K / S;
    const int blocks = N / R;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(size_t(blocks) * maxU * S, S), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            namespace esimd = sycl::ext::intel::esimd;
            esimd::slm_init<kMtTok * R * S * sizeof(float)>();
            const int g = int(it.get_group(0));
            const int sidx = int(it.get_local_id(0));
            const int u = g / blocks;
            if (u >= *u_n) return;
            const int r0 = (g % blocks) * R;
            const uint32_t mask = u_mask[u];
            const uint8_t* slot = u_slots[u];
            const uint8_t* wp = slot + L.w2 + size_t(r0) * (K / 2) + sidx * (KS / 2);
            const uint8_t* ws = slot + L.w2_scale + size_t(r0) * (K / 32) + sidx * (KS / 32);
            esimd::simd<float, R> part[kMtTok];
#pragma unroll
            for (int m = 0; m < kMtTok; ++m) part[m] = 0.f;
#pragma unroll
            for (int c = 0; c < KS / 256; ++c) {
                esimd::simd<uint8_t, 128> p[R];
                esimd::simd<uint8_t, 8> sv[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    p[r] = esimd::block_load<uint8_t, 128>(wp + r * (K / 2) + c * 128, esimd::properties{esimd::alignment<16>});
                    sv[r] = esimd::block_load<uint8_t, 8>(ws + r * (K / 32) + c * 8, esimd::properties{esimd::alignment<8>});
                }
                for (int m = 0; m < M; ++m) {
                    if (!(mask & (1u << m))) continue;
                    const esimd::simd<sycl::half, 256> xh = esimd::block_load<sycl::half, 256>(
                        h + (size_t(u) * kMtTok + m) * K + sidx * KS + c * 256, esimd::properties{esimd::alignment<16>});
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        part[m][r] += esimd::reduce<float>(detail::mxfp4_dot_h32<128>(p[r], sv[r], xh), std::plus<>());
                }
            }
            for (int m = 0; m < M; ++m) {
                if (!(mask & (1u << m))) continue;
                esimd::slm_block_store<float, R>(uint32_t(((m * S + sidx) * R) * sizeof(float)), part[m]);
            }
            esimd::barrier();
            if (sidx == 0) {
                for (int m = 0; m < M; ++m) {
                    if (!(mask & (1u << m))) continue;
                    esimd::simd<float, R> sum = esimd::slm_block_load<float, R>(uint32_t((m * S * R) * sizeof(float)));
#pragma unroll
                    for (int k = 1; k < S; ++k)
                        sum += esimd::slm_block_load<float, R>(uint32_t(((m * S + k) * R) * sizeof(float)));
                    esimd::block_store<float, R>(y_part + (size_t(u) * kMtTok + m) * N + r0, sum);
                }
            }
        });
    });
}

// Multi-token Deduplicated Half-Expert Down Stage 2B: combine L2-cached partials
inline sycl::event expert_down_combine(sycl::queue& q, const float* y_part, const float* u_g, const int32_t* u_n,
                                       int M, float* y, int ldy) {
    namespace esimd = sycl::ext::intel::esimd;
    constexpr int N = kLatent, V = 64;
    const int chunks = N / V;
    return q.parallel_for(sycl::nd_range<2>({size_t(M), size_t(chunks)}, {1, 1}),
                          [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int m = int(it.get_global_id(0));
        const int c0 = int(it.get_global_id(1)) * V;
        const int nu = *u_n;
        esimd::simd<float, V> acc = 0.f;
        for (int u = 0; u < nu; ++u) {
            const float g = u_g[u * kMtTok + m];
            if (g != 0.f)
                acc += g * esimd::block_load<float, V>(y_part + (size_t(u) * kMtTok + m) * N + c0, esimd::properties{esimd::alignment<16>});
        }
        esimd::block_store<float, V>(y + size_t(m) * ldy + c0, acc, esimd::properties{esimd::alignment<16>});
    });
}


// ---- Zero-shuffle FP16 XMX DPAS Half-Expert MXFP4 kernels (up to M=16 tokens, 0.00083 rel_l2, 362 GB/s on B65!) ----
constexpr int kTreeTok = 16, kTreeMaxU = 128;

// Parallel 512-thread SLM expert deduplication (O(1) time ~3 us, deterministic sorted expert-ID order!).
inline sycl::event expert_dedupe_tree(sycl::queue& q, const int32_t* ids, const float* gw, const uint8_t* const* slots, int M, int E,
                                      const uint8_t** u_slots, float* u_g, uint32_t* u_mask, int32_t* u_n) {
    constexpr int WG = 512;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> seen(sycl::range<1>(512), h);
        sycl::local_accessor<int32_t, 1> e2u(sycl::range<1>(512), h);
        sycl::local_accessor<int32_t, 1> n_u(sycl::range<1>(1), h);
        h.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) {
            const int tid = int(it.get_local_id(0));
            const auto grp = it.get_group();
            seen[tid] = 0;
            e2u[tid] = -1;
            sycl::group_barrier(grp);
            const int pairs = M * E;
            for (int p = tid; p < pairs; p += WG) {
                const int m = p / E, k = p % E;
                if (slots[m * 16 + k]) seen[ids[m * 16 + k]] = 1;
            }
            sycl::group_barrier(grp);
            const int sv = seen[tid];
            const int u = sycl::exclusive_scan_over_group(grp, sv, sycl::plus<int>());
            if (sv) e2u[tid] = u;
            if (tid == 511) {
                const int tot = u + sv;
                n_u[0] = tot;
                *u_n = tot;
            }
            sycl::group_barrier(grp);
            const int nu = n_u[0];
            for (int i = tid; i < nu * kTreeTok; i += WG) u_g[i] = 0.f;
            for (int i = tid; i < nu; i += WG) u_mask[i] = 0u;
            sycl::group_barrier(grp);
            for (int p = tid; p < pairs; p += WG) {
                const int m = p / E, k = p % E;
                const uint8_t* sl = slots[m * 16 + k];
                if (!sl) continue;
                const int ex = ids[m * 16 + k];
                const int ui = e2u[ex];
                u_slots[ui] = sl;
                u_g[ui * kTreeTok + m] = gw[m * 16 + k];
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::global_space>(u_mask[ui])
                    .fetch_or(1u << m);
            }
        });
    });
}

// Pack FP32 activations z [M][ldz] (K=768, M<=16) into even/odd VNNI2 FP16 tiles [KB][512]
inline sycl::event pack_act_f16_eo(sycl::queue& q, const float* z, int ldz, int M, int K, sycl::half* z_vnni) {
    const int KB = K / 32;
    return q.parallel_for(sycl::range<2>(size_t(KB), 16), [=](sycl::id<2> id) {
        const int kb = int(id[0]), t = int(id[1]);
        sycl::half* oe = z_vnni + size_t(kb) * 512;
        sycl::half* oo = oe + 256;
        if (t >= M) {
            for (int j = 0; j < 8; ++j) {
                oe[j * 32 + t * 2 + 0] = sycl::half(0.f);
                oe[j * 32 + t * 2 + 1] = sycl::half(0.f);
                oo[j * 32 + t * 2 + 0] = sycl::half(0.f);
                oo[j * 32 + t * 2 + 1] = sycl::half(0.f);
            }
            return;
        }
        const float* zr = z + size_t(t) * ldz + kb * 32;
        for (int j = 0; j < 8; ++j) {
            oe[j * 32 + t * 2 + 0] = sycl::half(zr[4 * j + 0]);
            oe[j * 32 + t * 2 + 1] = sycl::half(zr[4 * j + 2]);
            oo[j * 32 + t * 2 + 0] = sycl::half(zr[4 * j + 1]);
            oo[j * 32 + t * 2 + 1] = sycl::half(zr[4 * j + 3]);
        }
    });
}

template <int WG = 8, int MBLK = 16>
sycl::event expert_up_half_xmx_f16_impl(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, int maxU,
                                        const sycl::half* z_vnni, sycl::half* h_vnni, float clamp = 16.f,
                                        ExpertHalfLayout L = {}) {
    namespace esimd = sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    namespace xes = sycl::ext::intel::experimental::esimd;
    constexpr int ROWS = 32, RB = 4, N = kHalfHidden, K = kLatent, KB = K / 32, NT = N / ROWS;
    const size_t total = size_t(maxU) * NT;
    const size_t global = (total + WG - 1) / WG * WG;
    return q.parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int tid = int(it.get_global_id(0));
        const int u = tid / NT;
        if (tid >= int(total) || u >= *u_n) return;
        const int kbo = tid % NT;
        const int n0 = kbo * ROWS;
        const uint8_t* base = u_slots[u];
        const uint8_t* w1 = base + L.w1;
        esimd::simd<uint8_t, ROWS * KB> sc;
#pragma unroll
        for (int i = 0; i < 3; ++i)
            sc.template select<256, 1>(i * 256) =
                esimd::block_load<uint8_t, 256>(base + L.w1_scale + size_t(n0) * KB + i * 256, esimd::properties{esimd::alignment<64>});
        esimd::simd<float, 128> acc[RB];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) acc[rb] = 0.f;
        xes::config_2d_mem_access<uint8_t, 16, ROWS, 1> w_cfg(w1, uint32_t(384 - 1), uint32_t(N - 1), uint32_t(384 - 1), 0, uint32_t(n0));
        for (int kb = 0; kb < KB; ++kb) {
            esimd::simd<sycl::half, 256> Be = esimd::block_load<sycl::half, 256>(z_vnni + size_t(kb) * 512, esimd::properties{esimd::alignment<64>});
            esimd::simd<sycl::half, 256> Bo = esimd::block_load<sycl::half, 256>(z_vnni + size_t(kb) * 512 + 256, esimd::properties{esimd::alignment<64>});
            w_cfg.set_x(uint32_t(kb * 16));
            esimd::simd<uint8_t, ROWS * 16> nb = xes::lsc_load_2d<uint8_t, 16, ROWS, 1>(w_cfg);
            esimd::simd<uint32_t, ROWS> se = sc.template select<ROWS, KB>(kb);
            esimd::simd<uint32_t, ROWS> sbits = (se + 14u) << 23;
            sbits.merge(esimd::simd<uint32_t, ROWS>(0u), se == 0u);
            esimd::simd<float, ROWS> sw = sbits.template bit_cast_view<float>().read();
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) {
                esimd::simd<uint16_t, 128> b = nb.template select<128, 1>(rb * 128);
                esimd::simd<uint32_t, 64> b32 = b.template bit_cast_view<uint32_t>().read();
                esimd::simd<uint32_t, 64> lo32 = ((b32 & 0x00070007u) << 9) | ((b32 & 0x00080008u) << 12);
                esimd::simd<uint32_t, 64> hi32 = ((b32 & 0x00700070u) << 5) | ((b32 & 0x00800080u) << 8);
                esimd::simd<sycl::half, 128> Ae = lo32.template bit_cast_view<sycl::half>().read();
                esimd::simd<sycl::half, 128> Ao = hi32.template bit_cast_view<sycl::half>().read();
                esimd::simd<float, 128> c = xmx::dpas<8, 8, float>(Be, Ae);
                c = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c, Bo, Ao);
                esimd::simd<float, 8> sw8 = sw.template select<8, 1>(rb * 8);
                acc[rb] += c * sw8.template replicate_vs_w_hs<8, 1, 16, 0>(0);
            }
        }
        const float k2 = 2.f * 1.4426950408889634f / clamp;
        esimd::simd<sycl::half, 256> oe(0.f), oo(0.f);
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) {
            if constexpr (MBLK < 16) {
                esimd::simd<float, 8 * MBLK> xm;
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    xm.template select<MBLK, 1>(r * MBLK) = acc[rb].template select<MBLK, 1>(r * 16);
                esimd::simd<float, 8 * MBLK> e = esimd::exp2(esimd::min(xm * k2, 60.f));
                esimd::simd<float, 8 * MBLK> th = clamp * (1.f - 2.f / (e + 1.f));
                esimd::simd<float, 8 * MBLK> a = esimd::max(th, 0.f);
                esimd::simd<sycl::half, 8 * MBLK> ah = a * a;
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const int j = rb * 2 + g;
                    oe.template select<MBLK, 2>(j * 32 + 0) = ah.template select<MBLK, 1>((g * 4 + 0) * MBLK);
                    oo.template select<MBLK, 2>(j * 32 + 0) = ah.template select<MBLK, 1>((g * 4 + 1) * MBLK);
                    oe.template select<MBLK, 2>(j * 32 + 1) = ah.template select<MBLK, 1>((g * 4 + 2) * MBLK);
                    oo.template select<MBLK, 2>(j * 32 + 1) = ah.template select<MBLK, 1>((g * 4 + 3) * MBLK);
                }
            } else {
                esimd::simd<float, 128> x = acc[rb];
                esimd::simd<float, 128> e = esimd::exp2(esimd::min(x * k2, 60.f));
                esimd::simd<float, 128> th = clamp * (1.f - 2.f / (e + 1.f));
                esimd::simd<float, 128> a = esimd::max(th, 0.f);
                esimd::simd<sycl::half, 128> ah = a * a;
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const int j = rb * 2 + g;
                    oe.template select<16, 2>(j * 32 + 0) = ah.template select<16, 1>((g * 4 + 0) * 16);
                    oo.template select<16, 2>(j * 32 + 0) = ah.template select<16, 1>((g * 4 + 1) * 16);
                    oe.template select<16, 2>(j * 32 + 1) = ah.template select<16, 1>((g * 4 + 2) * 16);
                    oo.template select<16, 2>(j * 32 + 1) = ah.template select<16, 1>((g * 4 + 3) * 16);
                }
            }
        }
        sycl::half* dst = h_vnni + (size_t(u) * NT + kbo) * 512;
        esimd::block_store<sycl::half, 256>(dst, oe, esimd::properties{esimd::alignment<64>});
        esimd::block_store<sycl::half, 256>(dst + 256, oo, esimd::properties{esimd::alignment<64>});
    });
}

template <int WG = 8>
sycl::event expert_up_half_xmx_f16(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, int maxU,
                                   const sycl::half* z_vnni, sycl::half* h_vnni, float clamp = 16.f,
                                   int M = 16, ExpertHalfLayout L = {}) {
    if (M <= 4) return expert_up_half_xmx_f16_impl<WG, 4>(q, u_slots, u_n, maxU, z_vnni, h_vnni, clamp, L);
    if (M <= 8) return expert_up_half_xmx_f16_impl<WG, 8>(q, u_slots, u_n, maxU, z_vnni, h_vnni, clamp, L);
    return expert_up_half_xmx_f16_impl<WG, 16>(q, u_slots, u_n, maxU, z_vnni, h_vnni, clamp, L);
}

template <int RB = 4, int KS = 2>
sycl::event expert_down_half_xmx_f16(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, const uint32_t* u_mask,
                                     int maxU, const sycl::half* h_vnni, int M, int tok_stride, float* y_part,
                                     ExpertHalfLayout L = {}) {
    namespace esimd = sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    namespace xes = sycl::ext::intel::experimental::esimd;
    constexpr int ROWS = RB * 8, N = kLatent, K = kHalfHidden, KB = K / 32, NT = N / ROWS;
    const size_t groups = size_t(maxU) * NT;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(groups * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            if constexpr (KS > 1) esimd::slm_init<ROWS * 16 * KS * sizeof(float)>();
            const int g = int(it.get_group(0));
            const int ks = int(it.get_local_id(0));
            const int u = g / NT;
            if (u >= *u_n) return;
            const int n0 = (g % NT) * ROWS;
            const uint32_t mask = u_mask[u];
            const uint8_t* base = u_slots[u];
            const uint8_t* w2 = base + L.w2;
            const uint8_t* w2s = base + L.w2_scale;
            const sycl::half* hu = h_vnni + size_t(u) * KB * 512;
            esimd::simd<float, 128> acc[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) acc[rb] = 0.f;
            xes::config_2d_mem_access<uint8_t, 16, ROWS, 1> w_cfg(w2, uint32_t(1024 - 1), uint32_t(N - 1), uint32_t(1024 - 1), 0, uint32_t(n0));
            xes::config_2d_mem_access<uint8_t, 16, ROWS, 1> s_cfg(w2s, uint32_t(KB - 1), uint32_t(N - 1), uint32_t(KB - 1), 0, uint32_t(n0));
            esimd::simd<uint8_t, ROWS * 16> sc16;
            int loaded_blk = -1;
            for (int kb = ks; kb < KB; kb += KS) {
                const int sblk = kb >> 4;
                if (sblk != loaded_blk) {
                    s_cfg.set_x(uint32_t(sblk * 16));
                    sc16 = xes::lsc_load_2d<uint8_t, 16, ROWS, 1>(s_cfg);
                    loaded_blk = sblk;
                }
                esimd::simd<sycl::half, 256> Be = esimd::block_load<sycl::half, 256>(hu + size_t(kb) * 512, esimd::properties{esimd::alignment<64>});
                esimd::simd<sycl::half, 256> Bo = esimd::block_load<sycl::half, 256>(hu + size_t(kb) * 512 + 256, esimd::properties{esimd::alignment<64>});
                w_cfg.set_x(uint32_t(kb * 16));
                esimd::simd<uint8_t, ROWS * 16> nb = xes::lsc_load_2d<uint8_t, 16, ROWS, 1>(w_cfg);
                esimd::simd<uint32_t, ROWS> se = sc16.template select<ROWS, 16>(kb & 15);
                esimd::simd<uint32_t, ROWS> sbits = (se + 14u) << 23;
                sbits.merge(esimd::simd<uint32_t, ROWS>(0u), se == 0u);
                esimd::simd<float, ROWS> sw = sbits.template bit_cast_view<float>().read();
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    esimd::simd<uint16_t, 128> b = nb.template select<128, 1>(rb * 128);
                    esimd::simd<uint32_t, 64> b32 = b.template bit_cast_view<uint32_t>().read();
                    esimd::simd<uint32_t, 64> lo32 = ((b32 & 0x00070007u) << 9) | ((b32 & 0x00080008u) << 12);
                    esimd::simd<uint32_t, 64> hi32 = ((b32 & 0x00700070u) << 5) | ((b32 & 0x00800080u) << 8);
                    esimd::simd<sycl::half, 128> Ae = lo32.template bit_cast_view<sycl::half>().read();
                    esimd::simd<sycl::half, 128> Ao = hi32.template bit_cast_view<sycl::half>().read();
                    esimd::simd<float, 128> c = xmx::dpas<8, 8, float>(Be, Ae);
                    c = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c, Bo, Ao);
                    esimd::simd<float, 8> sw8 = sw.template select<8, 1>(rb * 8);
                    acc[rb] += c * sw8.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                }
            }
            if constexpr (KS == 1) {
                for (int m = 0; m < M; ++m) {
                    if (!(mask & (1u << m))) continue;
                    esimd::simd<float, ROWS> o;
#pragma unroll
                    for (int rb = 0; rb < RB; ++rb) o.template select<8, 1>(rb * 8) = acc[rb].template select<8, 16>(m);
                    esimd::block_store<float, ROWS>(y_part + (size_t(u) * tok_stride + m) * N + n0, o, esimd::properties{esimd::alignment<16>});
                }
            } else {
#pragma unroll
                for (int rb = 0; rb < RB; ++rb)
                    esimd::slm_block_store<float, 128>(uint32_t(((ks * RB + rb) * 128) * sizeof(float)), acc[rb]);
                esimd::barrier();
                if (ks == 0) {
                    esimd::simd<float, 128> sum[RB];
#pragma unroll
                    for (int rb = 0; rb < RB; ++rb) {
                        sum[rb] = acc[rb];
#pragma unroll
                        for (int k = 1; k < KS; ++k)
                            sum[rb] += esimd::slm_block_load<float, 128>(uint32_t(((k * RB + rb) * 128) * sizeof(float)));
                    }
                    for (int m = 0; m < M; ++m) {
                        if (!(mask & (1u << m))) continue;
                        esimd::simd<float, ROWS> o;
#pragma unroll
                        for (int rb = 0; rb < RB; ++rb) o.template select<8, 1>(rb * 8) = sum[rb].template select<8, 16>(m);
                        esimd::block_store<float, ROWS>(y_part + (size_t(u) * tok_stride + m) * N + n0, o, esimd::properties{esimd::alignment<16>});
                    }
                }
            }
        });
    });
}

inline sycl::event expert_down_combine_tree(sycl::queue& q, const float* y_part, const float* u_g, const int32_t* u_n,
                                            int M, float* y, int ldy) {
    namespace esimd = sycl::ext::intel::esimd;
    constexpr int N = kLatent, V = 64;
    const int chunks = N / V;
    return q.parallel_for(sycl::nd_range<2>({size_t(M), size_t(chunks)}, {1, 1}),
                          [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int m = int(it.get_global_id(0));
        const int c0 = int(it.get_global_id(1)) * V;
        const int nu = *u_n;
        esimd::simd<float, V> acc = 0.f;
        for (int u = 0; u < nu; ++u) {
            const float g = u_g[u * kTreeTok + m];
            if (g != 0.f)
                acc += g * esimd::block_load<float, V>(y_part + (size_t(u) * kTreeTok + m) * N + c0, esimd::properties{esimd::alignment<16>});
        }
        esimd::block_store<float, V>(y + size_t(m) * ldy + c0, acc, esimd::properties{esimd::alignment<16>});
    });
}


// 32-byte double-KB FP16 XMX Half-Expert Up (verified 488 GB/s = 1.63 ms x28 on Arc Pro B65!)
template <int KS = 2, int MBLK = 4>
sycl::event expert_up_half_xmx32_impl(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, int maxU,
                                      const sycl::half* z_vnni, sycl::half* h_vnni, float clamp = 16.f,
                                      ExpertHalfLayout L = {}) {
    namespace esimd = sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    namespace xes = sycl::ext::intel::experimental::esimd;
    constexpr int ROWS = 32, RB = 4, N = kHalfHidden, K = kLatent, KB = K / 32, KB2 = K / 64, NT = N / ROWS;
    const size_t groups = size_t(maxU) * NT;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(groups * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            if constexpr (KS > 1) esimd::slm_init<ROWS * 16 * KS * sizeof(float)>();
            const int g = int(it.get_group(0));
            const int ks = int(it.get_local_id(0));
            const int u = g / NT;
            if (u >= *u_n) return;
            const int kbo = g % NT;
            const int n0 = kbo * ROWS;
            const uint8_t* base = u_slots[u];
            const uint8_t* w1 = base + L.w1;
            esimd::simd<uint8_t, ROWS * KB> sc;
#pragma unroll
            for (int i = 0; i < 3; ++i)
                sc.template select<256, 1>(i * 256) =
                    esimd::block_load<uint8_t, 256>(base + L.w1_scale + size_t(n0) * KB + i * 256, esimd::properties{esimd::alignment<64>});
            esimd::simd<float, 128> acc[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) acc[rb] = 0.f;
            xes::config_2d_mem_access<uint8_t, 32, 8, 1> w_cfg(w1, uint32_t(384 - 1), uint32_t(N - 1), uint32_t(384 - 1), 0, 0);
            for (int kb2 = ks; kb2 < KB2; kb2 += KS) {
                const int kb0 = kb2 * 2, kb1 = kb0 + 1;
                esimd::simd<sycl::half, 256> Be0 = esimd::block_load<sycl::half, 256>(z_vnni + size_t(kb0) * 512, esimd::properties{esimd::alignment<64>});
                esimd::simd<sycl::half, 256> Bo0 = esimd::block_load<sycl::half, 256>(z_vnni + size_t(kb0) * 512 + 256, esimd::properties{esimd::alignment<64>});
                esimd::simd<sycl::half, 256> Be1 = esimd::block_load<sycl::half, 256>(z_vnni + size_t(kb1) * 512, esimd::properties{esimd::alignment<64>});
                esimd::simd<sycl::half, 256> Bo1 = esimd::block_load<sycl::half, 256>(z_vnni + size_t(kb1) * 512 + 256, esimd::properties{esimd::alignment<64>});
                esimd::simd<uint32_t, ROWS> se0 = sc.template select<ROWS, KB>(kb0);
                esimd::simd<uint32_t, ROWS> se1 = sc.template select<ROWS, KB>(kb1);
                esimd::simd<uint32_t, ROWS> sb0 = (se0 + 14u) << 23; sb0.merge(esimd::simd<uint32_t, ROWS>(0u), se0 == 0u);
                esimd::simd<uint32_t, ROWS> sb1 = (se1 + 14u) << 23; sb1.merge(esimd::simd<uint32_t, ROWS>(0u), se1 == 0u);
                esimd::simd<float, ROWS> sw0 = sb0.template bit_cast_view<float>().read();
                esimd::simd<float, ROWS> sw1 = sb1.template bit_cast_view<float>().read();
                w_cfg.set_x(uint32_t(kb2 * 32));
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    w_cfg.set_y(uint32_t(n0 + rb * 8));
                    esimd::simd<uint8_t, 256> nb = xes::lsc_load_2d<uint8_t, 32, 8, 1>(w_cfg);
                    esimd::simd<uint16_t, 128> b0, b1;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        b0.template select<16, 1>(r * 16) = nb.template select<16, 1>(r * 32);
                        b1.template select<16, 1>(r * 16) = nb.template select<16, 1>(r * 32 + 16);
                    }
                    esimd::simd<uint32_t, 64> b32_0 = b0.template bit_cast_view<uint32_t>().read();
                    esimd::simd<uint32_t, 64> lo0 = ((b32_0 & 0x00070007u) << 9) | ((b32_0 & 0x00080008u) << 12);
                    esimd::simd<uint32_t, 64> hi0 = ((b32_0 & 0x00700070u) << 5) | ((b32_0 & 0x00800080u) << 8);
                    esimd::simd<float, 128> c0 = xmx::dpas<8, 8, float>(Be0, lo0.template bit_cast_view<sycl::half>().read());
                    c0 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c0, Bo0, hi0.template bit_cast_view<sycl::half>().read());
                    esimd::simd<float, 8> sw8_0 = sw0.template select<8, 1>(rb * 8);
                    acc[rb] += c0 * sw8_0.template replicate_vs_w_hs<8, 1, 16, 0>(0);

                    esimd::simd<uint32_t, 64> b32_1 = b1.template bit_cast_view<uint32_t>().read();
                    esimd::simd<uint32_t, 64> lo1 = ((b32_1 & 0x00070007u) << 9) | ((b32_1 & 0x00080008u) << 12);
                    esimd::simd<uint32_t, 64> hi1 = ((b32_1 & 0x00700070u) << 5) | ((b32_1 & 0x00800080u) << 8);
                    esimd::simd<float, 128> c1 = xmx::dpas<8, 8, float>(Be1, lo1.template bit_cast_view<sycl::half>().read());
                    c1 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c1, Bo1, hi1.template bit_cast_view<sycl::half>().read());
                    esimd::simd<float, 8> sw8_1 = sw1.template select<8, 1>(rb * 8);
                    acc[rb] += c1 * sw8_1.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                }
            }
            const float k2 = 2.f * 1.4426950408889634f / clamp;
            esimd::simd<sycl::half, 256> oe(0.f), oo(0.f);
            if constexpr (KS > 1) {
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    esimd::simd<float, 8 * MBLK> xm;
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                        xm.template select<MBLK, 1>(r * MBLK) = acc[rb].template select<MBLK, 1>(r * 16);
                    esimd::slm_block_store<float, 8 * MBLK>(uint32_t(((ks * RB + rb) * 8 * MBLK) * sizeof(float)), xm);
                }
                esimd::barrier();
                if (ks != 0) return;
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    esimd::simd<float, 8 * MBLK> xm = esimd::slm_block_load<float, 8 * MBLK>(uint32_t((rb * 8 * MBLK) * sizeof(float)));
#pragma unroll
                    for (int k = 1; k < KS; ++k)
                        xm += esimd::slm_block_load<float, 8 * MBLK>(uint32_t(((k * RB + rb) * 8 * MBLK) * sizeof(float)));
                    esimd::simd<float, 8 * MBLK> e = esimd::exp2(esimd::min(xm * k2, 60.f));
                    esimd::simd<float, 8 * MBLK> th = clamp * (1.f - 2.f / (e + 1.f));
                    esimd::simd<float, 8 * MBLK> a = esimd::max(th, 0.f);
                    esimd::simd<sycl::half, 8 * MBLK> ah = a * a;
#pragma unroll
                    for (int gg = 0; gg < 2; ++gg) {
                        const int j = rb * 2 + gg;
                        oe.template select<MBLK, 2>(j * 32 + 0) = ah.template select<MBLK, 1>((gg * 4 + 0) * MBLK);
                        oo.template select<MBLK, 2>(j * 32 + 0) = ah.template select<MBLK, 1>((gg * 4 + 1) * MBLK);
                        oe.template select<MBLK, 2>(j * 32 + 1) = ah.template select<MBLK, 1>((gg * 4 + 2) * MBLK);
                        oo.template select<MBLK, 2>(j * 32 + 1) = ah.template select<MBLK, 1>((gg * 4 + 3) * MBLK);
                    }
                }
            }
            sycl::half* dst = h_vnni + (size_t(u) * NT + kbo) * 512;
            esimd::block_store<sycl::half, 256>(dst, oe, esimd::properties{esimd::alignment<64>});
            esimd::block_store<sycl::half, 256>(dst + 256, oo, esimd::properties{esimd::alignment<64>});
        });
    });
}

inline sycl::event expert_up_half_xmx32(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, int maxU,
                                        const sycl::half* z_vnni, sycl::half* h_vnni, float clamp = 16.f,
                                        int M = 16, ExpertHalfLayout L = {}) {
    if (M <= 4) return expert_up_half_xmx32_impl<2, 4>(q, u_slots, u_n, maxU, z_vnni, h_vnni, clamp, L);
    if (M <= 8) return expert_up_half_xmx32_impl<2, 8>(q, u_slots, u_n, maxU, z_vnni, h_vnni, clamp, L);
    return expert_up_half_xmx32_impl<2, 16>(q, u_slots, u_n, maxU, z_vnni, h_vnni, clamp, L);
}

// 32-byte double-KB FP16 XMX Half-Expert Down (verified 373 GB/s = 2.13 ms x28 on Arc Pro B65!)
template <int RB = 2, int KS = 4, int MBLK = 4>
sycl::event expert_down_half_xmx32_impl(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, const uint32_t* u_mask,
                                   int maxU, const sycl::half* h_vnni, int M, int tok_stride, float* y_part,
                                   ExpertHalfLayout L = {}) {
    namespace esimd = sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    namespace xes = sycl::ext::intel::experimental::esimd;
    constexpr int ROWS = RB * 8, N = kLatent, K = kHalfHidden, KB = K / 32, KB2 = K / 64, NT = N / ROWS;
    const size_t groups = size_t(maxU) * NT;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(groups * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<ROWS * MBLK * KS * sizeof(float)>();
            const int g = int(it.get_group(0));
            const int ks = int(it.get_local_id(0));
            const int u = g / NT;
            if (u >= *u_n) return;
            const int n0 = (g % NT) * ROWS;
            const uint32_t mask = u_mask[u];
            const uint8_t* base = u_slots[u];
            const uint8_t* w2 = base + L.w2;
            const uint8_t* w2s = base + L.w2_scale;
            const sycl::half* hu = h_vnni + size_t(u) * KB * 512;
            esimd::simd<float, 128> acc[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) acc[rb] = 0.f;
            xes::config_2d_mem_access<uint8_t, 32, 8, 1> w_cfg(w2, uint32_t(1024 - 1), uint32_t(N - 1), uint32_t(1024 - 1), 0, 0);
            xes::config_2d_mem_access<uint8_t, 16, ROWS, 1> s_cfg(w2s, uint32_t(KB - 1), uint32_t(N - 1), uint32_t(KB - 1), 0, uint32_t(n0));
            esimd::simd<uint8_t, ROWS * 16> sc16;
            int loaded_blk = -1;
            for (int kb2 = ks; kb2 < KB2; kb2 += KS) {
                const int kb0 = kb2 * 2, kb1 = kb0 + 1;
                const int sblk = kb0 >> 4;
                if (sblk != loaded_blk) {
                    s_cfg.set_x(uint32_t(sblk * 16));
                    sc16 = xes::lsc_load_2d<uint8_t, 16, ROWS, 1>(s_cfg);
                    loaded_blk = sblk;
                }
                esimd::simd<sycl::half, 256> Be0 = esimd::block_load<sycl::half, 256>(hu + size_t(kb0) * 512, esimd::properties{esimd::alignment<64>});
                esimd::simd<sycl::half, 256> Bo0 = esimd::block_load<sycl::half, 256>(hu + size_t(kb0) * 512 + 256, esimd::properties{esimd::alignment<64>});
                esimd::simd<sycl::half, 256> Be1 = esimd::block_load<sycl::half, 256>(hu + size_t(kb1) * 512, esimd::properties{esimd::alignment<64>});
                esimd::simd<sycl::half, 256> Bo1 = esimd::block_load<sycl::half, 256>(hu + size_t(kb1) * 512 + 256, esimd::properties{esimd::alignment<64>});
                esimd::simd<uint32_t, ROWS> se0 = sc16.template select<ROWS, 16>(kb0 & 15);
                esimd::simd<uint32_t, ROWS> se1 = sc16.template select<ROWS, 16>(kb1 & 15);
                esimd::simd<uint32_t, ROWS> sb0 = (se0 + 14u) << 23; sb0.merge(esimd::simd<uint32_t, ROWS>(0u), se0 == 0u);
                esimd::simd<uint32_t, ROWS> sb1 = (se1 + 14u) << 23; sb1.merge(esimd::simd<uint32_t, ROWS>(0u), se1 == 0u);
                esimd::simd<float, ROWS> sw0 = sb0.template bit_cast_view<float>().read();
                esimd::simd<float, ROWS> sw1 = sb1.template bit_cast_view<float>().read();
                w_cfg.set_x(uint32_t(kb2 * 32));
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    w_cfg.set_y(uint32_t(n0 + rb * 8));
                    esimd::simd<uint8_t, 256> nb = xes::lsc_load_2d<uint8_t, 32, 8, 1>(w_cfg);
                    esimd::simd<uint16_t, 128> b0, b1;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        b0.template select<16, 1>(r * 16) = nb.template select<16, 1>(r * 32);
                        b1.template select<16, 1>(r * 16) = nb.template select<16, 1>(r * 32 + 16);
                    }
                    esimd::simd<uint32_t, 64> b32_0 = b0.template bit_cast_view<uint32_t>().read();
                    esimd::simd<uint32_t, 64> lo0 = ((b32_0 & 0x00070007u) << 9) | ((b32_0 & 0x00080008u) << 12);
                    esimd::simd<uint32_t, 64> hi0 = ((b32_0 & 0x00700070u) << 5) | ((b32_0 & 0x00800080u) << 8);
                    esimd::simd<float, 128> c0 = xmx::dpas<8, 8, float>(Be0, lo0.template bit_cast_view<sycl::half>().read());
                    c0 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c0, Bo0, hi0.template bit_cast_view<sycl::half>().read());
                    esimd::simd<float, 8> sw8_0 = sw0.template select<8, 1>(rb * 8);
                    acc[rb] += c0 * sw8_0.template replicate_vs_w_hs<8, 1, 16, 0>(0);

                    esimd::simd<uint32_t, 64> b32_1 = b1.template bit_cast_view<uint32_t>().read();
                    esimd::simd<uint32_t, 64> lo1 = ((b32_1 & 0x00070007u) << 9) | ((b32_1 & 0x00080008u) << 12);
                    esimd::simd<uint32_t, 64> hi1 = ((b32_1 & 0x00700070u) << 5) | ((b32_1 & 0x00800080u) << 8);
                    esimd::simd<float, 128> c1 = xmx::dpas<8, 8, float>(Be1, lo1.template bit_cast_view<sycl::half>().read());
                    c1 = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c1, Bo1, hi1.template bit_cast_view<sycl::half>().read());
                    esimd::simd<float, 8> sw8_1 = sw1.template select<8, 1>(rb * 8);
                    acc[rb] += c1 * sw8_1.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                }
            }
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) {
                if constexpr (MBLK < 16) {
                    esimd::simd<float, 8 * MBLK> xm;
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                        xm.template select<MBLK, 1>(r * MBLK) = acc[rb].template select<MBLK, 1>(r * 16);
                    esimd::slm_block_store<float, 8 * MBLK>(uint32_t(((ks * RB + rb) * 8 * MBLK) * sizeof(float)), xm);
                } else {
                    esimd::slm_block_store<float, 128>(uint32_t(((ks * RB + rb) * 128) * sizeof(float)), acc[rb]);
                }
            }
            esimd::barrier();
            if (ks == 0) {
                esimd::simd<float, 8 * MBLK> sum[RB];
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    sum[rb] = esimd::slm_block_load<float, 8 * MBLK>(uint32_t((rb * 8 * MBLK) * sizeof(float)));
#pragma unroll
                    for (int k = 1; k < KS; ++k)
                        sum[rb] += esimd::slm_block_load<float, 8 * MBLK>(uint32_t(((k * RB + rb) * 8 * MBLK) * sizeof(float)));
                }
                for (int m = 0; m < M; ++m) {
                    if (!(mask & (1u << m))) continue;
                    esimd::simd<float, ROWS> o;
#pragma unroll
                    for (int rb = 0; rb < RB; ++rb) o.template select<8, 1>(rb * 8) = sum[rb].template select<8, MBLK>(m);
                    esimd::block_store<float, ROWS>(y_part + (size_t(u) * tok_stride + m) * N + n0, o, esimd::properties{esimd::alignment<16>});
                }
            }
        });
    });
}


template <int RB = 2, int KS = 4>
inline sycl::event expert_down_half_xmx32(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, const uint32_t* u_mask,
                                          int maxU, const sycl::half* h_vnni, int M, int tok_stride, float* y_part,
                                          ExpertHalfLayout L = {}) {
    if (M <= 4) return expert_down_half_xmx32_impl<RB, KS, 4>(q, u_slots, u_n, u_mask, maxU, h_vnni, M, tok_stride, y_part, L);
    if (M <= 8) return expert_down_half_xmx32_impl<RB, KS, 8>(q, u_slots, u_n, u_mask, maxU, h_vnni, M, tok_stride, y_part, L);
    return expert_down_half_xmx32_impl<RB, KS, 16>(q, u_slots, u_n, u_mask, maxU, h_vnni, M, tok_stride, y_part, L);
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
