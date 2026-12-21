#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
#include "device/devices.hpp"
#include "kernels/gemm_w8a8_esimd.hpp"
#include "kernels/mxfp4_expert_esimd.hpp"

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace xes = sycl::ext::intel::experimental::esimd;
using namespace nemo::kernels;

// 2D-block-load K-split XMX DPAS W8A8 GEMM for M <= 16 (zero register spills, saturates all 20 Xe2 cores!).
template <int RB = 2, int KS = 4>
sycl::event gemm_w8a8_ks2d(sycl::queue& q, const int8_t* qs, const uint16_t* dT, const ActQ8& a, float* y, int ldy, int N) {
    constexpr int ROWS = RB * 8;
    const int K = a.K, KB = K / 32, M = a.M, Mpad = a.Mpad, TT = Mpad / 16, Np = scales_pad(N);
    const int row_tiles = (N + ROWS - 1) / ROWS;
    const int8_t* xq = a.q;
    const float* xs = a.s;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(size_t(row_tiles) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<ROWS * 16 * KS * sizeof(float)>();
            const int rt = int(it.get_group(0));
            const int ks = int(it.get_local_id(0));
            const int r0 = rt * ROWS;
            esimd::simd<float, 128> acc[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) acc[rb] = 0.f;

            xes::config_2d_mem_access<int8_t, 32, 8, 1> w_cfg(qs, uint32_t(K - 1), uint32_t(Np - 1), uint32_t(K - 1), 0, 0);
            for (int kb = ks; kb < KB; kb += KS) {
                esimd::simd<float, 16> s_x = esimd::block_load<float, 16>(xs + size_t(kb) * Mpad);
                esimd::simd<int8_t, 512> b_in = esimd::block_load<int8_t, 512>(xq + (size_t(kb) * TT) * 512);
                esimd::simd<sycl::half, ROWS> s_wh = esimd::block_load<sycl::half, ROWS>(
                    reinterpret_cast<const sycl::half*>(dT) + size_t(kb) * Np + r0);
                esimd::simd<float, ROWS> s_w = s_wh;
                w_cfg.set_x(uint32_t(kb * 32));
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    w_cfg.set_y(uint32_t(r0 + rb * 8));
                    esimd::simd<int8_t, 256> a_in = xes::lsc_load_2d<int8_t, 32, 8, 1>(w_cfg);
                    esimd::simd<int32_t, 128> c32 = xmx::dpas<8, 8, int32_t>(b_in, a_in);
                    esimd::simd<float, 128> cf = c32;
                    esimd::simd<float, 8> sw8 = s_w.template select<8, 1>(rb * 8);
                    acc[rb] += cf * (sw8.template replicate_vs_w_hs<8, 1, 16, 0>(0) * s_x.template replicate<8>());
                }
            }
#pragma unroll
            for (int rb = 0; rb < RB; ++rb)
                esimd::slm_block_store<float, 128>(uint32_t(((ks * RB + rb) * 128) * sizeof(float)), acc[rb]);
            esimd::barrier();
            for (int rb = ks; rb < RB; rb += KS) {
                esimd::simd<float, 128> sum = esimd::slm_block_load<float, 128>(uint32_t((rb * 128) * sizeof(float)));
#pragma unroll
                for (int k = 1; k < KS; ++k)
                    sum += esimd::slm_block_load<float, 128>(uint32_t(((k * RB + rb) * 128) * sizeof(float)));
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = r0 + rb * 8 + r;
                    if (row < N) {
                        for (int t = 0; t < M; ++t) y[size_t(t) * ldy + row] = sum[r * 16 + t];
                    }
                }
            }
        });
    });
}

// TP2 Half-Expert layout (kHalfHidden = 2048 per GPU -> 1,671,168 bytes/expert)
constexpr int kHalfHidden = 2048;
struct ExpertHalfLayout {
    uint32_t w1 = 0, w1_scale = 786432, w2 = 835584, w2_scale = 1622016;
};

// M=1 Half-Expert Up: N=2048, K=768, R=16, S=3, D32=1
template <int R = 16, int S = 3>
sycl::event expert_up_half_v3(sycl::queue& q, const uint8_t* const* slots, int n_experts, const float* z, sycl::half* h,
                              ExpertHalfLayout L = {}) {
    constexpr int K = kLatent, N = kHalfHidden, KS = K / S;
    const int blocks = N / R;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(size_t(blocks) * n_experts * S, S), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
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

// M=1 Half-Expert Down: N=768, K=2048, R=4, S=4 (KS=512 = 2 chunks of 256), D32=1
template <int R = 4, int S = 4, int MAXE = 16>
sycl::event expert_down_half_v3(sycl::queue& q, const uint8_t* const* slots, int n_experts, const sycl::half* h,
                                const float* gate, float* y, ExpertHalfLayout L = {}) {
    constexpr int K = kHalfHidden, N = kLatent, KS = K / S;
    const int groups = N / R;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(size_t(groups) * n_experts * S, size_t(n_experts) * S), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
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

// Multi-token Deduplicated Half-Expert Up: R=8, S=3 (KS=256), loads w1 ONCE for all active tokens m!
template <int R = 8, int S = 3>
sycl::event expert_up_half_mt(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, const uint32_t* u_mask,
                              int maxU, const float* z, int ldz, int M, sycl::half* h, ExpertHalfLayout L = {}) {
    constexpr int K = kLatent, N = kHalfHidden, KS = K / S;
    const int blocks = N / R;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(size_t(blocks) * maxU * S, S), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<R * S * sizeof(float)>();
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
            // Load R rows of 128 packed bytes ONCE (R=8 -> 1024 B = 16 GRFs, 0 spills!)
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
                    esimd::block_store<sycl::half, R>(h + (size_t(u) * kMtTok + m) * N + r0, outh);
                }
                esimd::barrier();
            }
        });
    });
}

// Stage 2A: Deduplicated Half-Expert Down Partial: N=768, K=2048, R=4, S=4 (KS=512 = 2 chunks of 256).
// Loads w2 ONCE for all active tokens m routed to u! Writes y_part[(u*kMtTok + m)*768 + r0] (L2 cached!).
template <int R = 4, int S = 4>
sycl::event expert_down_half_part(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, const uint32_t* u_mask,
                                  int maxU, const sycl::half* h, int M, float* y_part, ExpertHalfLayout L = {}) {
    constexpr int K = kHalfHidden, N = kLatent, KS = K / S;
    const int blocks = N / R;
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(size_t(blocks) * maxU * S, S), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<R * S * sizeof(float)>();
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
                esimd::slm_block_store<float, R>(uint32_t(sidx * R * sizeof(float)), part[m]);
                esimd::barrier();
                if (sidx == 0) {
                    esimd::simd<float, R> sum = part[m];
#pragma unroll
                    for (int k = 1; k < S; ++k) sum += esimd::slm_block_load<float, R>(uint32_t(k * R * sizeof(float)));
                    esimd::block_store<float, R>(y_part + (size_t(u) * kMtTok + m) * N + r0, sum);
                }
                esimd::barrier();
            }
        });
    });
}

// Stage 2B: Combine L2-cached partials across unique experts u = 0..nu-1
inline sycl::event expert_down_combine(sycl::queue& q, const float* y_part, const float* u_g, const int32_t* u_n,
                                       int M, float* y, int ldy) {
    constexpr int N = kLatent, V = 64;
    const int chunks = N / V;  // 12
    return q.parallel_for(sycl::nd_range<2>({size_t(M), size_t(chunks)}, {1, 1}),
                          [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int m = int(it.get_global_id(0));
        const int c0 = int(it.get_global_id(1)) * V;
        const int nu = *u_n;
        esimd::simd<float, V> acc = 0.f;
        for (int u = 0; u < nu; ++u) {
            const float g = u_g[u * kMtTok + m];
            if (g != 0.f) {
                acc += g * esimd::block_load<float, V>(y_part + (size_t(u) * kMtTok + m) * N + c0, esimd::properties{esimd::alignment<16>});
            }
        }
        esimd::block_store<float, V>(y + size_t(m) * ldy + c0, acc, esimd::properties{esimd::alignment<16>});
    });
}

template <typename Fn>
double measure_us(sycl::queue& q, int iters, Fn&& fn) {
    for (int i = 0; i < 10; ++i) fn();
    q.wait();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    q.wait();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
}

int main() {
    auto gpus = nemo::enumerate_gpus();
    sycl::queue q(gpus[0].dev, sycl::property::queue::in_order{});
    ActQ8 aq = ActQ8::alloc(q, 16, 4096);
    std::printf("=== 1) 2D-LOAD K-SPLIT XMX DPAS (M=4) ===\n");
    auto test_xmx = [&](const char* label, int N, int K) {
        const int Np = scales_pad(N);
        int8_t* qs = sycl::malloc_device<int8_t>(size_t(Np) * K, q);
        uint16_t* dT = sycl::malloc_device<uint16_t>(size_t(K / 32) * Np, q);
        float* x = sycl::malloc_device<float>(size_t(16) * K, q);
        float* y = sycl::malloc_device<float>(size_t(16) * Np, q);
        q.memset(qs, 2, size_t(Np) * K); q.memset(dT, 0x3c, size_t(K / 32) * Np * 2); q.memset(x, 0, size_t(16) * K * 4); q.wait();
        const double gb = (size_t(N) * K + size_t(N) * (K / 32) * 2) / 1e9;
        const int it = (N > 20000) ? 60 : 400;
        double us2 = measure_us(q, it, [&] { quantize_act_q8(q, x, K, 4, K, aq); gemm_w8a8_ks2d<2, 2>(q, qs, dT, aq, y, Np, N); });
        double us4 = measure_us(q, it, [&] { quantize_act_q8(q, x, K, 4, K, aq); gemm_w8a8_ks2d<2, 4>(q, qs, dT, aq, y, Np, N); });
        double us8 = measure_us(q, it, [&] { quantize_act_q8(q, x, K, 4, K, aq); gemm_w8a8_ks2d<2, 8>(q, qs, dT, aq, y, Np, N); });
        std::printf("%-10s (%6dx%-4d): KS2=%5.1f  KS4=%5.1f  KS8=%5.1f GB/s\n", label, N, K, gb*1e6/us2, gb*1e6/us4, gb*1e6/us8);
        sycl::free(qs, q); sycl::free(dT, q); sycl::free(x, q); sycl::free(y, q);
    };
    test_xmx("gdp_wo", 3072, 768);
    test_xmx("gdp_proj", 8484, 3072);
    test_xmx("sh_w1", 2048, 3072);
    test_xmx("sh_w2", 3072, 2048);
    test_xmx("lm_half", 131072, 3072);

    std::printf("\n=== 2) TP2 HALF-EXPERT MXFP4 (M=1 AND M=4 DEDUP, 28 LAYERS EQUIV) ===\n");
    constexpr size_t kHalfBytes = 1671168;
    constexpr int NE = 40;
    uint8_t* pool = sycl::malloc_device<uint8_t>(NE * kHalfBytes, q);
    q.memset(pool, 0x33, NE * kHalfBytes);
    const uint8_t** slots = sycl::malloc_device<const uint8_t*>(40, q);
    std::vector<const uint8_t*> hs(40);
    for (int i = 0; i < 40; ++i) hs[i] = pool + i * kHalfBytes;
    q.memcpy(slots, hs.data(), 40 * sizeof(void*));
    float* z = sycl::malloc_device<float>(4 * 1280, q);
    sycl::half* h = sycl::malloc_device<sycl::half>(40 * kMtTok * kHalfHidden, q);
    float* y_part = sycl::malloc_device<float>(40 * kMtTok * kLatent, q);
    float* y = sycl::malloc_device<float>(4 * 3840, q);
    float* gate = sycl::malloc_device<float>(16, q);
    float* u_g = sycl::malloc_device<float>(40 * kMtTok, q);
    uint32_t* u_mask = sycl::malloc_device<uint32_t>(40, q);
    int32_t* u_n = sycl::malloc_device<int32_t>(1, q);
    // Simulate realistic M=4 with 22 unique experts (avg 1.82 tokens per expert)
    std::vector<uint32_t> hm(40, 0);
    std::vector<float> hg(40 * kMtTok, 0.f);
    for (int u = 0; u < 22; ++u) {
        hm[u] = (u < 14) ? 0x3u : ((u < 18) ? 0x7u : 0x1u);  // 28+12+4 = 44 assignments across 22 unique experts
        for (int m = 0; m < 4; ++m) if (hm[u] & (1u << m)) hg[u * kMtTok + m] = 0.25f;
    }
    int32_t nu_val = 22;
    q.memcpy(u_mask, hm.data(), 40 * 4);
    q.memcpy(u_g, hg.data(), hg.size() * 4);
    q.memcpy(u_n, &nu_val, 4);
    q.memset(z, 0, 4 * 1280 * 4);
    q.memset(gate, 0, 16 * 4);
    q.wait();

    double m1_us = measure_us(q, 200, [&] {
        expert_up_half_v3<16, 3>(q, slots, 10, z, h);
        expert_down_half_v3<4, 4>(q, slots, 10, h, gate, y);
    });
    double m4_pertok_us = measure_us(q, 100, [&] {
        for (int m = 0; m < 4; ++m) {
            expert_up_half_v3<16, 3>(q, slots + m * 10, 10, z + m * 1280, h);
            expert_down_half_v3<4, 4>(q, slots + m * 10, 10, h, gate, y + m * 3840);
        }
    });
    double m4_dedup_us = measure_us(q, 100, [&] {
        expert_up_half_mt<8, 3>(q, slots, u_n, u_mask, 40, z, 1280, 4, h);
        expert_down_half_part<4, 4>(q, slots, u_n, u_mask, 40, h, 4, y_part);
        expert_down_combine(q, y_part, u_g, u_n, 4, y, 3840);
    });
    std::printf("M=1 half-expert (10 experts):     %6.1f us/layer -> 28 layers = %5.2f ms (%.0f GB/s)\n",
                m1_us, m1_us * 28 / 1e3, (10.0 * kHalfBytes / 1e9) / (m1_us * 1e-6));
    std::printf("M=4 per-token   (40 experts):     %6.1f us/layer -> 28 layers = %5.2f ms (%.0f GB/s)\n",
                m4_pertok_us, m4_pertok_us * 28 / 1e3, (40.0 * kHalfBytes / 1e9) / (m4_pertok_us * 1e-6));
    std::printf("M=4 DEDUP 2-stg (22 uniq exp):    %6.1f us/layer -> 28 layers = %5.2f ms (%.0f GB/s)\n",
                m4_dedup_us, m4_dedup_us * 28 / 1e3, (22.0 * kHalfBytes / 1e9) / (m4_dedup_us * 1e-6));
    sycl::free(pool, q); sycl::free(slots, q); sycl::free(z, q); sycl::free(h, q);
    sycl::free(y_part, q); sycl::free(y, q); sycl::free(gate, q); sycl::free(u_g, q);
    sycl::free(u_mask, q); sycl::free(u_n, q); aq.free(q);
    return 0;
}
