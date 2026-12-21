#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/sycl.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "kernels/gemm_w8a8_esimd.hpp"
#include "kernels/mxfp4_expert_esimd.hpp"

using namespace nemo::kernels;

namespace xmx_f16 {
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace xes = sycl::ext::intel::experimental::esimd;

// Pack FP32 activations z [M][ldz] (K % 32 == 0, M <= 16) into even/odd VNNI2 FP16 tiles:
// For each kb in [0..K/32):
//   z_vnni[kb * 2 + 0]: 16 even-K elements (0,2,4,...,30) x 16 tokens in VNNI2 layout [8][16][2]
//   z_vnni[kb * 2 + 1]: 16 odd-K  elements (1,3,5,...,31) x 16 tokens in VNNI2 layout [8][16][2]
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
            // Even K: 4j, 4j+2; Odd K: 4j+1, 4j+3
            oe[j * 32 + t * 2 + 0] = sycl::half(zr[4 * j + 0]);
            oe[j * 32 + t * 2 + 1] = sycl::half(zr[4 * j + 2]);
            oo[j * 32 + t * 2 + 0] = sycl::half(zr[4 * j + 1]);
            oo[j * 32 + t * 2 + 1] = sycl::half(zr[4 * j + 3]);
        }
    });
}

// Zero-shuffle FP16 XMX DPAS Half-Expert Up (N=2048, K=768, M<=16):
// Decodes MXFP4 nibbles directly to exact FP16 (val * 2^-14) in 3 ALU ops (zero shuffle!).
// Fuses clamped_relu2(clamp=16) and writes hidden directly in VNNI2 even/odd FP16 for Down!
template <int WG = 8>
sycl::event expert_up_half_xmx_f16(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, int maxU,
                                   const sycl::half* z_vnni, sycl::half* h_vnni, float clamp = 16.f,
                                   ExpertHalfLayout L = {}) {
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
                esimd::simd<uint16_t, 128> lo = ((b & 0x7u) << 9) | ((b & 0x8u) << 12);
                esimd::simd<uint16_t, 128> hi = ((b & 0x70u) << 5) | ((b & 0x80u) << 8);
                esimd::simd<sycl::half, 128> Ae = lo.template bit_cast_view<sycl::half>().read();
                esimd::simd<sycl::half, 128> Ao = hi.template bit_cast_view<sycl::half>().read();
                esimd::simd<float, 128> c = xmx::dpas<8, 8, float>(Be, Ae);
                c = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c, Bo, Ao);
                esimd::simd<float, 8> sw8 = sw.template select<8, 1>(rb * 8);
                acc[rb] += c * sw8.template replicate_vs_w_hs<8, 1, 16, 0>(0);
            }
        }
        // Fused clamped_relu2(clamp) -> store directly as even/odd VNNI2 FP16 [512] halves!
        const float k2 = 2.f * 1.4426950408889634f / clamp;
        esimd::simd<sycl::half, 256> oe, oo;
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) {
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
        sycl::half* dst = h_vnni + (size_t(u) * NT + kbo) * 512;
        esimd::block_store<sycl::half, 256>(dst, oe, esimd::properties{esimd::alignment<64>});
        esimd::block_store<sycl::half, 256>(dst + 256, oo, esimd::properties{esimd::alignment<64>});
    });
}

// Zero-shuffle FP16 XMX DPAS Half-Expert Down (N=768, K=2048, M<=16)
template <int RB = 2, int KS = 2>
sycl::event expert_down_half_xmx_f16(sycl::queue& q, const uint8_t* const* u_slots, const int32_t* u_n, const uint32_t* u_mask,
                                     int maxU, const sycl::half* h_vnni, int M, int tok_stride, float* y_part,
                                     ExpertHalfLayout L = {}) {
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
                    esimd::simd<uint16_t, 128> lo = ((b & 0x7u) << 9) | ((b & 0x8u) << 12);
                    esimd::simd<uint16_t, 128> hi = ((b & 0x70u) << 5) | ((b & 0x80u) << 8);
                    esimd::simd<sycl::half, 128> Ae = lo.template bit_cast_view<sycl::half>().read();
                    esimd::simd<sycl::half, 128> Ao = hi.template bit_cast_view<sycl::half>().read();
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
}  // namespace xmx_f16

int main() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    constexpr int POOL = 64;
    uint8_t* pool = sycl::malloc_device<uint8_t>(size_t(POOL) * kHalfExpertBytes, q);
    std::vector<uint8_t> hpool(size_t(POOL) * kHalfExpertBytes);
    std::mt19937 rng(42);
    for (int e = 0; e < POOL; ++e) {
        uint8_t* p = hpool.data() + size_t(e) * kHalfExpertBytes;
        for (size_t i = 0; i < 786432; ++i) p[i] = uint8_t(rng());
        for (size_t i = 786432; i < 835584; ++i) p[i] = uint8_t(120 + (rng() % 7));
        for (size_t i = 835584; i < 1622016; ++i) p[i] = uint8_t(rng());
        for (size_t i = 1622016; i < kHalfExpertBytes; ++i) p[i] = uint8_t(120 + (rng() % 7));
    }
    q.memcpy(pool, hpool.data(), hpool.size()).wait();

    constexpr int MAX_M = 16, MAX_U = 64;
    std::vector<float> hz(size_t(MAX_M) * 1280);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (auto& v : hz) v = dist(rng);
    float* dz = sycl::malloc_device<float>(hz.size(), q);
    q.memcpy(dz, hz.data(), hz.size() * 4).wait();

    sycl::half* z_vnni = sycl::malloc_device<sycl::half>(24 * 512, q);
    sycl::half* h_vnni = sycl::malloc_device<sycl::half>(size_t(MAX_U) * 64 * 512, q);
    sycl::half* eh_ref = sycl::malloc_device<sycl::half>(size_t(MAX_U) * kMtTok * kHalfHidden, q);
    float* y_part = sycl::malloc_device<float>(size_t(MAX_U) * MAX_M * 768, q);
    float* y_out = sycl::malloc_device<float>(size_t(MAX_M) * 3840, q);
    float* y_ref = sycl::malloc_device<float>(size_t(MAX_M) * 3840, q);
    const uint8_t** uSlots = sycl::malloc_device<const uint8_t*>(MAX_U, q);
    float* uG = sycl::malloc_device<float>(size_t(MAX_U) * MAX_M, q);
    uint32_t* uMask = sycl::malloc_device<uint32_t>(MAX_U, q);
    int32_t* uN = sycl::malloc_device<int32_t>(1, q);

    auto test_case = [&](int M, int U) {
        std::vector<const uint8_t*> hs_slots(MAX_U, pool);
        std::vector<float> hg(size_t(MAX_U) * kMtTok, 0.f);
        std::vector<uint32_t> hm(MAX_U, 0u);
        for (int u = 0; u < U; ++u) {
            hs_slots[u] = pool + size_t(u % POOL) * kHalfExpertBytes;
            int m0 = u % M;
            hm[u] |= (1u << m0);
            if (u * kMtTok + m0 < int(hg.size())) hg[u * kMtTok + m0] = 0.25f;
            if (u < U / 2) {
                int m1 = (u + 1) % M;
                hm[u] |= (1u << m1);
                if (u * kMtTok + m1 < int(hg.size())) hg[u * kMtTok + m1] = 0.25f;
            }
        }
        q.memcpy(uSlots, hs_slots.data(), MAX_U * sizeof(void*));
        q.memcpy(uG, hg.data(), hg.size() * 4);
        q.memcpy(uMask, hm.data(), MAX_U * 4);
        q.memcpy(uN, &U, 4).wait();

        if (M <= 6) {
            expert_up_half_mt<8, 3>(q, uSlots, uN, uMask, U, dz + 512, 1280, M, eh_ref);
            expert_down_half_part<4, 4>(q, uSlots, uN, uMask, U, eh_ref, M, y_part);
            expert_down_combine(q, y_part, uG, uN, M, y_ref, 3840);
            q.wait();

            xmx_f16::pack_act_f16_eo(q, dz + 512, 1280, M, 768, z_vnni);
            xmx_f16::expert_up_half_xmx_f16<8>(q, uSlots, uN, U, z_vnni, h_vnni, 16.f);
            xmx_f16::expert_down_half_xmx_f16<2, 2>(q, uSlots, uN, uMask, U, h_vnni, M, kMtTok, y_part);
            expert_down_combine(q, y_part, uG, uN, M, y_out, 3840);
            q.wait();

            std::vector<float> a(M * 3840), b(M * 3840);
            q.memcpy(a.data(), y_ref, a.size() * 4);
            q.memcpy(b.data(), y_out, b.size() * 4).wait();
            double num = 0, den = 0;
            float maxd = 0;
            for (int m = 0; m < M; ++m)
                for (int c = 0; c < 768; ++c) {
                    float d = std::fabs(a[m * 3840 + c] - b[m * 3840 + c]);
                    maxd = std::max(maxd, d);
                    num += double(d) * d;
                    den += double(a[m * 3840 + c]) * a[m * 3840 + c];
                }
            std::printf("XMX-F16 Accuracy M=%d U=%d: rel_l2=%.6f max_abs=%.5f\n", M, U, std::sqrt(num / (den + 1e-12)), maxd);
        }

        auto bench = [&](const char* name, auto fn) {
            for (int i = 0; i < 5; ++i) fn();
            q.wait();
            const int iters = 40;
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) fn();
            q.wait();
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
            double bw = (double(U) * kHalfExpertBytes) / (us * 1e3);
            std::printf("  %-26s M=%2d U=%2d: %6.1f us/layer (%5.2f ms x28)  %5.1f GB/s\n", name, M, U, us, us * 28e-3, bw);
        };

        bench("xmx_f16 RB2 KS1", [&]() {
            xmx_f16::pack_act_f16_eo(q, dz + 512, 1280, M, 768, z_vnni);
            xmx_f16::expert_up_half_xmx_f16<8>(q, uSlots, uN, U, z_vnni, h_vnni, 16.f);
            xmx_f16::expert_down_half_xmx_f16<2, 1>(q, uSlots, uN, uMask, U, h_vnni, M, MAX_M, y_part);
        });
        bench("xmx_f16 RB2 KS2", [&]() {
            xmx_f16::pack_act_f16_eo(q, dz + 512, 1280, M, 768, z_vnni);
            xmx_f16::expert_up_half_xmx_f16<8>(q, uSlots, uN, U, z_vnni, h_vnni, 16.f);
            xmx_f16::expert_down_half_xmx_f16<2, 2>(q, uSlots, uN, uMask, U, h_vnni, M, MAX_M, y_part);
        });
        bench("xmx_f16 RB4 KS2", [&]() {
            xmx_f16::pack_act_f16_eo(q, dz + 512, 1280, M, 768, z_vnni);
            xmx_f16::expert_up_half_xmx_f16<8>(q, uSlots, uN, U, z_vnni, h_vnni, 16.f);
            xmx_f16::expert_down_half_xmx_f16<4, 2>(q, uSlots, uN, uMask, U, h_vnni, M, MAX_M, y_part);
        });
        bench("xmx_f16 RB2 KS4", [&]() {
            xmx_f16::pack_act_f16_eo(q, dz + 512, 1280, M, 768, z_vnni);
            xmx_f16::expert_up_half_xmx_f16<8>(q, uSlots, uN, U, z_vnni, h_vnni, 16.f);
            xmx_f16::expert_down_half_xmx_f16<2, 4>(q, uSlots, uN, uMask, U, h_vnni, M, MAX_M, y_part);
        });
    };

    test_case(4, 24);
    test_case(4, 30);
    test_case(8, 40);
    test_case(12, 48);
    return 0;
}
