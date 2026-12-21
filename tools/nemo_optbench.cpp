#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
#include "device/devices.hpp"
#include "kernels/gemm_w8a8_esimd.hpp"
#include "kernels/gemv_mt_esimd.hpp"
#include "kernels/mxfp4_expert_esimd.hpp"

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using namespace nemo::kernels;

// K-split XMX DPAS W8A8 GEMM for few tokens (M <= 16, TB = 1):
// KS threads per work-group split K/32 blocks, then reduce in SLM!
// Saturates all 20 Xe2 cores on Arc Pro B65 at M = 2..16!
template <int RB = 2, int KS = 4>
sycl::event gemm_w8a8_ksplit(sycl::queue& q, const int8_t* qs, const uint16_t* dT, const ActQ8& a, float* y, int ldy, int N) {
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

            for (int kb = ks; kb < KB; kb += KS) {
                esimd::simd<float, 16> s_x = esimd::block_load<float, 16>(xs + size_t(kb) * Mpad);
                esimd::simd<int8_t, 512> b_in = esimd::block_load<int8_t, 512>(xq + (size_t(kb) * TT) * 512);
                esimd::simd<sycl::half, ROWS> s_wh = esimd::block_load<sycl::half, ROWS>(
                    reinterpret_cast<const sycl::half*>(dT) + size_t(kb) * Np + r0);
                esimd::simd<float, ROWS> s_w = s_wh;
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    esimd::simd<int8_t, 256> a_in;
                    const int base_r = r0 + rb * 8;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        a_in.template select<32, 1>(r * 32) =
                            esimd::block_load<int8_t, 32>(qs + size_t(base_r + r) * K + kb * 32,
                                                          esimd::properties{esimd::alignment<16>});
                    }
                    esimd::simd<int32_t, 128> c32 = xmx::dpas<8, 8, int32_t>(b_in, a_in);
                    esimd::simd<float, 128> cf = c32;
                    esimd::simd<float, 8> sw8 = s_w.template select<8, 1>(rb * 8);
                    // scale[r][t] = sw8[r] * s_x[t]
                    esimd::simd<float, 128> sw_rep = sw8.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                    esimd::simd<float, 128> sx_rep = s_x.template replicate<8>();
                    acc[rb] += cf * (sw_rep * sx_rep);
                }
            }
            // Store to SLM [ks][ROWS][16]
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) {
                esimd::slm_block_store<float, 128>(uint32_t(((ks * RB + rb) * 128) * sizeof(float)), acc[rb]);
            }
            esimd::barrier();
            // Parallel reduce across KS: each thread reduces ROWS/KS rows (or thread 0..RB-1)
            for (int rb = ks; rb < RB; rb += KS) {
                esimd::simd<float, 128> sum = esimd::slm_block_load<float, 128>(uint32_t((rb * 128) * sizeof(float)));
#pragma unroll
                for (int k = 1; k < KS; ++k) {
                    sum += esimd::slm_block_load<float, 128>(uint32_t(((k * RB + rb) * 128) * sizeof(float)));
                }
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = r0 + rb * 8 + r;
                    if (row < N) {
                        for (int t = 0; t < M; ++t) {
                            y[size_t(t) * ldy + row] = sum[r * 16 + t];
                        }
                    }
                }
            }
        });
    });
}

template <typename Fn>
double measure_gbps(sycl::queue& q, size_t bytes, int iters, Fn&& fn) {
    for (int i = 0; i < 10; ++i) fn();
    q.wait();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    q.wait();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters;
    return (bytes / 1e9) / s;
}

int main() {
    auto gpus = nemo::enumerate_gpus();
    sycl::queue q(gpus[0].dev, sycl::property::queue::in_order{});
    ActQ8 aq = ActQ8::alloc(q, 16, 4096);
    auto test_shape = [&](const char* label, int N, int K) {
        const int Np = scales_pad(N);
        int8_t* qs = sycl::malloc_device<int8_t>(size_t(Np) * K, q);
        uint16_t* d = sycl::malloc_device<uint16_t>(size_t(Np) * (K / 32), q);
        uint16_t* dT = sycl::malloc_device<uint16_t>(size_t(K / 32) * Np, q);
        float* x = sycl::malloc_device<float>(size_t(16) * K, q);
        float* y = sycl::malloc_device<float>(size_t(16) * Np, q);
        std::vector<int8_t> hq(size_t(Np) * K, 3);
        std::vector<uint16_t> hd(size_t(Np) * (K / 32), 0x3c00);
        std::vector<uint16_t> hdt(size_t(K / 32) * Np, 0x3c00);
        std::vector<float> hx(size_t(16) * K, 0.5f);
        q.memcpy(qs, hq.data(), hq.size());
        q.memcpy(d, hd.data(), hd.size() * 2);
        q.memcpy(dT, hdt.data(), hdt.size() * 2);
        q.memcpy(x, hx.data(), hx.size() * 4);
        q.wait();
        const size_t b = size_t(N) * K + size_t(N) * (K / 32) * 2;
        const int it = (N > 20000) ? 50 : 400;
        double m4_mt = measure_gbps(q, b, it, [&] { gemv_w8_mt(q, qs, d, x, K, y, Np, N, K, 4); });
        double m4_ks2 = measure_gbps(q, b, it, [&] { quantize_act_q8(q, x, K, 4, K, aq); gemm_w8a8_ksplit<2, 2>(q, qs, dT, aq, y, Np, N); });
        double m4_ks4 = measure_gbps(q, b, it, [&] { quantize_act_q8(q, x, K, 4, K, aq); gemm_w8a8_ksplit<2, 4>(q, qs, dT, aq, y, Np, N); });
        double m4_ks8 = measure_gbps(q, b, it, [&] { quantize_act_q8(q, x, K, 4, K, aq); gemm_w8a8_ksplit<2, 8>(q, qs, dT, aq, y, Np, N); });
        double m4_r1_ks8 = measure_gbps(q, b, it, [&] { quantize_act_q8(q, x, K, 4, K, aq); gemm_w8a8_ksplit<1, 8>(q, qs, dT, aq, y, Np, N); });
        float out0 = 0; q.memcpy(&out0, y, 4).wait();
        std::printf("%-10s (%6dx%-4d): M4 mt=%5.1f | XMX_KS<2,2>=%5.1f  <2,4>=%5.1f  <2,8>=%5.1f  <1,8>=%5.1f GB/s (y0=%.1f want=%.1f)\n",
                    label, N, K, m4_mt, m4_ks2, m4_ks4, m4_ks8, m4_r1_ks8, out0, float(K) * 1.5f);
        sycl::free(qs, q); sycl::free(d, q); sycl::free(dT, q); sycl::free(x, q); sycl::free(y, q);
    };
    test_shape("gdp_wo", 3072, 768);
    test_shape("gdp_proj", 8484, 3072);
    test_shape("sh_w1", 2048, 3072);
    test_shape("sh_w2", 3072, 2048);
    test_shape("lm_half", 131072, 3072);
    aq.free(q);
    return 0;
}
