#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <vector>
#include "device/devices.hpp"
#include "kernels/gemv_mt_esimd.hpp"

namespace esimd = sycl::ext::intel::esimd;

// Method 1: FP16 dot per 32-element block, FP32 block scale + reduction.
// Exact int8->half, 2x Xe2 ALU rate, zero activation quantization error beyond FP16!
template <int ROWS, int T, int MT, int KC>
sycl::event gemv_w8_mt_fp16(sycl::queue& q, const int8_t* qs, const uint16_t* d, const float* x, int ldx,
                            float* y, int ldy, int N, int K, int M) {
    constexpr int NB = KC / 32;
    const int groups = (N + ROWS - 1) / ROWS;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(size_t(groups) * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<ROWS * MT * T * sizeof(float)>();
            const int g = int(it.get_group(0));
            const int t = int(it.get_local_id(0));
            const int r0 = g * ROWS;
            const int chunks = K / KC;
            const int KB = K / 32;
            esimd::simd<float, 32> acc[ROWS][MT];
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;
            for (int c = t; c < chunks; c += T) {
                esimd::simd<sycl::half, KC> xh[MT];
#pragma unroll
                for (int m = 0; m < MT; ++m)
                    if (m < M) xh[m] = esimd::block_load<float, KC>(x + size_t(m) * ldx + c * KC, esimd::properties{esimd::alignment<16>});
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const int row = (r0 + r < N) ? r0 + r : N - 1;
                    const esimd::simd<int8_t, KC> w8 = esimd::block_load<int8_t, KC>(
                        qs + size_t(row) * K + size_t(c) * KC, esimd::properties{esimd::alignment<16>});
                    const esimd::simd<sycl::half, NB> sh = esimd::block_load<sycl::half, NB>(
                        reinterpret_cast<const sycl::half*>(d) + size_t(row) * KB + size_t(c) * NB, esimd::properties{esimd::alignment<4>});
                    esimd::simd<sycl::half, KC> wh = w8;
                    const esimd::simd<float, NB> sf = sh;
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        const esimd::simd<sycl::half, 32> wb = wh.template select<32, 1>(b * 32);
                        const float sb = float(sf[b]);
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            if (m < M) {
                                const esimd::simd<sycl::half, 32> p = wb * xh[m].template select<32, 1>(b * 32);
                                acc[r][m] += esimd::simd<float, 32>(p) * sb;
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const float s = esimd::reduce<float>(acc[r][m], std::plus<>());
                    esimd::slm_scalar_store<float>(uint32_t(((r * MT + m) * T + t) * sizeof(float)), s);
                }
            esimd::barrier();
            if (t < ROWS * MT) {
                const int r = t / MT, m = t % MT;
                if (r0 + r < N && m < M) {
                    const esimd::simd<float, T> v = esimd::slm_block_load<float, T>(uint32_t((r * MT + m) * T * sizeof(float)));
                    y[size_t(m) * ldy + r0 + r] = esimd::reduce<float>(v, std::plus<>());
                }
            }
        });
    });
}

// Method 2: INT8 DP4A per-32 block dynamic activation quant (4x-8x faster ALU on Xe2!).
template <int ROWS, int T, int MT, int KC>
sycl::event gemv_w8_mt_dp4a(sycl::queue& q, const int8_t* qs, const uint16_t* d, const float* x, int ldx,
                            float* y, int ldy, int N, int K, int M) {
    constexpr int NB = KC / 32;
    const int groups = (N + ROWS - 1) / ROWS;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(size_t(groups) * T, T), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<ROWS * MT * T * sizeof(float)>();
            const int g = int(it.get_group(0));
            const int t = int(it.get_local_id(0));
            const int r0 = g * ROWS;
            const int chunks = K / KC;
            const int KB = K / 32;
            esimd::simd<float, 8> acc[ROWS][MT];
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;
            for (int c = t; c < chunks; c += T) {
                esimd::simd<uint32_t, KC / 4> xq[MT];
                esimd::simd<float, NB> xs[MT];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        esimd::simd<float, KC> xf = esimd::block_load<float, KC>(x + size_t(m) * ldx + c * KC, esimd::properties{esimd::alignment<16>});
                        esimd::simd<int8_t, KC> qi;
#pragma unroll
                        for (int b = 0; b < NB; ++b) {
                            const esimd::simd<float, 32> xb = xf.template select<32, 1>(b * 32);
                            const float amax = esimd::hmax<float>(esimd::abs(xb));
                            const float sc = amax * (1.f / 127.f);
                            const float inv = sc > 0.f ? (1.f / sc) : 0.f;
                            xs[m][b] = sc;
                            qi.template select<32, 1>(b * 32) = esimd::convert<int8_t>(esimd::rnde<float, 32>(xb * inv));
                        }
                        xq[m] = qi.template bit_cast_view<uint32_t>().read();
                    }
                }
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const int row = (r0 + r < N) ? r0 + r : N - 1;
                    esimd::simd<int8_t, KC> w8 = esimd::block_load<int8_t, KC>(
                        qs + size_t(row) * K + size_t(c) * KC, esimd::properties{esimd::alignment<16>});
                    esimd::simd<uint32_t, KC / 4> w32 = w8.template bit_cast_view<uint32_t>().read();
                    const esimd::simd<sycl::half, NB> sh = esimd::block_load<sycl::half, NB>(
                        reinterpret_cast<const sycl::half*>(d) + size_t(row) * KB + size_t(c) * NB, esimd::properties{esimd::alignment<4>});
                    const esimd::simd<float, NB> sf = sh;
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        esimd::simd<uint32_t, 8> wb = w32.template select<8, 1>(b * 8);
                        const esimd::simd<int32_t, 8> wi = wb.template bit_cast_view<int32_t>().read();
                        const float sw = float(sf[b]);
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            if (m < M) {
                                esimd::simd<uint32_t, 8> xb32 = xq[m].template select<8, 1>(b * 8);
                                const esimd::simd<int32_t, 8> dp = esimd::dp4a<int32_t, int32_t, int32_t, int32_t, 8>(
                                    esimd::simd<int32_t, 8>(0), wi, xb32.template bit_cast_view<int32_t>().read());
                                const float sprod = sw * float(xs[m][b]);
                                acc[r][m] += esimd::simd<float, 8>(dp) * sprod;
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const float s = esimd::reduce<float>(acc[r][m], std::plus<>());
                    esimd::slm_scalar_store<float>(uint32_t(((r * MT + m) * T + t) * sizeof(float)), s);
                }
            esimd::barrier();
            if (t < ROWS * MT) {
                const int r = t / MT, m = t % MT;
                if (r0 + r < N && m < M) {
                    const esimd::simd<float, T> v = esimd::slm_block_load<float, T>(uint32_t((r * MT + m) * T * sizeof(float)));
                    y[size_t(m) * ldy + r0 + r] = esimd::reduce<float>(v, std::plus<>());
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
    auto test_shape = [&](const char* label, int N, int K) {
        int8_t* qs = sycl::malloc_device<int8_t>(size_t(N) * K, q);
        uint16_t* d = sycl::malloc_device<uint16_t>(size_t(N) * (K / 32), q);
        float* x = sycl::malloc_device<float>(size_t(6) * K, q);
        float* y = sycl::malloc_device<float>(size_t(6) * N, q);
        std::vector<int8_t> hq(size_t(N) * K, 3);
        std::vector<uint16_t> hd(size_t(N) * (K / 32), 0x3c00);
        std::vector<float> hx(size_t(6) * K, 0.5f);
        q.memcpy(qs, hq.data(), hq.size());
        q.memcpy(d, hd.data(), hd.size() * 2);
        q.memcpy(x, hx.data(), hx.size() * 4);
        q.wait();
        const size_t b = size_t(N) * K + size_t(N) * (K / 32) * 2;
        const int it = (N > 20000) ? 50 : 400;
        double m4_base = measure_gbps(q, b, it, [&] { nemo::kernels::gemv_w8_mt(q, qs, d, x, K, y, N, N, K, 4); });
        double m4_fp16 = measure_gbps(q, b, it, [&] { gemv_w8_mt_fp16<2, 6, 4, 128>(q, qs, d, x, K, y, N, N, K, 4); });
        double m4_dp4a = measure_gbps(q, b, it, [&] { gemv_w8_mt_dp4a<2, 6, 4, 128>(q, qs, d, x, K, y, N, N, K, 4); });
        double m4_dp4a_r4 = measure_gbps(q, b, it, [&] { gemv_w8_mt_dp4a<4, 6, 4, 128>(q, qs, d, x, K, y, N, N, K, 4); });
        double m6_dp4a = measure_gbps(q, b, it, [&] { gemv_w8_mt_dp4a<2, 6, 6, 128>(q, qs, d, x, K, y, N, N, K, 6); });
        float out0 = 0; q.memcpy(&out0, y, 4).wait();
        std::printf("%-10s (%6dx%-4d): M4 base=%5.1f  fp16=%5.1f  dp4a<2,6>=%5.1f  dp4a<4,6>=%5.1f | M6 dp4a=%5.1f GB/s (y0=%.1f want=%.1f)\n",
                    label, N, K, m4_base, m4_fp16, m4_dp4a, m4_dp4a_r4, m6_dp4a, out0, float(K) * 1.5f);
        sycl::free(qs, q); sycl::free(d, q); sycl::free(x, q); sycl::free(y, q);
    };
    test_shape("gdp_wo", 3072, 768);
    test_shape("gdp_proj", 8484, 3072);
    test_shape("sh_w1", 2048, 3072);
    test_shape("sh_w2", 3072, 2048);
    test_shape("lm_half", 131072, 3072);
    return 0;
}
