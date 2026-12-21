#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <vector>
#include "device/devices.hpp"
#include "kernels/gemm_w8a8_esimd.hpp"
#include "kernels/gemv_mt_esimd.hpp"

using namespace nemo::kernels;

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
        q.memset(qs, 2, size_t(Np) * K);
        q.memset(d, 0x3c, size_t(Np) * (K / 32) * 2);
        q.memset(dT, 0x3c, size_t(K / 32) * Np * 2);
        q.memset(x, 0, size_t(16) * K * 4);
        q.wait();
        const size_t b = size_t(N) * K + size_t(N) * (K / 32) * 2;
        const int it = (N > 20000) ? 50 : 400;
        double m4_mt = measure_gbps(q, b, it, [&] { gemv_w8_mt(q, qs, d, x, K, y, Np, N, K, 4); });
        double m4_xmx1 = measure_gbps(q, b, it, [&] { quantize_act_q8(q, x, K, 4, K, aq); gemm_w8a8<1, 1>(q, qs, dT, aq, y, Np, N); });
        double m4_xmx2 = measure_gbps(q, b, it, [&] { quantize_act_q8(q, x, K, 4, K, aq); gemm_w8a8<2, 1>(q, qs, dT, aq, y, Np, N); });
        double m4_xmx4 = measure_gbps(q, b, it, [&] { quantize_act_q8(q, x, K, 4, K, aq); gemm_w8a8<4, 1>(q, qs, dT, aq, y, Np, N); });
        double m16_xmx2 = measure_gbps(q, b, it, [&] { quantize_act_q8(q, x, K, 16, K, aq); gemm_w8a8<2, 1>(q, qs, dT, aq, y, Np, N); });
        std::printf("%-10s (%6dx%-4d): M4 gemv_mt=%5.1f | XMX<1,1>=%5.1f  XMX<2,1>=%5.1f  XMX<4,1>=%5.1f | M16 XMX<2,1>=%5.1f GB/s\n",
                    label, N, K, m4_mt, m4_xmx1, m4_xmx2, m4_xmx4, m16_xmx2);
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
