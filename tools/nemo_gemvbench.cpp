#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <vector>
#include "device/devices.hpp"
#include "kernels/gemv_w8_esimd.hpp"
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
    std::printf("GPU0: %s\n", gpus[0].name.c_str());

    auto test_shape = [&](const char* label, int N, int K) {
        int8_t* qs = sycl::malloc_device<int8_t>(size_t(N) * K, q);
        uint8_t* q4 = sycl::malloc_device<uint8_t>(size_t(N) * (K / 2), q);
        uint16_t* d = sycl::malloc_device<uint16_t>(size_t(N) * (K / 32), q);
        float* x = sycl::malloc_device<float>(size_t(6) * K, q);
        float* y = sycl::malloc_device<float>(size_t(6) * N, q);
        q.memset(qs, 1, size_t(N) * K);
        q.memset(q4, 0x88, size_t(N) * (K / 2));
        q.memset(d, 0x3c, size_t(N) * (K / 32) * 2);
        q.memset(x, 0, size_t(6) * K * 4);
        q.wait();
        const size_t b_w8 = size_t(N) * K + size_t(N) * (K / 32) * 2;
        const size_t b_w4 = size_t(N) * (K / 2) + size_t(N) * (K / 32) * 2;
        const int it = (N > 20000) ? 50 : 400;
        double bw_base = measure_gbps(q, b_w8, it, [&] { gemv_w8<2, 8, 256>(q, qs, d, x, y, N, K); });
        double bw_t6_256 = (K % 256 == 0) ? measure_gbps(q, b_w8, it, [&] { gemv_w8<2, 6, 256>(q, qs, d, x, y, N, K); }) : 0;
        double bw_t12_256 = (K % 256 == 0) ? measure_gbps(q, b_w8, it, [&] { gemv_w8<2, 12, 256>(q, qs, d, x, y, N, K); }) : 0;
        double bw_r4_t6 = measure_gbps(q, b_w8, it, [&] { gemv_w8<4, 6, 128>(q, qs, d, x, y, N, K); });
        double bw_r2_t6 = measure_gbps(q, b_w8, it, [&] { gemv_w8<2, 6, 128>(q, qs, d, x, y, N, K); });
        double bw_m4 = measure_gbps(q, b_w8, it, [&] { gemv_w8_mt(q, qs, d, x, K, y, N, N, K, 4); });
        double bw_m4_t6 = measure_gbps(q, b_w8, it, [&] { detail::gemv_mt_impl<2, 6, 4, 128, 1>(q, qs, d, x, K, y, N, N, K, 4); });
        double bw_w4_m1 = measure_gbps(q, b_w4, it, [&] { gemv_w4_mt(q, q4, d, x, K, y, N, N, K, 1); });
        double bw_w4_m4 = measure_gbps(q, b_w4, it, [&] { gemv_w4_mt(q, q4, d, x, K, y, N, N, K, 4); });
        std::printf("%-14s (%6dx%-4d): M1 base<2,8,256>=%5.1f  <2,6,256>=%5.1f  <2,12,256>=%5.1f  <4,6,128>=%5.1f  <2,6,128>=%5.1f | M4 T8=%5.1f T6=%5.1f | W4 M1=%5.1f M4=%5.1f GB/s\n",
                    label, N, K, bw_base, bw_t6_256, bw_t12_256, bw_r4_t6, bw_r2_t6, bw_m4, bw_m4_t6, bw_w4_m1, bw_w4_m4);
        sycl::free(qs, q); sycl::free(q4, q); sycl::free(d, q); sycl::free(x, q); sycl::free(y, q);
    };

    test_shape("gdp_wo", 3072, 768);
    test_shape("gdp_proj", 8484, 3072);
    test_shape("sh_w1", 2048, 3072);
    test_shape("sh_w2", 3072, 2048);
    test_shape("lm_half", 131072, 3072);
    test_shape("draft_32k", 32768, 3072);
    return 0;
}
