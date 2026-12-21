// Sweep of W8 GEMM variants over the matrix shapes of Mistral 5 Nano (one card, M = 4), with a check against the old kernel.
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>
#include "kernels/gemm_fast_esimd.hpp"
namespace k = nemo::kernels; namespace sexp = sycl::ext::oneapi::experimental;
using clk = std::chrono::steady_clock;
int main(int argc, char** argv) {
    const int M = argc > 1 ? atoi(argv[1]) : 4;
    auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    sycl::queue q(sycl::context(devs[0]), devs[0], {sycl::property::queue::in_order{}});
    const size_t pool_b = size_t(1600) << 20;
    int8_t* pool = sycl::malloc_device<int8_t>(pool_b, q); uint16_t* dp = sycl::malloc_device<uint16_t>(pool_b / 32 + 4096, q);
    q.parallel_for(sycl::range<1>(pool_b / 4), [=](sycl::id<1> i) { uint32_t v = uint32_t(i[0]) * 2654435761u; v ^= v >> 13; reinterpret_cast<uint32_t*>(pool)[i] = v & 0x7f7f7f7fu; });
    q.parallel_for(sycl::range<1>(pool_b / 32), [=](sycl::id<1> i) { reinterpret_cast<sycl::half*>(dp)[i] = sycl::half(0.001f * float(1 + i[0] % 7)); }).wait();
    float* x = sycl::malloc_shared<float>(16 * 3072, q); for (int i = 0; i < 16 * 3072; ++i) x[i] = std::sin(i * 0.37f);
    float* y = sycl::malloc_device<float>(size_t(16) * 131072, q); std::vector<float> ref, got;
    k::ActQ8 a = k::ActQ8::alloc(q, 16, 3072);
    auto run = [&](const char* nm, int N, int K, const std::function<void(const int8_t*, const uint16_t*)>& f, bool isref) {
        const size_t b = size_t(k::scales_pad(N)) * K; const int L = int(std::min<size_t>(pool_b / b, 48));
        k::quantize_act_q8(q, x, K, M, K, a).wait();
        q.memset(y, 0, size_t(M) * N * 4).wait(); f(pool, dp); got.resize(size_t(M) * N); q.memcpy(got.data(), y, got.size() * 4).wait();
        double err = 0; if (isref) ref = got; else { double mx = 0; for (size_t i = 0; i < got.size(); ++i) { err = std::max(err, double(std::fabs(got[i] - ref[i]))); mx = std::max(mx, double(std::fabs(ref[i]))); } err /= mx; }
        sexp::command_graph<sexp::graph_state::modifiable> g(q.get_context(), q.get_device());
        g.begin_recording(q); for (int i = 0; i < L; ++i) f(pool + i * b, dp + i * b / 32); g.end_recording(q); auto e = g.finalize();
        double best = 1e9; for (int r = 0; r < 16; ++r) { auto t = clk::now(); q.ext_oneapi_graph(e).wait(); best = std::min(best, std::chrono::duration<double, std::micro>(clk::now() - t).count()); }
        std::printf("%6d x %-4d  %-16s %7.2f us  %5.0f GB/s  err %.1e\n", N, K, nm, best / L, double(b) * (1 + 1.0 / 16) * L / best * 1e-3, err); std::fflush(stdout);
    };
#define V(RB, KS, G, CP) run("rb" #RB " ks" #KS " g" #G " cp" #CP, N, K, [&](const int8_t* w, const uint16_t* d) { k::gemm_w8a8_fast<RB, KS, G, 0, CP>(q, w, d, a, y, N, N); }, false)
    for (int N : {9264, 2688, 2048, 1280, 131072}) { const int K = 3072;
        run("old ks2d<2,8>", N, K, [&](const int8_t* w, const uint16_t* d) { k::gemm_w8a8_ks2d<2, 8>(q, w, d, a, y, N, N); }, true);
        V(1, 8, 2, 0); V(1, 8, 2, 1); V(1, 8, 2, 2); V(1, 8, 1, 2); V(1, 8, 3, 2); V(1, 4, 4, 2); V(1, 4, 2, 2); V(2, 8, 1, 2); V(2, 8, 2, 0); V(2, 8, 2, 1); V(2, 8, 2, 2); V(2, 4, 2, 2); }
    { const int N = 3072, K = 2048; run("old ks2d<2,4>", N, K, [&](const int8_t* w, const uint16_t* d) { k::gemm_w8a8_ks2d<2, 4>(q, w, d, a, y, N, N); }, true);
      V(1, 8, 2, 2); V(1, 4, 2, 0); V(1, 4, 2, 2); V(1, 4, 4, 2); V(2, 8, 2, 2); V(2, 4, 2, 0); V(2, 4, 2, 1); V(2, 4, 2, 2); V(2, 8, 1, 2); }
    { const int N = 3072, K = 768; run("old ks1d<2,4>", N, K, [&](const int8_t* w, const uint16_t* d) { k::gemm_w8a8_ks1d<2, 4>(q, w, d, a, y, N, N); }, true);
      V(1, 12, 1, 0); V(1, 12, 1, 1); V(1, 12, 1, 2); V(1, 6, 2, 2); V(1, 4, 3, 2); V(2, 6, 2, 2); V(2, 12, 1, 2); }
    return 0;
}
