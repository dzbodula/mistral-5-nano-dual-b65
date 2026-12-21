// How much of the B65's bandwidth a chain of dense W8 kernels reaches, and whether independent kernels overlap on one card.
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>
#include "kernels/gemm_w8a8_esimd.hpp"
#include "kernels/small_ops.hpp"
namespace k = nemo::kernels; namespace sexp = sycl::ext::oneapi::experimental;
using clk = std::chrono::steady_clock;
static double ms(clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); }
struct W { int8_t* q; uint16_t* d; };
// pure read, 64 B x 4 per message
static sycl::event rd(sycl::queue& q, const int8_t* p, size_t bytes, float* sink) {
    constexpr int CH = 16384; const size_t n = bytes / CH;
    return q.parallel_for(sycl::nd_range<1>((n + 7) / 8 * 8, 8), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        const size_t i = it.get_global_id(0); if (i >= n) return;
        esimd::simd<uint32_t, 128> a = 0;
        for (int c = 0; c < CH; c += 512) a ^= esimd::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t*>(p + i * CH + c), esimd::properties{esimd::alignment<64>});
        if (esimd::hmax<uint32_t>(a) == 0xdeadbeef) sink[0] = 1.f;
    });
}
int main() {
    auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    sycl::context ctx(devs[0]);
    sycl::queue qi(ctx, devs[0], {sycl::property::queue::in_order{}}), qo(ctx, devs[0]);
    std::printf("%s  %u EU\n", devs[0].get_info<sycl::info::device::name>().c_str(), devs[0].get_info<sycl::info::device::max_compute_units>());
    const int K = 3072, L = 56, M = 4;
    const size_t big = size_t(L) * 4096 * K;
    int8_t* pool = sycl::malloc_device<int8_t>(big, qi); uint16_t* dp = sycl::malloc_device<uint16_t>(big / 32, qi);
    qi.memset(pool, 3, big); qi.memset(dp, 0x11, big / 16); 
    float* x = sycl::malloc_device<float>(16 * K, qi); float* y = sycl::malloc_device<float>(size_t(2) * 16 * 4096, qi); qi.fill(x, 0.5f, 16 * K).wait();
    k::ActQ8 a = k::ActQ8::alloc(qi, 16, K); k::quantize_act_q8(qi, x, K, M, K, a).wait();
    auto graph = [&](sycl::queue& q, const std::function<void(sycl::queue&)>& f) {
        sexp::command_graph<sexp::graph_state::modifiable> g(q.get_context(), q.get_device());
        g.begin_recording(q); f(q); g.end_recording(q); auto e = g.finalize();
        double best = 1e9; for (int r = 0; r < 24; ++r) { auto t = clk::now(); q.ext_oneapi_graph(e).wait(); best = std::min(best, ms(t)); }
        return best;
    };
    auto mat = [&](sycl::queue& q, int i, int N, float* out) { const size_t o = size_t(i) * N * K; k::gemm_w8a8_ks2d<2, 8>(q, pool + o, dp + o / 32, a, out, 4096, N); };
    std::printf("%-6s %8s | GB/s: %8s %8s %8s %8s %8s %8s\n", "N", "MB", "read", "serial", "ooo+bar", "pair", "quad", "nodeps");
    for (int N : {4096, 2048, 1024, 512, 256}) {
        const double gb = double(L) * N * K * (1 + 2.0 / 32) * 1e-9, gr = double(L) * N * K * 1e-9;
        double tr = graph(qi, [&](sycl::queue& q) { for (int i = 0; i < L; ++i) rd(q, pool + size_t(i) * N * K, size_t(N) * K, y); });
        double ts = graph(qi, [&](sycl::queue& q) { for (int i = 0; i < L; ++i) mat(q, i, N, y); });
        auto st = [&](int w) { return graph(qo, [&](sycl::queue& q) { for (int i = 0; i < L; ++i) { mat(q, i, N, y + (i % 2) * 16 * 4096); if (i % w == w - 1) q.ext_oneapi_submit_barrier(); } }); };
        double t1 = st(1), t2 = st(2), t4 = st(4), tn = st(1000);
        std::printf("%-6d %8.2f |       %8.0f %8.0f %8.0f %8.0f %8.0f %8.0f   us/launch serial %.1f nodeps %.1f\n", N, double(N) * K / 1e6, gr / tr * 1e3, gb / ts * 1e3, gb / t1 * 1e3, gb / t2 * 1e3, gb / t4 * 1e3, gb / tn * 1e3, ts / L * 1e3, tn / L * 1e3);
    }
    // tiny-launch cost
    auto tiny = [&](sycl::queue& q, int i) { float* p = y + i * 64; q.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) { p[it.get_local_id(0)] += 1.f; }); };
    double e1 = graph(qi, [&](sycl::queue& q) { for (int i = 0; i < 1000; ++i) tiny(q, i); });
    double e2 = graph(qo, [&](sycl::queue& q) { for (int i = 0; i < 1000; ++i) { tiny(q, i); q.ext_oneapi_submit_barrier(); } });
    double e3 = graph(qo, [&](sycl::queue& q) { for (int i = 0; i < 1000; ++i) tiny(q, i); });
    double e0 = graph(qi, [&](sycl::queue& q) { tiny(q, 0); });
    std::printf("tiny kernel: in-order %.2f us, ooo+barrier %.2f us, ooo no deps %.2f us; one-kernel graph round trip %.1f us\n", e1, e2, e3, e0 * 1e3);
    return 0;
}
