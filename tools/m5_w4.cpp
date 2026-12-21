// W4 head kernels: native 4-bit DPAS vs the previous W4 kernels (same numbers expected), the W8 head, and the two-pass argmax.
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "engine/mat.hpp"
#include "kernels/lm_fast_esimd.hpp"
#include "kernels/tp_ops.hpp"
#include "model/q8.hpp"
namespace k = nemo::kernels; namespace sexp = sycl::ext::oneapi::experimental;
using clk = std::chrono::steady_clock;
int main() {
    auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    sycl::queue q(sycl::context(devs[0]), devs[0], {sycl::property::queue::in_order{}});
    const int N = 131072, ND = 32768, K = 3072;
    std::vector<uint16_t> W(size_t(N) * K);
    { std::mt19937 r(1); std::normal_distribution<float> nd(0.f, 0.02f); std::vector<uint16_t> pool(1 << 20); for (auto& v : pool) { float f = nd(r); v = uint16_t(sycl::bit_cast<uint32_t>(f) >> 16); } for (size_t i = 0; i < W.size(); ++i) W[i] = pool[(i * 2654435761u >> 7) & ((1 << 20) - 1)]; }
    const auto q8m = nemo::q8::quantize_bf16(W.data(), N, K); const auto q4m = nemo::q8::quantize_bf16_w4(W.data(), N, K);
    auto upl = [&](auto& v) { using T = typename std::decay_t<decltype(v)>::value_type; T* d = sycl::malloc_device<T>(v.size(), q); q.memcpy(d, v.data(), v.size() * sizeof(T)).wait(); return d; };
    int8_t* qs = upl(q8m.qs); uint16_t* d8 = upl(q8m.d); auto t8 = k::transpose_scales(q8m.d.data(), N, K); uint16_t* dT8 = upl(t8);
    uint8_t* q4 = upl(q4m.q4); uint16_t* d4 = upl(q4m.d); auto t4 = k::transpose_scales(q4m.d.data(), N, K); uint16_t* dT4 = upl(t4);
    auto s4h = q4m.q4; for (auto& b : s4h) b ^= 0x88; uint8_t* s4 = upl(s4h);
    auto t4d = k::transpose_scales(q4m.d.data(), ND, K); uint16_t* dT4d = upl(t4d);
    std::mt19937 rng(5); std::normal_distribution<float> nd(0.f, 1.f); std::vector<float> xh(16 * K); for (auto& v : xh) v = nd(rng); float* x = upl(xh);
    float* y1 = sycl::malloc_device<float>(size_t(16) * N, q); float* y2 = sycl::malloc_device<float>(size_t(16) * N, q);
    k::ActQ8 a = k::ActQ8::alloc(q, 16, K);
    auto cmp = [&](int M, int n) { std::vector<float> A(size_t(M) * n), B(A.size()); q.memcpy(A.data(), y1, A.size() * 4); q.memcpy(B.data(), y2, B.size() * 4).wait(); double e = 0, mx = 0; for (size_t i = 0; i < A.size(); ++i) e = std::max(e, double(std::fabs(A[i] - B[i]))), mx = std::max(mx, double(std::fabs(A[i]))); return e / mx; };
    auto time = [&](auto f, int rep) { sexp::command_graph<sexp::graph_state::modifiable> g(q.get_context(), q.get_device()); g.begin_recording(q); for (int i = 0; i < rep; ++i) f(); g.end_recording(q); auto e = g.finalize(); double best = 1e9; for (int r = 0; r < 20; ++r) { auto t = clk::now(); q.ext_oneapi_graph(e).wait(); best = std::min(best, std::chrono::duration<double, std::micro>(clk::now() - t).count()); } return best / rep; };
    for (int M : {4}) {
        k::quantize_act_q8(q, x, K, M, K, a).wait();
        std::printf("M %d  W8 head fast<1,8,1>        %7.1f us\n", M, time([&] { k::gemm_w8a8_fast<1, 8, 1, 0, 2>(q, qs, dT8, a, y1, N, N); }, 4));
        k::gemm_w4a8_ks2d_32<2, 4>(q, q4, dT4, a, y1, N, N).wait();
        std::printf("M %d  W4 head old ks2d_32<2,4>   %7.1f us\n", M, time([&] { k::gemm_w4a8_ks2d_32<2, 4>(q, q4, dT4, a, y1, N, N); }, 4));
#define T_(RB, KS, G) { k::gemm_w4a8_fast<RB, KS, G>(q, s4, dT4, a, y2, N, N).wait(); const double e = cmp(M, N); \
            const double t = time([&] { k::gemm_w4a8_fast<RB, KS, G>(q, s4, dT4, a, y2, N, N); }, 4), td = time([&] { k::gemm_w4a8_fast<RB, KS, G>(q, s4, dT4d, a, y2, ND, ND); }, 8); \
            std::printf("M %d  W4 fast<%d,%d,%d> err %.1e  head %7.1f us (%.0f GB/s)  draft head %6.1f us\n", M, RB, KS, G, e, t, N * (K / 2 + K / 16) / t / 1e3, td); std::fflush(stdout); }
        T_(1, 3, 1) T_(2, 6, 1) T_(2, 8, 1) T_(3, 6, 1) T_(4, 8, 1) T_(4, 12, 1)
        if (M == 1) std::printf("M 1  draft head old gemv_w4_mt   %7.1f us\n", time([&] { k::gemv_w4_mt(q, q4, d4, x, K, y1, ND, ND, K, 1); }, 8));
    }
    // two-pass argmax against the full W8 head, on random tokens (nearly flat logits: the hard case)
    uint64_t* h1 = sycl::malloc_host<uint64_t>(16, q); uint64_t* h2 = sycl::malloc_host<uint64_t>(16, q); uint64_t* part = sycl::malloc_device<uint64_t>(8192, q); int32_t* nc = sycl::malloc_shared<int32_t>(16, q);
    int same = 0, tot = 0; double cs = 0;
    for (int r = 0; r < 16; ++r) { for (auto& v : xh) v = nd(rng); q.memcpy(x, xh.data(), xh.size() * 4); const int M = r % 2 ? 4 : 12; k::quantize_act_q8(q, x, K, M, K, a); k::gemm_w8a8_fast<1, 8, 1, 0, 2>(q, qs, dT8, a, y1, N, N); k::argmax_key_rows(q, y1, N, N, 0, M, part, h1);
        k::gemm_w4a8_fast<1, 4, 1>(q, s4, dT4, a, y2, N, N); k::argmax_rescore(q, y2, N, N, qs, d8, a, 0.4f, 0, h2, nc).wait();
        for (int m = 0; m < M; ++m) { same += k::argmax_key_index(h1[m]) == k::argmax_key_index(h2[m]); ++tot; cs += nc[m]; } if (r == 0) std::printf("keys %016lx %016lx\n", h1[0], h2[0]); }
    k::quantize_act_q8(q, x, K, 4, K, a).wait();
    std::printf("two-pass argmax: %d of %d equal, %.1f rows rescored on average; argmax old %.1f us, rescore %.1f us\n", same, tot, cs / tot, time([&] { k::argmax_key_rows(q, y1, N, N, 0, 4, part, h1); }, 8), time([&] { k::argmax_rescore(q, y2, N, N, qs, d8, a, 0.4f, 0, h2, nc); }, 8));
    return 0;
}
