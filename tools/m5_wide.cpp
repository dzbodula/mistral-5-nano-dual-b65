// Bench + check of the prompt-chunk kernels: variants of the W8A8 GEMM and of the GDP scan at M rows.
#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "kernels/wide_prefill_esimd.hpp"
#include "kernels/wide_var.hpp"
namespace k = nemo::kernels; namespace gdp = nemo::gdp;
using clk = std::chrono::steady_clock; constexpr int NH = 12; using L = gdp::Layout<NH>;
int main(int argc, char** argv) {
    const int M = argc > 1 ? std::atoi(argv[1]) : 512;
    auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    sycl::queue q(sycl::context(devs[0]), devs[0], {sycl::property::queue::in_order{}});
    std::mt19937 rng(7); std::normal_distribution<float> nd(0.f, 1.f);
    auto up = [&](size_t n, float sc, float off) { std::vector<float> v(n); for (auto& x : v) x = nd(rng) * sc + off; float* d = sycl::malloc_device<float>(n, q); q.memcpy(d, v.data(), n * 4).wait(); return d; };
    auto dev = [&](size_t n) { float* d = sycl::malloc_device<float>(n, q); q.memset(d, 0, n * 4).wait(); return d; };
    auto time = [&](auto f) { double best = 1e9; for (int r = 0; r < 6; ++r) { q.wait(); auto t = clk::now(); for (int i = 0; i < 4; ++i) f(); q.wait(); best = std::min(best, std::chrono::duration<double, std::micro>(clk::now() - t).count() / 4); } return best; };
    struct Sh { int N, K; };
    for (Sh s : {Sh{9264, 3072}, Sh{3072, 2048}, Sh{3072, 768}}) {
        std::vector<int8_t> w(size_t(s.N + 32) * s.K); for (auto& x : w) x = int8_t(int(rng() % 255) - 127);
        const int Np = k::scales_pad(s.N); std::vector<sycl::half> dt(size_t(Np) * (s.K / 32)); for (auto& x : dt) x = sycl::half(0.001f + 0.001f * float(rng() % 100) / 100.f);
        int8_t* dw = sycl::malloc_device<int8_t>(w.size(), q); sycl::half* dd = sycl::malloc_device<sycl::half>(dt.size(), q); q.memcpy(dw, w.data(), w.size()); q.memcpy(dd, dt.data(), dt.size() * 2).wait();
        const uint16_t* dT = reinterpret_cast<const uint16_t*>(dd);
        float* x = up(size_t(M) * s.K, 1.f, 0.f); k::ActQ8 a = k::wide_act_alloc(q, M, s.K); k::quant_wide(q, x, s.K, s.K, a, M).wait();
        float *y0 = dev(size_t(M) * s.N), *y1 = dev(size_t(M) * s.N);
        k::gemm_w8a8<4, 2>(q, dw, dT, a, y0, s.N, s.N).wait();
        std::vector<float> r0(size_t(M) * s.N), r1(r0.size()); q.memcpy(r0.data(), y0, r0.size() * 4).wait();
        const double macs = double(M) * s.N * s.K;
        auto run = [&](const char* n, auto f) { q.memset(y1, 0, r0.size() * 4).wait(); f(); q.memcpy(r1.data(), y1, r1.size() * 4).wait(); double e = 0, mx = 0; for (size_t i = 0; i < r0.size(); ++i) e = std::max(e, double(std::fabs(r0[i] - r1[i]))), mx = std::max(mx, double(std::fabs(r0[i])));
            const double t = time(f); std::printf("GEMM %5dx%4d  %-22s %8.1f us  %5.1f TMAC/s  max diff %.1e\n", s.N, s.K, n, t, macs / t * 1e-6, e / mx); std::fflush(stdout); };
        run("old <4,2>", [&] { k::gemm_w8a8<4, 2>(q, dw, dT, a, y1, s.N, s.N); });
        run("wide", [&] { k::gemm_w8a8_wide(q, dw, dT, a, y1, s.N, s.N); });
#define V(RB, TB, TH, GR) run(#RB "," #TB " thr" #TH " grf" #GR, [&] { k::gemm_var<RB, TB, TH, GR>(q, dw, dT, a, y1, s.N, s.N); });
        V(4, 2, 32, 256) V(4, 2, 64, 128) V(2, 2, 64, 128) V(4, 4, 32, 256) V(2, 4, 32, 256) V(8, 2, 32, 256) V(8, 1, 32, 256) V(4, 4, 8, 256)
        for (void* p : {(void*)dw, (void*)dd, (void*)x, (void*)y0, (void*)y1}) sycl::free(p, q);
        a.free(q);
    }
    gdp::SmallParams p; p.conv_w = up(size_t(L::kConvChannels) * 4, 0.5f, 0.2f); p.a_log = up(NH, 0.5f, 0.f); p.dt_bias = up(NH, 1.f, -4.f); p.o_norm = up(L::kGate, 0.2f, 1.f);
    const int P = (M + 63) / 64 * 64;
    float *pr = up(size_t(M) * L::kProjRows, 1.2f, 0.f), *xl = dev(k::gdp_xlog_floats<NH>()), *st = dev(L::kStateFloats), *st0 = dev(L::kStateFloats);
    k::WideGdp g; g.P = P; g.qkv = dev(size_t(NH) * P * 704); g.sc = dev(size_t(NH) * P * 8); g.o = dev(size_t(NH) * P * 64);
    std::printf("GDP prep %.1f us\n", time([&] { k::gdp_prep_wide<NH>(q, pr, L::kProjRows, xl, p, g, M); }));
    k::gdp_scan_wide<NH>(q, st0, g, M).wait(); std::vector<float> o0(size_t(NH) * P * 64), o1(o0.size()); q.memcpy(o0.data(), g.o, o0.size() * 4).wait();
    auto scan = [&](const char* n, auto f) { q.memset(st, 0, L::kStateFloats * 4).wait(); f(); q.memcpy(o1.data(), g.o, o1.size() * 4).wait(); double e = 0, mx = 0; for (size_t i = 0; i < o0.size(); ++i) e = std::max(e, double(std::fabs(o0[i] - o1[i]))), mx = std::max(mx, double(std::fabs(o0[i])));
        std::printf("SCAN %-24s %8.1f us  max diff %.1e\n", n, time(f), e / mx); std::fflush(stdout); };
    scan("now", [&] { k::gdp_scan_wide<NH>(q, st, g, M); });
#define S(R, TB, WG, GR) scan("R" #R " TB" #TB " wg" #WG " grf" #GR, [&] { k::scan_var<NH, R, TB, WG, GR>(q, st, g, M); });
    S(2, 1, 8, 128) S(2, 2, 8, 256) S(1, 2, 8, 128) S(1, 2, 16, 256) S(4, 2, 4, 256) S(2, 1, 32, 128) S(1, 1, 64, 128) S(4, 1, 4, 128)
    return 0;
}
