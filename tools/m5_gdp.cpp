// gdp_step (replay log) against gdp_decode (snapshots): rounds of T tokens with a random number accepted, same outputs expected.
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "kernels/gdp_decode.hpp"
#include "kernels/gdp_fast_esimd.hpp"
namespace k = nemo::kernels; namespace gdp = nemo::gdp; namespace sexp = sycl::ext::oneapi::experimental;
using clk = std::chrono::steady_clock; constexpr int NH = 12; using L = gdp::Layout<NH>;
int main() {
    auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    sycl::queue q(sycl::context(devs[0]), devs[0], {sycl::property::queue::in_order{}});
    std::mt19937 rng(7); std::normal_distribution<float> nd(0.f, 1.f);
    auto up = [&](size_t n, float sc, float off) { std::vector<float> v(n); for (auto& x : v) x = nd(rng) * sc + off; float* d = sycl::malloc_device<float>(n, q); q.memcpy(d, v.data(), n * 4).wait(); return d; };
    auto dev = [&](size_t n) { float* d = sycl::malloc_device<float>(n, q); q.memset(d, 0, n * 4).wait(); return d; };
    gdp::SmallParams p; p.conv_w = up(size_t(L::kConvChannels) * 4, 0.5f, 0.2f); p.a_log = up(NH, 0.5f, 0.f); p.dt_bias = up(NH, 1.f, -4.f); p.o_norm = up(L::kGate, 0.2f, 1.f);
    for (int T : {4, 1, 3, 6, 12}) {
        float *st = dev(L::kStateFloats), *cv = dev(L::kConvStateFloats), *ss = dev(size_t(16) * L::kStateFloats), *sc = dev(size_t(16) * L::kConvStateFloats);
        float *st2 = dev(L::kStateFloats), *xl = dev(k::gdp_xlog_floats<NH>()), *ul = dev(k::gdp_ulog_floats<NH>());
        float *o1 = dev(size_t(16) * L::kGate), *o2 = dev(size_t(16) * L::kGate), *pr = nullptr; int32_t* ap = sycl::malloc_shared<int32_t>(16, q); ap[0] = 0;
        double worst = 0;
        for (int rd = 0; rd < 12; ++rd) {
            if (pr) sycl::free(pr, q);
            pr = up(size_t(16) * L::kProjRows, 1.2f, 0.f);
            k::gdp_decode<NH>(q, pr, st, cv, p, o1, {}, T, L::kProjRows, L::kGate, ss, sc).wait();
            k::gdp_step<NH>(q, pr, st2, xl, ul, ap, p, o2, T).wait();
            std::vector<float> a(size_t(T) * L::kGate), b(a.size()); q.memcpy(a.data(), o1, a.size() * 4); q.memcpy(b.data(), o2, b.size() * 4).wait();
            double e = 0, mx = 0; for (size_t i = 0; i < a.size(); ++i) { e = std::max(e, double(std::fabs(a[i] - b[i]))); mx = std::max(mx, double(std::fabs(a[i]))); } worst = std::max(worst, e / mx);
            const int acc = int(rng() % unsigned(T));  // tokens 0..acc stay
            if (acc < T - 1) { q.memcpy(st, ss + size_t(acc) * L::kStateFloats, L::kStateFloats * 4); q.memcpy(cv, sc + size_t(acc) * L::kConvStateFloats, L::kConvStateFloats * 4).wait(); }
            ap[0] = acc + 1;
        }
        auto time = [&](auto f) { sexp::command_graph<sexp::graph_state::modifiable> g(q.get_context(), q.get_device()); g.begin_recording(q); for (int i = 0; i < 64; ++i) f(); g.end_recording(q); auto e = g.finalize();
            double best = 1e9; for (int r = 0; r < 20; ++r) { auto t = clk::now(); q.ext_oneapi_graph(e).wait(); best = std::min(best, std::chrono::duration<double, std::micro>(clk::now() - t).count()); } return best / 64; };
        ap[0] = std::min(T, 3);
        const double t1 = time([&] { k::gdp_decode<NH>(q, pr, st, cv, p, o1, {}, T, L::kProjRows, L::kGate, ss, sc); }), t2 = time([&] { k::gdp_step<NH>(q, pr, st2, xl, ul, ap, p, o2, T); });
        std::printf("T %2d  max rel diff over 12 rounds %.2e   old %.2f us  new %.2f us\n", T, worst, t1, t2); std::fflush(stdout);
    }
    return 0;
}
