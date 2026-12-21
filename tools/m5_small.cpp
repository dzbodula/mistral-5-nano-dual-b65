// Fused small kernels against the kernels they replace.
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "kernels/expert_packed_esimd.hpp"
#include "kernels/mxfp4_expert_esimd.hpp"
#include "kernels/small_fast_esimd.hpp"
#include "kernels/gdp_fast_esimd.hpp"
namespace k = nemo::kernels; namespace gdp = nemo::gdp; namespace sexp = sycl::ext::oneapi::experimental; using clk = std::chrono::steady_clock;
int main() {
    auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    sycl::queue q(sycl::context(devs[0]), devs[0], {sycl::property::queue::in_order{}});
    std::mt19937 rng(3); std::normal_distribution<float> nd(0.f, 1.f); const int D = 3072;
    auto up = [&](size_t n, float sc, float off) { std::vector<float> v(n); for (auto& x : v) x = nd(rng) * sc + off; float* d = sycl::malloc_device<float>(n, q); q.memcpy(d, v.data(), n * 4).wait(); return d; };
    auto time = [&](auto f) { sexp::command_graph<sexp::graph_state::modifiable> g(q.get_context(), q.get_device()); g.begin_recording(q); for (int i = 0; i < 64; ++i) f(); g.end_recording(q); auto e = g.finalize(); double best = 1e9; for (int r = 0; r < 20; ++r) { auto t = clk::now(); q.ext_oneapi_graph(e).wait(); best = std::min(best, std::chrono::duration<double, std::micro>(clk::now() - t).count()); } return best / 64; };
    auto get = [&](auto* p, size_t n) { std::vector<std::decay_t<decltype(*p)>> v(n); q.memcpy(v.data(), p, n * sizeof(*p)).wait(); return v; };
    k::ActQ8 a = k::ActQ8::alloc(q, 16, 6144), b = k::ActQ8::alloc(q, 16, 6144), a2 = k::ActQ8::alloc(q, 16, 6144), b2 = k::ActQ8::alloc(q, 16, 6144);
    auto cq = [&](k::ActQ8& A, k::ActQ8& B, int M, int K, const char* nm) { auto qa = get(A.q, size_t(K) * 16), qb = get(B.q, size_t(K) * 16); auto sa = get(A.s, size_t(K) / 2), sb = get(B.s, size_t(K) / 2); long d1 = 0, dm = 0; double es = 0;
        for (int kb = 0; kb < K / 32; ++kb) for (int t = 0; t < M; ++t) { es = std::max(es, std::fabs(double(sa[kb * 16 + t]) / (sb[kb * 16 + t] + 1e-30) - 1)); for (int i = 0; i < 8; ++i) for (int c = 0; c < 4; ++c) { const size_t o = size_t(kb) * 512 + i * 64 + t * 4 + c; const int df = std::abs(int(qa[o]) - int(qb[o])); d1 += df > 0; dm = std::max<long>(dm, df); } }
        std::printf("    %-10s int8 values that differ %ld of %d (max %ld), scale rel err %.1e\n", nm, d1, M * K, dm, es); };
    k::WriteCoef wc{{0.97f, 0.93f, 0.95f}, {0.8f, 1.1f, 0.6f}}; k::ReadCoef r1{{0.5f, 0.3f, 0.7f}}, r2{{0.2f, 0.6f, 0.4f}};
    float *S1 = up(16 * 3 * D, 1.f, 0.f), *S2 = sycl::malloc_device<float>(16 * 3 * D, q); q.memcpy(S2, S1, 16 * 3 * D * 4).wait();
    float *u = up(16 * (D + 768), 1.f, 0.f), *u2 = up(16 * D, 0.5f, 0.f), *n1 = up(D, 0.2f, 1.f), *n2 = up(D, 0.2f, 1.f), *x1 = up(16 * D, 0, 0), *x2 = up(16 * D, 0, 0), *y1 = up(16 * D, 0, 0);
    for (int M : {4, 1, 12}) {
        std::printf("M %d\n", M);
        k::wide_write_read(q, S1, wc, u, u2, r1, n1, x1, true, r2, n2, x2, D, 1e-5f, M, D + 768); k::quantize_act_q8(q, x1, D, M, D, a); k::quantize_act_q8(q, x2, D, M, D, a2);
        k::wide_step(q, S2, wc, u, D + 768, u2, r1, n1, y1, b, true, r2, n2, b2, D, 1e-5f, M).wait(); cq(a, b, M, D, "residual x"); cq(a2, b2, M, D, "residual r");
        { auto s1 = get(S1, size_t(M) * 3 * D), s2 = get(S2, size_t(M) * 3 * D); double e = 0; for (size_t i = 0; i < s1.size(); ++i) e = std::max(e, double(std::fabs(s1[i] - s2[i]))); std::printf("    streams max abs diff %.1e\n", e); }
        std::printf("    old write+read+2 q8 %.2f us, fused %.2f us\n", time([&] { k::wide_write_read(q, S1, wc, u, u2, r1, n1, x1, true, r2, n2, x2, D, 1e-5f, M, D + 768); k::quantize_act_q8(q, x1, D, M, D, a); k::quantize_act_q8(q, x2, D, M, D, a2); }),
                    time([&] { k::wide_step(q, S2, wc, u, D + 768, u2, r1, n1, nullptr, b, true, r2, n2, b2, D, 1e-5f, M); }));
        k::rmsnorm(q, u + D, n1, x1, 768, 1e-5f, M, D + 768); k::quantize_act_q8(q, x1, 768, M, 768, a); k::norm_q8(q, u + D, D + 768, n1, nullptr, b, 768, 1e-5f, M).wait(); cq(a, b, M, 768, "norm 768");
        std::printf("    old norm+q8 %.2f us, fused %.2f us\n", time([&] { k::rmsnorm(q, u + D, n1, x1, 768, 1e-5f, M, D + 768); k::quantize_act_q8(q, x1, 768, M, 768, a); }), time([&] { k::norm_q8(q, u + D, D + 768, n1, nullptr, b, 768, 1e-5f, M); }));
        q.memcpy(x1, u2, size_t(M) * 2048 * 4); k::clamped_relu2_inplace(q, x1, M * 2048, 16.f); k::quantize_act_q8(q, x1, 2048, M, 2048, a); k::act_q8(q, u2, 2048, 16.f, b, M).wait(); cq(a, b, M, 2048, "activation");
        std::printf("    old act+q8 %.2f us, fused %.2f us\n", time([&] { k::clamped_relu2_inplace(q, x1, M * 2048, 16.f); k::quantize_act_q8(q, x1, 2048, M, 2048, a); }), time([&] { k::act_q8(q, u2, 2048, 16.f, b, M); }));
        float* gz = up(16 * 1280, 1.5f, -2.f); float* bias = up(512, 0.02f, 0.f); std::vector<uint64_t> tb(512); for (int i = 0; i < 512; ++i) tb[i] = 0x1000u + 64u * i; const uint8_t** table = reinterpret_cast<const uint8_t**>(sycl::malloc_device<uint64_t>(512, q)); q.memcpy(table, tb.data(), 4096).wait();
        struct Rt { int32_t* ids; float* gw; const uint8_t** sl; const uint8_t** us; float* ug; uint32_t* um; int32_t* un; sycl::half* zp; }; auto mk = [&] { return Rt{sycl::malloc_device<int32_t>(256, q), sycl::malloc_device<float>(256, q), sycl::malloc_device<const uint8_t*>(256, q), sycl::malloc_device<const uint8_t*>(256, q), sycl::malloc_device<float>(256 * 16, q), sycl::malloc_device<uint32_t>(256, q), sycl::malloc_device<int32_t>(16, q), sycl::malloc_device<sycl::half>(48 * 16 * 16, q)}; }; Rt A = mk(), B = mk();
        auto old = [&] { k::router_topk(q, gz, bias, 2.5f, A.ids, A.gw, nullptr, nullptr, {}, table, A.sl, M, 1280); k::expert_dedupe_tree(q, A.ids, A.gw, A.sl, M, 10, A.us, A.ug, A.um, A.un); if (M <= 4) k::expert_pack_act<4>(q, gz + 512, 1280, M, A.zp); else k::expert_pack_act<16>(q, gz + 512, 1280, M, A.zp); };
        auto nw = [&] { if (M <= 4) k::router_fused<10, 4>(q, gz, 1280, bias, 2.5f, table, B.ids, B.gw, B.sl, B.us, B.ug, B.um, B.un, B.zp, M); else k::router_fused<10, 16>(q, gz, 1280, bias, 2.5f, table, B.ids, B.gw, B.sl, B.us, B.ug, B.um, B.un, B.zp, M); };
        old(); nw(); q.wait(); const int nu = get(A.un, 1)[0], nv = get(B.un, 1)[0]; auto s1 = get(A.us, 256), s2 = get(B.us, 256); auto g1 = get(A.ug, 4096), g2 = get(B.ug, 4096); auto m1 = get(A.um, 256), m2 = get(B.um, 256); int bs = 0, bm = 0; double eg = 0; for (int i = 0; i < nu; ++i) { bs += s1[i] != s2[i]; bm += m1[i] != m2[i]; for (int m = 0; m < M; ++m) eg = std::max(eg, double(std::fabs(g1[i * 16 + m] - g2[i * 16 + m]))); }
        const size_t zn = 48 * 16 * (M <= 4 ? 4 : 16); auto z1 = get(A.zp, zn), z2 = get(B.zp, zn); int bz = 0; for (size_t i = 0; i < zn; ++i) bz += float(z1[i]) != float(z2[i]);
        auto i1 = get(A.ids, 256), i2 = get(B.ids, 256); int bi = 0; for (int m = 0; m < M; ++m) for (int j = 0; j < 10; ++j) bi += i1[m * 16 + j] != i2[m * 16 + j];
        std::printf("    router: %d / %d distinct experts, wrong ids %d slots %d masks %d inputs %d, weight err %.1e;  old %.2f us, fused %.2f us\n", nu, nv, bi, bs, bm, bz, eg, time(old), time(nw));
        std::fflush(stdout);
    }
    return 0;
}
