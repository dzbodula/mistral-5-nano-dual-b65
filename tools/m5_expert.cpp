// Sweep of the routed-expert kernels (one card): time per layer for U unique experts, checked against the engine's current ones.
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>
#include "kernels/expert_fast_esimd.hpp"
#include "kernels/expert_packed_esimd.hpp"
namespace k = nemo::kernels; namespace sexp = sycl::ext::oneapi::experimental;
using clk = std::chrono::steady_clock;
int main(int argc, char** argv) {
    const int M = argc > 1 ? atoi(argv[1]) : 4, U = argc > 2 ? atoi(argv[2]) : 28, maxU = M * 10, L = 24;
    constexpr size_t SLOT = 1671168 + 4096 - 1671168 % 4096;
    auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    sycl::queue q(sycl::context(devs[0]), devs[0], {sycl::property::queue::in_order{}});
    uint8_t* pool = sycl::malloc_device<uint8_t>(SLOT * U * L, q);
    q.parallel_for(sycl::range<1>(SLOT * U * L / 4), [=](sycl::id<1> i) { uint32_t v = uint32_t(i[0]) * 2654435761u; v ^= v >> 15; reinterpret_cast<uint32_t*>(pool)[i] = v; });
    q.parallel_for(sycl::range<2>(size_t(U) * L, 49152), [=](sycl::id<2> i) { uint8_t* b = pool + i[0] * SLOT; b[786432 + i[1]] = uint8_t(121 + i[1] % 3); b[1622016 + i[1]] = uint8_t(118 + i[1] % 3); }).wait();
    const uint8_t** slots = sycl::malloc_device<const uint8_t*>(size_t(128) * L, q); float* ug = sycl::malloc_device<float>(128 * 16, q); uint32_t* um = sycl::malloc_device<uint32_t>(128, q); int32_t* un = sycl::malloc_device<int32_t>(1, q);
    std::vector<const uint8_t*> hs(size_t(128) * L, nullptr); for (int l = 0; l < L; ++l) for (int u = 0; u < U; ++u) hs[l * 128 + u] = pool + SLOT * (size_t(l) * U + u);
    std::vector<float> hg(128 * 16, 0.f); std::vector<uint32_t> hm(128, 0);
    for (int m = 0; m < M; ++m) for (int e = 0; e < 10; ++e) { const int u = (m * 7 + e * (e % 3 == 0 ? 3 : 1) + m) % U; hg[u * 16 + m] = 0.05f * float(e + 1); hm[u] |= 1u << m; }
    q.memcpy(slots, hs.data(), hs.size() * 8); q.memcpy(ug, hg.data(), hg.size() * 4); q.memcpy(um, hm.data(), hm.size() * 4); q.memcpy(un, &U, 4);
    float* z = sycl::malloc_shared<float>(16 * 768, q); for (int i = 0; i < 16 * 768; ++i) z[i] = std::sin(i * 0.61f);
    auto* zv = sycl::malloc_device<sycl::half>(24 * 512, q); auto* hv = sycl::malloc_device<sycl::half>(size_t(128) * 64 * 512, q);
    float* yp = sycl::malloc_device<float>(size_t(128) * 16 * 768, q); float* y = sycl::malloc_device<float>(16 * 768, q); q.memset(yp, 0, size_t(128) * 16 * 768 * 4);
    k::pack_act_f16_eo(q, z, 768, M, 768, zv).wait();
    std::vector<sycl::half> h0, h1; std::vector<float> y0, y1;
    auto time = [&](const char* nm, double bytes, const std::function<void(int)>& f) {
        sexp::command_graph<sexp::graph_state::modifiable> g(q.get_context(), q.get_device());
        g.begin_recording(q); for (int i = 0; i < L; ++i) f(i); g.end_recording(q); auto e = g.finalize();
        double best = 1e9; for (int r = 0; r < 20; ++r) { auto t = clk::now(); q.ext_oneapi_graph(e).wait(); best = std::min(best, std::chrono::duration<double, std::micro>(clk::now() - t).count()); }
        std::printf("%-26s %7.2f us  %5.0f GB/s", nm, best / L, bytes * L / best * 1e-3);
    };
    const double hb = 786432.0 * 17 / 16 * U;
    auto up = [&](const char* nm, const std::function<void(int)>& f, bool ref) {
        q.fill(hv, sycl::half(0.f), size_t(U) * 64 * 512).wait(); f(0); auto& h = ref ? h0 : h1; h.resize(size_t(U) * 64 * 512); q.memcpy(h.data(), hv, h.size() * 2).wait();
        time(nm, hb, f); double e = 0, mx = 0; for (size_t i = 0; i < h.size(); ++i) { e = std::max(e, std::fabs(double(h[i]) - double(h0[i]))); mx = std::max(mx, std::fabs(double(h0[i]))); } std::printf("  err %.1e (max %.3g)\n", e / mx, mx); std::fflush(stdout);
    };
    std::printf("M %d U %d\n", M, U);
    up("up old", [&](int l) { k::expert_up_half_xmx32(q, slots + l * 128, un, maxU, zv, hv, 16.f, M); }, true);
#define UP(RB, G) up("up rb" #RB " g" #G, [&](int l) { k::expert_up_fast<RB, 4, G>(q, slots + l * 128, un, maxU, zv, hv); }, false)
        // packed copies of every slot
    uint8_t* tmp = sycl::malloc_device<uint8_t>(SLOT, q); uint8_t* pool2 = sycl::malloc_device<uint8_t>(SLOT * U * L, q);
    { auto t = clk::now(); for (int i = 0; i < U * L; ++i) k::expert_pack_slot(q, pool + SLOT * i, pool2 + SLOT * i); q.wait(); std::printf("repack %.1f us per slot\n", std::chrono::duration<double, std::micro>(clk::now() - t).count() / (U * L)); }
    const uint8_t** slots2 = sycl::malloc_device<const uint8_t*>(size_t(128) * L, q);
    std::vector<const uint8_t*> hs2(size_t(128) * L, nullptr); for (int l = 0; l < L; ++l) for (int u = 0; u < U; ++u) hs2[l * 128 + u] = pool2 + SLOT * (size_t(l) * U + u);
    q.memcpy(slots2, hs2.data(), hs2.size() * 8).wait();
    auto* zp = sycl::malloc_device<sycl::half>(48 * 16 * 16, q); auto* hp = sycl::malloc_device<sycl::half>(size_t(128) * 128 * 16 * 16, q);
    auto up2 = [&](const char* nm, int TOK, const std::function<void(int)>& f) {
        f(0); std::vector<sycl::half> h(size_t(U) * 128 * TOK * 16); q.memcpy(h.data(), hp, h.size() * 2).wait(); time(nm, hb, f);
        double e = 0, mx = 0;  // old layout: [u][kb][even/odd][j 8][t 16][2]
        for (int u = 0; u < U; ++u) for (int n = 0; n < 2048; ++n) for (int m = 0; m < M; ++m) {
            const int kb = n / 32, r = n % 32, j = r / 4, odd = r & 1, b = (r >> 1) & 1;
            const double o = h0[(size_t(u) * 64 + kb) * 512 + odd * 256 + j * 32 + m * 2 + b], v = h[(size_t(u) * 128 + n / 16) * TOK * 16 + m * 16 + n % 16];
            e = std::max(e, std::fabs(o - v)); mx = std::max(mx, std::fabs(o)); }
        std::printf("  err %.1e\n", e / mx); std::fflush(stdout);
    };
#define UPK(RC, NG, T, G) UPC(RC, NG, T, G, 0); UPC(RC, NG, T, G, 1); UPC(RC, NG, T, G, 2)
#define UPC(RC, NG, T, G, CP) up2("up pk rc" #RC "x" #NG " t" #T " g" #G " cp" #CP, RC * NG, [&](int l) { k::expert_up_pk<RC, NG, T, G, CP>(q, slots2 + l * 128, un, maxU, zp, hp); })
#define DPK(RC, NG, T, KS, G) DPC(RC, NG, T, KS, G, 0); DPC(RC, NG, T, KS, G, 1); DPC(RC, NG, T, KS, G, 2)
#define DPC(RC, NG, T, KS, G, CP) k::expert_up_pk<RC, NG, 2, 2>(q, slots2, un, maxU, zp, hp).wait(); dn("down pk rc" #RC "x" #NG " t" #T " ks" #KS " g" #G " cp" #CP, [&](int l) { k::expert_down_pk<RC, NG, T, KS, G, CP>(q, slots2 + l * 128, un, um, maxU, hp, M, 16, yp); }, false)
    k::expert_up_half_xmx32(q, slots, un, maxU, zv, hv, 16.f, M).wait();
    auto dn = [&](const char* nm, const std::function<void(int)>& f, bool ref) {
        f(0); auto& h = ref ? y0 : y1; h.resize(size_t(U) * 16 * 768); q.memcpy(h.data(), yp, h.size() * 4).wait(); time(nm, hb, f);
        double e = 0, mx = 0; for (size_t i = 0; i < h.size(); ++i) { e = std::max(e, double(std::fabs(h[i] - y0[i]))); mx = std::max(mx, double(std::fabs(y0[i]))); } std::printf("  err %.1e (max %.3g)\n", e / mx, mx); std::fflush(stdout);
    };
    dn("down old", [&](int l) { k::expert_down_half_xmx32<2, 4>(q, slots + l * 128, un, um, maxU, hv, M, 16, yp); }, true);
    if (M == 1) { k::expert_pack_act<1>(q, z, 768, M, zp).wait(); UPK(1, 1, 1, 2); UPK(1, 1, 1, 4); UPK(1, 1, 1, 6); UPK(1, 1, 2, 2); DPK(1, 1, 1, 2, 4); DPK(1, 1, 1, 4, 2); DPK(1, 1, 1, 4, 4); DPK(1, 1, 1, 8, 4); DPK(1, 1, 2, 4, 2); }
    else if (M <= 4) { k::expert_pack_act<4>(q, z, 768, M, zp).wait(); UPK(4, 1, 1, 1); UPK(4, 1, 1, 2); UPK(4, 1, 1, 4); UPK(4, 1, 1, 6); UPK(4, 1, 2, 1); UPK(4, 1, 2, 2); UPK(4, 1, 2, 4);
        DPK(4, 1, 1, 1, 2); DPK(4, 1, 1, 1, 4); DPK(4, 1, 1, 2, 2); DPK(4, 1, 1, 2, 4); DPK(4, 1, 1, 4, 1); DPK(4, 1, 1, 4, 2); DPK(4, 1, 1, 4, 4); DPK(4, 1, 1, 4, 8); DPK(4, 1, 1, 8, 2); DPK(4, 1, 1, 8, 4); DPK(4, 1, 2, 2, 2); DPK(4, 1, 2, 4, 1); DPK(4, 1, 2, 4, 2); DPK(4, 1, 2, 4, 4); }
    else if (M <= 8) { k::expert_pack_act<8>(q, z, 768, M, zp).wait(); UPK(8, 1, 1, 2); UPK(8, 1, 1, 4); UPK(8, 1, 2, 2); DPK(8, 1, 1, 2, 2); DPK(8, 1, 1, 4, 2); DPK(8, 1, 1, 4, 4); DPK(8, 1, 2, 4, 2); }
    k::expert_down_half_xmx32<2, 4>(q, slots, un, um, maxU, hv, M, 16, yp).wait();
    auto cb = [&](const char* nm, const std::function<void(int)>& f, bool ref) {
        f(0); auto& h = ref ? y0 : y1; h.resize(size_t(M) * 768); q.memcpy(h.data(), y, h.size() * 4).wait(); time(nm, 0, f);
        double e = 0, mx = 0; for (size_t i = 0; i < h.size(); ++i) { e = std::max(e, double(std::fabs(h[i] - y0[i]))); mx = std::max(mx, double(std::fabs(y0[i]))); } std::printf("  err %.1e\n", e / mx); std::fflush(stdout);
    };
    cb("combine old", [&](int) { k::expert_down_combine_tree(q, yp, ug, un, M, y, 768); }, true);
    cb("combine fast ug10", [&](int) { k::expert_combine_fast<10>(q, yp, ug, um, un, M, y, 768); }, false);
    cb("combine fast ug5", [&](int) { k::expert_combine_fast<5>(q, yp, ug, um, un, M, y, 768); }, false);
    time("pack", 0, [&](int) { k::pack_act_f16_eo(q, z, 768, M, 768, zv); }); std::printf("\n");
    return 0;
}
