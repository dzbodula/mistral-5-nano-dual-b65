#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include "device/devices.hpp"

namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr uint32_t kEmpty = 0x7fc00001u;
constexpr uint32_t kNanW  = 0x7fc00000u;
constexpr uint32_t kNanB  = 0x7fc07fc0u;

template <bool B16, int COLS>
double bench_p2p(sycl::queue q[2], int M, int N, int iters, bool use_p2p) {
    const int chunks = N / COLS;
    constexpr int W = B16 ? COLS / 2 : COLS;
    constexpr int P = W < 128 ? W : 128;
    const size_t stride = size_t(M) * N;
    uint32_t* inbox[2];
    float* part[2];
    float* out[2];
    uint32_t* err[2];
    for (int g = 0; g < 2; ++g) {
        inbox[g] = use_p2p ? sycl::malloc_device<uint32_t>(2 * stride, q[g])
                           : sycl::malloc_host<uint32_t>(2 * stride, q[0]);
        part[g] = sycl::malloc_device<float>(stride, q[g]);
        out[g]  = sycl::malloc_device<float>(stride, q[g]);
        err[g]  = sycl::malloc_host<uint32_t>(16, q[0]);
        std::memset(err[g], 0, 64);
        q[g].fill(inbox[g], kEmpty, 2 * stride);
        std::vector<float> init(stride, g ? 2.0f : 1.0f);
        q[g].memcpy(part[g], init.data(), stride * 4);
    }
    q[0].wait(); q[1].wait();
    const uint64_t wait_cyc = 1000000000ull;
    auto run_iter = [&](int k) {
        const int par = k & 1;
        for (int g = 0; g < 2; ++g) {
            const float* pt = part[g];
            float* o = out[g];
            uint32_t* my_box = inbox[g];
            uint32_t* peer_box = inbox[1 - g];
            uint32_t* er = err[g];
            q[g].parallel_for(sycl::nd_range<2>({size_t(M), size_t(chunks)}, {1, 1}),
                              [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                constexpr auto UC = esimd::properties{
                    esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                    esimd::alignment<64>};
                const int r = int(it.get_global_id(0));
                const int c0 = int(it.get_global_id(1)) * COLS;
                const size_t at = (size_t(par) * M + r) * N + c0;
                esimd::simd<float, COLS> acc = esimd::block_load<float, COLS>(pt + size_t(r) * N + c0);
                esimd::simd<float, COLS> mine_f = acc;
                esimd::simd<uint32_t, W> mine;
                const uint32_t nw = B16 ? kNanB : kNanW;
                if constexpr (B16) {
                    esimd::simd<bf16, COLS> mb = acc;
                    mine_f = mb;
                    mine = mb.template bit_cast_view<uint32_t>().read();
                } else {
                    mine = acc.template bit_cast_view<uint32_t>().read();
                }
                #pragma unroll
                for (int p = 0; p < W / P; ++p) {
                    esimd::simd<uint32_t, P> w = mine.template select<P, 1>(p * P);
                    w.merge(esimd::simd<uint32_t, P>(nw), w == kEmpty);
                    esimd::block_store<uint32_t, P>(peer_box + at + p * P, w, UC);
                }
                esimd::simd<uint32_t, W> got;
                #pragma unroll
                for (int p = 0; p < W / P; ++p) {
                    esimd::simd<uint32_t, P> g1 = esimd::block_load<uint32_t, P>(my_box + at + p * P, UC);
                    bool ok = !(g1 == kEmpty).any();
                    if (!ok) {
                        const uint64_t t0 = esimd::rdtsc();
                        while (!ok) {
                            esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
                            g1 = esimd::block_load<uint32_t, P>(my_box + at + p * P, UC);
                            ok = !(g1 == kEmpty).any();
                            if (!ok && esimd::rdtsc() - t0 > wait_cyc) break;
                        }
                    }
                    if (!ok) er[0] = 1;
                    esimd::block_store<uint32_t, P>(my_box + at + p * P, esimd::simd<uint32_t, P>(kEmpty), UC);
                    got.template select<P, 1>(p * P) = g1;
                }
                esimd::simd<float, COLS> res;
                if constexpr (B16) res = mine_f + esimd::simd<float, COLS>(got.template bit_cast_view<bf16>().read());
                else res = acc + got.template bit_cast_view<float>().read();
                esimd::block_store<float, COLS>(o + size_t(r) * N + c0, res);
            });
        }
    };
    for (int k = 0; k < 20; ++k) run_iter(k);
    q[0].wait(); q[1].wait();
    const auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < iters; ++k) run_iter(k);
    q[0].wait(); q[1].wait();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    float check0 = 0, check1 = 0;
    q[0].memcpy(&check0, out[0], 4).wait();
    q[1].memcpy(&check1, out[1], 4).wait();
    std::printf("mode=%s fmt=%s M=%d N=%d COLS=%d: %.2f us/ar (out=%.1f/%.1f err=%u/%u)\n",
                use_p2p ? "P2P" : "HOST", B16 ? "BF16" : "FP32", M, N, COLS, us, check0, check1, err[0][0], err[1][0]);
    for (int g = 0; g < 2; ++g) {
        sycl::free(inbox[g], q[0].get_context());
        sycl::free(part[g], q[g]);
        sycl::free(out[g], q[g]);
        sycl::free(err[g], q[0]);
    }
    return us;
}

int main() {
    auto gpus = nemo::enumerate_gpus();
    if (gpus.size() < 2) { std::fprintf(stderr, "need 2 GPUs\n"); return 1; }
    bool p2p = gpus[0].dev.ext_oneapi_can_access_peer(gpus[1].dev, sycl::ext::oneapi::peer_access::access_supported);
    std::printf("GPU0=%s GPU1=%s can_access_peer=%d\n", gpus[0].name.c_str(), gpus[1].name.c_str(), int(p2p));
    if (p2p) {
        gpus[0].dev.ext_oneapi_enable_peer_access(gpus[1].dev);
        gpus[1].dev.ext_oneapi_enable_peer_access(gpus[0].dev);
    }
    sycl::context ctx({gpus[0].dev, gpus[1].dev});
    sycl::queue q[2] = {sycl::queue(ctx, gpus[0].dev, sycl::property::queue::in_order()),
                        sycl::queue(ctx, gpus[1].dev, sycl::property::queue::in_order())};
    if (p2p) {
        bench_p2p<false, 64>(q, 1, 3072, 2000, true);
        bench_p2p<true,  64>(q, 1, 3072, 2000, true);
        bench_p2p<true, 128>(q, 1, 3072, 2000, true);
        bench_p2p<true,  64>(q, 1, 3840, 2000, true);
        bench_p2p<false, 64>(q, 4, 3072, 1000, true);
        bench_p2p<true, 128>(q, 4, 3072, 1000, true);
        bench_p2p<true, 256>(q, 4, 3072, 1000, true);
    }
    bench_p2p<true, 64>(q, 1, 3072, 2000, false);
    bench_p2p<true, 128>(q, 4, 3072, 1000, false);
    return 0;
}
