// GPU0 <-> GPU1 all-reduce through pinned host memory (tensor-parallel decode feasibility).
// Per iteration k, on both GPUs: producer kernel writes this GPU's partial [3072] to host
// part[k%2][g]; combine kernel: one thread stores flag[g] = k (uncached), polls flag[1-g] >= k
// (uncached, address-dependent loads), then all threads read both partials (uncached) and sum in
// GPU order (p0 + p1, bit-identical on both GPUs). Reports us/iteration, timeouts, bad sums.
//   nemo_tpsync [--iters N] [--fused]   (--fused: producer + combine in one kernel)
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

#include "device/devices.hpp"

namespace esimd = sycl::ext::intel::esimd;
constexpr int N = 3072, V = 64, TH = N / V;  // 48 threads x 64 floats

int main(int argc, char** argv) {
    int iters = 5000;
    bool fused = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else if (a == "--fused") fused = true;
    }
    auto gpus = nemo::enumerate_gpus();
    if (gpus.size() < 2) { std::fprintf(stderr, "need 2 GPUs\n"); return 1; }
    sycl::context ctx({gpus[0].dev, gpus[1].dev});
    sycl::queue q[2] = {sycl::queue(ctx, gpus[0].dev, sycl::property::queue::in_order()),
                        sycl::queue(ctx, gpus[1].dev, sycl::property::queue::in_order())};
    int32_t* flag = sycl::malloc_host<int32_t>(2 * 16, q[0]);
    float* part = sycl::malloc_host<float>(2 * 2 * N, q[0]);  // [k%2][g][N]
    int32_t* res = sycl::malloc_host<int32_t>(2 * 16, q[0]);  // per GPU: [0] timeouts [1] bad
    std::memset(flag, 0, 2 * 64);
    std::memset(res, 0, 2 * 64);
    float* out[2] = {sycl::malloc_device<float>(N, q[0]), sycl::malloc_device<float>(N, q[1])};
    const auto t0 = std::chrono::steady_clock::now();
    for (int k = 1; k <= iters; ++k)
        for (int g = 0; g < 2; ++g) {
            float* mine = part + (size_t(k % 2) * 2 + g) * N;
            const float* p0 = part + (size_t(k % 2) * 2 + 0) * N;
            const float* p1 = part + (size_t(k % 2) * 2 + 1) * N;
            int32_t* fmine = flag + g * 16;
            const int32_t* fpeer = flag + (1 - g) * 16;
            int32_t* r = res + g * 16;
            float* o = out[g];
            auto produce = [=](int l) SYCL_ESIMD_FUNCTION {
                esimd::simd<int32_t, V> idx(0, 1);
                esimd::simd<float, V> v = idx;
                v = v + float(l * V) + float(k) * (g ? 0.5f : 0.25f);
                esimd::block_store<float, V>(mine + l * V, v);
            };
            if (!fused)
                q[g].parallel_for(sycl::nd_range<1>(TH, TH), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { produce(int(it.get_local_id(0))); });
            q[g].parallel_for(sycl::nd_range<1>(TH, TH), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr auto UC = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                      esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<64>};
                constexpr auto UCS = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                       esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<64>};
                esimd::slm_init<64>();
                const int l = int(it.get_local_id(0));
                if (fused) {
                    produce(l);
                    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
                    esimd::barrier();
                }
                if (l == 0) {
                    esimd::simd<int32_t, 16> f(k);
                    esimd::block_store<int32_t, 16>(fmine, f, UCS);
                    int ok = 0, dep = 0;
                    for (int s = 0; s < (1 << 20); ++s) {
                        const esimd::simd<int32_t, 16> c = esimd::block_load<int32_t, 16>(fpeer + dep, UC);
                        if (c[0] >= k) { ok = 1; break; }
                        dep = c[0] == int32_t(0x80000001) ? 16 : 0;
                    }
                    if (!ok) r[0] = r[0] + 1;
                }
                esimd::barrier();
                esimd::simd<float, V> a = esimd::block_load<float, V>(p0 + l * V, UC);
                esimd::simd<float, V> b = esimd::block_load<float, V>(p1 + l * V, UC);
                esimd::simd<float, V> s = a + b;
                esimd::block_store<float, V>(o + l * V, s);
                esimd::simd<int32_t, V> idx(0, 1);
                esimd::simd<float, V> want = idx;
                want = want * 2.f + float(l * 2 * V) + float(k) * 0.75f;
                esimd::simd<int32_t, V> neq = esimd::merge(esimd::simd<int32_t, V>(1), esimd::simd<int32_t, V>(0), s != want);
                const int bad = esimd::reduce<int32_t>(neq, std::plus<>());
                if (bad) r[1] = r[1] + 1;
            });
        }
    q[0].wait();
    q[1].wait();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("%s: %d all-reduces of %d floats, %.2f us each; GPU0 timeouts %d bad %d; GPU1 timeouts %d bad %d\n",
                fused ? "fused" : "2-kernel", iters, N, us, res[0], res[1], res[16], res[17]);
    return 0;
}
