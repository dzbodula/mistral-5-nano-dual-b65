// GPU <-> CPU handshake test over pinned host memory (decode CPU cold-expert path).
// Round trip: GPU kernel k (one per iteration, in-order queue) writes data[i] and flag_g = i,
// then spins until flag_c == i and reads back the CPU's payload; a CPU thread mirrors it.
//   nemo_hostsync [--mode sycl|esimd] [--iters N]
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cctype>
#include <cstring>
#include <string>
#include <thread>
#include <immintrin.h>

namespace esimd = sycl::ext::intel::esimd;

int main(int argc, char** argv) {
    std::string mode = "esimd";
    int iters = 2000;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
    }
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    int32_t* flag_g = sycl::malloc_host<int32_t>(16, q);  // GPU -> CPU
    int32_t* flag_c = sycl::malloc_host<int32_t>(16, q);  // CPU -> GPU
    float* pay_g = sycl::malloc_host<float>(768, q);      // GPU -> CPU payload
    float* pay_c = sycl::malloc_host<float>(768, q);      // CPU -> GPU payload
    float* out = sycl::malloc_device<float>(768, q);
    int32_t* res = sycl::malloc_host<int32_t>(8, q);      // [0] timeouts, [1] bad payload reads
    std::memset(flag_g, 0, 64);
    std::memset(flag_c, 0, 64);
    std::memset(res, 0, 32);
    std::atomic<int> cpu_bad{0}, cpu_to{0};
    std::thread cpu([&] {
        for (int it = 1; it <= iters; ++it) {
            std::atomic_ref<int32_t> fg(*flag_g);
            const auto t0 = std::chrono::steady_clock::now();
            while (fg.load(std::memory_order_acquire) != it) {
                _mm_pause();
                if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(200)) { ++cpu_to; break; }
            }
            for (int i = 0; i < 768; ++i) if (pay_g[i] != float(it * 1000 + i)) { ++cpu_bad; break; }
            for (int i = 0; i < 768; ++i) pay_c[i] = float(it * 7 + i);
            std::atomic_ref<int32_t>(*flag_c).store(it, std::memory_order_release);
        }
    });
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 1; it <= iters; ++it) {
        const bool rmw = mode == "sycl2";
        const int em = mode.rfind("esimd_at", 0) == 0 ? 1 : 2;
        const int pmode = mode.size() > 2 && mode[mode.size() - 2] == '_' && std::isdigit(mode.back()) ? mode.back() - '0' : 0;
        if (mode == "sycl" || mode == "sycl2") {
            // kernel A: publish payload + flag (visible to the host at kernel end at the latest)
            q.parallel_for(sycl::nd_range<1>(1024, 1024), [=](sycl::nd_item<1> ndi) {
                const int l = int(ndi.get_local_id(0));
                if (l < 768) pay_g[l] = float(it * 1000 + l);
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                sycl::group_barrier(ndi.get_group());
                if (l == 0)
                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                     sycl::access::address_space::global_space>(*flag_g).store(it);
            });
            // kernel B: wait for the CPU, read its payload
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<int, 1> ok(sycl::range<1>(1), h);
                h.parallel_for(sycl::nd_range<1>(1024, 1024), [=](sycl::nd_item<1> ndi) {
                    const int l = int(ndi.get_local_id(0));
                    if (l == 0) {
                        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                         sycl::access::address_space::global_space> fc(*flag_c);
                        int good = 0;
                        if (rmw) {
                            for (int k = 0; k < (1 << 16); ++k) if (fc.fetch_add(0) == it) { good = 1; break; }
                        } else {
                            for (int k = 0; k < (1 << 16); ++k) if (fc.load() == it) { good = 1; break; }
                        }
                        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                        if (!good) res[0] += 1;
                        ok[0] = good;
                    }
                    sycl::group_barrier(ndi.get_group());
                    if (l < 768) {
                        const float v = sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                                         sycl::access::address_space::global_space>(pay_c[l]).load();
                        out[l] = v;
                        if (ok[0] && v != float(it * 7 + l)) sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                         sycl::access::address_space::global_space>(res[1]).fetch_add(1);
                    }
                });
            });
        } else {
            // ESIMD: kernel A publishes; kernel B polls with uncached LSC loads (L1 + L3 bypass).
            q.parallel_for(sycl::nd_range<1>(48, 48), [=](sycl::nd_item<1> ndi) SYCL_ESIMD_KERNEL {
                const int l = int(ndi.get_local_id(0));
                esimd::simd<float, 16> v(float(it * 1000 + l * 16), 1.f);
                esimd::block_store<float, 16>(pay_g + l * 16, v);
                esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
                esimd::barrier();
                if (l == 0) {
                    esimd::simd<int32_t, 16> f(it);
                    esimd::block_store<int32_t, 16>(flag_g, f);
                }
            });
            q.parallel_for(sycl::nd_range<1>(48, 48), [=](sycl::nd_item<1> ndi) SYCL_ESIMD_KERNEL {
                const int l = int(ndi.get_local_id(0));
                constexpr auto UC = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                      esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<64>};
                int good = 0;
                if (em == 1) {
                    esimd::simd<uint32_t, 16> off(0, 0);
                    for (int k = 0; k < (1 << 16); ++k) {
                        esimd::simd<int32_t, 16> c = esimd::atomic_update<esimd::atomic_op::load, int32_t, 16>(
                            flag_c, off, esimd::simd_mask<16>(1),
                            esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::uncached>});
                        if (c[0] == it) { good = 1; break; }
                    }
                } else {
                    int dep = 0;  // address depends on the previous load: cannot be hoisted
                    for (int k = 0; k < (1 << 16); ++k) {
                        esimd::simd<int32_t, 16> c = esimd::block_load<int32_t, 16>(flag_c + dep, UC);
                        if (c[0] == it) { good = 1; break; }
                        dep = c[0] == -123456 ? 16 : 0;
                    }
                }
                if (!good && l == 0) res[0] += 1;
                int pdep = 0;
                if (pmode & 1) esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::invalidate, esimd::fence_scope::system>();
                if (pmode & 2) {  // payload address depends on a fresh flag read
                    esimd::simd<int32_t, 16> c2 = esimd::block_load<int32_t, 16>(flag_c, UC);
                    pdep = c2[0] == -123456 ? 16 : 0;
                }
                esimd::simd<float, 16> p = esimd::block_load<float, 16>(pay_c + l * 16 + pdep, UC);
                esimd::block_store<float, 16>(out + l * 16, p);
                esimd::simd<int32_t, 16> idx(0, 1);
                esimd::simd<float, 16> want = idx;
                want += float(it * 7 + l * 16);
                if (good) {
                    for (int i = 0; i < 16; ++i)
                        if (float(p[i]) != float(want[i])) {
                            res[1] = res[1] + 1;
                            res[2] = it;
                            res[3] = l * 1000 + i;
                            reinterpret_cast<float*>(res)[4] = p[i];
                            break;
                        }
                }
            });
        }
    }
    q.wait();
    cpu.join();
    {
        float o[20];
        q.memcpy(o, out, sizeof o).wait();
        std::printf("last GPU payload read: %.0f %.0f %.0f %.0f ... [17]=%.0f; CPU wrote %d + i\n", o[0], o[1], o[2], o[3], o[17], iters * 7);
    }
    std::printf("first bad: it %d thread/lane %d value %.0f\n", res[2], res[3], reinterpret_cast<float*>(res)[4]);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("mode %s: %d round trips, %.1f us each; GPU timeouts %d, GPU bad payload %d; CPU timeouts %d, CPU bad payload %d\n",
                mode.c_str(), iters, ms * 1e3 / iters, res[0], res[1], cpu_to.load(), cpu_bad.load());
    return 0;
}
