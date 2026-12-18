// Tensor-parallel (2 GPUs) helpers: all-reduce through pinned host memory, split-vocab argmax.
//
// allreduce2: x (device, n floats) holds this GPU's partial sum; afterwards both GPUs hold
// p0 + p1 in x (float addition is commutative, so the result is bit-identical on both GPUs).
// Protocol (verified by tools/nemo_tpsync, BMG + compute-runtime 26.44): every thread stores its
// slice of x to this GPU's host slot, system fence, barrier; thread 0 stores the flag value
// want = *epoch * 256 + idx (uncached) and polls the peer flag with uncached, address-dependent
// loads (SYCL atomics see stale host lines on BMG); then the peer slot is read uncached. A slot
// per call index (idx < 256) is never reused within a token; across tokens the flag handshake
// orders reuse. Flags are monotonic, so a late peer from the previous token is never mistaken.
#pragma once

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>

namespace nemo::kernels {

namespace tp {
constexpr int kMaxReduce = 4096;  // floats per all-reduce
constexpr int kMaxCalls = 256;    // all-reduces per token (flag value = epoch * 256 + idx)
}  // namespace tp

// n % 64 == 0, n <= 4096. host_mine/host_peer: [n] pinned slots of this call index;
// flag_mine/flag_peer: pinned 64 B lines; epoch: device int[16] (token number); err: pinned.
inline sycl::event allreduce2(sycl::queue& q, float* x, int n, float* host_mine, const float* host_peer, int32_t* flag_mine,
                              const int32_t* flag_peer, const int32_t* epoch, int idx, int32_t* err) {
    constexpr int V = 64;
    const int threads = n / V;
    return q.parallel_for(sycl::nd_range<1>(threads, threads), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        constexpr auto UC = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<64>};
        const int l = int(it.get_local_id(0));
        const esimd::simd<float, V> mine = esimd::block_load<float, V>(x + l * V, esimd::properties{esimd::alignment<64>});
        esimd::block_store<float, V>(host_mine + l * V, mine);
        esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
        esimd::barrier();
        if (l == 0) {
            const esimd::simd<int32_t, 16> ep = esimd::block_load<int32_t, 16>(epoch, esimd::properties{esimd::alignment<64>});
            const int32_t want = ep[0] * tp::kMaxCalls + idx;
            esimd::simd<int32_t, 16> f(want);
            esimd::block_store<int32_t, 16>(flag_mine, f, UC);
            int ok = 0, dep = 0;
            for (int s = 0; s < (1 << 22); ++s) {
                const esimd::simd<int32_t, 16> c = esimd::block_load<int32_t, 16>(flag_peer + dep, UC);
                if (c[0] >= want) {
                    ok = 1;
                    break;
                }
                dep = c[0] == int32_t(0x80000001) ? 16 : 0;  // never true: makes the next load address-dependent
            }
            if (!ok) {
                esimd::simd<int32_t, 16> one(1);
                esimd::block_store<int32_t, 16>(err, one, UC);
            }
        }
        esimd::barrier();
        const esimd::simd<float, V> peer = esimd::block_load<float, V>(host_peer + l * V, UC);
        const esimd::simd<float, V> s = mine + peer;
        esimd::block_store<float, V>(x + l * V, s);
    });
}

// Argmax over x[0..n) as the packed key of index offset + i (orderable float << 32 | ~index;
// ties -> lower index) written to *host_key, so the host takes the max over both GPUs' keys.
inline sycl::event argmax_key(sycl::queue& q, const float* x, int n, int offset, uint64_t* part, uint64_t* host_key) {
    constexpr int WG = 1024, G = 256;
    q.parallel_for(sycl::nd_range<1>(G * WG, WG), [=](sycl::nd_item<1> it) {
        uint64_t best = 0;
        for (int i = int(it.get_global_id(0)); i < n; i += G * WG) {
            uint32_t u = sycl::bit_cast<uint32_t>(x[i]);
            u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
            best = sycl::max(best, (uint64_t(u) << 32) | uint32_t(0x7FFFFFFF - (i + offset)));
        }
        best = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<uint64_t>());
        if (it.get_local_id(0) == 0) part[it.get_group(0)] = best;
    });
    return q.parallel_for(sycl::nd_range<1>(G, G), [=](sycl::nd_item<1> it) {
        const uint64_t best = sycl::reduce_over_group(it.get_group(), part[it.get_local_id(0)], sycl::maximum<uint64_t>());
        if (it.get_local_id(0) == 0) *host_key = best;
    });
}

inline int32_t argmax_key_index(uint64_t key) { return 0x7FFFFFFF - int32_t(key & 0xFFFFFFFFu); }

}  // namespace nemo::kernels
