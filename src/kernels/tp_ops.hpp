// Modified 2026 by dzbodula from NemoChonkXe2 (see NOTICE).
// Tensor-parallel (2 GPUs) helpers: P2P / host self-flagging mailbox all-reduce (BF16/FP32,
// single-row and multi-row), legacy host-pinned all-reduce, and split-vocab batched argmax.
#pragma once

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>

namespace nemo::kernels {

namespace tp {
constexpr int kMaxReduce = 4096;  // floats per row
constexpr int kMaxCalls = 256;    // all-reduces per token (also mailbox slots)
constexpr int kMaxRows = 16;       // max rows in a speculative verify / batched step
constexpr uint32_t kMailEmpty = 0x7fc00001u;
constexpr uint32_t kNanWord   = 0x7fc00000u;
constexpr uint32_t kNanPair   = 0x7fc07fc0u;
}  // namespace tp

// Self-flagging 2-GPU mailbox all-reduce (Xenithium/B-Line protocol, verified on 2x Arc Pro B65
// at 4.01 us M=1 BF16 and 5.90 us M=4 BF16 over Level Zero P2P).
// Works identically over direct P2P VRAM inboxes or pinned host inboxes.
// x: [M][ld] FP32 (in-place sum), n % COLS == 0.
// my_inbox / peer_inbox: slot region of size >= M * n words (bf16 uses first n/2 words per row).
template <bool B16, int COLS>
inline sycl::event allreduce2_mail(sycl::queue& q, float* x, int n, int ld, int M, uint32_t* my_inbox, uint32_t* peer_inbox,
                                   int32_t* err, uint64_t wait_cycles = 2000000000ull) {
    constexpr int W = B16 ? COLS / 2 : COLS;
    constexpr int P = W < 128 ? W : 128;
    const int chunks = n / COLS;
    return q.parallel_for(sycl::nd_range<2>({size_t(M), size_t(chunks)}, {1, 1}),
                          [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        using bf16 = sycl::ext::oneapi::bfloat16;
        constexpr auto UC = esimd::properties{
            esimd::cache_hint_L1<esimd::cache_hint::uncached>,
            esimd::cache_hint_L2<esimd::cache_hint::uncached>,
            esimd::alignment<64>};
        const int r = int(it.get_global_id(0));
        const int c0 = int(it.get_global_id(1)) * COLS;
        const size_t x_off = size_t(r) * ld + c0;
        const size_t at = size_t(r) * n + c0;  // fp32 word layout; bf16 uses first W words per chunk
        esimd::simd<float, COLS> acc = esimd::block_load<float, COLS>(x + x_off, esimd::properties{esimd::alignment<16>});
        esimd::simd<float, COLS> mine_f = acc;
        esimd::simd<uint32_t, W> mine;
        constexpr uint32_t nw = B16 ? tp::kNanPair : tp::kNanWord;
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
            w.merge(esimd::simd<uint32_t, P>(nw), w == tp::kMailEmpty);
            esimd::block_store<uint32_t, P>(peer_inbox + at + p * P, w, UC);
        }
        esimd::simd<uint32_t, W> got;
#pragma unroll
        for (int p = 0; p < W / P; ++p) {
            esimd::simd<uint32_t, P> g1 = esimd::block_load<uint32_t, P>(my_inbox + at + p * P, UC);
            bool ok = !(g1 == tp::kMailEmpty).any();
            if (!ok) {
                const uint64_t t0 = esimd::rdtsc();
                while (!ok) {
                    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
                    g1 = esimd::block_load<uint32_t, P>(my_inbox + at + p * P, UC);
                    ok = !(g1 == tp::kMailEmpty).any();
                    if (!ok && esimd::rdtsc() - t0 > wait_cycles) break;
                }
            }
            if (!ok) {
                esimd::simd<int32_t, 16> one(1);
                esimd::block_store<int32_t, 16>(err, one, UC);
                g1 = nw;
            }
            esimd::block_store<uint32_t, P>(my_inbox + at + p * P, esimd::simd<uint32_t, P>(tp::kMailEmpty), UC);
            got.template select<P, 1>(p * P) = g1;
        }
        esimd::simd<float, COLS> sum;
        if constexpr (B16) sum = mine_f + esimd::simd<float, COLS>(got.template bit_cast_view<bf16>().read());
        else sum = acc + got.template bit_cast_view<float>().read();
        esimd::block_store<float, COLS>(x + x_off, sum, esimd::properties{esimd::alignment<16>});
    });
}

// Dispatcher picking optimal chunk width for M and n (verified on 2x Arc Pro B65).
inline sycl::event allreduce2_fast(sycl::queue& q, float* x, int n, int ld, int M, uint32_t* my_inbox, uint32_t* peer_inbox,
                                   int32_t* err, bool bf16) {
    if (bf16) {
        if (M >= 3 && (n % 256) == 0) return allreduce2_mail<true, 256>(q, x, n, ld, M, my_inbox, peer_inbox, err);
        if (M >= 2 && (n % 128) == 0) return allreduce2_mail<true, 128>(q, x, n, ld, M, my_inbox, peer_inbox, err);
        return allreduce2_mail<true, 64>(q, x, n, ld, M, my_inbox, peer_inbox, err);
    } else {
        if (M >= 3 && (n % 128) == 0) return allreduce2_mail<false, 128>(q, x, n, ld, M, my_inbox, peer_inbox, err);
        return allreduce2_mail<false, 64>(q, x, n, ld, M, my_inbox, peer_inbox, err);
    }
}

// Legacy host-pinned FP32 all-reduce (kept for A/B benchmarking).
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
                dep = c[0] == int32_t(0x80000001) ? 16 : 0;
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

// Argmax over x[0..n) as packed key of index offset + i.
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

// Batched split-vocab argmax over M rows x[m][0..n) (row stride ld).
// part: [M * G] device, host_keys: [M] pinned host.
inline sycl::event argmax_key_rows(sycl::queue& q, const float* x, int n, int ld, int offset, int M,
                                   uint64_t* part, uint64_t* host_keys) {
    constexpr int WG = 512, G = 128;
    q.parallel_for(sycl::nd_range<2>({size_t(M), size_t(G * WG)}, {1, WG}), [=](sycl::nd_item<2> it) {
        const int m = int(it.get_group(0));
        const float* xm = x + size_t(m) * ld;
        uint64_t best = 0;
        for (int i = int(it.get_global_id(1)); i < n; i += G * WG) {
            uint32_t u = sycl::bit_cast<uint32_t>(xm[i]);
            u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
            best = sycl::max(best, (uint64_t(u) << 32) | uint32_t(0x7FFFFFFF - (i + offset)));
        }
        best = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<uint64_t>());
        if (it.get_local_id(1) == 0) part[size_t(m) * G + it.get_group(1)] = best;
    });
    return q.parallel_for(sycl::nd_range<2>({size_t(M), G}, {1, G}), [=](sycl::nd_item<2> it) {
        const int m = int(it.get_group(0));
        const uint64_t best = sycl::reduce_over_group(it.get_group(), part[size_t(m) * G + it.get_local_id(1)], sycl::maximum<uint64_t>());
        if (it.get_local_id(1) == 0) host_keys[m] = best;
    });
}

inline int32_t argmax_key_index(uint64_t key) { return 0x7FFFFFFF - int32_t(key & 0xFFFFFFFFu); }


// Batched top-2 key reduction across M rows: writes host_keys[m*2+0] (best), host_keys[m*2+1] (2nd best).
// part must hold at least M * 256 uint64_t.
inline sycl::event top2_key_rows(sycl::queue& q, const float* x, int n, int ld, int offset, int M,
                                 uint64_t* part, uint64_t* host_keys) {
    constexpr int WG = 512, G = 128;
    q.parallel_for(sycl::nd_range<2>({size_t(M), size_t(G * WG)}, {1, WG}), [=](sycl::nd_item<2> it) {
        const int m = int(it.get_group(0));
        const float* xm = x + size_t(m) * ld;
        uint64_t b1 = 0, b2 = 0;
        for (int i = int(it.get_global_id(1)); i < n; i += G * WG) {
            uint32_t u = sycl::bit_cast<uint32_t>(xm[i]);
            u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
            const uint64_t k = (uint64_t(u) << 32) | uint32_t(0x7FFFFFFF - (i + offset));
            if (k > b1) { b2 = b1; b1 = k; }
            else if (k > b2) { b2 = k; }
        }
        const uint64_t g1 = sycl::reduce_over_group(it.get_group(), b1, sycl::maximum<uint64_t>());
        const uint64_t c2 = (b1 == g1) ? b2 : b1;
        const uint64_t g2 = sycl::reduce_over_group(it.get_group(), c2, sycl::maximum<uint64_t>());
        if (it.get_local_id(1) == 0) {
            part[(size_t(m) * G + it.get_group(1)) * 2 + 0] = g1;
            part[(size_t(m) * G + it.get_group(1)) * 2 + 1] = g2;
        }
    });
    return q.parallel_for(sycl::nd_range<2>({size_t(M), G}, {1, G}), [=](sycl::nd_item<2> it) {
        const int m = int(it.get_group(0));
        const size_t idx = (size_t(m) * G + it.get_local_id(1)) * 2;
        const uint64_t b1 = part[idx + 0];
        const uint64_t b2 = part[idx + 1];
        const uint64_t g1 = sycl::reduce_over_group(it.get_group(), b1, sycl::maximum<uint64_t>());
        const uint64_t c2 = (b1 == g1) ? b2 : b1;
        const uint64_t g2 = sycl::reduce_over_group(it.get_group(), c2, sycl::maximum<uint64_t>());
        if (it.get_local_id(1) == 0) {
            host_keys[m * 2 + 0] = g1;
            host_keys[m * 2 + 1] = g2;
        }
    });
}

}  // namespace nemo::kernels
