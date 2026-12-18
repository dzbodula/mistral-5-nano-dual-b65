// Grouped routed-expert FFN for a prefill chunk of M tokens (one MoE layer), on XMX.
//
//   1. moe_align:     group the M*K (token, expert) pairs by expert into 16-row tiles
//                     (rowtok[row] = token or -1 for padding, rowof[t*16+k] = row,
//                     tile_expert[tile], *ntiles). Deterministic results (row order inside an
//                     expert does not affect any value).
//   2. quantize_act_q8(..., rowmap = rowtok): gather + int8-quantize the latents z per row.
//   3. moe_up_mxfp4:  H = act(W1_e z) per tile (int8 DPAS, MXFP4 nibbles expanded to the exact
//                     int8 values 2*E2M1, scale 2^(e8m0-128)), act + int8 requantization fused
//                     in the epilogue, written directly as the next GEMM's B operand.
//   4. moe_down_mxfp4: Y = W2_e H per tile.
//   5. moe_combine:   y[t] = sum_k w[t][k] * Y[rowof[t][k]].
// Each touched expert's weights are read once per tile (usually once per chunk) instead of
// once per token. Weights come through the layer's slot table (VRAM cache or pinned host).
#pragma once

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>

#include "kernels/gemm_w8a8_esimd.hpp"

namespace nemo::kernels {

namespace moep {
constexpr int kTSUp = 2, kTSDown = 4;  // tiles of one expert per thread (weights loaded once)
constexpr int kNE = 512, kZ = 768, kH = 4096;
constexpr size_t kW1 = 0, kW1S = 1572864, kW2 = 1671168, kW2S = 3244032;  // in-slot offsets
// Rows needed for M tokens x K experts: every pair plus <= 15 padding rows per touched expert.
inline int max_rows(int M, int K) {
    const int pairs = M * K;
    return (pairs + 15 * (pairs < kNE ? pairs : kNE) + 15) / 16 * 16;
}
}  // namespace moep

struct MoeScratch {
    int32_t* rowtok = nullptr;       // [Rmax]
    int32_t* rowof = nullptr;        // [Mmax*16]
    int32_t* tile_expert = nullptr;  // [Rmax/16]
    int32_t* ntiles = nullptr;       // [1]
    int32_t* sup_up = nullptr;       // [Rmax/16] super-tiles for moe_up: first tile | count << 24
    int32_t* sup_dn = nullptr;       // [Rmax/16] super-tiles for moe_down
    int32_t* nsup = nullptr;         // [2] counts (up, down)
    ActQ8 zq, hq;                    // latents (K=768) and hidden (K=4096), Rmax rows
    float* Y = nullptr;              // [Rmax][768]
    int Rmax = 0;
    static MoeScratch alloc(sycl::queue& q, int Mmax, int K) {
        MoeScratch s;
        s.Rmax = moep::max_rows(Mmax, K);
        s.rowtok = sycl::malloc_device<int32_t>(s.Rmax, q);
        s.rowof = sycl::malloc_device<int32_t>(size_t(Mmax) * 16, q);
        s.tile_expert = sycl::malloc_device<int32_t>(s.Rmax / 16, q);
        s.ntiles = sycl::malloc_device<int32_t>(1, q);
        s.sup_up = sycl::malloc_device<int32_t>(s.Rmax / 16, q);
        s.sup_dn = sycl::malloc_device<int32_t>(s.Rmax / 16, q);
        s.nsup = sycl::malloc_device<int32_t>(2, q);
        s.zq = ActQ8::alloc(q, s.Rmax, moep::kZ);
        s.hq = ActQ8::alloc(q, s.Rmax, moep::kH);
        s.Y = sycl::malloc_device<float>(size_t(s.Rmax) * moep::kZ, q);
        return s;
    }
    size_t bytes() const {
        return size_t(Rmax) * (4 + 4 + moep::kZ * 4) + size_t(Rmax) * (moep::kZ + moep::kH) * 9 / 8;
    }
    void free(sycl::queue& q) {
        for (void* p : {(void*)rowtok, (void*)rowof, (void*)tile_expert, (void*)ntiles, (void*)sup_up, (void*)sup_dn, (void*)nsup, (void*)Y})
            if (p) sycl::free(p, q);
        zq.free(q);
        hq.free(q);
    }
};

// ids [M][16] (first K used) -> rowtok/rowof/tile_expert/ntiles. One work-group of 512.
inline sycl::event moe_align(sycl::queue& q, const int32_t* ids, int M, int K, MoeScratch& s) {
    using namespace moep;
    int32_t* rowtok = s.rowtok;
    int32_t* rowof = s.rowof;
    int32_t* tile_expert = s.tile_expert;
    int32_t* ntiles = s.ntiles;
    int32_t* sup_up = s.sup_up;
    int32_t* sup_dn = s.sup_dn;
    int32_t* nsup = s.nsup;
    const int Rmax = s.Rmax;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> cnt(sycl::range<1>(kNE), h);
        sycl::local_accessor<int, 1> fill(sycl::range<1>(kNE), h);
        h.parallel_for(sycl::nd_range<1>(kNE, kNE), [=](sycl::nd_item<1> it) {
            const int e = int(it.get_local_id(0));
            const auto g = it.get_group();
            cnt[e] = 0;
            fill[e] = 0;
            for (int r = e; r < Rmax; r += kNE) rowtok[r] = -1;
            sycl::group_barrier(g);
            const int pairs = M * K;
            for (int p = e; p < pairs; p += kNE) {
                const int ex = ids[(p / K) * 16 + p % K];
                sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>(cnt[ex])
                    .fetch_add(1);
            }
            sycl::group_barrier(g);
            const int padded = (cnt[e] + 15) / 16 * 16;
            const int off = sycl::exclusive_scan_over_group(g, padded, sycl::plus<int>());
            for (int t = off / 16; t < (off + padded) / 16; ++t) tile_expert[t] = e;
            if (e == kNE - 1) *ntiles = (off + padded) / 16;
            {  // super-tiles: runs of <= TS consecutive tiles of expert e
                const int nt = padded / 16;
                const int su = (nt + kTSUp - 1) / kTSUp, sd = (nt + kTSDown - 1) / kTSDown;
                const int ou = sycl::exclusive_scan_over_group(g, su, sycl::plus<int>());
                const int od = sycl::exclusive_scan_over_group(g, sd, sycl::plus<int>());
                for (int i = 0; i < su; ++i) sup_up[ou + i] = (off / 16 + i * kTSUp) | (sycl::min(kTSUp, nt - i * kTSUp) << 24);
                for (int i = 0; i < sd; ++i) sup_dn[od + i] = (off / 16 + i * kTSDown) | (sycl::min(kTSDown, nt - i * kTSDown) << 24);
                if (e == kNE - 1) {
                    nsup[0] = ou + su;
                    nsup[1] = od + sd;
                }
            }
            cnt[e] = off;  // reuse as the expert's first row
            sycl::group_barrier(g);
            for (int p = e; p < pairs; p += kNE) {
                const int t = p / K, k = p % K;
                const int ex = ids[t * 16 + k];
                const int slot = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                                  sycl::access::address_space::local_space>(fill[ex])
                                     .fetch_add(1);
                const int row = cnt[ex] + slot;
                rowtok[row] = t;
                rowof[t * 16 + k] = row;
            }
        });
    });
}

namespace moep {
// 2*E2M1 code -> exact int value in {0,+-1,2,3,4,6,8,12}
template <int N>
inline sycl::ext::intel::esimd::simd<int16_t, N> e2m1x2(sycl::ext::intel::esimd::simd<uint16_t, N> c) {
    namespace esimd = sycl::ext::intel::esimd;
    esimd::simd<uint16_t, N> m = c & 7;
    esimd::simd<uint16_t, N> sh = (m >> 1) - 1;  // only used where m >= 4
    esimd::simd<uint16_t, N> big = (2 + (m & 1)) << sh;
    esimd::simd<int16_t, N> v = m;
    v.merge(esimd::simd<int16_t, N>(big), m >= 4);
    v.merge(-v, (c & 8) != 0);
    return v;
}
// E8M0 byte -> 2^(e-128) (the 1/2 undoes the x2 of e2m1x2); e == 0 -> 0
template <int N>
inline sycl::ext::intel::esimd::simd<float, N> e8m0_half(sycl::ext::intel::esimd::simd<uint32_t, N> e) {
    namespace esimd = sycl::ext::intel::esimd;
    esimd::simd<uint32_t, N> bits = (e - 1) << 23;
    bits.merge(esimd::simd<uint32_t, N>(0u), e == 0);
    return bits.template bit_cast_view<float>().read();
}
// 8 rows x 16 nibble bytes -> A operand [8][32] int8 (low nibble = even element)
inline sycl::ext::intel::esimd::simd<int8_t, 256> expand8(sycl::ext::intel::esimd::simd<uint8_t, 128> b8) {
    namespace esimd = sycl::ext::intel::esimd;
    esimd::simd<uint16_t, 128> b = b8;
    esimd::simd<int8_t, 256> A;
    A.template select<128, 2>(0) = e2m1x2<128>(b & 0xF);
    A.template select<128, 2>(1) = e2m1x2<128>(b >> 4);
    return A;
}
}  // namespace moep

// H = act(W1_e . z) for 32 hidden rows x one super-tile (<= kTSUp tiles of 16 rows of the same
// expert; the weight block is loaded and expanded once per super-tile); writes hq (VNNI int8 + scales).
inline sycl::event moe_up_mxfp4(sycl::queue& q, const uint8_t* const* slot_table, MoeScratch& s, float clamp) {
    using namespace moep;
    constexpr int ROWS = 32, RB = 4, NT = kH / ROWS, KB = kZ / 32, TS = kTSUp;
    const int Rmax = s.Rmax, TT = Rmax / 16;
    const int8_t* zq = s.zq.q;
    const float* zs = s.zq.s;
    int8_t* hq = s.hq.q;
    float* hs = s.hq.s;
    const int32_t* tile_expert = s.tile_expert;
    const int32_t* sup = s.sup_up;
    const int32_t* nsup = s.nsup;
    s.hq.M = s.hq.Mpad = Rmax;
    s.hq.K = kH;
    constexpr int WG = 8;
    const size_t total = size_t(TT) * NT;
    return q.parallel_for(sycl::nd_range<1>((total + WG - 1) / WG * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        const int tid = int(it.get_global_id(0));
        const int si = tid / NT;
        if (tid >= int(total) || si >= nsup[0]) return;
        const int sv = sup[si];
        const int tile0 = sv & 0xFFFFFF, cnt = sv >> 24;
        const int n0 = (tid % NT) * ROWS;
        const uint8_t* base = slot_table[tile_expert[tile0]];
        const uint8_t* w1 = base + kW1;
        // all 32 rows x 24 scale bytes of this row block are contiguous (768 bytes)
        esimd::simd<uint8_t, ROWS * KB> sc;
#pragma unroll
        for (int i = 0; i < 3; ++i)
            sc.template select<256, 1>(i * 256) =
                esimd::block_load<uint8_t, 256>(base + kW1S + size_t(n0) * KB + i * 256, esimd::properties{esimd::alignment<64>});
        esimd::simd<float, 128> acc[TS][RB];
#pragma unroll
        for (int j = 0; j < TS; ++j)
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) acc[j][rb] = 0.f;
        for (int kb = 0; kb < KB; ++kb) {
            esimd::simd<int8_t, 512> B[TS];
            esimd::simd<float, 16> sx[TS];
#pragma unroll
            for (int j = 0; j < TS; ++j) {
                const int tile = j < cnt ? tile0 + j : tile0;
                B[j] = esimd::block_load<int8_t, 512>(zq + (size_t(kb) * TT + tile) * 512, esimd::properties{esimd::alignment<64>});
                sx[j] = esimd::block_load<float, 16>(zs + size_t(kb) * Rmax + tile * 16, esimd::properties{esimd::alignment<64>});
            }
            esimd::simd<uint8_t, ROWS * 16> nb = esimd::load_2d<uint8_t, 16, ROWS>(w1, 384 - 1, kH - 1, 384 - 1, kb * 16, n0);
            esimd::simd<uint32_t, ROWS> se = sc.template select<ROWS, KB>(kb);
            esimd::simd<float, ROWS> sw = e8m0_half<ROWS>(se);
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) {
                esimd::simd<int8_t, 256> A = expand8(nb.template select<128, 1>(rb * 128));
#pragma unroll
                for (int j = 0; j < TS; ++j) {
                    if (j >= cnt) break;
                    esimd::simd<int, 128> C = xmx::dpas<8, 8, int, int, int8_t, int8_t>(esimd::simd<int, 128>(0), B[j], A);
                    esimd::simd<float, 128> Cf = C;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float swr = sw[rb * 8 + r];
                        acc[j][rb].template select<16, 1>(r * 16) += Cf.template select<16, 1>(r * 16) * (sx[j] * swr);
                    }
                }
            }
        }
        // epilogue per tile: act = relu(c*tanh(x/c))^2, per-token absmax over the 32 rows, int8 VNNI
        const float k2 = 2.f * 1.4426950408889634f / clamp;
        const int kbo = n0 / 32;
#pragma unroll
        for (int j = 0; j < TS; ++j) {
            if (j >= cnt) break;
            const int tile = tile0 + j;
            esimd::simd<float, 16> vmax = 0.f;
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) {
                esimd::simd<float, 128> x = acc[j][rb];
                esimd::simd<float, 128> e = esimd::exp2(esimd::min(x * k2, 60.f));
                esimd::simd<float, 128> th = clamp * (1.f - 2.f / (e + 1.f));
                esimd::simd<float, 128> a = esimd::max(th, 0.f);
                acc[j][rb] = a * a;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    esimd::simd<float, 16> row = acc[j][rb].template select<16, 1>(r * 16);
                    vmax = esimd::max(vmax, row);
                }
            }
            esimd::simd<float, 16> inv = 127.f / vmax;
            inv.merge(esimd::simd<float, 16>(0.f), vmax == 0.f);
            esimd::simd<int8_t, 512> out;
#pragma unroll
            for (int rb = 0; rb < RB; ++rb)
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int rr = rb * 8 + r;
                    esimd::simd<float, 16> v = acc[j][rb].template select<16, 1>(r * 16) * inv;
                    esimd::simd<float, 16> rv = esimd::rnde<float, 16>(v);
                    esimd::simd<int8_t, 16> qv = rv;
                    out.template select<16, 4>((rr / 4) * 64 + rr % 4) = qv;
                }
            esimd::block_store<int8_t, 512>(hq + (size_t(kbo) * TT + tile) * 512, out);
            esimd::simd<float, 16> so = vmax * (1.f / 127.f);
            esimd::block_store<float, 16>(hs + size_t(kbo) * Rmax + tile * 16, so);
        }
    });
}

// Y = W2_e . H for 16 output rows x one super-tile (<= kTSDown tiles of the same expert).
inline sycl::event moe_down_mxfp4(sycl::queue& q, const uint8_t* const* slot_table, const MoeScratch& s) {
    using namespace moep;
    constexpr int ROWS = 16, RB = 2, NT = kZ / ROWS, KB = kH / 32, TS = kTSDown;
    const int Rmax = s.Rmax, TT = Rmax / 16;
    const int8_t* hq = s.hq.q;
    const float* hs = s.hq.s;
    float* Y = s.Y;
    const int32_t* tile_expert = s.tile_expert;
    const int32_t* sup = s.sup_dn;
    const int32_t* nsup = s.nsup;
    constexpr int WG = 8;
    const size_t total = size_t(TT) * NT;
    return q.parallel_for(sycl::nd_range<1>((total + WG - 1) / WG * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        const int tid = int(it.get_global_id(0));
        const int si = tid / NT;
        if (tid >= int(total) || si >= nsup[1]) return;
        const int sv = sup[si];
        const int tile0 = sv & 0xFFFFFF, cnt = sv >> 24;
        const int n0 = (tid % NT) * ROWS;
        const uint8_t* base = slot_table[tile_expert[tile0]];
        const uint8_t* w2 = base + kW2;
        const uint8_t* w2s = base + kW2S;
        esimd::simd<float, 128> acc[TS][RB];
#pragma unroll
        for (int j = 0; j < TS; ++j)
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) acc[j][rb] = 0.f;
        esimd::simd<uint8_t, ROWS * 4> sc4;
        for (int kb = 0; kb < KB; ++kb) {
            if ((kb & 3) == 0) sc4 = esimd::load_2d<uint8_t, 4, ROWS>(w2s, KB - 1, kZ - 1, KB - 1, kb, n0);
            esimd::simd<uint8_t, ROWS * 16> nb = esimd::load_2d<uint8_t, 16, ROWS>(w2, 2048 - 1, kZ - 1, 2048 - 1, kb * 16, n0);
            esimd::simd<uint32_t, ROWS> se = sc4.template select<ROWS, 4>(kb & 3);
            esimd::simd<float, ROWS> sw = e8m0_half<ROWS>(se);
            esimd::simd<int8_t, 256> A[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) A[rb] = expand8(nb.template select<128, 1>(rb * 128));
#pragma unroll
            for (int j = 0; j < TS; ++j) {
                if (j >= cnt) break;
                const int tile = tile0 + j;
                esimd::simd<int8_t, 512> B =
                    esimd::block_load<int8_t, 512>(hq + (size_t(kb) * TT + tile) * 512, esimd::properties{esimd::alignment<64>});
                esimd::simd<float, 16> sx =
                    esimd::block_load<float, 16>(hs + size_t(kb) * Rmax + tile * 16, esimd::properties{esimd::alignment<64>});
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    esimd::simd<int, 128> C = xmx::dpas<8, 8, int, int, int8_t, int8_t>(esimd::simd<int, 128>(0), B, A[rb]);
                    esimd::simd<float, 128> Cf = C;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float swr = sw[rb * 8 + r];
                        acc[j][rb].template select<16, 1>(r * 16) += Cf.template select<16, 1>(r * 16) * (sx * swr);
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < TS; ++j) {
            if (j >= cnt) break;
            const int tile = tile0 + j;
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                esimd::simd<float, ROWS> o;
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) o.template select<8, 1>(rb * 8) = acc[j][rb].template select<8, 16>(t);
                esimd::block_store<float, ROWS>(Y + size_t(tile * 16 + t) * kZ + n0, o, esimd::properties{esimd::alignment<16>});
            }
        }
    });
}

// y [M][768] = sum_k w[t*16+k] * Y[rowof[t*16+k]]
inline sycl::event moe_combine(sycl::queue& q, const MoeScratch& s, const float* w, int M, int K, float* y) {
    const float* Y = s.Y;
    const int32_t* rowof = s.rowof;
    return q.parallel_for(sycl::range<2>(size_t(M), size_t(moep::kZ)), [=](sycl::id<2> id) {
        const int t = int(id[0]), c = int(id[1]);
        float acc = 0.f;
        for (int k = 0; k < K; ++k) acc += w[t * 16 + k] * Y[size_t(rowof[t * 16 + k]) * moep::kZ + c];
        y[size_t(t) * moep::kZ + c] = acc;
    });
}

}  // namespace nemo::kernels
