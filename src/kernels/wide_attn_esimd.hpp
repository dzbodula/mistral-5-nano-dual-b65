// Attention for a prompt chunk on XMX: the same sparse attention as sparse_mqa_decode.hpp (FP8 cache rows, top-2048 rows per token), with
// the dot products as FP16 systolic multiplies.
//  * indexer_scores_wide: 16 cache rows (operand B) x many queries (operand A); a row is decoded once for all tokens of the pass.
//  * mqa_partial_wide: one thread per (token, 64 of its rows): block loads, rows as operand A for the scores and as operand B for the values.
#pragma once
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/sycl.hpp>
#include "kernels/sparse_mqa_decode.hpp"
#include "kernels/wide_prefill_esimd.hpp"

namespace nemo::kernels {

namespace wa {
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
// E4M3 bytes -> FP16 value / 256 (e4m3_x256inv)
template <int N>
SYCL_ESIMD_FUNCTION inline esimd::simd<sycl::half, N> e4m3(esimd::simd<uint8_t, N> b) {
    esimd::simd<uint16_t, N> w = b;
    esimd::simd<uint16_t, N> r = ((w & 0x7F) << 7) | ((w & 0x80) << 8);
    return r.template bit_cast_view<sycl::half>().read();
}
// 16 rows x 32 dims gathered as [8 dwords][16 rows] -> two B operands ([8 dim pairs][16 rows][2 dims]) for dims 0..15 and 16..31
SYCL_ESIMD_FUNCTION inline void vnni_rows(esimd::simd<uint32_t, 128> g, esimd::simd<sycl::half, 256>& b0, esimd::simd<sycl::half, 256>& b1) {
    esimd::simd<sycl::half, 512> h = e4m3<512>(g.bit_cast_view<uint8_t>().read());  // [8 dwords][16 rows][4 dims]
    auto d = h.bit_cast_view<uint32_t>();                                          // [8][16][2 pairs]
    auto o0 = b0.bit_cast_view<uint32_t>();
    auto o1 = b1.bit_cast_view<uint32_t>();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        o0.select<16, 1>(i * 32) = d.select<16, 2>(i * 32);
        o0.select<16, 1>(i * 32 + 16) = d.select<16, 2>(i * 32 + 1);
        o1.select<16, 1>(i * 32) = d.select<16, 2>((i + 4) * 32);
        o1.select<16, 1>(i * 32 + 16) = d.select<16, 2>((i + 4) * 32 + 1);
    }
}
SYCL_ESIMD_FUNCTION inline esimd::simd<uint64_t, 16> region_of(const KvView& kv, esimd::simd<int32_t, 16> r) {
    esimd::simd<int32_t, 16> pg = esimd::gather<int32_t, 16>(kv.table, esimd::simd<uint32_t, 16>((r >> 6) * 4));
    esimd::simd<uint64_t, 16> a = esimd::simd<uint64_t, 16>(pg) * uint64_t(kv.page_bytes);
    return a + (reinterpret_cast<uint64_t>(kv.pool) + kv.layer_off);
}
}  // namespace wa

// scores[j * ngrid + t] = sum_h w[j][h] * relu(q[j][h] . key[t]) for t < ngrid (rows a token may not see are cut by the top-k's own bound).
// qi [M][4][128], w [M][4]. Tokens in tiles of TQ (TQ * 4 query rows at once).
inline sycl::event indexer_scores_wide(sycl::queue& q, const float* qi, const float* w, const KvView kv, int ngrid, float* scores, int M) {
    constexpr int TQ = 8, RT = 16;  // tokens x cache rows per thread
    const int nr = (ngrid + RT - 1) / RT, nt = (M + TQ - 1) / TQ;
    return q.parallel_for(sycl::nd_range<1>(size_t(nr) * nt, 1), big_grf(), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        using namespace wa;
        const int g = int(it.get_global_id(0)), r0 = g / nt * RT, j0 = g % nt * TQ;
        // 16 consecutive rows lie in one page
        const uint8_t* reg = kv.pool + uint64_t(kv.table[r0 >> 6]) * kv.page_bytes + kv.layer_off;
        const uint8_t* kp = reg + KvView::kIOff + uint64_t(r0 & 63) * 128;
        esimd::simd<float, 16> ks = esimd::block_load<float, 16>(reinterpret_cast<const float*>(reg + KvView::kSOff) + 2 * KvView::kPage + (r0 & 63), esimd::properties{esimd::alignment<4>});
        ks *= 256.f;
        esimd::simd<float, TQ * 4 * 16> acc = 0.f;
        esimd::simd<uint32_t, 16> ro(0u, 128u);
#pragma unroll
        for (int c = 0; c < 4; ++c) {  // 32 dims at a time
            esimd::simd<uint32_t, 128> raw = esimd::gather<uint32_t, 128, 8>(reinterpret_cast<const uint32_t*>(kp + c * 32), ro);
            esimd::simd<sycl::half, 256> b[2];
            vnni_rows(raw, b[0], b[1]);
#pragma unroll
            for (int t = 0; t < TQ; t += 2) {  // 8 query rows = 2 tokens x 4 heads
                esimd::simd<sycl::half, 256> qh;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int j = j0 + t + i / 4 < M ? j0 + t + i / 4 : M - 1;
                    qh.template select<32, 1>(i * 32) = esimd::block_load<float, 32>(qi + size_t(j) * 512 + (i % 4) * 128 + c * 32, esimd::properties{esimd::alignment<16>});
                }
                esimd::simd<float, 128> s = acc.template select<128, 1>(t * 64);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    esimd::simd<sycl::half, 128> a = qh.template bit_cast_view<sycl::half, 8, 32>().template select<8, 1, 16, 1>(0, h * 16);
                    s = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(s, b[h], a);
                }
                acc.template select<128, 1>(t * 64) = s;
            }
        }
#pragma unroll
        for (int t = 0; t < TQ; ++t) {
            const int j = j0 + t;
            if (j >= M) break;
            esimd::simd<float, 4> wh = esimd::block_load<float, 4>(w + size_t(j) * 4, esimd::properties{esimd::alignment<16>});
            esimd::simd<float, 16> s = 0.f;
#pragma unroll
            for (int h = 0; h < 4; ++h) s += esimd::max(esimd::simd<float, 16>(acc.template select<16, 1>((t * 4 + h) * 16) * ks), esimd::simd<float, 16>(0.f)) * float(wh[h]);
            if (r0 + 16 <= ngrid) esimd::block_store<float, 16>(scores + size_t(j) * ngrid + r0, s, esimd::properties{esimd::alignment<4>});
            else
                for (int i = 0; r0 + i < ngrid; ++i) scores[size_t(j) * ngrid + r0 + i] = s[i];
        }
    });
}

// The partial pass of mqa_partial for NH = 8 heads: a thread takes one token and CH of its rows. Partials: part_o [M][32][8][256], part_ml
// [M][32][8][2] (the memory of mqa_partial's 16 x 16 heads).
constexpr int kWideCh = 64, kWideParts = mqa::kTopK / kWideCh;
template <int GRF = 256>
inline sycl::event mqa_partial_wide(sycl::queue& q, const float* qv0, const KvView kv, const int32_t* rows0, const int32_t* nrow, int mgrid, float* part_o0, float* part_ml0, int M, int ld_q) {
    using namespace mqa;
    constexpr int NH = 8, CH = kWideCh;
    const int chunks = (std::min(mgrid, kTopK) + CH - 1) / CH;
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * chunks, 1), grf<GRF>(), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        using namespace wa;
        constexpr auto A4 = esimd::properties{esimd::alignment<4>};
        constexpr auto A16 = esimd::properties{esimd::alignment<16>};
        constexpr auto A64 = esimd::properties{esimd::alignment<64>};
        const int g = int(it.get_global_id(0)), j = g / chunks, c = g % chunks, n = nrow[j], m = n < kTopK ? n : kTopK, r0 = c * CH;
        if (r0 >= m) return;
        const int nr = m - r0 < CH ? m - r0 : CH, n8 = (nr + 7) / 8, n16 = (nr + 15) / 16;
        const float* qv = qv0 + size_t(j) * ld_q;
        esimd::simd<uint64_t, CH> ka;  // address of the K row; the V row sits kVOff - kKOff behind it
        esimd::simd<float, CH> ks, vs;
        for (int t = 0; t < n16; ++t) {
            esimd::simd<int32_t, 16> r;
            if (rows0 && n > kTopK) r = esimd::block_load<int32_t, 16>(rows0 + size_t(j) * kTopK + r0 + t * 16, A4);
            else r = esimd::simd<int32_t, 16>(r0 + t * 16, 1);
            r.merge(0, esimd::simd<int32_t, 16>(t * 16, 1) >= nr);
            esimd::simd<uint64_t, 16> reg = region_of(kv, r), sl = esimd::simd<int32_t, 16>(r & 63);
            ka.template select<16, 1>(t * 16) = reg + sl * 256u + KvView::kKOff;
            esimd::simd<uint64_t, 16> sa = reg + KvView::kSOff + sl * 4u;
            esimd::simd<float, 16> k1 = esimd::gather<float, 16>(reinterpret_cast<const float*>(0), sa), v1 = esimd::gather<float, 16>(reinterpret_cast<const float*>(0), esimd::simd<uint64_t, 16>(sa + KvView::kPage * 4u));
            ks.template select<16, 1>(t * 16) = k1 * 256.f;
            vs.template select<16, 1>(t * 16) = v1 * 256.f;
        }
        // scores [row][16 lanes, 8 used]: the queries are operand B (heads in the lanes), eight cache rows at a time operand A
        esimd::simd<float, CH * 16> S = 0.f;
        for (int half = 0; half < 2; ++half) {
            esimd::simd<sycl::half, 2048> B = 0;  // [8 blocks of 16 dims][8 pairs][16 lanes][2]
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                esimd::simd<sycl::half, 128> v;
#pragma unroll
                for (int d = 0; d < 2; ++d) v.template select<64, 1>(d * 64) = esimd::simd<float, 64>(esimd::block_load<float, 64>(qv + h * kD + half * 128 + d * 64, A16) * 0.0625f);
                B.template bit_cast_view<uint32_t>().template select<64, 16>(h) = v.template bit_cast_view<uint32_t>();
            }
            for (int r = 0; r < n8; ++r) {
                esimd::simd<uint8_t, 1024> raw;
#pragma unroll
                for (int i = 0; i < 8; ++i) raw.template select<128, 1>(i * 128) = esimd::block_load<uint8_t, 128>(reinterpret_cast<const uint8_t*>(uint64_t(ka[r * 8 + i])) + half * 128, A64);
                esimd::simd<float, 128> acc = S.template select<128, 1>(r * 128);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    esimd::simd<uint8_t, 128> ab = raw.template bit_cast_view<uint8_t, 8, 128>().template select<8, 1, 16, 1>(0, e * 16);
                    acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc, esimd::simd<sycl::half, 256>(B.template select<256, 1>(e * 256)), e4m3<128>(ab));
                }
                S.template select<128, 1>(r * 128) = acc;
            }
        }
        esimd::simd<float, NH> mx = -1e30f, sum = 0.f;
        for (int r = 0; r < nr; ++r) {
            esimd::simd<float, NH> x = S.template select<NH, 1>(r * 16) * float(ks[r]);
            S.template select<NH, 1>(r * 16) = x;
            mx = esimd::max(mx, x);
        }
        esimd::simd<sycl::half, CH * NH> P = 0;  // [16 rows][head][row]: probability x V scale
        for (int r = 0; r < nr; ++r) {
            esimd::simd<float, NH> e = esimd::exp(esimd::max(esimd::simd<float, NH>(S.template select<NH, 1>(r * 16) - mx), esimd::simd<float, NH>(-80.f)));
            sum += e;
            P.template select<NH, 16>(r / 16 * 128 + r % 16) = esimd::simd<float, NH>(e * float(vs[r]));
        }
        float* po = part_o0 + (size_t(j) * kWideParts + c) * NH * kD;
        float* pm = part_ml0 + (size_t(j) * kWideParts + c) * NH * 2;
        esimd::simd<float, NH * 2> ml;
        ml.template select<NH, 2>(0) = mx;
        ml.template select<NH, 2>(1) = sum;
        esimd::block_store<float, NH * 2>(pm, ml, A4);
        for (int d0 = 0; d0 < kD; d0 += 64) {  // 64 value dims at a time
            esimd::simd<float, 512> o = 0.f;   // [4 blocks of 16 dims][8 heads][16]
            for (int t = 0; t < n16; ++t) {
                esimd::simd<uint8_t, 1024> raw;  // [4 blocks][8 row pairs][16 dims][2 rows]
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    esimd::simd<uint8_t, 64> v = esimd::block_load<uint8_t, 64>(reinterpret_cast<const uint8_t*>(uint64_t(ka[t * 16 + r])) + (KvView::kVOff - KvView::kKOff) + d0, A64);
#pragma unroll
                    for (int e = 0; e < 4; ++e) raw.template select<16, 2>((e * 8 + r / 2) * 32 + r % 2) = v.template select<16, 1>(e * 16);
                }
                esimd::simd<sycl::half, 128> a = P.template select<128, 1>(t * 128);
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    o.template select<128, 1>(e * 128) = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(esimd::simd<float, 128>(o.template select<128, 1>(e * 128)), e4m3<256>(raw.template select<256, 1>(e * 256)), a);
            }
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                esimd::simd<float, 64> v;
#pragma unroll
                for (int e = 0; e < 4; ++e) v.template select<16, 1>(e * 16) = o.template select<16, 1>((e * 8 + h) * 16);
                esimd::block_store<float, 64>(po + h * kD + d0, v, A16);
            }
        }
    });
}

// mqa_combine for these partials: one thread per (token, head).
inline sycl::event mqa_combine_wide(sycl::queue& q, const float* part_o0, const float* part_ml0, const int32_t* nrow, float* out0, int M, int ld_out) {
    using namespace mqa;
    constexpr int NH = 8, CP = kWideParts;
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * NH, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        const int g = int(it.get_global_id(0)), j = g / NH, h = g % NH, n = nrow[j], chunks = ((n < kTopK ? n : kTopK) + kWideCh - 1) / kWideCh;
        const float* po = part_o0 + size_t(j) * CP * NH * kD + h * kD;
        const float* pm = part_ml0 + size_t(j) * CP * NH * 2 + h * 2;
        esimd::simd<uint32_t, CP> off(0u, NH * 8u);
        esimd::simd_mask<CP> on = esimd::simd<int32_t, CP>(0, 1) < chunks;
        esimd::simd<float, CP> mx = esimd::gather<float, CP>(pm, off), sm = esimd::gather<float, CP>(pm + 1, off);
        mx.merge(-1e30f, !on);
        const float M_ = esimd::hmax<float>(mx);
        esimd::simd<float, CP> f = esimd::exp(esimd::max(esimd::simd<float, CP>(mx - M_), esimd::simd<float, CP>(-80.f)));
        f.merge(0.f, !on);
        sm.merge(0.f, !on);
        const float inv = 1.f / esimd::reduce<float>(esimd::simd<float, CP>(f * sm), std::plus<>());
        esimd::simd<float, kD> acc = 0.f;
        for (int c = 0; c < chunks; ++c) {
            const float fc = float(f[c]) * inv;
#pragma unroll
            for (int d = 0; d < kD; d += 128) acc.template select<128, 1>(d) += fc * esimd::block_load<float, 128>(po + size_t(c) * NH * kD + d, esimd::properties{esimd::alignment<16>});
        }
#pragma unroll
        for (int d = 0; d < kD; d += 128) esimd::block_store<float, 128>(out0 + size_t(j) * ld_out + h * kD + d, esimd::simd<float, 128>(acc.template select<128, 1>(d)), esimd::properties{esimd::alignment<16>});
    });
}

}  // namespace nemo::kernels
