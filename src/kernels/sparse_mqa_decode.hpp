// Modified 2026 by dzbodula from NemoChonkXe2 (see NOTICE).
// Sparse MQA attention (DSA-style) for one layer: decode (1 token) or a prefill chunk of M
// consecutive query tokens.
//
//   indexer:  score_t = sum_h w_h * relu(q_h . kidx_t)            (4 heads x 128, t < n)
//   select:   top-2048 keys by score (exact radix select)         only if n > 2048
//   attend:   16 q heads, 1 KV head, d = 256, NoPE, scale 1/16, over the selected rows
//             (split-K flash decoding: partial kernel per 128-row chunk + combine)
//
// Cache layout: paged FP8 (see KvView). Pages of 64 rows; a session's row r lives in page
// table[r / 64], slot r % 64. K, V and the indexer key of a row are FP8 E4M3 with one dynamic FP32
// scale per row (amax / 448); the checkpoint has fp8_kv_cache / fp8_indexer but no calibrated scales.
//
// Token dimension: query token j (0..M-1) sees n_j = *n + j cached rows (its own row is the
// last). Every kernel takes the token count M (decode: 1). Each token decides dense
// (n_j <= 2048) or sparse (n_j > 2048) by itself, so a chunk may straddle the boundary.
//
// Graph-friendly: *n lives in device memory (MqaScratch::n), never baked into kernel arguments;
// host-side sizes are only grid bounds: ngrid >= n_{M-1} (the largest n of the call).
// The indexer/top-k kernels are launched iff ngrid > 2048 (tokens with n_j <= 2048 skip them).
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace nemo::kernels {

namespace mqa {
constexpr int kHeads = 16, kD = 256, kIdxHeads = 4, kIdxD = 128, kTopK = 2048, kChunk = 128;
constexpr int kMaxChunks = kTopK / kChunk;  // 16 partials per token at most
constexpr int kHist = 4096 + 4096 + 256;
constexpr int max_chunks(int rows) { return (rows + kChunk - 1) / kChunk; }

inline float bf(uint16_t v) { return sycl::bit_cast<float>(uint32_t(v) << 16); }

inline uint32_t order_key(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// FP8 E4M3 (bias 7, max 448, no inf) <-> float. Decode via FP16: bits (b & 0x7F) << 7 give the
// value times 2^-8 for normals and subnormals alike, so callers fold 256 into the row scale.
inline float e4m3_x256inv(uint32_t b) {
    const uint16_t h = uint16_t(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7));
    return float(sycl::bit_cast<sycl::half>(h));
}
inline uint8_t f2e4m3(float x) {  // |x| <= 448 expected; RNE, saturating
    const uint32_t sg = x < 0.f ? 0x80u : 0u;
    const float v = sycl::fabs(x);
    if (v >= 0.015625f) {  // normal: 2^-6 .. 448
        int e = sycl::ilogb(v);
        float qf = sycl::rint(sycl::ldexp(v, 3 - e));  // 8..16
        if (qf >= 16.f) {
            ++e;
            qf = 8.f;
        }
        uint32_t code = (uint32_t(e + 7) << 3) | (uint32_t(qf) - 8u);
        if (e > 8 || code > 0x7Eu) code = 0x7Eu;
        return uint8_t(sg | code);
    }
    return uint8_t(sg | uint32_t(sycl::rint(v * 512.f)));  // subnormal (8 -> 0x08, the smallest normal)
}
// Rows seen by query token j (incl. itself): *nd + j for consecutive tokens of one session, or
// nrow[j] for a batch of rows from different sessions (multi-session decode).
struct RowN {
    const int32_t* nd = nullptr;
    const int32_t* nrow = nullptr;
    RowN(const int32_t* p = nullptr, const int32_t* rows = nullptr) : nd(p), nrow(rows) {}
    int operator()(int j) const { return nrow ? nrow[j] : *nd + j; }
};
}  // namespace mqa

// Paged FP8 KV of one attention layer for one session. A page holds kPage rows of every attention
// layer of the GPU; this layer's region starts at layer_off:
//   K [64][256] e4m3 | V [64][256] e4m3 | Kidx [64][128] e4m3 | sK [64] | sV [64] | sI [64] (FP32)
struct KvView {
    static constexpr int kPage = 64;
    static constexpr uint64_t kKOff = 0, kVOff = kPage * 256, kIOff = 2 * kPage * 256, kSOff = kIOff + kPage * 128;
    static constexpr uint64_t kLayerBytes = kSOff + 3 * kPage * 4;  // 41,728 B = 652 B per row
    uint8_t* pool = nullptr;
    const int32_t* table = nullptr;  // device [pages of the session]
    uint64_t page_bytes = 0, layer_off = 0;
    const int32_t* sess = nullptr;  // multi-session batch: row j uses page table table + sess[j] * tstride
    int tstride = 0;
    KvView row(int j) const {
        KvView v = *this;
        if (sess) v.table = table + size_t(sess[j]) * size_t(tstride);
        return v;
    }
    uint8_t* region(int r) const { return pool + uint64_t(table[r >> 6]) * page_bytes + layer_off; }
    uint8_t* k(int r) const { return region(r) + kKOff + uint64_t(r & 63) * 256; }
    uint8_t* v(int r) const { return region(r) + kVOff + uint64_t(r & 63) * 256; }
    uint8_t* ki(int r) const { return region(r) + kIOff + uint64_t(r & 63) * 128; }
    float* sk(int r) const { return reinterpret_cast<float*>(region(r) + kSOff) + (r & 63); }
    float* sv(int r) const { return reinterpret_cast<float*>(region(r) + kSOff) + kPage + (r & 63); }
    float* si(int r) const { return reinterpret_cast<float*>(region(r) + kSOff) + 2 * kPage + (r & 63); }
};

// Scratch for one attention call (device memory), for up to mmax tokens per call. scores holds
// M x ngrid floats per call (row stride ngrid): callers keep M * ngrid <= scores_len.
struct MqaScratch {
    float* scores = nullptr;     // [scores_len]
    uint32_t* hist = nullptr;    // [mmax][kHist]
    uint32_t* sel = nullptr;     // [mmax][8]: b1, need1, b2, need2, b3, need3, -, -
    int32_t* rows = nullptr;     // [mmax][kTopK]
    float* part_o = nullptr;     // [mmax][16 chunks][16][256]
    float* part_ml = nullptr;    // [mmax][16 chunks][16][2]
    int32_t* n = nullptr;        // [1] rows seen by token 0 (incl. itself), device
    const int32_t* nrow = nullptr;  // optional per-row n (multi-session batch; overrides *n + j)
    uint32_t* gcnt = nullptr;    // [mmax][2][256] per-group (above, tie) counts (deterministic compaction)
    int mmax = 1;
    size_t scores_len = 0;
    static MqaScratch alloc(sycl::queue& q, int cap, int mmax = 1, size_t scores_len = 0) {
        MqaScratch s;
        s.mmax = mmax;
        s.scores_len = std::max(scores_len, size_t(cap));
        s.n = sycl::malloc_device<int32_t>(1, q);
        s.gcnt = sycl::malloc_device<uint32_t>(size_t(mmax) * 512, q);
        s.scores = sycl::malloc_device<float>(s.scores_len, q);
        s.hist = sycl::malloc_device<uint32_t>(size_t(mmax) * mqa::kHist, q);
        s.sel = sycl::malloc_device<uint32_t>(size_t(mmax) * 8, q);
        s.rows = sycl::malloc_device<int32_t>(size_t(mmax) * mqa::kTopK, q);
        s.part_o = sycl::malloc_device<float>(size_t(mmax) * mqa::kMaxChunks * mqa::kHeads * mqa::kD, q);
        s.part_ml = sycl::malloc_device<float>(size_t(mmax) * mqa::kMaxChunks * mqa::kHeads * 2, q);
        return s;
    }
    size_t bytes() const {
        return scores_len * 4 + size_t(mmax) * (512 * 4 + mqa::kHist * 4 + 32 + mqa::kTopK * 4 +
                                                mqa::kMaxChunks * mqa::kHeads * (mqa::kD + 2) * 4);
    }
    void free(sycl::queue& q) {
        for (void* p : {(void*)scores, (void*)hist, (void*)sel, (void*)rows, (void*)part_o, (void*)part_ml, (void*)n, (void*)gcnt})
            if (p) sycl::free(p, q);
    }
};

// scores[j][t] for t < n_j, tokens with n_j > kTopK only (row stride ngrid).
// qi: token j at qi + j*ld_qi ([4][128]); w: token j at w + j*4 (already / sqrt(512)).
inline sycl::event indexer_scores(sycl::queue& q, const float* qi, const float* w, const KvView kv0, const mqa::RowN nd,
                                  int ngrid, float* scores, const std::vector<sycl::event>& deps = {}, int M = 1,
                                  int ld_qi = mqa::kIdxHeads * mqa::kIdxD, const uint32_t* tree_mask = nullptr,
                                  const int32_t* tree_base = nullptr) {
    using namespace mqa;
    constexpr int WG = 256;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        sycl::local_accessor<float, 1> qs(sycl::range<1>(kIdxHeads * kIdxD + kIdxHeads), h);
        const size_t groups = (size_t(ngrid) + WG - 1) / WG;
        h.parallel_for(sycl::nd_range<2>({size_t(M), groups * WG}, {1, WG}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            const int j = int(it.get_group(0));
            const int n = nd(j);
            if (n <= kTopK || int(it.get_group(1)) * WG >= n) return;  // uniform per group
            const int lid = int(it.get_local_id(1));
            const float* qj = qi + size_t(j) * ld_qi;
            for (int i = lid; i < kIdxHeads * kIdxD; i += WG) qs[i] = qj[i];
            if (lid < kIdxHeads) qs[kIdxHeads * kIdxD + lid] = w[j * 4 + lid];
            sycl::group_barrier(it.get_group());
            const int t = int(it.get_global_id(1));
            if (t >= n) return;
            const KvView kv = kv0.row(j);
            const sycl::vec<uint32_t, 4>* kr = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(kv.ki(t));
            const float ks = *kv.si(t) * 256.f;
            float acc[kIdxHeads] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int c = 0; c < kIdxD / 16; ++c) {
                const sycl::vec<uint32_t, 4> v = kr[c];
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
                    for (int bb = 0; bb < 4; ++bb) {
                        const float kf = mqa::e4m3_x256inv(v[jj] >> (8 * bb));
                        const int d = c * 16 + jj * 4 + bb;
#pragma unroll
                        for (int hh = 0; hh < kIdxHeads; ++hh) acc[hh] += kf * qs[hh * kIdxD + d];
                    }
                }
            }
            float s = 0.f;
#pragma unroll
            for (int hh = 0; hh < kIdxHeads; ++hh) s += sycl::fmax(acc[hh] * ks, 0.f) * qs[kIdxHeads * kIdxD + hh];
            if (tree_mask) {
                const int b0 = tree_base ? *tree_base : (*nd.nd - 1);
                if (t >= b0 && !((tree_mask[j] >> (t - b0)) & 1u)) s = -INFINITY;
            }
            scores[size_t(j) * ngrid + t] = s;
        });
    });
}

// Exact top-K of scores[j][0..n_j) by 3-pass radix select (12 + 12 + 8 bits of the order key),
// for every token j with n_j > K. Writes the K selected row ids of token j to s.rows + j*K in
// index order (deterministic: lowest index wins ties at the threshold).
inline sycl::event topk_select(sycl::queue& q, const MqaScratch& s, int ngrid, const std::vector<sycl::event>& deps = {},
                               int M = 1) {
    using namespace mqa;
    constexpr int WG = 256;
    const int groups = std::min(256, (ngrid + WG * 8 - 1) / (WG * 8));
    const mqa::RowN nd{s.n, s.nrow};
    uint32_t* hist = s.hist;
    uint32_t* sel = s.sel;
    const float* sc0 = s.scores;
    int32_t* rows0 = s.rows;
    uint32_t* gcnt0 = s.gcnt;
    auto e0 = q.memset(hist, 0, size_t(M) * kHist * 4, deps);
    auto e1 = q.memset(sel, 0, size_t(M) * 8 * 4, {e0});  // chained (no submit_barrier: graph recording friendly)
    const sycl::nd_range<2> grid({size_t(M), size_t(groups) * WG}, {1, WG});
    // pass p: histogram of key bits for keys whose higher bits match the selection so far
    auto hist_pass = [&](int pass, sycl::event dep) {
        return q.submit([&](sycl::handler& h) {
            h.depends_on(dep);
            sycl::local_accessor<uint32_t, 1> lh(sycl::range<1>(4096), h);
            h.parallel_for(grid, [=](sycl::nd_item<2> it) {
                const int j = int(it.get_group(0));
                const int n = nd(j);
                if (n <= kTopK) return;
                const float* sc = sc0 + size_t(j) * ngrid;
                const uint32_t* sl = sel + j * 8;
                const int lid = int(it.get_local_id(1));
                const int bins = pass == 2 ? 256 : 4096;
                for (int i = lid; i < bins; i += WG) lh[i] = 0;
                sycl::group_barrier(it.get_group());
                const uint32_t b1 = sl[0], b2 = sl[2];
                for (int t = int(it.get_global_id(1)); t < n; t += groups * WG) {
                    const uint32_t u = order_key(sc[t]);
                    int bin = -1;
                    if (pass == 0) bin = int(u >> 20);
                    else if (pass == 1) { if ((u >> 20) == b1) bin = int((u >> 8) & 0xFFF); }
                    else if ((u >> 8) == ((b1 << 12) | b2)) bin = int(u & 0xFF);
                    if (bin >= 0) {
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(lh[bin])
                            .fetch_add(1u);
                    }
                }
                sycl::group_barrier(it.get_group());
                uint32_t* gh = hist + size_t(j) * kHist + (pass == 0 ? 0 : pass == 1 ? 4096 : 8192);
                for (int i = lid; i < bins; i += WG)
                    if (lh[i]) sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(gh[i]).fetch_add(lh[i]);
            });
        });
    };
    // choose: find the bin (from the top) holding the need-th largest; record bin and remaining need
    auto choose = [&](int pass, sycl::event dep) {
        return q.submit([&](sycl::handler& h) {
            h.depends_on(dep);
            h.parallel_for(sycl::nd_range<1>(size_t(M) * WG, WG), [=](sycl::nd_item<1> it) {
                const int j = int(it.get_group(0));
                if (nd(j) <= kTopK) return;
                uint32_t* sl = sel + j * 8;
                const int lid = int(it.get_local_id(0));
                const int bins = pass == 2 ? 256 : 4096;
                const int per = bins / WG;
                const uint32_t* gh = hist + size_t(j) * kHist + (pass == 0 ? 0 : pass == 1 ? 4096 : 8192);
                const uint32_t need = pass == 0 ? uint32_t(kTopK) : sl[2 * pass - 1];
                // lid owns bins [bins - (lid+1)*per, bins - lid*per) counted from the top
                uint32_t local = 0;
                for (int i = 0; i < per; ++i) local += gh[bins - 1 - (lid * per + i)];
                const uint32_t before = sycl::exclusive_scan_over_group(it.get_group(), local, sycl::plus<uint32_t>());
                if (before < need && before + local >= need) {
                    uint32_t acc = before;
                    for (int i = 0; i < per; ++i) {
                        const int bin = bins - 1 - (lid * per + i);
                        const uint32_t c = gh[bin];
                        if (acc + c >= need) {
                            sl[2 * pass] = uint32_t(bin);
                            sl[2 * pass + 1] = need - acc;
                            break;
                        }
                        acc += c;
                    }
                }
            });
        });
    };
    auto e = hist_pass(0, e1);
    e = choose(0, e);
    e = hist_pass(1, e);
    e = choose(1, e);
    e = hist_pass(2, e);
    e = choose(2, e);
    // Deterministic compaction in index order: keys above the threshold always, keys equal to it
    // lowest index first until need3 is used up. Group g owns the contiguous range
    // [g*chunk, (g+1)*chunk). Pass A counts (above, tie) per group; pass B places them.
    auto ea = q.submit([&](sycl::handler& h) {
        h.depends_on(e);
        h.parallel_for(grid, [=](sycl::nd_item<2> it) {
            const int j = int(it.get_group(0));
            const int n = nd(j);
            if (n <= kTopK) return;
            const uint32_t* sl = sel + j * 8;
            const float* sc = sc0 + size_t(j) * ngrid;
            uint32_t* gcnt = gcnt0 + size_t(j) * 512;
            const uint32_t T = (sl[0] << 20) | (sl[2] << 8) | sl[4];
            const int chunk = (n + groups * WG - 1) / (groups * WG) * WG;
            const int g = int(it.get_group(1)), lid = int(it.get_local_id(1));
            uint32_t above = 0, tie = 0;
            for (int t = g * chunk + lid; t < sycl::min(n, (g + 1) * chunk); t += WG) {
                const uint32_t u = order_key(sc[t]);
                above += u > T;
                tie += u == T;
            }
            above = sycl::reduce_over_group(it.get_group(), above, sycl::plus<uint32_t>());
            tie = sycl::reduce_over_group(it.get_group(), tie, sycl::plus<uint32_t>());
            if (lid == 0) {
                gcnt[g] = above;
                gcnt[256 + g] = tie;
            }
        });
    });
    return q.submit([&](sycl::handler& h) {
        h.depends_on(ea);
        h.parallel_for(grid, [=](sycl::nd_item<2> it) {
            const int j = int(it.get_group(0));
            const int n = nd(j);
            if (n <= kTopK) return;
            const uint32_t* sl = sel + j * 8;
            const float* sc = sc0 + size_t(j) * ngrid;
            const uint32_t* gcnt = gcnt0 + size_t(j) * 512;
            int32_t* rows = rows0 + size_t(j) * kTopK;
            const uint32_t T = (sl[0] << 20) | (sl[2] << 8) | sl[4];
            const uint32_t need3 = sl[5];
            const int chunk = (n + groups * WG - 1) / (groups * WG) * WG;
            const int g = int(it.get_group(1)), lid = int(it.get_local_id(1));
            // ties before this group (global index order) and output slots before this group
            uint32_t tie_base = 0, out_base = 0;
            for (int jj = lid; jj < g; jj += WG) tie_base += gcnt[256 + jj];
            tie_base = sycl::reduce_over_group(it.get_group(), tie_base, sycl::plus<uint32_t>());
            for (int jj = lid; jj < g; jj += WG) {
                // selected ties of group jj = clamp(need3 - ties before jj, 0, ties of jj)
                uint32_t before = 0;
                for (int i = 0; i < jj; ++i) before += gcnt[256 + i];
                const uint32_t tj = gcnt[256 + jj];
                const uint32_t selj = before >= need3 ? 0u : sycl::min(tj, need3 - before);
                out_base += gcnt[jj] + selj;
            }
            out_base = sycl::reduce_over_group(it.get_group(), out_base, sycl::plus<uint32_t>());
            uint32_t tie_run = tie_base, out_run = out_base;
            const int end = sycl::min(n, (g + 1) * chunk);
            for (int t0 = g * chunk; t0 < end; t0 += WG) {
                const int t = t0 + lid;
                const uint32_t u = t < end ? order_key(sc[t]) : 0u;
                const uint32_t is_tie = (t < end && u == T) ? 1u : 0u;
                const uint32_t tie_rank = tie_run + sycl::exclusive_scan_over_group(it.get_group(), is_tie, sycl::plus<uint32_t>());
                const uint32_t take = (t < end && (u > T || (is_tie && tie_rank < need3))) ? 1u : 0u;
                const uint32_t slot = out_run + sycl::exclusive_scan_over_group(it.get_group(), take, sycl::plus<uint32_t>());
                if (take) rows[slot] = t;
                tie_run += sycl::reduce_over_group(it.get_group(), is_tie, sycl::plus<uint32_t>());
                out_run += sycl::reduce_over_group(it.get_group(), take, sycl::plus<uint32_t>());
            }
        });
    });
}

// Store token j's K, V (BF16) and LayerNorm'ed indexer key at row pos_j = *nd - 1 + j.
// proj row j (at proj + j*ld_proj) = [q 4096 | k 256 | v 256 | kidx_raw 128 | w_raw 4];
// writes w_out[j*4 + h] = w_raw / sqrt(512).
// NH: q heads in the projection row (16; 8 per GPU under tensor parallel).
template <int NH = mqa::kHeads>
inline sycl::event attn_store_kv(sycl::queue& q, const float* proj0, const float* kn_w, const float* kn_b, float eps,
                                 const KvView kv0, const mqa::RowN nd, float* w_out, int M = 1, int ld_proj = 0) {
    using namespace mqa;
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * kD, kD), [=](sycl::nd_item<1> it) {
        const int i = int(it.get_local_id(0));
        const int j = int(it.get_group(0));
        const int pos = nd(j) - 1;
        const KvView kv = kv0.row(j);
        const auto grp = it.get_group();
        const float* proj = proj0 + size_t(j) * ld_proj;
        const float* kp = proj + NH * kD;
        const float kx = kp[i], vx = kp[kD + i];
        const float ka = sycl::reduce_over_group(grp, sycl::fabs(kx), sycl::maximum<float>());
        const float va = sycl::reduce_over_group(grp, sycl::fabs(vx), sycl::maximum<float>());
        const float* ki = kp + 2 * kD;
        const float xi = i < kIdxD ? ki[i] : 0.f;
        const float mean = sycl::reduce_over_group(grp, xi, sycl::plus<float>()) / float(kIdxD);
        const float dv = i < kIdxD ? (xi - mean) * (xi - mean) : 0.f;
        const float var = sycl::reduce_over_group(grp, dv, sycl::plus<float>()) / float(kIdxD);
        const float yi = i < kIdxD ? (xi - mean) * sycl::rsqrt(var + eps) * kn_w[i] + kn_b[i] : 0.f;
        const float ia = sycl::reduce_over_group(grp, sycl::fabs(yi), sycl::maximum<float>());
        const float ks = ka > 0.f ? ka / 448.f : 1.f, vs = va > 0.f ? va / 448.f : 1.f, is = ia > 0.f ? ia / 448.f : 1.f;
        kv.k(pos)[i] = f2e4m3(kx / ks);
        kv.v(pos)[i] = f2e4m3(vx / vs);
        if (i < kIdxD) kv.ki(pos)[i] = f2e4m3(yi / is);
        if (i == 0) {
            *kv.sk(pos) = ks;
            *kv.sv(pos) = vs;
            *kv.si(pos) = is;
        }
        if (i < kIdxHeads) w_out[j * 4 + i] = ki[kIdxD + i] * 0.044194173824159216f;  // 1/sqrt(512)
    });
}

// Flash-decoding partial pass. Token j attends m_j rows: its kTopK selected rows (rows + j*K)
// if rows != nullptr and n_j > kTopK, else rows 0..n_j-1 (n_j <= kTopK). Chunks past m_j exit.
// qv: token j's [16][256] FP32 (unscaled) at qv + j*ld_q. mgrid >= max n_j sizes the grid.
template <int NH = mqa::kHeads>
inline sycl::event mqa_partial(sycl::queue& q, const float* qv0, const KvView kv0, const int32_t* rows0,
                               const mqa::RowN nd, int mgrid, float* part_o0, float* part_ml0,
                               const std::vector<sycl::event>& deps = {}, int M = 1, int ld_q = 0,
                               const uint32_t* tree_mask = nullptr, const int32_t* tree_base = nullptr) {
    using namespace mqa;
    constexpr int WG = 256;
    const int chunks = max_chunks(std::min(mgrid, kTopK));
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        sycl::local_accessor<float, 1> qs(sycl::range<1>(NH * kD), h);      // 16 KB
        sycl::local_accessor<float, 1> ps(sycl::range<1>(NH * kChunk), h);  // 8 KB
        sycl::local_accessor<int, 1> rid(sycl::range<1>(kChunk), h);
        sycl::local_accessor<uint64_t, 1> kp(sycl::range<1>(kChunk), h), vp(sycl::range<1>(kChunk), h);  // row addresses
        sycl::local_accessor<float, 1> ksc(sycl::range<1>(kChunk), h), vsc(sycl::range<1>(kChunk), h);   // row scales x 256
        h.parallel_for(sycl::nd_range<2>({size_t(M), size_t(chunks) * WG}, {1, WG}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            const int lid = int(it.get_local_id(1));
            const int c = int(it.get_group(1));
            const int j = int(it.get_group(0));
            const int n = nd(j);
            const int32_t* rows = (rows0 && n > kTopK) ? rows0 + size_t(j) * kTopK : nullptr;
            const int m = sycl::min(n, kTopK);
            const int r0 = c * kChunk;
            if (r0 >= m) return;  // uniform per group
            const int nr = sycl::min(kChunk, m - r0);
            const KvView kv = kv0.row(j);
            const float* qv = qv0 + size_t(j) * ld_q;
            float* part_o = part_o0 + size_t(j) * kMaxChunks * NH * kD;
            float* part_ml = part_ml0 + size_t(j) * kMaxChunks * NH * 2;
            const float scale = 0.0625f;  // 1/sqrt(256)
            for (int i = lid; i < NH * kD; i += WG) qs[i] = qv[i] * scale;
            if (lid < kChunk) {  // resolve the page table once per row
                const int rr = lid < nr ? (rows ? rows[r0 + lid] : r0 + lid) : 0;
                rid[lid] = rr;
                kp[lid] = reinterpret_cast<uint64_t>(kv.k(rr));
                vp[lid] = reinterpret_cast<uint64_t>(kv.v(rr));
                ksc[lid] = *kv.sk(rr) * 256.f;
                vsc[lid] = *kv.sv(rr) * 256.f;
            }
            sycl::group_barrier(it.get_group());
            // scores: lane = (row r = lid / 2, half hf = lid % 2 of d); each K element is decoded once
            // and feeds all NH heads; the two halves meet with one sub-group shuffle.
            {
                static_assert(WG == 2 * kChunk, "two lanes per row");
                const int r = lid >> 1, hf = lid & 1;
                float acc[NH];
#pragma unroll
                for (int hh = 0; hh < NH; ++hh) acc[hh] = 0.f;
                if (r < nr) {
                    const sycl::vec<uint32_t, 4>* kr = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(reinterpret_cast<const uint8_t*>(kp[r]) + hf * (kD / 2));
                    sycl::vec<uint32_t, 4> kb[kD / 32];  // the lane's whole 128 B half-row in flight at once
#pragma unroll
                    for (int cc = 0; cc < kD / 32; ++cc) kb[cc] = kr[cc];
#pragma unroll
                    for (int cc = 0; cc < kD / 32; ++cc) {
                        const sycl::vec<uint32_t, 4> v = kb[cc];
#pragma unroll
                        for (int jj = 0; jj < 4; ++jj)
#pragma unroll
                            for (int bb = 0; bb < 4; ++bb) {
                                const float kf = e4m3_x256inv(v[jj] >> (8 * bb));
                                const int d = hf * (kD / 2) + cc * 16 + jj * 4 + bb;
#pragma unroll
                                for (int hh = 0; hh < NH; ++hh) acc[hh] += kf * qs[hh * kD + d];
                            }
                    }
                }
                const auto sg0 = it.get_sub_group();
#pragma unroll
                for (int hh = 0; hh < NH; ++hh) acc[hh] += sycl::permute_group_by_xor(sg0, acc[hh], 1);
                if (hf == 0) {
                    const int b0 = tree_mask ? (tree_base ? *tree_base : (*nd.nd - 1)) : 0;
                    const bool ok = (r < nr) && (!tree_mask || rid[r] < b0 || ((tree_mask[j] >> (rid[r] - b0)) & 1u));
                    const float ks = ok ? ksc[r] : 0.f;
#pragma unroll
                    for (int hh = 0; hh < NH; ++hh) ps[hh * kChunk + r] = ok ? acc[hh] * ks : -INFINITY;
                }
            }
            sycl::group_barrier(it.get_group());
            // softmax stats per head: sub-group hh handles head hh (16 sub-groups)
            {
                const auto sg = it.get_sub_group();
                const int hh = int(sg.get_group_id()[0]);
                const int lane = int(sg.get_local_id()[0]);
                if (hh < NH) {
                float mx = -INFINITY;
                for (int r = lane; r < kChunk; r += 16) mx = sycl::fmax(mx, ps[hh * kChunk + r]);
                mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
                float sum = 0.f;
                for (int r = lane; r < kChunk; r += 16) {
                    const float e = r < nr ? sycl::exp(ps[hh * kChunk + r] - mx) : 0.f;
                    ps[hh * kChunk + r] = e;
                    sum += e;
                }
                sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
                if (lane == 0) {
                    part_ml[(size_t(c) * NH + hh) * 2] = mx;
                    part_ml[(size_t(c) * NH + hh) * 2 + 1] = sum;
                }
                }
            }
            sycl::group_barrier(it.get_group());
            // o[h][d] = sum_r p[h][r] V[r][d]; item lid owns dim d = lid for all heads
            float o[NH];
#pragma unroll
            for (int hh = 0; hh < NH; ++hh) o[hh] = 0.f;
#pragma unroll 8
            for (int r = 0; r < nr; ++r) {
                const float v = e4m3_x256inv(reinterpret_cast<const uint8_t*>(vp[r])[lid]) * vsc[r];
#pragma unroll
                for (int hh = 0; hh < NH; ++hh) o[hh] += ps[hh * kChunk + r] * v;
            }
#pragma unroll
            for (int hh = 0; hh < NH; ++hh) part_o[(size_t(c) * NH + hh) * kD + lid] = o[hh];
        });
    });
}

// Combine partials -> token j's attention output [16][256] FP32 at out + j*ld_out (before wo).
template <int NH = mqa::kHeads>
inline sycl::event mqa_combine(sycl::queue& q, const float* part_o0, const float* part_ml0, const mqa::RowN nd, float* out0,
                               const std::vector<sycl::event>& deps = {}, int M = 1, int ld_out = 0) {
    using namespace mqa;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<2>({size_t(M), size_t(NH) * kD}, {1, kD}), [=](sycl::nd_item<2> it) {
            const int j = int(it.get_group(0));
            const int hh = int(it.get_group(1));
            const int d = int(it.get_local_id(1));
            const int chunks = max_chunks(sycl::min(nd(j), kTopK));
            const float* part_o = part_o0 + size_t(j) * kMaxChunks * NH * kD;
            const float* part_ml = part_ml0 + size_t(j) * kMaxChunks * NH * 2;
            float M_ = -INFINITY;
            for (int c = 0; c < chunks; ++c) M_ = sycl::fmax(M_, part_ml[(size_t(c) * NH + hh) * 2]);
            float L = 0.f, acc = 0.f;
            for (int c = 0; c < chunks; ++c) {
                const float f = sycl::exp(part_ml[(size_t(c) * NH + hh) * 2] - M_);
                L += f * part_ml[(size_t(c) * NH + hh) * 2 + 1];
                acc += f * part_o[(size_t(c) * NH + hh) * kD + d];
            }
            out0[size_t(j) * ld_out + hh * kD + d] = acc / L;
        });
    });
}

// Full attention for one layer: tokens j = 0..M-1 with n_j = *s.n + j cached rows (their
// K/V/Kidx already stored). Indexer + top-k run iff ngrid > kTopK (only for tokens with
// n_j > kTopK); qi/w only used there. Requires M <= s.mmax and M * ngrid <= s.scores_len.
template <int NH = mqa::kHeads>
inline sycl::event sparse_mqa_decode(sycl::queue& q, const float* qv, const float* qi, const float* w, const KvView kv,
                                     int ngrid, const MqaScratch& s, float* out,
                                     const std::vector<sycl::event>& deps = {}, int M = 1, int ld_q = 0, int ld_qi = 0,
                                     int ld_out = 0, const uint32_t* tree_mask = nullptr, const int32_t* tree_base = nullptr) {
    using namespace mqa;
    const bool sparse = ngrid > kTopK;
    const int32_t* rows = nullptr;
    std::vector<sycl::event> d = deps;
    if (sparse) {
        auto e = indexer_scores(q, qi, w, kv, mqa::RowN{s.n, s.nrow}, ngrid, s.scores, deps, M, ld_qi ? ld_qi : kIdxHeads * kIdxD,
                                tree_mask, tree_base);
        e = topk_select(q, s, ngrid, {e}, M);
        d = {e};
        rows = s.rows;
    }
    const mqa::RowN rn{s.n, s.nrow};
    auto e = mqa_partial<NH>(q, qv, kv, rows, rn, ngrid, s.part_o, s.part_ml, d, M, ld_q, tree_mask, tree_base);
    return mqa_combine<NH>(q, s.part_o, s.part_ml, rn, out, {e}, M, ld_out);
}

// Compact accepted speculative tree KV rows path[1..n_acc] -> base_pos + 1..n_acc (strictly increasing path!).
inline sycl::event kv_compact_rows(sycl::queue& q, const KvView kv, int base_pos, const int32_t* path, int n_acc) {
    if (n_acc <= 0) return {};
    return q.parallel_for(sycl::nd_range<1>(size_t(mqa::kD), mqa::kD), [=](sycl::nd_item<1> it) {
        const int i = int(it.get_local_id(0));
        for (int k = 1; k <= n_acc; ++k) {
            const int src_rel = path[k];
            if (src_rel != k) {
                const int src = base_pos + src_rel;
                const int dst = base_pos + k;
                kv.k(dst)[i] = kv.k(src)[i];
                kv.v(dst)[i] = kv.v(src)[i];
                if (i < mqa::kIdxD) kv.ki(dst)[i] = kv.ki(src)[i];
                if (i == 0) {
                    *kv.sk(dst) = *kv.sk(src);
                    *kv.sv(dst) = *kv.sv(src);
                    *kv.si(dst) = *kv.si(src);
                }
            }
            sycl::group_barrier(it.get_group());
        }
    });
}

}  // namespace nemo::kernels
