// Modified 2026 by dzbodula from NemoChonkXe2 (see NOTICE).
// Small fused decode ops: wide-residual read+RMSNorm, wide-residual write, MoE router top-k.
// All operate on one token (batch 1). Sigmoids of the per-layer logits are precomputed
// on the host at load time and passed by value.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

#include "model/fp8.hpp"

namespace nemo::kernels {

constexpr int kDim = 3072;
constexpr int kStreams = 3;

struct ReadCoef {
    float w[kStreams];  // sigma(read_logit_k)
};
struct WriteCoef {
    float gamma[kStreams];  // 1 - 0.1 * sigma(-retention_logit_k)
    float w[kStreams];      // 2 * sigma(write_logit_k)
};

// x = RMSNorm(sum_k w_k S_k) * norm_w   (S: [3][n] FP32, n <= 4096, multiple of 512)
// Batched: M tokens, S [M][3][n], x [M][n] (one work-group per token).
inline sycl::event wide_read_norm(sycl::queue& q, const float* S0, ReadCoef c, const float* norm_w, float* x0, int n = kDim,
                                  float eps = 1e-5f, const std::vector<sycl::event>& deps = {}, int M = 1) {
    constexpr int WG = 512, PER = 8;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>(size_t(M) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int lid = int(it.get_local_id(0));
            const size_t tk = it.get_group(0);
            const float* S = S0 + tk * 3 * n;
            float* x = x0 + tk * n;
            float v[PER];
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < PER; ++i) {
                const int j = lid + i * WG;
                v[i] = 0.f;
                if (j < n) v[i] = c.w[0] * S[j] + c.w[1] * S[n + j] + c.w[2] * S[2 * n + j];
                ss += v[i] * v[i];
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float r = sycl::rsqrt(ss / float(n) + eps);
#pragma unroll
            for (int i = 0; i < PER; ++i) {
                const int j = lid + i * WG;
                if (j < n) x[j] = v[i] * r * norm_w[j];
            }
        });
    });
}

// S_k = gamma_k S_k + w_k (u + u2)   (u2 optional). Batched: M tokens, S [M][3][n], u/u2 [M][n].
inline sycl::event wide_write(sycl::queue& q, float* S, WriteCoef c, const float* u, int n = kDim,
                              const std::vector<sycl::event>& deps = {}, const float* u2 = nullptr, int M = 1, int ldu = 0) {
    const int su = ldu > 0 ? ldu : n;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::range<2>(size_t(M), size_t(n)), [=](sycl::id<2> id) {
            const size_t tk = id[0];
            const int j = int(id[1]);
            const float uj = u[tk * su + j] + (u2 ? u2[tk * n + j] : 0.f);
            float* St = S + tk * 3 * n;
#pragma unroll
            for (int k = 0; k < kStreams; ++k) St[k * n + j] = c.gamma[k] * St[k * n + j] + c.w[k] * uj;
        });
    });
}

// Fused residual write + up to two reads of the updated streams (decode, one token):
//   S_k = gamma_k S_k + w_k (u + u2);  x1 = RMSNorm(sum_k r1_k S_k) * nw1;  [x2 likewise]
// Same work-group shape, element order and reductions as wide_write + wide_read_norm; results
// differ from the unfused sequence only by FMA contraction (BF16 parity: KL 2e-5, top-1 100%).
inline sycl::event wide_write_read(sycl::queue& q, float* S0, WriteCoef wc, const float* u0, const float* u20, ReadCoef r1,
                                   const float* nw1, float* x10, bool has2, ReadCoef r2, const float* nw2, float* x20,
                                   int n = kDim, float eps = 1e-5f, int M = 1, int ldu = 0) {
    const int su = ldu > 0 ? ldu : n;
    constexpr int WG = 512, PER = 8;
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t tk = it.get_group(0);
        const int lid = int(it.get_local_id(0));
        float* S = S0 + tk * 3 * n;
        const float* u = u0 + tk * su;
        const float* u2 = u20 ? (u20 + tk * n) : nullptr;
        float* x1 = x10 + tk * n;
        float* x2 = has2 ? (x20 + tk * n) : nullptr;
        float v1[PER], v2[PER];
        float ss1 = 0.f, ss2 = 0.f;
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int j = lid + i * WG;
            v1[i] = 0.f;
            v2[i] = 0.f;
            if (j < n) {
                const float uj = u[j] + (u2 ? u2[j] : 0.f);
                const float a = wc.gamma[0] * S[j] + wc.w[0] * uj;
                const float b = wc.gamma[1] * S[n + j] + wc.w[1] * uj;
                const float c = wc.gamma[2] * S[2 * n + j] + wc.w[2] * uj;
                S[j] = a;
                S[n + j] = b;
                S[2 * n + j] = c;
                v1[i] = r1.w[0] * a + r1.w[1] * b + r1.w[2] * c;
                if (has2) v2[i] = r2.w[0] * a + r2.w[1] * b + r2.w[2] * c;
            }
            ss1 += v1[i] * v1[i];
            ss2 += v2[i] * v2[i];
        }
        ss1 = sycl::reduce_over_group(it.get_group(), ss1, sycl::plus<float>());
        const float rr1 = sycl::rsqrt(ss1 / float(n) + eps);
        float rr2 = 0.f;
        if (has2) {
            ss2 = sycl::reduce_over_group(it.get_group(), ss2, sycl::plus<float>());
            rr2 = sycl::rsqrt(ss2 / float(n) + eps);
        }
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int j = lid + i * WG;
            if (j < n) {
                x1[j] = v1[i] * rr1 * nw1[j];
                if (has2) x2[j] = v2[i] * rr2 * nw2[j];
            }
        }
    });
}

// Gather M rows of width D from src[idx[m]] into dst[m].
inline sycl::event gather_rows_f32(sycl::queue& q, const float* src, const int32_t* idx, float* dst, int D, int M) {
    return q.parallel_for(sycl::range<2>(size_t(M), size_t(D)), [=](sycl::id<2> id) {
        const size_t m = id[0], j = id[1];
        dst[m * D + j] = src[size_t(idx[m]) * D + j];
    });
}

// Router epilogue: s = sigmoid(logits); pick top-K by s + bias; weights = s_sel / sum(s_sel) * scale.
// Writes ids/weights to device buffers and, if non-null, to a pinned host mirror (zero-copy store).
// Exact top-K with pruning: the K-th largest of the per-sub-group maxima is a lower bound T
// on the K-th largest key, so only keys >= T (typically ~K..3K of them) are ranked.
// Ties are broken towards the lower expert id. 32-bit math only.
// CPU cold-expert hand-off (decode, M = 1). Slot-table entries with bit 0 set are experts the CPU
// computes: the router gives the GPU kernels a null slot for them, mirrors the tagged slots,
// weights and the latent z to pinned host memory, writes the miss count to *nmiss, and finally
// sets *ready = *seq (system-scope release) so the host worker can start.
struct CpuMiss {
    const int32_t* seq = nullptr;  // device: this token's sequence number
    int32_t* ready = nullptr;      // pinned host flag (this layer)
    uint64_t* hslots = nullptr;    // pinned host [16]
    float* hw = nullptr;           // pinned host [16]
    float* hz = nullptr;           // pinned host [768]
    const float* z = nullptr;      // device latent [768]
    int32_t* nmiss = nullptr;      // device: CPU experts in this layer
    int ld_z = 0;                  // batched (M > 1): row t uses ready/hslots/hw/nmiss + t*16, hz + t*768, z + t*ld_z
};

template <int NE = 512, int K = 10>
sycl::event router_topk(sycl::queue& q, const float* logits0, const float* bias, float scale, int32_t* ids0, float* weights0,
                        int32_t* host_ids0, float* host_weights0, const std::vector<sycl::event>& deps = {},
                        const uint8_t* const* slot_table = nullptr, const uint8_t** slots0 = nullptr, int M = 1,
                        int ld_logits = NE, uint32_t* counts = nullptr,  // counts[512]: usage tally (expert placement profile)
                        CpuMiss cm = {}) {
    // Batched: token t reads logits0 + t*ld_logits and writes its outputs at offset t*16.
    static_assert(NE == 512 && K <= 16, "pruning bound assumes 32 sub-groups of 16");
    constexpr int NSG = NE / 16;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        sycl::local_accessor<float, 1> sgmax(sycl::range<1>(NSG), h);
        sycl::local_accessor<float, 1> ckey(sycl::range<1>(NE), h);
        sycl::local_accessor<float, 1> cs(sycl::range<1>(NE), h);
        sycl::local_accessor<int, 1> cid(sycl::range<1>(NE), h);
        sycl::local_accessor<float, 1> ssel(sycl::range<1>(K), h);
        sycl::local_accessor<int, 1> isel(sycl::range<1>(K), h);
        sycl::local_accessor<int, 1> misc(sycl::range<1>(2), h);  // [0] = candidate count, [1] = T bits
        h.parallel_for(sycl::nd_range<1>(size_t(M) * NE, NE), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t tk = it.get_group(0);
            const float* logits = logits0 + tk * ld_logits;
            int32_t* ids = ids0 + tk * 16;
            float* weights = weights0 + tk * 16;
            int32_t* host_ids = host_ids0 ? host_ids0 + tk * 16 : nullptr;
            float* host_weights = host_weights0 ? host_weights0 + tk * 16 : nullptr;
            const uint8_t** slots = slots0 ? slots0 + tk * 16 : nullptr;
            const auto grp = it.get_group();
            const auto sg = it.get_sub_group();
            const int e = int(it.get_local_id(0));
            const int lane = int(sg.get_local_id()[0]);
            const int sgid = int(sg.get_group_id()[0]);
            const float s = 1.f / (1.f + sycl::exp(-logits[e]));
            const float key = s + bias[e];
            const float m = sycl::reduce_over_group(sg, key, sycl::maximum<float>());
            if (lane == 0) sgmax[sgid] = m;
            if (e == 0) misc[0] = 0;
            sycl::group_barrier(grp);
            if (sgid == 0) {
                // K-th largest of the 32 maxima (value ties are harmless for a lower bound).
                const float a = sgmax[lane], b = sgmax[lane + 16];
                int ra = 0, rb = 0;
#pragma unroll
                for (int l = 0; l < 16; ++l) {
                    const float x = sycl::group_broadcast(sg, a, l), y = sycl::group_broadcast(sg, b, l);
                    ra += (x > a) + (y > a);
                    rb += (x > b) + (y > b);
                }
                // The element with rank <= K-1 < rank+multiplicity: pick the smallest value with rank <= K-1.
                float t = sycl::reduce_over_group(sg, sycl::fmin(ra <= K - 1 ? a : INFINITY, rb <= K - 1 ? b : INFINITY),
                                                  sycl::minimum<float>());
                if (lane == 0) misc[1] = sycl::bit_cast<int>(t);
            }
            sycl::group_barrier(grp);
            const float T = sycl::bit_cast<float>(misc[1]);
            if (key >= T) {
                sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>
                    cnt(misc[0]);
                const int slot = cnt.fetch_add(1);
                ckey[slot] = key;
                cs[slot] = s;
                cid[slot] = e;
            }
            sycl::group_barrier(grp);
            const int nc = misc[0];
            if (e < nc) {
                const float k0 = ckey[e];
                const int i0 = cid[e];
                int rank = 0;
                for (int j = 0; j < nc; ++j) {
                    const float kj = ckey[j];
                    rank += (kj > k0) || (kj == k0 && cid[j] < i0);
                }
                if (rank < K) {
                    ssel[rank] = cs[e];
                    isel[rank] = i0;
                }
            }
            sycl::group_barrier(grp);
            if (e < K) {
                float sum = 0.f;
#pragma unroll
                for (int k = 0; k < K; ++k) sum += ssel[k];
                const int id = isel[e];
                const float w = ssel[e] / sum * scale;
                ids[e] = id;
                weights[e] = w;
                if (host_ids) host_ids[e] = id;
                if (host_weights) host_weights[e] = w;
                if (slots) {
                    const uint8_t* p = slot_table[id];
                    const bool cpu = cm.ready && (reinterpret_cast<uintptr_t>(p) & 1u);
                    slots[e] = cpu ? nullptr : p;
                    if (cm.ready) {
                        cm.hslots[tk * 16 + e] = reinterpret_cast<uintptr_t>(p);
                        cm.hw[tk * 16 + e] = w;
                    }
                }
                if (counts)
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>(counts[id])
                        .fetch_add(1u);
            }
            if (cm.ready) {
                for (int i = e; i < 768; i += NE) cm.hz[tk * 768 + i] = cm.z[tk * size_t(cm.ld_z) + i];
                const bool mine = e < K && (reinterpret_cast<uintptr_t>(slot_table[isel[e < K ? e : 0]]) & 1u);
                const int nm = sycl::reduce_over_group(grp, mine ? 1 : 0, sycl::plus<int>());
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                sycl::group_barrier(grp);
                if (e == 0) {
                    cm.nmiss[tk * 16] = nm;
                    sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                     sycl::access::address_space::global_space>(cm.ready[tk * 16])
                        .store(*cm.seq);
                }
            }
        });
    });
}

// ---- misc decode ops -----------------------------------------------------------

// x = relu(c * tanh(x / c))^2 in place
inline sycl::event clamped_relu2_inplace(sycl::queue& q, float* x, int n, float c = 16.f) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        const float t = c * sycl::tanh(x[i] / c);
        x[i] = t > 0.f ? t * t : 0.f;
    });
}

// y = RMSNorm(x) * w  (one work-group per row; n <= 8192). Batched: M rows of n.
inline sycl::event rmsnorm(sycl::queue& q, const float* x0, const float* w, float* y0, int n, float eps, int M = 1, int ldx = 0) {
    const int sx = ldx > 0 ? ldx : n;
    constexpr int WG = 1024;
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * WG, WG), [=](sycl::nd_item<1> it) {
        const int lid = int(it.get_local_id(0));
        const float* x = x0 + it.get_group(0) * size_t(sx);
        float* y = y0 + it.get_group(0) * size_t(n);
        float ss = 0.f;
        for (int i = lid; i < n; i += WG) ss += x[i] * x[i];
        ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
        const float r = sycl::rsqrt(ss / float(n) + eps);
        for (int i = lid; i < n; i += WG) y[i] = x[i] * r * w[i];
    });
}

// y = LayerNorm(x) * w + b  (one work-group per row; n <= 8192). Batched: M rows of n.
inline sycl::event layernorm(sycl::queue& q, const float* x0, const float* w, const float* b, float* y0, int n, float eps,
                             int M = 1) {
    constexpr int WG = 1024;
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * WG, WG), [=](sycl::nd_item<1> it) {
        const int lid = int(it.get_local_id(0));
        const float* x = x0 + it.get_group(0) * size_t(n);
        float* y = y0 + it.get_group(0) * size_t(n);
        float s = 0.f;
        for (int i = lid; i < n; i += WG) s += x[i];
        const float mean = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / float(n);
        float v = 0.f;
        for (int i = lid; i < n; i += WG) v += (x[i] - mean) * (x[i] - mean);
        const float r = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()) / float(n) + eps);
        for (int i = lid; i < n; i += WG) y[i] = (x[i] - mean) * r * w[i] + b[i];
    });
}

// S[k][:] = embedding row of *tok (BF16 table, may live in pinned host memory), for all 3 streams.
// Batched: tokens tok[0..M), S [M][3][n].
inline sycl::event embed_wide(sycl::queue& q, const uint16_t* table, const int32_t* tok, float* S0, int n = kDim, int M = 1) {
    return q.parallel_for(sycl::range<2>(size_t(M), size_t(n)), [=](sycl::id<2> id) {
        const int j = int(id[1]);
        float* S = S0 + id[0] * 3 * n;
        const float v = sycl::bit_cast<float>(uint32_t(table[size_t(tok[id[0]]) * n + j]) << 16);
        S[j] = v;
        S[n + j] = v;
        S[2 * n + j] = v;
    });
}

// embed_wide with image rows: token t with row[t] >= 0 takes img[row[t]] (FP32, [rows][n]).
inline sycl::event embed_wide_img(sycl::queue& q, const uint16_t* table, const int32_t* tok, const int32_t* row, const float* img,
                                  float* S0, int n, int M) {
    return q.parallel_for(sycl::range<2>(size_t(M), size_t(n)), [=](sycl::id<2> id) {
        const int j = int(id[1]);
        float* S = S0 + id[0] * 3 * n;
        const int r = row[id[0]];
        const float v = r >= 0 ? img[size_t(r) * n + j] : sycl::bit_cast<float>(uint32_t(table[size_t(tok[id[0]]) * n + j]) << 16);
        S[j] = v;
        S[n + j] = v;
        S[2 * n + j] = v;
    });
}

// y[t][:] = embedding row of tok[t] (BF16 table, may be pinned host memory). y [M][n].
inline sycl::event embed_rows(sycl::queue& q, const uint16_t* table, const int32_t* tok, float* y, int n, int M) {
    return q.parallel_for(sycl::range<2>(size_t(M), size_t(n)), [=](sycl::id<2> id) {
        y[id[0] * n + id[1]] = sycl::bit_cast<float>(uint32_t(table[size_t(tok[id[0]]) * n + id[1]]) << 16);
    });
}

// MTP input: out[t] = [RMSNorm(e[t]) * we | RMSNorm(h[t]) * wh]  (out row stride 2n). One group per half-row.
inline sycl::event concat_norm2(sycl::queue& q, const float* e, const float* h, const float* we, const float* wh, float* out, int n,
                                int M, float eps) {
    constexpr int WG = 1024;
    return q.parallel_for(sycl::nd_range<1>(size_t(M) * 2 * WG, WG), [=](sycl::nd_item<1> it) {
        const int lid = int(it.get_local_id(0));
        const size_t g = it.get_group(0), t = g / 2;
        const bool second = g % 2;
        const float* x = (second ? h : e) + t * n;
        const float* w = second ? wh : we;
        float* y = out + t * 2 * n + (second ? n : 0);
        float ss = 0.f;
        for (int i = lid; i < n; i += WG) ss += x[i] * x[i];
        ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
        const float r = sycl::rsqrt(ss / float(n) + eps);
        for (int i = lid; i < n; i += WG) y[i] = x[i] * r * w[i];
    });
}

// out = x + u (+ u2), elementwise over n floats (out may alias x).
// MTP drafting with cached experts only: entries whose slot is tagged uncached (bit 0, cpu_table)
// get weight 0 and a VRAM dummy slot; the kept weights are rescaled to the row's original sum.
inline sycl::event draft_mask(sycl::queue& q, const uint8_t** slots, float* gw, int M, int E, const uint8_t* dummy) {
    return q.parallel_for(sycl::range<1>(size_t(M)), [=](sycl::id<1> id) {
        const int j = int(id[0]);
        float all = 0.f, kept = 0.f;
        for (int e = 0; e < E; ++e) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(slots[j * 16 + e]);
            all += gw[j * 16 + e];
            if (p & 1u) {
                gw[j * 16 + e] = 0.f;
                slots[j * 16 + e] = dummy;
            } else {
                kept += gw[j * 16 + e];
            }
        }
        const float sc = kept > 0.f ? all / kept : 0.f;
        for (int e = 0; e < E; ++e) gw[j * 16 + e] *= sc;
    });
}

inline sycl::event add_rows(sycl::queue& q, const float* x, const float* u, const float* u2, float* out, size_t n) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { out[i] = x[i] + u[i] + (u2 ? u2[i] : 0.f); });
}

// Greedy argmax over n logits -> *out (and *host_out if non-null). Two passes in one kernel
// would need a grid barrier, so: pass 1 per-group maxima into part[], pass 2 one group.
inline sycl::event argmax(sycl::queue& q, const float* x, int n, uint64_t* part, int32_t* out, int32_t* host_out) {
    constexpr int WG = 1024, G = 256;
    auto key = [](float f, int i) {
        uint32_t u = sycl::bit_cast<uint32_t>(f);
        u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        return (uint64_t(u) << 32) | uint32_t(0x7FFFFFFF - i);  // ties -> lower index
    };
    q.parallel_for(sycl::nd_range<1>(G * WG, WG), [=](sycl::nd_item<1> it) {
        uint64_t best = 0;
        for (int i = int(it.get_global_id(0)); i < n; i += G * WG) best = sycl::max(best, key(x[i], i));
        best = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<uint64_t>());
        if (it.get_local_id(0) == 0) part[it.get_group(0)] = best;
    });
    return q.parallel_for(sycl::nd_range<1>(G, G), [=](sycl::nd_item<1> it) {
        const uint64_t best = sycl::reduce_over_group(it.get_group(), part[it.get_local_id(0)], sycl::maximum<uint64_t>());
        if (it.get_local_id(0) == 0) {
            const int32_t id = 0x7FFFFFFF - int32_t(best & 0xFFFFFFFFu);
            *out = id;
            if (host_out) *host_out = id;
        }
    });
}

// dst[i] = src[i] (either side may be pinned host memory, read/written zero-copy).
// Used for the multi-MB prefill handoff between GPUs: a 9.4 MB host->device queue.memcpy on
// a profiling-enabled in-order queue faulted the GPU (copy-engine reset + CAT error, xe
// driver / compute-runtime 26.44); a kernel copy avoids that path.
inline sycl::event copy_f32(sycl::queue& q, const float* src, float* dst, size_t n) {
    const size_t n4 = n / 4;
    return q.parallel_for(sycl::range<1>(n4 + (n % 4)), [=](sycl::id<1> id) {
        const size_t i = id[0];
        if (i < n4) reinterpret_cast<sycl::float4*>(dst)[i] = reinterpret_cast<const sycl::float4*>(src)[i];
        else dst[n4 * 4 + (i - n4)] = src[n4 * 4 + (i - n4)];
    });
}

// Reference FP8 emulation: y = dequant(quant_e4m3(x)) with one dynamic UE8M0 scale per
// 32 consecutive elements (vLLM per-token-group FP8, use_ue8m0). n % 32 == 0. y may alias x.
inline sycl::event fake_quant_fp8_act(sycl::queue& q, const float* x, float* y, int n) {
    return q.parallel_for(sycl::range<1>(size_t(n / 32)), [=](sycl::id<1> id) {
        const int b = int(id[0]) * 32;
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) amax = sycl::fmax(amax, sycl::fabs(x[b + i]));
        const float s = nemo::fp8::ue8m0_scale(amax);
        const float inv = 1.f / s;  // exact: s is a power of two
        for (int i = 0; i < 32; ++i) y[b + i] = nemo::fp8::e4m3_round(x[b + i] * inv) * s;
    });
}

}  // namespace nemo::kernels
