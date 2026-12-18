// GDP mixer for a prefill chunk of T tokens (one layer), in three phases:
//
//   1. gdp_prep  (parallel over token x head): causal conv1d(4) + SiLU on q|k|v, L2 norms
//      (q also x 128^-0.5), beta = sigmoid, alpha = exp(-exp(A_log) softplus(decay + dt_bias)).
//   2. gdp_scan  (sequential over tokens, no barriers): every state row S[i, :] (dv row i,
//      128 columns) evolves independently: S_i *= alpha; 3x { u = S_i.k_j;
//      S_i += beta_j (v_j[i] - u) k_j }; o_i = S_i.q. A head's 64 rows are split over 4
//      work-groups (16 rows x 8 lanes), so 96 work-groups fill the GPU; each row's dot products
//      are 8-lane sub-group reductions only.
//   3. gdp_post  (parallel): o * silu(gate), per-head RMSNorm(64) x o_norm -> out[1536];
//      plus the conv-tail update (last 3 inputs) after every read of the old tail.
//
// Same math as gdp_decode (T = 1 decode keeps that kernel); only reduction orders differ.
#pragma once

#include <sycl/sycl.hpp>

#include "model/gdp_layout.hpp"

namespace nemo::kernels {

namespace gdpp {
// Scratch floats per token: q,k (24 x 4 x 128) | v (24 x 3 x 64) | beta (72) | alpha (24) | o (1536)
constexpr int kQK = gdp::kHeads * 4 * gdp::kDk;          // 12288: per head [q | k0 | k1 | k2]
constexpr int kVV = gdp::kHeads * gdp::kSteps * gdp::kDv;  // 4608
constexpr int kGram = gdp::kHeads * 8;  // per head: k0.k1, k0.k2, k1.k2, k0.q, k1.q, k2.q, log(alpha), -
constexpr int kPerToken = kQK + kVV + gdp::kBeta + gdp::kDecay + gdp::kGate + kGram;
// Chunked form: Ct tokens = C delta steps per chunk; per (chunk, head) block:
//   WQT [128][64] (columns 0..47 = W' rows, 48..63 = q rows) | U [C][64] | P [Ct][C] | gq [Ct] | D [C] | gC (padded to 16)
constexpr int kCt = 16, kC = kCt * gdp::kSteps;  // 48
constexpr int kR = kC + kCt;                     // 64 rows of [W'; Q]
constexpr int kOffW = 0, kOffU = gdp::kDk * kR, kOffP = kOffU + kC * gdp::kDv, kOffGq = kOffP + kCt * kC, kOffD = kOffGq + kCt,
              kOffGC = kOffD + kC, kChunkBlock = kOffGC + 16;  // 12112 floats
inline int nchunks(int T) { return (T + kCt - 1) / kCt; }
}  // namespace gdpp

struct GdpScratch {
    float* qk = nullptr;     // [T][24][4][128]
    float* v = nullptr;      // [T][24][3][64]
    float* beta = nullptr;   // [T][72]
    float* alpha = nullptr;  // [T][24]
    float* o = nullptr;      // [T][1536] raw readout
    float* gram = nullptr;   // [T][24][8]
    float* chunk = nullptr;  // [nchunks][24][kChunkBlock]
    float* base = nullptr;
    int Tmax = 0;
    static GdpScratch alloc(sycl::queue& q, int Tmax) {
        using namespace gdpp;
        GdpScratch s;
        s.Tmax = Tmax;
        s.base = sycl::malloc_device<float>(size_t(Tmax) * kPerToken + size_t(nchunks(Tmax)) * gdp::kHeads * kChunkBlock, q);
        s.qk = s.base;
        s.v = s.qk + size_t(Tmax) * kQK;
        s.beta = s.v + size_t(Tmax) * kVV;
        s.alpha = s.beta + size_t(Tmax) * gdp::kBeta;
        s.o = s.alpha + size_t(Tmax) * gdp::kDecay;
        s.gram = s.o + size_t(Tmax) * gdp::kGate;
        s.chunk = s.gram + size_t(Tmax) * kGram;
        return s;
    }
    size_t bytes() const { return (size_t(Tmax) * gdpp::kPerToken + size_t(gdpp::nchunks(Tmax)) * gdp::kHeads * gdpp::kChunkBlock) * 4; }
    void free(sycl::queue& q) {
        if (base) sycl::free(base, q);
    }
};

// Phase 1. One work-group of 128 per (token, head).
inline sycl::event gdp_prep(sycl::queue& q, const float* proj0, const float* conv_state, const gdp::SmallParams p, int T,
                            int ld_proj, GdpScratch& s, const std::vector<sycl::event>& deps = {}) {
    using namespace gdp;
    float* qk = s.qk;
    float* vv = s.v;
    float* beta = s.beta;
    float* alpha = s.alpha;
    float* gram = s.gram;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<2>({size_t(T), size_t(kHeads) * kDk}, {1, kDk}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            const int t = int(it.get_group(0));
            const int head = int(it.get_group(1));
            const int d = int(it.get_local_id(1));
            const auto grp = it.get_group();
            // conv over channel gc for token t: inputs x_{t-3..t}, earlier than 0 from the conv tail
            auto conv = [&](int gc) {
                const float* w = p.conv_w + size_t(gc) * kConv;
                float y = 0.f;
#pragma unroll
                for (int k = 0; k < kConv; ++k) {
                    const int tt = t - (kConv - 1) + k;
                    const float x = tt >= 0 ? proj0[size_t(tt) * ld_proj + gc] : conv_state[size_t(gc) * (kConv - 1) + (kConv - 1 + tt)];
                    y += w[k] * x;
                }
                return y / (1.f + sycl::exp(-y));
            };
            float a[4];
            a[0] = conv(kOffQ + head * kDk + d);
#pragma unroll
            for (int j = 0; j < kSteps; ++j) a[1 + j] = conv(kOffK + (head * kSteps + j) * kDk + d);
            float* dst = qk + (size_t(t) * kHeads + head) * 4 * kDk;
            float nv[4];
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const float ss = sycl::reduce_over_group(grp, a[v] * a[v], sycl::plus<float>());
                const float sc = sycl::rsqrt(ss + kL2Eps) * (v == 0 ? kQScale : 1.f);
                nv[v] = a[v] * sc;
                dst[v * kDk + d] = nv[v];
            }
            // Gram scalars of the normalized vectors (q already scaled)
            const float g01 = sycl::reduce_over_group(grp, nv[1] * nv[2], sycl::plus<float>());
            const float g02 = sycl::reduce_over_group(grp, nv[1] * nv[3], sycl::plus<float>());
            const float g12 = sycl::reduce_over_group(grp, nv[2] * nv[3], sycl::plus<float>());
            const float q0 = sycl::reduce_over_group(grp, nv[1] * nv[0], sycl::plus<float>());
            const float q1 = sycl::reduce_over_group(grp, nv[2] * nv[0], sycl::plus<float>());
            const float q2 = sycl::reduce_over_group(grp, nv[3] * nv[0], sycl::plus<float>());
            if (d == 0) {
                float* gp = gram + (size_t(t) * kHeads + head) * 8;
                gp[0] = g01;
                gp[1] = g02;
                gp[2] = g12;
                gp[3] = q0;
                gp[4] = q1;
                gp[5] = q2;
            }
            // v: 192 channels per head
            for (int c = d; c < kSteps * kDv; c += kDk)
                vv[(size_t(t) * kHeads + head) * kSteps * kDv + c] = conv(kOffV + head * kSteps * kDv + c);
            const float* proj = proj0 + size_t(t) * ld_proj;
            if (d < kSteps) beta[size_t(t) * kBeta + head * kSteps + d] = 1.f / (1.f + sycl::exp(-proj[kOffBeta + head * kSteps + d]));
            if (d == kSteps) {
                const float dl = proj[kOffDecay + head] + p.dt_bias[head];
                const float sp = dl > 20.f ? dl : sycl::log1p(sycl::exp(dl));
                const float lg = -sycl::exp(p.a_log[head]) * sp;
                alpha[size_t(t) * kDecay + head] = sycl::exp(lg);
                gram[(size_t(t) * kHeads + head) * 8 + 6] = lg;
            }
        });
    });
}

// Phase 2. Work-group = 16 rows x 8 lanes of one head; 4 work-groups per head. Inputs are staged
// into SLM in blocks of TB tokens (one latency round trip per block instead of per token).
// snap (optional): the state after token t is also written to snap + t * kStateFloats for t < nsnap
// (speculative verification rolls back to the last accepted token).
inline sycl::event gdp_scan(sycl::queue& q, float* state, int T, GdpScratch& s, const std::vector<sycl::event>& deps = {},
                            float* snap = nullptr, int nsnap = 0) {
    using namespace gdp;
    constexpr int LANES = 8, COLS = kDk / LANES, RPW = 16, WG = RPW * LANES, WPH = kDv / RPW, TB = 16;
    constexpr int QKF = 4 * kDk, VF = kSteps * kDv, XF = 16;  // per token in SLM: q|k0|k1|k2, v, beta(3)|alpha|gram(6)
    const float* qk = s.qk;
    const float* vv = s.v;
    const float* beta = s.beta;
    const float* alpha = s.alpha;
    const float* gram = s.gram;
    float* o = s.o;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        sycl::local_accessor<sycl::vec<float, 4>, 1> sqk(sycl::range<1>(TB * QKF / 4), h);  // 32 KB
        sycl::local_accessor<float, 1> sv(sycl::range<1>(TB * VF), h);                     // 12 KB
        sycl::local_accessor<float, 1> sx(sycl::range<1>(TB * XF), h);
        h.parallel_for(sycl::nd_range<1>(size_t(kHeads) * WPH * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int g = int(it.get_group(0));
            const int head = g / WPH;
            const int lid = int(it.get_local_id(0));
            const int row = (g % WPH) * RPW + lid / LANES, part = lid % LANES;
            const auto sg = it.get_sub_group();
            const auto grp = it.get_group();
            float* S = state + size_t(head) * kDv * kDk + size_t(row) * kDk + part * COLS;
            float st[COLS];
            using VC = sycl::vec<float, COLS>;
            using V4 = sycl::vec<float, 4>;
            {
                const VC x = *reinterpret_cast<const VC*>(S);
#pragma unroll
                for (int c = 0; c < COLS; ++c) st[c] = x[c];
            }
            for (int t0 = 0; t0 < T; t0 += TB) {
                const int nb = sycl::min(TB, T - t0);
                if (t0 > 0) sycl::group_barrier(grp);  // previous block fully consumed
                for (int i = lid; i < nb * QKF / 4; i += WG) {
                    const int tt = i / (QKF / 4), e = i % (QKF / 4);
                    sqk[i] = reinterpret_cast<const V4*>(qk + (size_t(t0 + tt) * kHeads + head) * QKF)[e];
                }
                for (int i = lid; i < nb * VF; i += WG) {
                    const int tt = i / VF, e = i % VF;
                    sv[i] = vv[(size_t(t0 + tt) * kHeads + head) * VF + e];
                }
                for (int i = lid; i < nb * XF; i += WG) {
                    const int tt = i / XF, e = i % XF;
                    const int t = t0 + tt;
                    float x = 0.f;
                    if (e < 3) x = beta[size_t(t) * kBeta + head * kSteps + e];
                    else if (e == 3) x = alpha[size_t(t) * kDecay + head];
                    else if (e < 10) x = gram[(size_t(t) * kHeads + head) * 8 + (e - 4)];
                    sx[i] = x;
                }
                sycl::group_barrier(grp);
                // Per token (exact algebra of decay + 3 delta steps + readout):
                //   d_v = alpha * (S . x_v) for x = k0, k1, k2, q (four independent dot products)
                //   u_j = d_j + sum_{i<j} c_i (k_i . k_j),  c_j = beta_j (v_j[row] - u_j)
                //   r   = d_q + sum_j c_j (k_j . q),        S   = alpha S + sum_j c_j k_j
                for (int tt = 0; tt < nb; ++tt) {
                    float cv[4][COLS];  // q, k0, k1, k2 (this lane's 16 columns)
#pragma unroll
                    for (int v = 0; v < 4; ++v)
#pragma unroll
                        for (int c4 = 0; c4 < COLS / 4; ++c4) {
                            const V4 x = sqk[(tt * QKF + v * kDk + part * COLS) / 4 + c4];
#pragma unroll
                            for (int e = 0; e < 4; ++e) cv[v][c4 * 4 + e] = x[e];
                        }
                    const float* xs = &sx[tt * XF];
                    const float al = xs[3];
                    float dd[4][2];
#pragma unroll
                    for (int v = 0; v < 4; ++v) dd[v][0] = dd[v][1] = 0.f;
#pragma unroll
                    for (int c = 0; c < COLS; c += 2)
#pragma unroll
                        for (int h2 = 0; h2 < 2; ++h2)
#pragma unroll
                            for (int v = 0; v < 4; ++v) dd[v][h2] += st[c + h2] * cv[v][c + h2];
                    float dv[4];
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        float x = dd[v][0] + dd[v][1];
                        x += sycl::permute_group_by_xor(sg, x, 1);
                        x += sycl::permute_group_by_xor(sg, x, 2);
                        x += sycl::permute_group_by_xor(sg, x, 4);
                        if (LANES == 16) x += sycl::permute_group_by_xor(sg, x, 8);
                        dv[v] = al * x;
                    }
                    const float* vt = &sv[tt * VF];
                    const float c0 = xs[0] * (vt[row] - dv[1]);
                    const float c1 = xs[1] * (vt[kDv + row] - (dv[2] + c0 * xs[4]));
                    const float c2 = xs[2] * (vt[2 * kDv + row] - (dv[3] + c0 * xs[5] + c1 * xs[6]));
                    const float r = dv[0] + c0 * xs[7] + c1 * xs[8] + c2 * xs[9];
#pragma unroll
                    for (int c = 0; c < COLS; ++c) st[c] = al * st[c] + c0 * cv[1][c] + c1 * cv[2][c] + c2 * cv[3][c];
                    if (part == 0) o[size_t(t0 + tt) * kGate + head * kDv + row] = r;
                    if (snap && t0 + tt < nsnap) {
                        VC x;
#pragma unroll
                        for (int c = 0; c < COLS; ++c) x[c] = st[c];
                        *reinterpret_cast<VC*>(snap + size_t(t0 + tt) * kStateFloats + (S - state)) = x;
                    }
                }
            }
            VC x;
#pragma unroll
            for (int c = 0; c < COLS; ++c) x[c] = st[c];
            *reinterpret_cast<VC*>(S) = x;
        });
    });
}


// Phase 2 (chunked). Kernel A, one work-group of 256 per (chunk, head): intra-chunk WY solve.
//   Expanded steps r = 3 tt + j; g_r = cumulative log decay up to token tt (chunk-relative).
//   A[r][s] = beta_r e^{g_r - g_s} k_r.k_s (s < r);  [W' | U] = (I + A)^-1 [beta e^g K | beta V]
//   P[t][s] = e^{g_{3t+2} - g_s} q_t.k_s (s <= 3t+2);  gq_t = e^{g_{3t+2}};  D_s = e^{g_{C-1} - g_s};  gC = e^{g_{C-1}}
// Gram products by a 4x4 register-tiled GEMM over XT = [K; Q]^T in SLM; the triangular solve
// keeps one column of [W' | U] per item in registers (192 independent columns, no barriers).
inline sycl::event gdp_chunk_a(sycl::queue& q, int T, GdpScratch& s, const std::vector<sycl::event>& deps = {}) {
    using namespace gdp;
    using namespace gdpp;
    constexpr int WG = 256, BW = kDk + kDv;  // 192 columns of [K | V]
    using V4 = sycl::vec<float, 4>;
    const float* qk = s.qk;
    const float* vv = s.v;
    const float* beta = s.beta;
    const float* gram = s.gram;
    float* chunk = s.chunk;
    const int NC = nchunks(T);
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        sycl::local_accessor<V4, 1> XT(sycl::range<1>(kDk * kR / 4), h);  // [128][64] 32 KB
        sycl::local_accessor<V4, 1> As(sycl::range<1>(kC * kC / 4), h);    // [48][48]  9 KB
        sycl::local_accessor<float, 1> gs(sycl::range<1>(kC + kCt), h);
        sycl::local_accessor<float, 1> bs(sycl::range<1>(kC), h);
        h.parallel_for(sycl::nd_range<2>({size_t(NC), size_t(kHeads) * WG}, {1, WG}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            const int c = int(it.get_group(0));
            const int head = int(it.get_group(1));
            const int lid = int(it.get_local_id(1));
            const auto grp = it.get_group();
            const int t0 = c * kCt;
            const int nt = sycl::min(kCt, T - t0);
            float* xt = reinterpret_cast<float*>(&XT[0]);
            float* as = reinterpret_cast<float*>(&As[0]);
            // XT[d][r]: r < 48 -> k row r (token r/3, step r%3); r >= 48 -> q row r-48
            for (int i = lid; i < kR * kDk; i += WG) {
                const int r = i / kDk, d = i % kDk;
                const int tt = r < kC ? r / kSteps : r - kC, v = r < kC ? 1 + r % kSteps : 0;
                xt[d * kR + r] = tt < nt ? qk[((size_t(t0 + tt) * kHeads + head) * 4 + v) * kDk + d] : 0.f;
            }
            if (lid < kC) {
                const int tt = lid / kSteps, j = lid % kSteps;
                bs[lid] = tt < nt ? beta[size_t(t0 + tt) * kBeta + head * kSteps + j] : 0.f;
            }
            if (lid < kCt) gs[kC + lid] = lid < nt ? gram[(size_t(t0 + lid) * kHeads + head) * 8 + 6] : 0.f;
            sycl::group_barrier(grp);
            float gr = 0.f;
            if (lid < kC) {  // cumulative log decay (16 terms)
                for (int u = 0; u <= lid / kSteps; ++u) gr += gs[kC + u];
            }
            sycl::group_barrier(grp);
            if (lid < kC) gs[lid] = gr;
            sycl::group_barrier(grp);
            float* blk = chunk + (size_t(c) * kHeads + head) * kChunkBlock;
            // G[r][s] = X_r . K_s for r < 64, s < 48: 16 x 12 tiles of 4 x 4
            if (lid < (kR / 4) * (kC / 4)) {
                const int rb = lid / (kC / 4), sb = lid % (kC / 4);
                float acc[4][4] = {};
#pragma unroll 4
                for (int d = 0; d < kDk; ++d) {
                    const V4 xr = XT[(d * kR + rb * 4) / 4];
                    const V4 xs = XT[(d * kR + sb * 4) / 4];
#pragma unroll
                    for (int a = 0; a < 4; ++a)
#pragma unroll
                        for (int b = 0; b < 4; ++b) acc[a][b] += xr[a] * xs[b];
                }
#pragma unroll
                for (int a = 0; a < 4; ++a)
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int r = rb * 4 + a, s2 = sb * 4 + b;
                        if (r < kC) {
                            as[r * kC + s2] = s2 < r ? bs[r] * sycl::exp(gs[r] - gs[s2]) * acc[a][b] : 0.f;
                        } else {
                            const int t = r - kC, rq = t * kSteps + kSteps - 1;
                            blk[kOffP + t * kC + s2] = s2 <= rq ? sycl::exp(gs[rq] - gs[s2]) * acc[a][b] : 0.f;
                        }
                    }
            }
            sycl::group_barrier(grp);
            // forward substitution per column: X_r = B_r - sum_{s<r} A[r][s] X_s
            if (lid < BW) {
                const int col = lid;
                float x[kC];
#pragma unroll
                for (int r = 0; r < kC; ++r) {
                    const int tt = r / kSteps, j = r % kSteps;
                    const float b = col < kDk ? sycl::exp(gs[r]) * xt[col * kR + r]
                                              : (tt < nt ? vv[(size_t(t0 + tt) * kHeads + head) * kSteps * kDv + j * kDv + (col - kDk)] : 0.f);
                    x[r] = bs[r] * b;
                }
#pragma unroll
                for (int r = 1; r < kC; ++r) {
                    float a0 = 0.f, a1 = 0.f;
#pragma unroll
                    for (int s4 = 0; s4 < (r + 3) / 4; ++s4) {
                        const V4 av = As[(r * kC) / 4 + s4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int s2 = s4 * 4 + e;
                            if (s2 < r) {
                                if (e & 1) a1 += av[e] * x[s2];
                                else a0 += av[e] * x[s2];
                            }
                        }
                    }
                    x[r] -= a0 + a1;
                }
                if (col < kDk) {
#pragma unroll
                    for (int r4 = 0; r4 < kC / 4; ++r4)
                        *reinterpret_cast<V4*>(blk + kOffW + col * kR + r4 * 4) = V4(x[r4 * 4], x[r4 * 4 + 1], x[r4 * 4 + 2], x[r4 * 4 + 3]);
                } else {
#pragma unroll
                    for (int r = 0; r < kC; ++r) blk[kOffU + r * kDv + (col - kDk)] = x[r];
                }
            }
            // q columns of WQT
            for (int i = lid; i < kDk * kCt / 4; i += WG) {
                const int d = i / (kCt / 4), t4 = i % (kCt / 4);
                *reinterpret_cast<V4*>(blk + kOffW + d * kR + kC + t4 * 4) = XT[(d * kR + kC) / 4 + t4];
            }
            if (lid < kCt) blk[kOffGq + lid] = sycl::exp(gs[lid * kSteps + kSteps - 1]);
            if (lid < kC) blk[kOffD + lid] = sycl::exp(gs[kC - 1] - gs[lid]);
            if (lid == 0) blk[kOffGC] = sycl::exp(gs[kC - 1]);
        });
    });
}

// Kernel B, sequential over chunks: one work-group of 512 per head; the head's state lives in SLM
// as MT [128][64] (d-major). Per chunk:
//   R = [W'; Q] M^T (64 x 64, 4x4 register tiles); E = U - R[0..48)
//   o_t = gq_t R[48+t] + sum_s P[t][s] E_s;   M^T = gC M^T + K^T diag(D) E   (4x4 tiles)
inline sycl::event gdp_chunk_b(sycl::queue& q, float* state, int T, GdpScratch& s, const std::vector<sycl::event>& deps = {}) {
    using namespace gdp;
    using namespace gdpp;
    constexpr int WG = 512;
    using V4 = sycl::vec<float, 4>;
    const float* qk = s.qk;
    const float* chunk = s.chunk;
    float* o = s.o;
    const int NC = nchunks(T);
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        sycl::local_accessor<V4, 1> WQ(sycl::range<1>(kDk * kR / 4), h);   // [128][64] 32 KB
        sycl::local_accessor<V4, 1> Ks(sycl::range<1>(kC * kDk / 4), h);   // [48][128] 24 KB
        sycl::local_accessor<V4, 1> MT(sycl::range<1>(kDk * kDv / 4), h);  // [128][64] 32 KB
        sycl::local_accessor<V4, 1> Rs(sycl::range<1>(kR * kDv / 4), h);   // [64][64]  16 KB
        sycl::local_accessor<float, 1> Ps(sycl::range<1>(kCt * kC), h);
        sycl::local_accessor<float, 1> xs(sycl::range<1>(kCt + kC + 16), h);
        h.parallel_for(sycl::nd_range<1>(size_t(kHeads) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int head = int(it.get_group(0));
            const int lid = int(it.get_local_id(0));
            const auto grp = it.get_group();
            float* Sg = state + size_t(head) * kDv * kDk;
            float* mt = reinterpret_cast<float*>(&MT[0]);
            float* rs = reinterpret_cast<float*>(&Rs[0]);
            for (int i = lid; i < kDv * kDk; i += WG) mt[(i % kDk) * kDv + i / kDk] = Sg[i];
            for (int c = 0; c < NC; ++c) {
                const int t0 = c * kCt, nt = sycl::min(kCt, T - t0);
                const float* blk = chunk + (size_t(c) * kHeads + head) * kChunkBlock;
                sycl::group_barrier(grp);  // previous chunk finished with all SLM buffers
                for (int i = lid; i < kDk * kR / 4; i += WG) WQ[i] = reinterpret_cast<const V4*>(blk + kOffW)[i];
                for (int i = lid; i < kC * kDk / 4; i += WG) {
                    const int r = i / (kDk / 4), d4 = i % (kDk / 4), tt = r / kSteps, j = r % kSteps;
                    Ks[i] = tt < nt ? reinterpret_cast<const V4*>(qk + ((size_t(t0 + tt) * kHeads + head) * 4 + 1 + j) * kDk)[d4] : V4(0.f);
                }
                for (int i = lid; i < kCt * kC; i += WG) Ps[i] = blk[kOffP + i];
                if (lid < kCt + kC + 1) xs[lid] = blk[kOffGq + lid];  // gq | D | gC
                sycl::group_barrier(grp);
                if (lid < (kR / 4) * (kDv / 4)) {  // R tiles: 16 x 16
                    const int rb = lid / (kDv / 4), ib = lid % (kDv / 4);
                    float acc[4][4] = {};
#pragma unroll 4
                    for (int d = 0; d < kDk; ++d) {
                        const V4 w = WQ[(d * kR) / 4 + rb];
                        const V4 m = MT[(d * kDv) / 4 + ib];
#pragma unroll
                        for (int a = 0; a < 4; ++a)
#pragma unroll
                            for (int b = 0; b < 4; ++b) acc[a][b] += w[a] * m[b];
                    }
#pragma unroll
                    for (int a = 0; a < 4; ++a) {
                        const int r = rb * 4 + a;
                        V4 out;
                        if (r < kC) {
                            const V4 u = *reinterpret_cast<const V4*>(blk + kOffU + r * kDv + ib * 4);
#pragma unroll
                            for (int b = 0; b < 4; ++b) out[b] = u[b] - acc[a][b];
                        } else {
#pragma unroll
                            for (int b = 0; b < 4; ++b) out[b] = acc[a][b];
                        }
                        Rs[(r * kDv) / 4 + ib] = out;
                    }
                }
                sycl::group_barrier(grp);
                // outputs: 16 t x 64 rows, 2 per item
                for (int e = lid; e < kCt * kDv; e += WG) {
                    const int t = e / kDv, i = e % kDv;
                    if (t >= nt) continue;
                    float acc = xs[t] * rs[(kC + t) * kDv + i];
#pragma unroll 8
                    for (int s2 = 0; s2 < kC; ++s2) acc += Ps[t * kC + s2] * rs[s2 * kDv + i];
                    o[size_t(t0 + t) * kGate + head * kDv + i] = acc;
                }
                // state: MT[d][i] = gC MT[d][i] + sum_s K[s][d] D_s E[s][i]   (32 x 16 tiles of 4 x 4)
                {
                    const int db = lid / (kDv / 4), ib = lid % (kDv / 4);
                    float acc[4][4] = {};
#pragma unroll 4
                    for (int s2 = 0; s2 < kC; ++s2) {
                        const V4 k = Ks[(s2 * kDk) / 4 + db];
                        const V4 e = Rs[(s2 * kDv) / 4 + ib] * xs[kCt + s2];
#pragma unroll
                        for (int a = 0; a < 4; ++a)
#pragma unroll
                            for (int b = 0; b < 4; ++b) acc[a][b] += k[a] * e[b];
                    }
                    const float gC = xs[kCt + kC];
#pragma unroll
                    for (int a = 0; a < 4; ++a) {
                        const int idx = ((db * 4 + a) * kDv) / 4 + ib;
                        V4 m = MT[idx];
#pragma unroll
                        for (int b = 0; b < 4; ++b) m[b] = gC * m[b] + acc[a][b];
                        MT[idx] = m;
                    }
                }
            }
            sycl::group_barrier(grp);
            for (int i = lid; i < kDv * kDk; i += WG) Sg[i] = mt[(i % kDk) * kDv + i / kDk];
        });
    });
}

// Phase 3a. out[t][h*64 + i] = RMSNorm_h(o * silu(gate)) * o_norm. One work-group of 64 per (token, head).
inline sycl::event gdp_post(sycl::queue& q, const float* proj0, const gdp::SmallParams p, int T, int ld_proj, const GdpScratch& s,
                            float* out0, int ld_out, const std::vector<sycl::event>& deps = {}) {
    using namespace gdp;
    const float* o = s.o;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<2>({size_t(T), size_t(kHeads) * kDv}, {1, kDv}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            const int t = int(it.get_group(0));
            const int c = int(it.get_global_id(1));  // head * 64 + row
            const float gt = proj0[size_t(t) * ld_proj + kOffGate + c];
            const float v = o[size_t(t) * kGate + c] * (gt / (1.f + sycl::exp(-gt)));
            const float ms = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
            out0[size_t(t) * ld_out + c] = v * sycl::rsqrt(ms / kDv + kNormEps) * p.o_norm[c];
        });
    });
}

// Phase 3b. New conv tail = the last 3 inputs of (old tail, x_0..x_{T-1}). Run after gdp_prep.
inline sycl::event gdp_conv_tail(sycl::queue& q, const float* proj0, float* conv_state, int T, int ld_proj,
                                 const std::vector<sycl::event>& deps = {}) {
    using namespace gdp;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::range<1>(kConvChannels), [=](sycl::id<1> id) {
            const int gc = int(id[0]);
            float* cs = conv_state + size_t(gc) * (kConv - 1);
            float nt[kConv - 1];
#pragma unroll
            for (int k = 0; k < kConv - 1; ++k) {
                const int tt = T - (kConv - 1) + k;  // index in the concatenated sequence (negative = old tail)
                nt[k] = tt >= 0 ? proj0[size_t(tt) * ld_proj + gc] : cs[kConv - 1 + tt];
            }
#pragma unroll
            for (int k = 0; k < kConv - 1; ++k) cs[k] = nt[k];
        });
    });
}

// Conv-tail snapshots: snapc + t * kConvStateFloats = tail after token t (t < nsnap), i.e. the last
// 3 inputs of (old tail, x_0..x_t). Run before gdp_conv_tail overwrites the old tail.
inline sycl::event gdp_conv_snap(sycl::queue& q, const float* proj0, const float* conv_state, float* snapc, int nsnap, int ld_proj,
                                 const std::vector<sycl::event>& deps = {}) {
    using namespace gdp;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::range<2>(size_t(nsnap), size_t(kConvChannels)), [=](sycl::id<2> id) {
            const int t = int(id[0]), gc = int(id[1]);
            const float* cs = conv_state + size_t(gc) * (kConv - 1);
            float* dst = snapc + size_t(t) * kConvStateFloats + size_t(gc) * (kConv - 1);
#pragma unroll
            for (int k = 0; k < kConv - 1; ++k) {
                const int tt = t + 1 - (kConv - 1) + k;
                dst[k] = tt >= 0 ? proj0[size_t(tt) * ld_proj + gc] : cs[kConv - 1 + tt];
            }
        });
    });
}

// All phases. state/conv_state updated in place; out rows ld_out apart.
inline sycl::event gdp_prefill(sycl::queue& q, const float* proj0, float* state, float* conv_state, const gdp::SmallParams p,
                               float* out0, int T, int ld_proj, int ld_out, GdpScratch& s) {
    gdp_prep(q, proj0, conv_state, p, T, ld_proj, s);
    gdp_conv_tail(q, proj0, conv_state, T, ld_proj);
    gdp_scan(q, state, T, s);
    return gdp_post(q, proj0, p, T, ld_proj, s, out0, ld_out);
}

}  // namespace nemo::kernels
