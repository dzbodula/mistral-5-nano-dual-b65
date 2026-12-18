// Vision tower (Pixtral-style ViT) device ops: patch im2col, 2D RoPE, bidirectional flash
// attention, SwiGLU, GELU(tanh), 2x2 patch merge. The projections use the W8A8 GEMM.
#pragma once

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>

namespace nemo::kernels::vit {

constexpr int kPatch = 14, kDim = 2048, kHeads = 16, kHeadDim = 128, kFfn = 6144;
constexpr int kPatchK = 3 * kPatch * kPatch;  // 588
constexpr int kPatchKPad = 640;               // GEMM K: multiple of 128 (multi-token GEMV) and 32 (W8A8)

// img [3][H][W] -> out [Np][640] (row-major patches; k = c*196 + ky*14 + kx; 588..639 zero).
inline sycl::event im2col(sycl::queue& q, const float* img, int H, int W, float* out) {
    const int Hp = H / kPatch, Wp = W / kPatch;
    return q.parallel_for(sycl::range<2>(size_t(Hp) * Wp, kPatchKPad), [=](sycl::id<2> id) {
        const int p = int(id[0]), k = int(id[1]);
        float v = 0.f;
        if (k < kPatchK) {
            const int c = k / 196, r = k % 196, ky = r / kPatch, kx = r % kPatch;
            const int y = (p / Wp) * kPatch + ky, x = (p % Wp) * kPatch + kx;
            v = img[(size_t(c) * H + y) * W + x];
        }
        out[size_t(p) * kPatchKPad + k] = v;
    });
}

// qkv [N][3*2048] (q | k | v, head-major inside) -> Qh, Kh, Vh [16][N][128] FP16, with 2D RoPE on
// q and k: pair j < 32 rotates by row * theta^(-4j/128), pair 32 + j by col * theta^(-(4j+2)/128)
// (vLLM pixtral: freqs_h = h x freqs[::2], freqs_w = w x freqs[1::2]; adjacent pairs).
inline sycl::event rope2d_split(sycl::queue& q, const float* qkv, int N, int Wp, float theta, sycl::half* Qh, sycl::half* Kh,
                                sycl::half* Vh) {
    return q.parallel_for(sycl::range<2>(size_t(N), size_t(kHeads) * 64), [=](sycl::id<2> id) {
        const int t = int(id[0]), h = int(id[1]) / 64, j = int(id[1]) % 64;
        const float pos = float(j < 32 ? t / Wp : t % Wp);
        const int fi = j < 32 ? 2 * j : 2 * (j - 32) + 1;  // index into freqs_i = theta^(-2i/128)
        const float freq = sycl::pow(theta, -float(2 * fi) / float(kHeadDim));
        float sn, cs;
        sn = sycl::sincos(pos * freq, &cs);
        const float* row = qkv + size_t(t) * 3 * kDim + h * kHeadDim + 2 * j;
        const size_t o = (size_t(h) * N + t) * kHeadDim + 2 * j;
        const float q0 = row[0], q1 = row[1], k0 = row[kDim], k1 = row[kDim + 1];
        Qh[o] = sycl::half(q0 * cs - q1 * sn);
        Qh[o + 1] = sycl::half(q0 * sn + q1 * cs);
        Kh[o] = sycl::half(k0 * cs - k1 * sn);
        Kh[o + 1] = sycl::half(k0 * sn + k1 * cs);
        Vh[o] = sycl::half(row[2 * kDim]);
        Vh[o + 1] = sycl::half(row[2 * kDim + 1]);
    });
}

// Bidirectional attention within one image: out [N][2048] (head h at cols h*128). One sub-group
// (16 lanes x 8 dims) per query, 8 queries per work-group, K/V tiles of 64 keys in SLM; scores in
// FP32, online softmax per 16-key block.
inline sycl::event flash_attn(sycl::queue& q, const sycl::half* Qh, const sycl::half* Kh, const sycl::half* Vh, int N, float* out) {
    constexpr int QPG = 8, TK = 64, WG = QPG * 16;
    const int qgroups = (N + QPG - 1) / QPG;
    const float scale = 1.f / std::sqrt(float(kHeadDim));
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> ks(sycl::range<1>(TK * kHeadDim), h);
        sycl::local_accessor<sycl::half, 1> vs(sycl::range<1>(TK * kHeadDim), h);
        h.parallel_for(sycl::nd_range<1>(size_t(kHeads) * qgroups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int g = int(it.get_group(0));
            const int head = g / qgroups, qg = g % qgroups;
            const auto sg = it.get_sub_group();
            const int lane = int(sg.get_local_id()[0]);
            const int sgi = int(sg.get_group_id()[0]);
            const int lid = int(it.get_local_id(0));
            const int qi = qg * QPG + sgi;
            const bool active = qi < N;
            const sycl::half* Qb = Qh + size_t(head) * N * kHeadDim;
            const sycl::half* Kb = Kh + size_t(head) * N * kHeadDim;
            const sycl::half* Vb = Vh + size_t(head) * N * kHeadDim;
            float qv[8], o[8];
            for (int d = 0; d < 8; ++d) {
                qv[d] = active ? float(Qb[size_t(qi) * kHeadDim + lane * 8 + d]) * scale : 0.f;
                o[d] = 0.f;
            }
            float m = -INFINITY, l = 0.f;
            for (int k0 = 0; k0 < N; k0 += TK) {
                const int nk = sycl::min(TK, N - k0);
                sycl::group_barrier(it.get_group());
                // cooperative tile load: TK*128 halves = 1024 x 16 B; WG = 128 lanes -> 8 rounds each
                for (int i = lid; i < TK * kHeadDim / 8; i += WG) {
                    const int key = i / (kHeadDim / 8);
                    sycl::vec<sycl::half, 8> kv(0), vv(0);
                    if (key < nk) {
                        kv = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(Kb + size_t(k0) * kHeadDim + size_t(i) * 8);
                        vv = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(Vb + size_t(k0) * kHeadDim + size_t(i) * 8);
                    }
                    *reinterpret_cast<sycl::vec<sycl::half, 8>*>(&ks[i * 8]) = kv;
                    *reinterpret_cast<sycl::vec<sycl::half, 8>*>(&vs[i * 8]) = vv;
                }
                sycl::group_barrier(it.get_group());
                for (int b0 = 0; b0 < nk; b0 += 16) {
                    const int nb = sycl::min(16, nk - b0);
                    float s[16];
                    float bm = -INFINITY;
                    for (int j = 0; j < 16; ++j) {
                        float part = 0.f;
                        const sycl::vec<sycl::half, 8> kv =
                            *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(&ks[(b0 + j) * kHeadDim + lane * 8]);
                        for (int d = 0; d < 8; ++d) part += qv[d] * float(kv[d]);
                        const float sj = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                        s[j] = j < nb ? sj : -INFINITY;
                        bm = sycl::fmax(bm, s[j]);
                    }
                    const float mn = sycl::fmax(m, bm);
                    const float corr = sycl::exp(m - mn);
                    l *= corr;
                    for (int d = 0; d < 8; ++d) o[d] *= corr;
                    for (int j = 0; j < 16; ++j) {
                        const float p = sycl::exp(s[j] - mn);
                        l += p;
                        const sycl::vec<sycl::half, 8> vv =
                            *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(&vs[(b0 + j) * kHeadDim + lane * 8]);
                        for (int d = 0; d < 8; ++d) o[d] += p * float(vv[d]);
                    }
                    m = mn;
                }
            }
            if (active) {
                const float inv = 1.f / l;
                float* orow = out + size_t(qi) * kDim + head * kHeadDim + lane * 8;
                for (int d = 0; d < 8; ++d) orow[d] = o[d] * inv;
            }
        });
    });
}

// ---- XMX (DPAS) flash attention ----------------------------------------------------------------
// Layouts written by rope2d_split_dpas (N16 = N rounded up to 16, padding rows zero):
//   Qa [16 heads][N16/8][8 dc][8 q][16 d]          -> DPAS A operand (8 queries x 16 dims) per dc
//   Kb [16 heads][N16/16][64 dp][16 key][2]         -> DPAS B operand (16 dims x 16 keys, VNNI) per dc
//   Vb [16 heads][N16/16][8 dc][8 kp][16 d][2]      -> DPAS B operand (16 keys x 16 dims, VNNI)
inline int pad16(int n) { return (n + 15) / 16 * 16; }

inline sycl::event rope2d_split_dpas(sycl::queue& q, const float* qkv, int N, int Wp, float theta, sycl::half* Qa,
                                     sycl::half* Kb, sycl::half* Vb) {
    const int N16 = pad16(N), QB = N16 / 8, NB = N16 / 16;
    return q.parallel_for(sycl::range<2>(size_t(N16), size_t(kHeads) * 64), [=](sycl::id<2> id) {
        const int t = int(id[0]), h = int(id[1]) / 64, j = int(id[1]) % 64;
        float q0 = 0.f, q1 = 0.f, k0 = 0.f, k1 = 0.f, v0 = 0.f, v1 = 0.f;
        if (t < N) {
            const float pos = float(j < 32 ? t / Wp : t % Wp);
            const int fi = j < 32 ? 2 * j : 2 * (j - 32) + 1;
            const float freq = sycl::pow(theta, -float(2 * fi) / float(kHeadDim));
            float sn, cs;
            sn = sycl::sincos(pos * freq, &cs);
            const float* row = qkv + size_t(t) * 3 * kDim + h * kHeadDim + 2 * j;
            const float a0 = row[0], a1 = row[1], b0 = row[kDim], b1 = row[kDim + 1];
            q0 = a0 * cs - a1 * sn;
            q1 = a0 * sn + a1 * cs;
            k0 = b0 * cs - b1 * sn;
            k1 = b0 * sn + b1 * cs;
            v0 = row[2 * kDim];
            v1 = row[2 * kDim + 1];
        }
        const int dc = j / 8, dd = (2 * j) % 16;
        const size_t qo = ((((size_t(h) * QB + t / 8) * 8 + dc) * 8 + t % 8) * 16) + dd;
        Qa[qo] = sycl::half(q0);
        Qa[qo + 1] = sycl::half(q1);
        const size_t ko = (((size_t(h) * NB + t / 16) * 64 + j) * 16 + t % 16) * 2;
        Kb[ko] = sycl::half(k0);
        Kb[ko + 1] = sycl::half(k1);
        const size_t vo = (((((size_t(h) * NB + t / 16) * 8 + dc) * 8 + (t % 16) / 2) * 16 + dd) * 2) + t % 2;
        Vb[vo] = sycl::half(v0);
        Vb[vo + 2] = sycl::half(v1);
    });
}

// One thread = QR x 8 queries of one head over all keys, 16 keys per online-softmax step.
// S = Q K^T and O += P V on DPAS (FP16 in, FP32 accumulate); softmax in FP32 (exp2 domain).
// Work-groups hold consecutive query blocks of one head so K/V tiles are shared through L1;
// QR = 2 reuses every K/V tile load for 16 queries.
template <int QR = 1, int PF = 1>
inline sycl::event flash_attn_dpas(sycl::queue& q, const sycl::half* Qa, const sycl::half* Kb, const sycl::half* Vb, int N,
                                   float* out) {
    const int N16 = pad16(N), QB = N16 / 8, NB = N16 / 16, QT = (QB + QR - 1) / QR;
    const float c = 1.4426950408889634f / std::sqrt(float(kHeadDim));
    constexpr int WG = 16;
    const int total = kHeads * QT;
    const size_t groups = size_t(total + WG - 1) / WG;
    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;
    syclex::properties props{intelex::grf_size<256>};
    return q.submit([&](sycl::handler& hd) {
      syclex::nd_launch(hd, syclex::launch_config(sycl::nd_range<1>(groups * WG, WG), props), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using sycl::half;
        const int tid = int(it.get_global_id(0));
        if (tid >= total) return;
        const int head = tid / QT, qb0 = (tid % QT) * QR;
        esimd::simd<half, 1024> Q[QR];
#pragma unroll
        for (int r = 0; r < QR; ++r) {
            const int qb = qb0 + r < QB ? qb0 + r : QB - 1;
            Q[r] = esimd::block_load<half, 1024>(Qa + (size_t(head) * QB + qb) * 1024, esimd::properties{esimd::alignment<64>});
        }
        const half* Kh = Kb + size_t(head) * NB * 2048;
        const half* Vh = Vb + size_t(head) * NB * 2048;
        esimd::simd<float, 128> O[QR][8];
        esimd::simd<float, 8> m[QR], l[QR];
#pragma unroll
        for (int r = 0; r < QR; ++r) {
            m[r] = -1e30f;
            l[r] = 0.f;
#pragma unroll
            for (int dc = 0; dc < 8; ++dc) O[r][dc] = 0.f;
        }
        for (int kb = 0; kb < NB; ++kb) {
            if constexpr (PF > 0) {
                if (kb + PF < NB) {
                    // 4 KB K tile + 4 KB V tile of block kb+PF into L1 (16 x 256 B block prefetches each)
                    const uint32_t* kp = reinterpret_cast<const uint32_t*>(Kh + size_t(kb + PF) * 2048);
                    const uint32_t* vp = reinterpret_cast<const uint32_t*>(Vh + size_t(kb + PF) * 2048);
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        esimd::prefetch<uint32_t, 64>(kp + i * 64, esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                                                                     esimd::cache_hint_L2<esimd::cache_hint::cached>});
                        esimd::prefetch<uint32_t, 64>(vp + i * 64, esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                                                                     esimd::cache_hint_L2<esimd::cache_hint::cached>});
                    }
                }
            }
            esimd::simd<float, 128> S[QR];
#pragma unroll
            for (int r = 0; r < QR; ++r) S[r] = 0.f;
#pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const esimd::simd<half, 256> B = esimd::block_load<half, 256>(Kh + (size_t(kb) * 64 + dc * 8) * 32,
                                                                                esimd::properties{esimd::alignment<64>});
#pragma unroll
                for (int r = 0; r < QR; ++r)
                    S[r] = xmx::dpas<8, 8, float, float, half, half>(S[r], B, esimd::simd<half, 128>(Q[r].template select<128, 1>(dc * 128)));
            }
            esimd::simd<float, 16> pen = 0.f;
            if (kb * 16 + 16 > N) {
                esimd::simd<int, 16> kid(0, 1);
                kid += kb * 16;
                pen.merge(-INFINITY, kid >= N);
            }
            esimd::simd<half, 128> P[QR];
#pragma unroll
            for (int r = 0; r < QR; ++r) {
                S[r] *= c;
#pragma unroll
                for (int i = 0; i < 8; ++i) S[r].template select<16, 1>(i * 16) += pen;
                esimd::simd<float, 8> rm = S[r].template select<8, 16>(0);
#pragma unroll
                for (int j = 1; j < 16; ++j) rm = esimd::max(rm, esimd::simd<float, 8>(S[r].template select<8, 16>(j)));
                const esimd::simd<float, 8> mn = esimd::max(m[r], rm);
                const esimd::simd<float, 8> corr = esimd::exp2(m[r] - mn);
                m[r] = mn;
                esimd::simd<float, 128> mb, cb;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    mb.template select<16, 1>(i * 16) = float(mn[i]);
                    cb.template select<16, 1>(i * 16) = float(corr[i]);
                }
                esimd::simd<float, 128> p = esimd::exp2(S[r] - mb);
                P[r] = p;
                esimd::simd<float, 8> rs = p.template select<8, 16>(0);
#pragma unroll
                for (int j = 1; j < 16; ++j) rs += p.template select<8, 16>(j);
                l[r] = l[r] * corr + rs;
#pragma unroll
                for (int dc = 0; dc < 8; ++dc) O[r][dc] *= cb;
            }
#pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const esimd::simd<half, 256> B = esimd::block_load<half, 256>(Vh + (size_t(kb) * 8 + dc) * 256,
                                                                                esimd::properties{esimd::alignment<64>});
#pragma unroll
                for (int r = 0; r < QR; ++r) O[r][dc] = xmx::dpas<8, 8, float, float, half, half>(O[r][dc], B, P[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < QR; ++r) {
            const esimd::simd<float, 8> inv = 1.f / l[r];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int qi = (qb0 + r) * 8 + i;
                if (qi >= N) break;
                esimd::simd<float, 128> row;
#pragma unroll
                for (int dc = 0; dc < 8; ++dc) row.template select<16, 1>(dc * 16) = O[r][dc].template select<16, 1>(i * 16) * inv[i];
                esimd::block_store<float, 128>(out + size_t(qi) * kDim + head * kHeadDim, row, esimd::properties{esimd::alignment<16>});
            }
        }
      });
    });
}
// out [M][6144] = silu(t[:, :6144]) * t[:, 6144:]   (t = fused w1 | w3 output, row stride 12288)
inline sycl::event swiglu(sycl::queue& q, const float* t, float* out, int M) {
    return q.parallel_for(sycl::range<2>(size_t(M), kFfn), [=](sycl::id<2> id) {
        const float* r = t + id[0] * 2 * kFfn;
        const float a = r[id[1]], b = r[kFfn + id[1]];
        out[id[0] * kFfn + id[1]] = a / (1.f + sycl::exp(-a)) * b;
    });
}

// x = gelu_tanh(x)
inline sycl::event gelu_tanh(sycl::queue& q, float* x, size_t n) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.f + sycl::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    });
}

// x += y
inline sycl::event add_inplace(sycl::queue& q, float* x, const float* y, size_t n) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { x[i] += y[i]; });
}

// x [Hp*Wp][2048] -> out [(Hp/2)*(Wp/2)][8192]: out[(i,j)][c*4 + kh*2 + kw] = x[(2i+kh)*Wp + 2j+kw][c]
// (torch unfold(kernel 2, stride 2) channel order).
inline sycl::event merge_gather(sycl::queue& q, const float* x, int Hp, int Wp, float* out) {
    const int Wm = Wp / 2, Nm = (Hp / 2) * Wm;
    return q.parallel_for(sycl::range<2>(size_t(Nm), size_t(kDim) * 4), [=](sycl::id<2> id) {
        const int t = int(id[0]), e = int(id[1]);
        const int c = e / 4, kh = (e % 4) / 2, kw = e % 2;
        const int i = t / Wm, j = t % Wm;
        out[size_t(t) * kDim * 4 + e] = x[(size_t(2 * i + kh) * Wp + 2 * j + kw) * kDim + c];
    });
}

}  // namespace nemo::kernels::vit
