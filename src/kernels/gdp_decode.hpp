// Modified 2026 by dzbodula from NemoChonkXe2 (see NOTICE).
// Fused GDP decode step (one token or T consecutive tokens, one layer), SYCL ND-range.
// Supports optional per-token state snapshots (snap_state / snap_conv) for zero-overhead MTP rollback.
#pragma once

#include <sycl/sycl.hpp>

#include "model/gdp_layout.hpp"

namespace nemo::kernels {

namespace detail {
// TFIX > 0: compile-time token count (decode uses TFIX = 1: no loop overhead); 0 = runtime T.
// rslot != nullptr: multi-session batch, T_ rows of one token each; row j uses state slot rslot[j].
// snap_state / snap_conv != nullptr: when T > 1, save post-token tk state for tk = 0..T-2 directly from registers.
template <int TFIX, int NH>
inline sycl::event gdp_decode_impl(sycl::queue& q, const float* proj_base, float* state0, float* conv0,
                                   const gdp::SmallParams p, float* out_base, const std::vector<sycl::event>& deps, int T_,
                                   int ld_proj, int ld_out, const int32_t* rslot = nullptr,
                                   float* snap_state = nullptr, float* snap_conv = nullptr, const int32_t* tree_parent = nullptr) {
    const int T = TFIX > 0 ? TFIX : T_;
    const int rows = rslot ? T_ : 1;
    using namespace nemo::gdp;
    using Lay = Layout<NH>;
    constexpr int kOffQ = Lay::kOffQ, kOffK = Lay::kOffK, kOffV = Lay::kOffV, kOffBeta = Lay::kOffBeta, kOffDecay = Lay::kOffDecay,
                  kOffGate = Lay::kOffGate;
    constexpr int LANES = 8, WG = kDv * LANES, COLS = kDk / LANES;  // 512 items, 16 cols per lane
    constexpr int kHeadCh = kDk + kSteps * kDk + kSteps * kDv;  // 704
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        sycl::local_accessor<float, 1> act(sycl::range<1>(kHeadCh), h);
        sycl::local_accessor<float, 1> sqs(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>(size_t(rows) * NH * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int head = int(it.get_group(0)) % NH;
            const int rj = int(it.get_group(0)) / NH;
            const size_t slot = rslot ? size_t(rslot[rj]) : 0;
            float* state = state0 + slot * Lay::kStateFloats;
            float* conv_state = conv0 + slot * Lay::kConvStateFloats;
            const float* proj0 = proj_base + size_t(rj) * ld_proj;
            float* out0 = out_base + size_t(rj) * ld_out;
            const int lid = int(it.get_local_id(0));
            const auto grp = it.get_group();
            const auto sg = it.get_sub_group();

            constexpr int CPI = (kHeadCh + WG - 1) / WG;  // 2
            int gch[CPI];
            float cst[CPI][3];
            #pragma unroll
            for (int i = 0; i < CPI; ++i) {
                const int c = lid + i * WG;
                int gc = -1;
                if (c < kDk) gc = kOffQ + head * kDk + c;
                else if (c < kDk + kSteps * kDk) gc = kOffK + head * kSteps * kDk + (c - kDk);
                else if (c < kHeadCh) gc = kOffV + head * kSteps * kDv + (c - kDk - kSteps * kDk);
                gch[i] = gc;
                #pragma unroll
                for (int k = 0; k < 3; ++k) cst[i][k] = gc >= 0 ? conv_state[size_t(gc) * (kConv - 1) + k] : 0.f;
            }
            const int row = lid / LANES, part = lid % LANES;
            const size_t s_off = size_t(head) * kDv * kDk + size_t(row) * kDk + part * COLS;
            float* S = state + s_off;
            float s[COLS];
            {
                const auto* S4 = reinterpret_cast<const sycl::vec<float, 4>*>(S);
                #pragma unroll
                for (int q4 = 0; q4 < COLS / 4; ++q4) {
                    const auto v4 = S4[q4];
                    s[q4 * 4 + 0] = v4[0]; s[q4 * 4 + 1] = v4[1]; s[q4 * 4 + 2] = v4[2]; s[q4 * 4 + 3] = v4[3];
                }
            }
            const float a_exp = sycl::exp(p.a_log[head]);

          for (int tk = 0; tk < T; ++tk) {
            const float* proj = proj0 + size_t(tk) * ld_proj;
            float* out = out0 + size_t(tk) * ld_out;
            if (tk > 0) sycl::group_barrier(grp);
            if (tree_parent && tk > 0) {
                const int par = tree_parent[tk];
                if (par != tk - 1) {
                    const float* Sp = snap_state + size_t(par) * Lay::kStateFloats + s_off;
                    #pragma unroll
                    for (int d = 0; d < COLS; ++d) s[d] = Sp[d];
                    const float* Cp = snap_conv + size_t(par) * Lay::kConvStateFloats;
                    #pragma unroll
                    for (int i = 0; i < CPI; ++i)
                        if (gch[i] >= 0)
                            #pragma unroll
                            for (int k = 0; k < 3; ++k) cst[i][k] = Cp[size_t(gch[i]) * (kConv - 1) + k];
                }
            }

            #pragma unroll
            for (int i = 0; i < CPI; ++i) {
                if (gch[i] < 0) continue;
                const float x = proj[gch[i]];
                const float* w = p.conv_w + size_t(gch[i]) * kConv;
                const float y = w[0] * cst[i][0] + w[1] * cst[i][1] + w[2] * cst[i][2] + w[3] * x;
                cst[i][0] = cst[i][1];
                cst[i][1] = cst[i][2];
                cst[i][2] = x;
                act[lid + i * WG] = y / (1.f + sycl::exp(-y));
            }
            sycl::group_barrier(grp);

            // Single-barrier reduction for all 4 norms (Q + 3 K steps) using the 4 independent 128-lane slices of WG=512!
            {
                const int v = lid >> 7;        // 0..3
                const int lane = lid & 127;    // 0..127
                const float a = act[v * kDk + lane];
                const float sg_sum = sycl::reduce_over_group(sg, a * a, sycl::plus<float>());
                if (sg.get_local_linear_id() == 0) sqs[lid >> 4] = sg_sum;
            }
            sycl::group_barrier(grp);
            float sq[4];
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                float tot = 0.f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) tot += sqs[v * 8 + j];
                sq[v] = tot;
            }
            const float qn = sycl::rsqrt(sq[0] + kL2Eps) * kQScale;
            float kn[kSteps];
            #pragma unroll
            for (int j = 0; j < kSteps; ++j) kn[j] = sycl::rsqrt(sq[1 + j] + kL2Eps);

            float qv[COLS], kv[kSteps][COLS];
            #pragma unroll
            for (int d = 0; d < COLS; ++d) {
                const int col = part * COLS + d;
                qv[d] = act[col] * qn;
                #pragma unroll
                for (int j = 0; j < kSteps; ++j) kv[j][d] = act[kDk + j * kDk + col] * kn[j];
            }

            const float dl = proj[kOffDecay + head] + p.dt_bias[head];
            const float sp = dl > 20.f ? dl : sycl::log1p(sycl::exp(dl));
            const float alpha = sycl::exp(-a_exp * sp);
            #pragma unroll
            for (int d = 0; d < COLS; ++d) s[d] *= alpha;

            #pragma unroll
            for (int j = 0; j < kSteps; ++j) {
                float u = 0.f;
                #pragma unroll
                for (int d = 0; d < COLS; ++d) u += s[d] * kv[j][d];
                u += sycl::permute_group_by_xor(sg, u, 1);
                u += sycl::permute_group_by_xor(sg, u, 2);
                u += sycl::permute_group_by_xor(sg, u, 4);
                const float beta = 1.f / (1.f + sycl::exp(-proj[kOffBeta + head * kSteps + j]));
                const float coef = beta * (act[kDk + kSteps * kDk + j * kDv + row] - u);
                #pragma unroll
                for (int d = 0; d < COLS; ++d) s[d] += coef * kv[j][d];
            }
            float o = 0.f;
            #pragma unroll
            for (int d = 0; d < COLS; ++d) o += s[d] * qv[d];
            o += sycl::permute_group_by_xor(sg, o, 1);
            o += sycl::permute_group_by_xor(sg, o, 2);
            o += sycl::permute_group_by_xor(sg, o, 4);
            const float gt = proj[kOffGate + head * kDv + row];
            o *= gt / (1.f + sycl::exp(-gt));
            const float ms = sycl::reduce_over_group(grp, part == 0 ? o * o : 0.f, sycl::plus<float>());
            const float rn = sycl::rsqrt(ms / kDv + kNormEps);
            if (part == 0) out[head * kDv + row] = o * rn * p.o_norm[head * kDv + row];

            // Optional zero-overhead speculative rollback snapshot right from registers.
            if (snap_state && (tree_parent || tk < T - 1)) {
                auto* Sn4 = reinterpret_cast<sycl::vec<float, 4>*>(snap_state + size_t(tk) * Lay::kStateFloats + s_off);
                #pragma unroll
                for (int q4 = 0; q4 < COLS / 4; ++q4)
                    Sn4[q4] = sycl::vec<float, 4>(s[q4 * 4 + 0], s[q4 * 4 + 1], s[q4 * 4 + 2], s[q4 * 4 + 3]);
                float* Cn = snap_conv + size_t(tk) * Lay::kConvStateFloats;
                #pragma unroll
                for (int i = 0; i < CPI; ++i)
                    if (gch[i] >= 0)
                        #pragma unroll
                        for (int k = 0; k < 3; ++k) Cn[size_t(gch[i]) * (kConv - 1) + k] = cst[i][k];
            }
          }  // tokens
            {
                auto* S4 = reinterpret_cast<sycl::vec<float, 4>*>(S);
                #pragma unroll
                for (int q4 = 0; q4 < COLS / 4; ++q4)
                    S4[q4] = sycl::vec<float, 4>(s[q4 * 4 + 0], s[q4 * 4 + 1], s[q4 * 4 + 2], s[q4 * 4 + 3]);
            }
            #pragma unroll
            for (int i = 0; i < CPI; ++i)
                if (gch[i] >= 0)
                    #pragma unroll
                    for (int k = 0; k < 3; ++k) conv_state[size_t(gch[i]) * (kConv - 1) + k] = cst[i][k];
        });
    });
}
}  // namespace detail

template <int NH = gdp::kHeads>
inline sycl::event gdp_decode(sycl::queue& q, const float* proj0, float* state, float* conv_state, const gdp::SmallParams p,
                              float* out0, const std::vector<sycl::event>& deps = {}, int T = 1,
                              int ld_proj = gdp::Layout<NH>::kProjRows, int ld_out = gdp::Layout<NH>::kGate,
                              float* snap_state = nullptr, float* snap_conv = nullptr, const int32_t* tree_parent = nullptr) {
    if (T == 1 && !snap_state) return detail::gdp_decode_impl<1, NH>(q, proj0, state, conv_state, p, out0, deps, 1, ld_proj, ld_out);
    if (T == 4 && !tree_parent)
        return detail::gdp_decode_impl<4, NH>(q, proj0, state, conv_state, p, out0, deps, 4, ld_proj, ld_out, nullptr, snap_state, snap_conv, nullptr);
    return detail::gdp_decode_impl<0, NH>(q, proj0, state, conv_state, p, out0, deps, T, ld_proj, ld_out, nullptr, snap_state, snap_conv, tree_parent);
}

template <int NH = gdp::kHeads>
inline sycl::event gdp_decode_batch(sycl::queue& q, const float* proj0, float* state0, float* conv0, const gdp::SmallParams p,
                                    float* out0, int M, const int32_t* rslot, int ld_proj = gdp::Layout<NH>::kProjRows,
                                    int ld_out = gdp::Layout<NH>::kGate) {
    return detail::gdp_decode_impl<1, NH>(q, proj0, state0, conv0, p, out0, {}, M, ld_proj, ld_out, rslot);
}

}  // namespace nemo::kernels
