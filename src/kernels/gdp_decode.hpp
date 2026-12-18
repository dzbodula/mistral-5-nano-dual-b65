// Fused GDP decode step (one token, one layer), SYCL ND-range.
//
// One work-group per head (24), 512 work-items: item = (row i = lid/8, part = lid%8),
// each owning 16 columns of the head's FP32 state row S[i, :] (64 x 128 per head).
// Steps: causal conv1d(4)+SiLU on the head's 704 q|k|v channels (conv state
// updated in place) -> L2 norms -> decay -> 3 delta-rule updates -> readout ->
// gated RMSNorm(64) -> out[1536]. State lives in VRAM and is updated in place.
//
// Multi-token (prefill): T consecutive tokens in one launch (proj rows ld_proj apart, out rows
// ld_out apart). The state rows and each item's conv taps stay in registers across tokens;
// heads are independent, so only work-group barriers are needed. T = 1 is the decode step.
#pragma once

#include <sycl/sycl.hpp>

#include "model/gdp_layout.hpp"

namespace nemo::kernels {

namespace detail {
// TFIX > 0: compile-time token count (decode uses TFIX = 1: no loop overhead); 0 = runtime T.
// rslot != nullptr: multi-session batch, T_ rows of one token each; row j uses state slot rslot[j]
// (state0 + slot * kStateFloats, conv0 + slot * kConvStateFloats). Grid = rows x heads.
template <int TFIX, int NH>
inline sycl::event gdp_decode_impl(sycl::queue& q, const float* proj_base, float* state0, float* conv0,
                                   const gdp::SmallParams p, float* out_base, const std::vector<sycl::event>& deps, int T_,
                                   int ld_proj, int ld_out, const int32_t* rslot = nullptr) {
    const int T = TFIX > 0 ? TFIX : T_;  // batch (rslot) is always called with TFIX = 1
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

            // this item's conv channels (local c = lid, lid + 512): global index, taps, weights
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
            float* S = state + size_t(head) * kDv * kDk + size_t(row) * kDk + part * COLS;
            float s[COLS];
            #pragma unroll
            for (int d = 0; d < COLS; ++d) s[d] = S[d];
            const float a_exp = sycl::exp(p.a_log[head]);

          for (int tk = 0; tk < T; ++tk) {
            const float* proj = proj0 + size_t(tk) * ld_proj;
            float* out = out0 + size_t(tk) * ld_out;
            if (tk > 0) sycl::group_barrier(grp);  // previous token's reads of act[] are done

            // 1) conv + SiLU for this head's channels: local [0,128) q, [128,512) k (j,d), [512,704) v (j,dv)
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

            // 2) L2 norms of q and k_j (each 128 long)
            float sq[4];
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const float a = lid < kDk ? act[v * kDk + lid] : 0.f;
                sq[v] = sycl::reduce_over_group(grp, a * a, sycl::plus<float>());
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

            // 3) decay
            const float dl = proj[kOffDecay + head] + p.dt_bias[head];
            const float sp = dl > 20.f ? dl : sycl::log1p(sycl::exp(dl));
            const float alpha = sycl::exp(-a_exp * sp);
            #pragma unroll
            for (int d = 0; d < COLS; ++d) s[d] *= alpha;

            // 4) delta-rule steps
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
            // 5) readout + gated RMSNorm over the head's 64 rows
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
          }  // tokens
            #pragma unroll
            for (int d = 0; d < COLS; ++d) S[d] = s[d];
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
                              int ld_proj = gdp::Layout<NH>::kProjRows, int ld_out = gdp::Layout<NH>::kGate) {
    if (T == 1) return detail::gdp_decode_impl<1, NH>(q, proj0, state, conv_state, p, out0, deps, 1, ld_proj, ld_out);
    return detail::gdp_decode_impl<0, NH>(q, proj0, state, conv_state, p, out0, deps, T, ld_proj, ld_out);
}

// Multi-session decode: M rows (one token each, proj rows ld_proj apart, out rows ld_out apart);
// row j updates the state slot rslot[j] (device array) of the slot arrays state0 / conv0.
template <int NH = gdp::kHeads>
inline sycl::event gdp_decode_batch(sycl::queue& q, const float* proj0, float* state0, float* conv0, const gdp::SmallParams p,
                                    float* out0, int M, const int32_t* rslot, int ld_proj = gdp::Layout<NH>::kProjRows,
                                    int ld_out = gdp::Layout<NH>::kGate) {
    return detail::gdp_decode_impl<1, NH>(q, proj0, state0, conv0, p, out0, {}, M, ld_proj, ld_out, rslot);
}

}  // namespace nemo::kernels
