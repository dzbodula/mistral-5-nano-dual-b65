// FP32/FP64 CPU reference for one GDP decode step (one token, one layer).
// Mirrors vLLM gdp_recur.py + RMSNormGated(norm_before_gate=False) + causal conv1d.
#pragma once

#include <cmath>
#include <vector>

#include "model/gdp_layout.hpp"

namespace nemo::ref {

struct GdpHostParams {
    std::vector<float> conv_w;  // [16896*4]
    std::vector<float> a_log, dt_bias, o_norm;
};

inline float silu(float x) { return x / (1.f + std::exp(-x)); }
inline float softplus(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

// proj: fused projection output [18528]; state [24][64][128]; conv_state [16896][3]
// (oldest first); out: [1536] gated-normed mixer output (input of wo).
inline void gdp_step(const GdpHostParams& p, const float* proj, float* state, float* conv_state, float* out) {
    using namespace nemo::gdp;
    // Causal conv over q|k|v channels, then SiLU; shift the conv state.
    std::vector<float> act(kConvChannels);
    for (int c = 0; c < kConvChannels; ++c) {
        float* cs = conv_state + c * (kConv - 1);
        const float* w = p.conv_w.data() + c * kConv;
        const float x = proj[c];
        double y = double(w[0]) * cs[0] + double(w[1]) * cs[1] + double(w[2]) * cs[2] + double(w[3]) * x;
        cs[0] = cs[1];
        cs[1] = cs[2];
        cs[2] = x;
        act[c] = silu(float(y));
    }
    for (int h = 0; h < kHeads; ++h) {
        // L2-normalized query (with output scale) and keys.
        float q[kDk], k[kSteps][kDk], v[kSteps][kDv];
        double ss = 0;
        for (int d = 0; d < kDk; ++d) ss += double(act[kOffQ + h * kDk + d]) * act[kOffQ + h * kDk + d];
        const float qn = float(1.0 / std::sqrt(ss + kL2Eps)) * kQScale;
        for (int d = 0; d < kDk; ++d) q[d] = act[kOffQ + h * kDk + d] * qn;
        for (int j = 0; j < kSteps; ++j) {
            const float* kr = act.data() + kOffK + (h * kSteps + j) * kDk;
            double s2 = 0;
            for (int d = 0; d < kDk; ++d) s2 += double(kr[d]) * kr[d];
            const float kn = float(1.0 / std::sqrt(s2 + kL2Eps));
            for (int d = 0; d < kDk; ++d) k[j][d] = kr[d] * kn;
            const float* vr = act.data() + kOffV + (h * kSteps + j) * kDv;
            for (int i = 0; i < kDv; ++i) v[j][i] = vr[i];
        }
        const float g = -std::exp(p.a_log[h]) * softplus(proj[kOffDecay + h] + p.dt_bias[h]);
        const float alpha = std::exp(g);
        float* S = state + size_t(h) * kDv * kDk;
        for (int i = 0; i < kDv * kDk; ++i) S[i] *= alpha;
        for (int j = 0; j < kSteps; ++j) {
            const float beta = sigmoid(proj[kOffBeta + h * kSteps + j]);
            for (int i = 0; i < kDv; ++i) {
                double u = 0;
                for (int d = 0; d < kDk; ++d) u += double(S[i * kDk + d]) * k[j][d];
                const float coef = beta * (v[j][i] - float(u));
                for (int d = 0; d < kDk; ++d) S[i * kDk + d] += coef * k[j][d];
            }
        }
        // Readout + gated RMSNorm over this head's 64 values.
        float o[kDv];
        double ms = 0;
        for (int i = 0; i < kDv; ++i) {
            double acc = 0;
            for (int d = 0; d < kDk; ++d) acc += double(S[i * kDk + d]) * q[d];
            o[i] = float(acc) * silu(proj[kOffGate + h * kDv + i]);
            ms += double(o[i]) * o[i];
        }
        const float rn = float(1.0 / std::sqrt(ms / kDv + kNormEps));
        for (int i = 0; i < kDv; ++i) out[h * kDv + i] = o[i] * rn * p.o_norm[h * kDv + i];
    }
}

}  // namespace nemo::ref
