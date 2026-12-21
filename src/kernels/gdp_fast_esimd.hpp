// GDP mixer step for T consecutive tokens (one layer, NH heads on this card) with a replay log instead of rollback snapshots.
//
// A token changes the head state S [64][128] by S = alpha * S, then three rank-1 terms S += coef_j (x) k_j. The kernel stores
// (alpha, coef, k) per token and leaves the base state alone; the next step first replays the *apply tokens that were accepted
// (the same operations in the same order, so the same bits), stores the new base, and goes on. The causal-conv inputs work the
// same way: xlog rows 0..2 are the base history, rows 3.. the step's inputs, and the next history starts at row *apply.
// So a rejected draft costs nothing: no per-token state snapshots (1.2 MB of writes per layer and step) and no copies back.
#pragma once
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#include "kernels/small_fast_esimd.hpp"
#include "model/gdp_layout.hpp"

namespace nemo::kernels {

constexpr int kGdpLogTok = 16, kGdpLogFloats = 640;  // per head and token: alpha @0, coef [3][64] @64, k [3][128] @256
template <int NH> constexpr size_t gdp_ulog_floats() { return size_t(NH) * kGdpLogTok * kGdpLogFloats; }
template <int NH> constexpr size_t gdp_xlog_floats() { return size_t(3 + kGdpLogTok) * gdp::Layout<NH>::kConvChannels; }

template <int NH, int TMAX>
sycl::event gdp_step_impl(sycl::queue& q, const float* proj, float* state, float* xlog, float* ulog, const int32_t* apply, const gdp::SmallParams p,
                          float* out, int T, int ld_proj, int ld_out, int8_t* qo, float* so) {
    namespace esimd = sycl::ext::intel::esimd;
    using Lay = gdp::Layout<NH>;
    constexpr int WG = 32, R = gdp::kDv / WG, DK = gdp::kDk, C = Lay::kConvChannels;  // 2 state rows per thread
    constexpr int CH = TMAX <= 6 ? 64 : 32;                                            // conv channels in registers at a time
    constexpr int SLM_TOK = 704, SLM_RN = SLM_TOK * TMAX, SLM_SQ = SLM_RN + 4 * TMAX, SLM_OV = SLM_SQ + WG * TMAX;  // q[128] k[3][128] v[3][64]; norms of q, k; partial sums; outputs
    return q.parallel_for(sycl::nd_range<1>(size_t(NH) * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<(SLM_OV + gdp::kDv * TMAX) * sizeof(float)>();
        const int head = int(it.get_group(0)), lid = int(it.get_local_id(0));
        constexpr auto AL = esimd::properties{esimd::alignment<16>};
        float* U = ulog + size_t(head) * kGdpLogTok * kGdpLogFloats;
        float* S0 = state + size_t(head) * gdp::kDv * DK + size_t(lid) * R * DK;
        esimd::simd<float, DK> s[R];
#pragma unroll
        for (int r = 0; r < R; ++r) s[r] = esimd::block_load<float, DK>(S0 + r * DK, AL);
        // per-token scalars of this head, all requested before anything waits
        esimd::simd<float, 3> bt[TMAX];
        esimd::simd<float, 1> dt[TMAX];
        esimd::simd<float, R> gt[TMAX];
#pragma unroll
        for (int t = 0; t < TMAX; ++t) {
            const float* P = proj + size_t(t < T ? t : 0) * ld_proj;
            constexpr auto A4 = esimd::properties{esimd::alignment<4>};
            bt[t] = esimd::block_load<float, 3>(P + Lay::kOffBeta + head * gdp::kSteps, A4);
            dt[t] = esimd::block_load<float, 1>(P + Lay::kOffDecay + head, A4);
            gt[t] = esimd::block_load<float, R>(P + Lay::kOffGate + head * gdp::kDv + lid * R, AL);
        }
        esimd::simd<float, 1> al = esimd::block_load<float, 1>(p.a_log + head, esimd::properties{esimd::alignment<4>});
        esimd::simd<float, 1> db = esimd::block_load<float, 1>(p.dt_bias + head, esimd::properties{esimd::alignment<4>});
        esimd::simd<float, R> on = esimd::block_load<float, R>(p.o_norm + head * gdp::kDv + lid * R, AL);
        const int na = *apply;
        if (lid < na)  // warm L1 with the replay log, one token per thread
#pragma unroll
            for (int i = 0; i < 5; ++i)
                esimd::prefetch<uint64_t, 64>(reinterpret_cast<const uint64_t*>(U + size_t(lid) * kGdpLogFloats + i * 128), esimd::properties{esimd::alignment<64>, esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>});

        // causal conv + SiLU (+ L2 norm for q and k): threads 0..3 take q, k0, k1, k2; 4..6 the three v
        if (lid < 7) {
            const bool qk = lid < 4;
            const int j = qk ? lid - 1 : lid - 4;
            const int gc0 = lid == 0 ? head * DK : (qk ? Lay::kOffK + (head * gdp::kSteps + j) * DK : Lay::kOffV + (head * gdp::kSteps + j) * gdp::kDv);
            const int so = lid == 0 ? 0 : (qk ? DK * (1 + j) : 512 + j * 64);
            esimd::simd<float, TMAX> sq = 0.f;
            for (int c = 0; c < (qk ? 128 : 64); c += CH) {
                const int gc = gc0 + c;
                esimd::simd<float, CH> X[3 + TMAX];
#pragma unroll
                for (int i = 0; i < 3; ++i) X[i] = esimd::block_load<float, CH>(xlog + size_t(na + i) * C + gc, AL);
#pragma unroll
                for (int t = 0; t < TMAX; ++t) X[3 + t] = esimd::block_load<float, CH>(proj + size_t(t < T ? t : 0) * ld_proj + gc, AL);
                esimd::simd<float, CH * 4> w = esimd::block_load<float, CH * 4>(p.conv_w + size_t(gc) * gdp::kConv, AL);
#pragma unroll
                for (int t = 0; t < TMAX; ++t) {
                    esimd::simd<float, CH> y = w.template select<CH, 4>(0) * X[t];
                    y += w.template select<CH, 4>(1) * X[t + 1];
                    y += w.template select<CH, 4>(2) * X[t + 2];
                    y += w.template select<CH, 4>(3) * X[t + 3];
                    esimd::simd<float, CH> a = y / (1.f + esimd::exp(esimd::simd<float, CH>(-y)));
                    if (qk) sq[t] += esimd::reduce<float>(esimd::simd<float, CH>(a * a), std::plus<>());
                    esimd::slm_block_store<float, CH>(uint32_t((t * SLM_TOK + so + c) * 4), a);
                }
#pragma unroll
                for (int i = 0; i < 3; ++i) esimd::block_store<float, CH>(xlog + size_t(i) * C + gc, X[i], AL);
#pragma unroll
                for (int t = 0; t < TMAX; ++t)
                    if (t < T) esimd::block_store<float, CH>(xlog + size_t(3 + t) * C + gc, X[3 + t], AL);
            }
            if (qk) {
                esimd::simd<float, TMAX> rn = esimd::rsqrt(esimd::simd<float, TMAX>(sq + gdp::kL2Eps));
                if (lid == 0) rn *= gdp::kQScale;
#pragma unroll
                for (int t = 0; t < TMAX; ++t) esimd::slm_scalar_store<float>(uint32_t((SLM_RN + t * 4 + lid) * 4), float(rn[t]));
            }
        }

        // replay the accepted tokens of the previous step into the base state
        for (int a = 0; a < na; ++a) {
            const float* L = U + size_t(a) * kGdpLogFloats;
            const float alpha = L[0];
#pragma unroll
            for (int r = 0; r < R; ++r) s[r] *= alpha;
#pragma unroll
            for (int j = 0; j < gdp::kSteps; ++j) {
                esimd::simd<float, DK> k = esimd::block_load<float, DK>(L + 256 + j * DK, AL);
                esimd::simd<float, R> cf = esimd::block_load<float, R>(L + 64 + j * 64 + lid * R, AL);
#pragma unroll
                for (int r = 0; r < R; ++r) s[r] += float(cf[r]) * k;
            }
        }
        if (na > 0)
#pragma unroll
            for (int r = 0; r < R; ++r) esimd::block_store<float, DK>(S0 + r * DK, s[r], AL);
        esimd::simd<float, TMAX> alphas;
#pragma unroll
        for (int t = 0; t < TMAX; ++t) {
            const float dl = float(dt[t][0]) + float(db[0]);
            const float ed = esimd::exp(esimd::simd<float, 1>(dl < 20.f ? dl : 20.f))[0];
            const float lp = ed < 0.02f ? ed * (1.f - ed * (0.5f - ed * (1.f / 3.f - ed * 0.25f))) : float(esimd::log(esimd::simd<float, 1>(1.f + ed))[0]);  // log1p
            alphas[t] = esimd::exp(esimd::simd<float, 1>(-float(esimd::exp(al)[0]) * (dl > 20.f ? dl : lp)))[0];
            bt[t] = 1.f / (1.f + esimd::exp(esimd::simd<float, 3>(-bt[t])));
            gt[t] = gt[t] / (1.f + esimd::exp(esimd::simd<float, R>(-gt[t])));
        }
        esimd::barrier();

        esimd::simd<float, R> o[TMAX];
#pragma unroll
        for (int t = 0; t < TMAX; ++t) {
            if (t >= T) continue;
            const float alpha = alphas[t];
            esimd::simd<float, 4> rn = esimd::slm_block_load<float, 4>(uint32_t((SLM_RN + t * 4) * 4));
            float* L = U + size_t(t) * kGdpLogFloats;
            if (lid == 0) L[0] = alpha;
#pragma unroll
            for (int r = 0; r < R; ++r) s[r] *= alpha;
#pragma unroll
            for (int j = 0; j < gdp::kSteps; ++j) {
                esimd::simd<float, DK> k = esimd::slm_block_load<float, DK>(uint32_t((t * SLM_TOK + DK * (1 + j)) * 4));
                k *= float(rn[1 + j]);
                esimd::simd<float, R> v = esimd::slm_block_load<float, R>(uint32_t((t * SLM_TOK + 512 + j * 64 + lid * R) * 4));
                const float beta = bt[t][j];
                esimd::simd<float, R> cf;
#pragma unroll
                for (int r = 0; r < R; ++r) cf[r] = beta * (float(v[r]) - esimd::reduce<float>(esimd::simd<float, DK>(s[r] * k), std::plus<>()));
#pragma unroll
                for (int r = 0; r < R; ++r) s[r] += float(cf[r]) * k;
                esimd::block_store<float, R>(L + 64 + j * 64 + lid * R, cf, AL);
                if (lid == 1 + j) esimd::block_store<float, DK>(L + 256 + j * DK, k, AL);
            }
            esimd::simd<float, DK> qv = esimd::slm_block_load<float, DK>(uint32_t(t * SLM_TOK * 4));
            qv *= float(rn[0]);
#pragma unroll
            for (int r = 0; r < R; ++r) o[t][r] = esimd::reduce<float>(esimd::simd<float, DK>(s[r] * qv), std::plus<>());
            o[t] *= gt[t];
            if (qo) esimd::slm_block_store<float, R>(uint32_t((SLM_OV + t * gdp::kDv + lid * R) * 4), o[t], esimd::properties{esimd::alignment<4>});
            else esimd::slm_scalar_store<float>(uint32_t((SLM_SQ + t * WG + lid) * 4), esimd::reduce<float>(esimd::simd<float, R>(o[t] * o[t]), std::plus<>()));
        }
        esimd::barrier();
        if (qo) {  // one thread per token: normalize the head's 64 outputs and store them as the int8 activations of the output matrix
            if (lid < T) {
                esimd::simd<float, 64> v = esimd::slm_block_load<float, 64>(uint32_t((SLM_OV + lid * gdp::kDv) * 4));
                esimd::simd<float, 64> nw = esimd::block_load<float, 64>(p.o_norm + head * gdp::kDv, AL);
                const float ms = esimd::reduce<float>(esimd::simd<float, 64>(v * v), std::plus<>());
                const float rn = esimd::rsqrt(esimd::simd<float, 1>(ms / gdp::kDv + gdp::kNormEps))[0];
                q8_put64(esimd::simd<float, 64>(v * rn * nw), qo, so, head * gdp::kDv, lid);
            }
            return;
        }
#pragma unroll
        for (int t = 0; t < TMAX; ++t) {
            if (t >= T) continue;
            const float ms = esimd::reduce<float>(esimd::slm_block_load<float, WG>(uint32_t((SLM_SQ + t * WG) * 4)), std::plus<>());
            const float rn = esimd::rsqrt(esimd::simd<float, 1>(ms / gdp::kDv + gdp::kNormEps))[0];
            esimd::block_store<float, R>(out + size_t(t) * ld_out + head * gdp::kDv + lid * R, esimd::simd<float, R>(o[t] * rn * on), AL);
        }
    });
}

template <int NH>
sycl::event gdp_step(sycl::queue& q, const float* proj, float* state, float* xlog, float* ulog, const int32_t* apply, const gdp::SmallParams p, float* out, int T,
                     int ld_proj = gdp::Layout<NH>::kProjRows, int ld_out = gdp::Layout<NH>::kGate, ActQ8* aq = nullptr) {
    int8_t* qo = aq ? aq->q : nullptr;
    float* so = aq ? aq->s : nullptr;
    if (aq) q8_desc(*aq, T, gdp::Layout<NH>::kGate);
    if (T <= 1) return gdp_step_impl<NH, 1>(q, proj, state, xlog, ulog, apply, p, out, T, ld_proj, ld_out, qo, so);
    if (T <= 4) return gdp_step_impl<NH, 4>(q, proj, state, xlog, ulog, apply, p, out, T, ld_proj, ld_out, qo, so);
    if (T <= 6) return gdp_step_impl<NH, 6>(q, proj, state, xlog, ulog, apply, p, out, T, ld_proj, ld_out, qo, so);
    return gdp_step_impl<NH, 16>(q, proj, state, xlog, ulog, apply, p, out, T, ld_proj, ld_out, qo, so);
}

}  // namespace nemo::kernels
