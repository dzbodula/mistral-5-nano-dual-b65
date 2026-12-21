// Bench-only variants (tools/m5_wide.cpp).
#pragma once
#include "kernels/wide_prefill_esimd.hpp"
namespace nemo::kernels {
template <int G> inline auto grf_p() { return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<G>}; }
template <int RB, int TB, int THR, int GRF>
sycl::event gemm_var(sycl::queue& q, const int8_t* qs, const uint16_t* dT, const ActQ8& a, float* y, int ldy, int N) {
    namespace esimd = sycl::ext::intel::esimd; namespace xmx = sycl::ext::intel::esimd::xmx; namespace xes = sycl::ext::intel::experimental::esimd;
    constexpr int ROWS = RB * 8;
    const int K = a.K, KB = K / 32, M = a.M, Mpad = a.Mpad, TT = Mpad / 16, Np = scales_pad(N);
    const int rt = (N + ROWS - 1) / ROWS, tg = TT / TB, rs = std::max(1, THR / tg);
    const int8_t* xq = a.q; const float* xs = a.s;
    return q.parallel_for(sycl::nd_range<1>(size_t((rt + rs - 1) / rs) * rs * tg, size_t(rs) * tg), grf_p<GRF>(), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int l = int(it.get_local_id(0)), r_tile = int(it.get_group(0)) * rs + l / tg, t0 = (l % tg) * TB;
        if (r_tile >= rt) return;
        const int r0 = r_tile * ROWS;
        esimd::simd<float, 128> acc[RB][TB];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb)
#pragma unroll
            for (int tb = 0; tb < TB; ++tb) acc[rb][tb] = 0.f;
        for (int kb = 0; kb < KB; ++kb) {
            esimd::simd<int8_t, ROWS * 32> W;
            if constexpr (ROWS <= 32) W = esimd::load_2d<int8_t, 32, ROWS>(qs, unsigned(K - 1), unsigned(Np - 1), unsigned(K - 1), kb * 32, r0);
            else {
                W.template select<1024, 1>(0) = esimd::load_2d<int8_t, 32, 32>(qs, unsigned(K - 1), unsigned(Np - 1), unsigned(K - 1), kb * 32, r0);
                W.template select<1024, 1>(1024) = esimd::load_2d<int8_t, 32, 32>(qs, unsigned(K - 1), unsigned(Np - 1), unsigned(K - 1), kb * 32, r0 + 32);
            }
            esimd::simd<int8_t, 512> b[TB];
#pragma unroll
            for (int tb = 0; tb < TB; ++tb) b[tb] = esimd::block_load<int8_t, 512>(xq + (size_t(kb) * TT + t0 + tb) * 512, esimd::properties{esimd::alignment<64>});
            esimd::simd<float, TB * 16> sx = esimd::block_load<float, TB * 16>(xs + size_t(kb) * Mpad + t0 * 16, esimd::properties{esimd::alignment<64>});
            esimd::simd<sycl::half, ROWS> swh = esimd::block_load<sycl::half, ROWS>(reinterpret_cast<const sycl::half*>(dT) + size_t(kb) * Np + r0, esimd::properties{esimd::alignment<8>});
            esimd::simd<float, ROWS> sw = swh;
#pragma unroll
            for (int rb = 0; rb < RB; ++rb)
#pragma unroll
                for (int tb = 0; tb < TB; ++tb) {
                    esimd::simd<float, 128> cf = xmx::dpas<8, 8, int32_t>(b[tb], esimd::simd<int8_t, 256>(W.template select<256, 1>(rb * 256)));
                    esimd::simd<float, 16> s16 = sx.template select<16, 1>(tb * 16);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        esimd::simd<float, 16> sr = s16 * float(sw[rb * 8 + r]);
                        acc[rb][tb].template select<16, 1>(r * 16) += cf.template select<16, 1>(r * 16) * sr;
                    }
                }
        }
#pragma unroll
        for (int tb = 0; tb < TB; ++tb)
            for (int t = 0; t < 16; ++t) {
                const int tok = (t0 + tb) * 16 + t;
                if (tok >= M) break;
                esimd::simd<float, ROWS> o;
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) o.template select<8, 1>(rb * 8) = acc[rb][tb].template select<8, 16>(t);
                float* dst = y + size_t(tok) * ldy + r0;
                if (r0 + ROWS <= N) esimd::block_store<float, ROWS>(dst, o, esimd::properties{esimd::alignment<4>});
                else for (int r = 0; r < ROWS && r0 + r < N; ++r) dst[r] = o[r];
            }
    });
}
template <int NH, int R, int TB, int WG, int GRF>
sycl::event scan_var(sycl::queue& q, float* state, const WideGdp& w, int T) {
    namespace esimd = sycl::ext::intel::esimd;
    constexpr int DK = gdp::kDk, TPH = gdp::kDv / R;
    const int P = w.P; const float *qkv = w.qkv, *sc0 = w.sc; float* o0 = w.o;
    return q.parallel_for(sycl::nd_range<1>(size_t(NH) * TPH, WG), grf_p<GRF>(), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        constexpr auto AL = esimd::properties{esimd::alignment<16>}; constexpr auto A4 = esimd::properties{esimd::alignment<4>};
        const int g = int(it.get_global_id(0)), head = g / TPH, row = (g % TPH) * R;
        float* S0 = state + (size_t(head) * gdp::kDv + row) * DK;
        esimd::simd<float, DK> s[R];
#pragma unroll
        for (int r = 0; r < R; ++r) s[r] = esimd::block_load<float, DK>(S0 + r * DK, AL);
        for (int t0 = 0; t0 < T; t0 += TB) {
            const float* X = qkv + (size_t(head) * P + t0) * WideGdp::kQkv;
            esimd::simd<float, DK * 4> v[TB]; esimd::simd<float, R> vj[TB][3];
#pragma unroll
            for (int t = 0; t < TB; ++t) {
#pragma unroll
                for (int j = 0; j < 4; ++j) v[t].template select<DK, 1>(j * DK) = esimd::block_load<float, DK>(X + t * WideGdp::kQkv + j * DK, AL);
#pragma unroll
                for (int j = 0; j < 3; ++j) vj[t][j] = esimd::block_load<float, R>(X + t * WideGdp::kQkv + 512 + j * 64 + row, A4);
            }
            esimd::simd<float, TB * 8> sc = esimd::block_load<float, TB * 8>(sc0 + (size_t(head) * P + t0) * WideGdp::kSc, AL);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (t0 + t >= T) break;
                const float alpha = sc[t * 8 + 3];
#pragma unroll
                for (int r = 0; r < R; ++r) s[r] *= alpha;
#pragma unroll
                for (int j = 0; j < gdp::kSteps; ++j) {
                    const float rn = sc[t * 8 + 5 + j], beta = sc[t * 8 + j];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        esimd::simd<float, 64> d = s[r].template select<64, 1>(0) * v[t].template select<64, 1>((1 + j) * DK);
                        d += s[r].template select<64, 1>(64) * v[t].template select<64, 1>((1 + j) * DK + 64);
                        const float cf = beta * (float(vj[t][j][r]) - rn * esimd::reduce<float>(d, std::plus<>())) * rn;
                        s[r] += cf * v[t].template select<DK, 1>((1 + j) * DK);
                    }
                }
                esimd::simd<float, R> o;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    esimd::simd<float, 64> d = s[r].template select<64, 1>(0) * v[t].template select<64, 1>(0);
                    d += s[r].template select<64, 1>(64) * v[t].template select<64, 1>(64);
                    o[r] = float(sc[t * 8 + 4]) * esimd::reduce<float>(d, std::plus<>());
                }
                esimd::block_store<float, R>(o0 + (size_t(head) * P + t0 + t) * 64 + row, o, A4);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) esimd::block_store<float, DK>(S0 + r * DK, s[r], AL);
    });
}
}  // namespace nemo::kernels
