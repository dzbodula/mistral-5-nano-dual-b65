// Sampling support: per row, the candidate tokens whose probability (at temperature T) is at
// least pfloor x p_max, i.e. logit >= max + T ln(pfloor), at most `cap` of them (the threshold
// moves up towards the max until they fit). Written straight to pinned host memory; the host
// applies temperature / min_p / top_k / top_p and draws. Rows with T <= 0 (greedy) get n = 0.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace nemo::kernels {

inline sycl::event logit_candidates(sycl::queue& q, const float* logits0, int V, int M, const float* temp, const float* pfloor,
                                    int32_t* idx0, float* val0, int32_t* n0, int cap) {
    constexpr int WG = 1024;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> cnt(sycl::range<1>(1), h);
        h.parallel_for(sycl::nd_range<1>(size_t(M) * WG, WG), [=](sycl::nd_item<1> it) {
            const int row = int(it.get_group(0)), l = int(it.get_local_id(0));
            const float* x = logits0 + size_t(row) * V;
            const float T = temp[row];
            if (T <= 0.f) {
                if (l == 0) n0[row] = 0;
                return;
            }
            float m = -INFINITY;
            for (int i = l; i < V; i += WG) m = sycl::fmax(m, x[i]);
            m = sycl::reduce_over_group(it.get_group(), m, sycl::maximum<float>());
            float thr = m + T * sycl::log(sycl::fmax(pfloor[row], 1e-30f));
            for (int iter = 0; iter < 24; ++iter) {
                int c = 0;
                for (int i = l; i < V; i += WG) c += x[i] >= thr;
                c = sycl::reduce_over_group(it.get_group(), c, sycl::plus<int>());
                if (c <= cap) break;
                thr = thr + 0.5f * (m - thr);  // narrow the window (flat distribution / high T)
            }
            if (l == 0) cnt[0] = 0;
            sycl::group_barrier(it.get_group());
            sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> a(cnt[0]);
            int32_t* idx = idx0 + size_t(row) * cap;
            float* val = val0 + size_t(row) * cap;
            for (int i = l; i < V; i += WG)
                if (x[i] >= thr) {
                    const int s = a.fetch_add(1);
                    if (s < cap) {
                        idx[s] = i;
                        val[s] = x[i];
                    }
                }
            sycl::group_barrier(it.get_group());
            if (l == 0) n0[row] = sycl::min(cnt[0], cap);
        });
    });
}

}  // namespace nemo::kernels
