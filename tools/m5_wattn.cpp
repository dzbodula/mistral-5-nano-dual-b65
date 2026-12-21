// Check + bench of the prompt-chunk attention (wide_attn_esimd.hpp) against sparse_mqa_decode.hpp.
#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "kernels/wide_attn_esimd.hpp"
#include "kernels/big_regs.hpp"
namespace k = nemo::kernels; using clk = std::chrono::steady_clock;
int main(int argc, char** argv) {
    const int M = argc > 1 ? std::atoi(argv[1]) : 64;
    auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    sycl::queue q(sycl::context(devs[0]), devs[0], {sycl::property::queue::in_order{}});
    std::mt19937 rng(7); std::normal_distribution<float> nd(0.f, 1.f);
    constexpr int NH = 8, D = 256;
    for (int base : {100, 1500, 2030, 8000, 16000}) {
        const int ngrid = base + M, pages = (ngrid + 63) / 64;
        std::vector<uint8_t> pool(size_t(pages) * k::KvView::kLayerBytes);
        std::vector<int32_t> table(pages); for (int i = 0; i < pages; ++i) table[i] = (i * 7) % pages; 
        if (pages % 7 == 0) for (int i = 0; i < pages; ++i) table[i] = pages - 1 - i;
        for (int p = 0; p < pages; ++p) {
            uint8_t* r = pool.data() + size_t(p) * k::KvView::kLayerBytes;
            for (size_t i = 0; i < k::KvView::kSOff; ++i) { uint8_t v = uint8_t(rng()); if ((v & 0x7F) == 0x7F) v ^= 1; if ((v & 0x78) > 0x70) v &= 0x8F; r[i] = v; }
            float* s = reinterpret_cast<float*>(r + k::KvView::kSOff);
            for (int i = 0; i < 192; ++i) s[i] = (i < 64 ? 0.02f : 0.01f) * (1.f + 0.3f * std::fabs(nd(rng)));
        }
        uint8_t* dp = sycl::malloc_device<uint8_t>(pool.size(), q); int32_t* dt = sycl::malloc_device<int32_t>(pages, q);
        q.memcpy(dp, pool.data(), pool.size()); q.memcpy(dt, table.data(), pages * 4).wait();
        k::KvView kv; kv.pool = dp; kv.table = dt; kv.page_bytes = k::KvView::kLayerBytes; kv.layer_off = 0;
        auto up = [&](size_t n, float sc, bool pos) { std::vector<float> v(n); for (auto& x : v) { x = nd(rng) * sc; if (pos) x = std::fabs(x); } float* d = sycl::malloc_device<float>(n, q); q.memcpy(d, v.data(), n * 4).wait(); return d; };
        float *qv = up(size_t(M) * NH * D, 0.5f, false), *qi = up(size_t(M) * 512, 1.f, false), *wi = up(size_t(M) * 4, 1.f, true);
        std::vector<int32_t> nr(M); for (int j = 0; j < M; ++j) nr[j] = base + 1 + j;
        int32_t* nrow = sycl::malloc_device<int32_t>(M, q); q.memcpy(nrow, nr.data(), M * 4).wait();
        k::MqaScratch a = k::MqaScratch::alloc(q, ngrid, M, size_t(M) * ngrid), b = k::MqaScratch::alloc(q, ngrid, M, size_t(M) * ngrid);
        a.nrow = b.nrow = nrow; const k::mqa::RowN rn{nullptr, nrow}; const bool sparse = ngrid > k::mqa::kTopK;
        float *oa = sycl::malloc_device<float>(size_t(M) * NH * D, q), *ob = sycl::malloc_device<float>(size_t(M) * NH * D, q);
        auto time = [&](auto f) { double best = 1e9; for (int r = 0; r < 5; ++r) { q.wait(); auto t = clk::now(); f(); q.wait(); best = std::min(best, std::chrono::duration<double, std::micro>(clk::now() - t).count()); } return best; };
        auto cmp = [&](const float* x, const float* y, size_t n, auto keep) { std::vector<float> u(n), v(n); q.memcpy(u.data(), x, n * 4); q.memcpy(v.data(), y, n * 4).wait(); double e = 0, s = 0, mx = 0; for (size_t i = 0; i < n; ++i) if (keep(i)) { const double d = double(u[i]) - v[i]; e += d * d; s += double(u[i]) * u[i]; mx = std::max(mx, std::fabs(d)); } std::printf(" rel %.1e max %.1e", std::sqrt(e / s), mx); };
        std::printf("base %5d:", base);
        const int32_t *ra = nullptr, *rb = nullptr;
        if (sparse) {
            const double t0 = time([&] { k::indexer_scores(q, qi, wi, kv, rn, ngrid, a.scores, {}, M, 512); }), t1 = time([&] { k::indexer_scores_wide(q, qi, wi, kv, ngrid, b.scores, M); });
            std::printf(" index %.0f -> %.0f us", t0, t1); cmp(a.scores, b.scores, size_t(M) * ngrid, [&](size_t i) { return int(i % ngrid) < nr[i / ngrid] && nr[i / ngrid] > 2048; });
            std::printf(" | topk %.0f us", time([&] { k::topk_select(q, a, ngrid, {}, M); })); k::topk_select(q, b, ngrid, {}, M).wait();
            std::vector<int32_t> u(size_t(M) * 2048), v(u.size()); q.memcpy(u.data(), a.rows, u.size() * 4); q.memcpy(v.data(), b.rows, v.size() * 4).wait();
            long miss = 0, tot = 0; for (int j = 0; j < M; ++j) if (nr[j] > 2048) { size_t x = 0, y = 0; tot += 2048; while (x < 2048) { while (y < 2048 && v[j * 2048 + y] < u[j * 2048 + x]) ++y; if (y >= 2048 || v[j * 2048 + y] != u[j * 2048 + x]) ++miss; ++x; } }
            std::printf(" rows differ %ld of %ld", miss, tot);
            ra = rb = a.rows;
        }
        const double t2 = time([&] { k::mqa_partial<NH>(q, qv, kv, ra, rn, ngrid, a.part_o, a.part_ml, {}, M, NH * D); }), t3 = time([&] { k::mqa_partial_big(q, qv, kv, rb, nrow, ngrid, b.part_o, b.part_ml, M, NH * D); });
        const double t4 = time([&] { k::mqa_combine<NH>(q, a.part_o, a.part_ml, rn, oa, {}, M, NH * D); }), t5 = time([&] { k::mqa_combine_wide(q, b.part_o, b.part_ml, nrow, ob, M, NH * D); });
        std::printf(" | core %.0f -> %.0f us, combine %.0f -> %.0f us", t2, t3, t4, t5); cmp(oa, ob, size_t(M) * NH * D, [](size_t) { return true; });
        std::printf("\n"); std::fflush(stdout);
        for (void* p : {(void*)dp, (void*)dt, (void*)qv, (void*)qi, (void*)wi, (void*)nrow, (void*)oa, (void*)ob}) sycl::free(p, q);
        a.free(q); b.free(q);
    }
    return 0;
}
