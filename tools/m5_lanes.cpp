// Can one card run a chain of small dependent kernels alongside big expert kernels? Serial graph vs two in-order queues in one graph
// joined once per layer (events), 24 layers.
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/sycl.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>
#include "kernels/gemm_fast_esimd.hpp"
namespace k = nemo::kernels; namespace sexp = sycl::ext::oneapi::experimental;
using clk = std::chrono::steady_clock;
int main() {
    auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    sycl::context ctx(devs[0]);
    sycl::queue q(ctx, devs[0], {sycl::property::queue::in_order{}}), q2(ctx, devs[0], {sycl::property::queue::in_order{}});
    const int L = 24, K = 3072, NB = 8192, NS = 2048; const size_t pool_b = size_t(L) * (NB + 2 * NS) * K;
    int8_t* pool = sycl::malloc_device<int8_t>(pool_b, q); uint16_t* dp = sycl::malloc_device<uint16_t>(pool_b / 32, q); q.memset(pool, 1, pool_b); q.memset(dp, 0x11, pool_b / 16);
    float* x = sycl::malloc_device<float>(16 * K, q); q.fill(x, 0.5f, 16 * K); float* yb = sycl::malloc_device<float>(16 * NB, q); float* ys = sycl::malloc_device<float>(16 * NS, q); float* sm = sycl::malloc_device<float>(16 * K, q); q.memset(sm, 0, 64 * K);
    k::ActQ8 a = k::ActQ8::alloc(q, 16, K); k::quantize_act_q8(q, x, K, 4, K, a).wait();
    auto big = [&](sycl::queue& Q, int l) { const size_t o = size_t(l) * (NB + 2 * NS) * K; return k::gemm_w8a8_fast<1, 8, 1, 0, 2>(Q, pool + o, dp + o / 32, a, yb, NB, NB); };
    auto med = [&](sycl::queue& Q, int l, int i) { const size_t o = (size_t(l) * (NB + 2 * NS) + NB + i * NS) * K; return k::gemm_w8a8_fast<1, 8, 1, 0, 2>(Q, pool + o, dp + o / 32, a, ys, NS, NS); };
    auto small = [&](sycl::queue& Q) { return Q.parallel_for(sycl::nd_range<1>(4 * 512, 512), [=](sycl::nd_item<1> it) { const int i = int(it.get_global_id(0)); float v = sm[i]; v = sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()); sm[i] = v * 0.5f; }); };
    auto chain = [&](sycl::queue& Q, int l) { sycl::event e; for (int i = 0; i < 4; ++i) small(Q); med(Q, l, 0); small(Q); small(Q); med(Q, l, 1); for (int i = 0; i < 4; ++i) e = small(Q); return e; };
    auto time = [&](const char* nm, auto g) { double best = 1e9; for (int r = 0; r < 30; ++r) { auto t = clk::now(); q.ext_oneapi_graph(g).wait(); best = std::min(best, std::chrono::duration<double, std::micro>(clk::now() - t).count()); } std::printf("%-34s %7.1f us per layer\n", nm, best / L); std::fflush(stdout); };
    using G = sexp::command_graph<sexp::graph_state::modifiable>;
    { G g(ctx, devs[0]); g.begin_recording(q); for (int l = 0; l < L; ++l) big(q, l); g.end_recording(q); time("big alone", g.finalize()); }
    { G g(ctx, devs[0]); g.begin_recording(q); for (int l = 0; l < L; ++l) chain(q, l); g.end_recording(q); time("chain alone (10 small + 2 medium)", g.finalize()); }
    { G g(ctx, devs[0]); g.begin_recording(q); for (int l = 0; l < L; ++l) { big(q, l); chain(q, l); } g.end_recording(q); time("serial", g.finalize()); }
    { G g(ctx, devs[0]); std::vector<sycl::queue> qs{q, q2}; g.begin_recording(qs);
      for (int l = 0; l < L; ++l) { auto e1 = big(q, l); auto e2 = chain(q2, l); q.ext_oneapi_submit_barrier({e1, e2}); auto j = q2.ext_oneapi_submit_barrier({e1, e2}); (void)j; }
      g.end_recording(qs); time("two lanes, joined per layer", g.finalize()); }
    // hand-made overlap: the chain's launches go first in each layer, the big one is split in 4 and interleaved (in-order, no overlap) for reference
    // two separate graphs on two queues, joined by host per layer is not useful; instead run both queues eagerly without a graph
    { double best = 1e9; for (int r = 0; r < 10; ++r) { auto t = clk::now(); for (int l = 0; l < L; ++l) { auto e1 = big(q, l); auto e2 = chain(q2, l); q.ext_oneapi_submit_barrier({e1, e2}); q2.ext_oneapi_submit_barrier({e1, e2}); } q.wait(); q2.wait(); best = std::min(best, std::chrono::duration<double, std::micro>(clk::now() - t).count()); } std::printf("two eager queues, joined per layer  %7.1f us per layer\n", best / L); }
    { double best = 1e9; for (int r = 0; r < 10; ++r) { auto t = clk::now(); for (int l = 0; l < L; ++l) { big(q, l); chain(q2, l); } q.wait(); q2.wait(); best = std::min(best, std::chrono::duration<double, std::micro>(clk::now() - t).count()); } std::printf("two eager queues, never joined      %7.1f us per layer\n", best / L); }
    return 0;
}
