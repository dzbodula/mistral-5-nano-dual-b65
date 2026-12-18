// Launch-overhead microbenchmark: a chain of N small dependent kernels, submitted
// (a) out-of-order queue with event deps, (b) in-order queue, (c) in-order queue with
// profiling off, (d) SYCL graph replay of the chain. Reports us per kernel.
#include <sycl/sycl.hpp>

#include <chrono>
#include <cstdio>
#include <vector>

namespace sexp = sycl::ext::oneapi::experimental;

static void kern(sycl::queue& q, float* buf, int i, std::vector<sycl::event> deps = {}, sycl::event* out = nullptr) {
    auto e = q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>(3072, 256), [=](sycl::nd_item<1> it) {
            const size_t g = it.get_global_id(0);
            buf[g] = buf[g] * 0.999f + float(i);
        });
    });
    if (out) *out = e;
}

template <class F>
static double time_us(F&& f, int reps) {
    f();  // warm
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) f();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}

int main() {
    constexpr int N = 300, REPS = 10;
    sycl::device dev{sycl::gpu_selector_v};
    std::printf("device: %s, chain of %d dependent kernels (3072 work-items each)\n",
                dev.get_info<sycl::info::device::name>().c_str(), N);
    {
        sycl::queue q(dev, sycl::property::queue::enable_profiling{});
        float* b = sycl::malloc_device<float>(3072, q);
        q.memset(b, 0, 3072 * 4).wait();
        const double t = time_us([&] {
            sycl::event e;
            kern(q, b, 0, {}, &e);
            for (int i = 1; i < N; ++i) kern(q, b, i, {e}, &e);
            e.wait();
        }, REPS);
        std::printf("  out-of-order + event deps + profiling : %7.2f us/kernel\n", t / N);
        sycl::free(b, q);
    }
    {
        sycl::queue q(dev, sycl::property::queue::in_order{});
        float* b = sycl::malloc_device<float>(3072, q);
        q.memset(b, 0, 3072 * 4).wait();
        const double t = time_us([&] {
            for (int i = 0; i < N; ++i) kern(q, b, i);
            q.wait();
        }, REPS);
        std::printf("  in-order                              : %7.2f us/kernel\n", t / N);
        // graph
        sexp::command_graph<sexp::graph_state::modifiable> g(q.get_context(), dev);
        g.begin_recording(q);
        for (int i = 0; i < N; ++i) kern(q, b, i);
        g.end_recording(q);
        auto ge = g.finalize();
        const double tg = time_us([&] {
            q.ext_oneapi_graph(ge);
            q.wait();
        }, REPS);
        std::printf("  in-order + SYCL graph replay          : %7.2f us/kernel\n", tg / N);
        // ESIMD-free empty kernel single round trip for reference
        const double t1 = time_us([&] {
            kern(q, b, 0);
            q.wait();
        }, 50);
        std::printf("  single kernel submit+wait round trip  : %7.2f us\n", t1);
        sycl::free(b, q);
    }
    return 0;
}
