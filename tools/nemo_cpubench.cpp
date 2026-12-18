// CPU cold-expert path benchmark: top-10 MXFP4 experts per layer from a >1 GB pool
// of real experts (defeats the 64 MB L3), checked against the FP64 reference.
//   nemo_cpubench --model DIR [--pool N] [--iters N]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "cpu/cpu_moe.hpp"
#include "model/catalog.hpp"
#include "model/config.hpp"
#include "model/safetensors.hpp"
#include "ref/ref_ops.hpp"

int main(int argc, char** argv) {
    std::string model;
    int pool_n = 400, iters = 40;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--model" && i + 1 < argc) model = argv[++i];
        else if (s == "--pool" && i + 1 < argc) pool_n = std::stoi(argv[++i]);
        else if (s == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: nemo_cpubench --model DIR [--pool N] [--iters N]\n");
            return 2;
        }
    }
    try {
        if (!nemo::cpu::has_avx512()) throw std::runtime_error("AVX-512 required");
        const auto cfg = nemo::load_model_config(model + "/params.json");
        const auto ck = nemo::open_checkpoint(model);
        const auto cat = nemo::build_catalog(cfg, ck);
        const uint64_t slot = cat.expert_bytes;
        std::vector<uint8_t> pool(slot * pool_n);
        std::mt19937 rng(5);
        for (int i = 0; i < pool_n; ++i) {
            const auto& ref = cat.experts[i % cat.experts.size()][rng() % 512];
            nemo::TensorInfo span = ck.tensors[ref.tensors[0]];
            span.file_offset = ref.file_offset;
            span.nbytes = ref.bytes;
            nemo::read_tensor(ck, span, pool.data() + uint64_t(i) * slot);
        }
        constexpr int E = 10;
        std::vector<float> z(768), gate(E), y(768), scratch(E * 4096);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : z) v = nd(rng);
        for (auto& v : gate) v = 0.316f;

        // Correctness vs FP64 reference on the first 10 experts.
        std::vector<const uint8_t*> slots(E);
        for (int e = 0; e < E; ++e) slots[e] = pool.data() + uint64_t(e) * slot;
        std::vector<float> ref(768, 0.f), h(4096), t(768);
        for (int e = 0; e < E; ++e) {
            nemo::ref::gemv_mxfp4(slots[e] + 0, slots[e] + 1572864, z.data(), h.data(), 4096, 768);
            for (auto& v : h) v = nemo::ref::clamped_relu2(v);
            nemo::ref::gemv_mxfp4(slots[e] + 1671168, slots[e] + 3244032, h.data(), t.data(), 768, 4096);
            for (int i = 0; i < 768; ++i) ref[i] += gate[e] * t[i];
        }

        for (int threads : {6, 12, 24}) {
            nemo::cpu::ThreadPool tp(threads);
            for (int e = 0; e < E; ++e) slots[e] = pool.data() + uint64_t(e) * slot;  // reference experts
            nemo::cpu::experts_forward(tp, slots.data(), gate.data(), E, z.data(), y.data(), scratch.data());
            double num = 0, den = 0;
            for (int i = 0; i < 768; ++i) {
                num += (y[i] - ref[i]) * double(y[i] - ref[i]);
                den += double(ref[i]) * ref[i];
            }
            std::vector<double> ts;
            for (int it = 0; it < iters; ++it) {
                for (int e = 0; e < E; ++e) slots[e] = pool.data() + uint64_t(rng() % pool_n) * slot;
                const auto t0 = std::chrono::steady_clock::now();
                nemo::cpu::experts_forward(tp, slots.data(), gate.data(), E, z.data(), y.data(), scratch.data());
                ts.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(ts.begin(), ts.end());
            const double s = ts[ts.size() / 2];
            std::printf("CPU %2d threads: %7.1f us/layer (top-10) = %5.1f GB/s, x28 = %5.1f ms/token full-miss, rms_rel %.2e\n",
                        threads, s * 1e6, E * slot / 1e9 / s, 28 * s * 1e3, std::sqrt(num / den));
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
