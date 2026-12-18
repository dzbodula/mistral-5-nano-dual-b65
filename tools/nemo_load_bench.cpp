// Loads all routed experts into pinned host memory, verifies a sample against
// the file, then measures "full-miss token" transfers: 28 layers x 10 random
// experts copied host -> VRAM, on each GPU alone and on both GPUs at once.
//
//   nemo_load_bench --model DIR [--threads N] [--no-mtp] [--tokens N]
#include <fcntl.h>
#include <unistd.h>

#include <sycl/sycl.hpp>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "device/devices.hpp"
#include "model/catalog.hpp"
#include "model/config.hpp"
#include "model/safetensors.hpp"
#include "runtime/expert_store.hpp"

namespace {
using Clock = std::chrono::steady_clock;
double secs(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }
}  // namespace

int main(int argc, char** argv) {
    std::string model;
    int threads = 8, tokens = 20;
    bool mtp = true;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--model" && i + 1 < argc) model = argv[++i];
        else if (s == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (s == "--tokens" && i + 1 < argc) tokens = std::stoi(argv[++i]);
        else if (s == "--no-mtp") mtp = false;
        else {
            std::fprintf(stderr, "usage: nemo_load_bench --model DIR [--threads N] [--no-mtp] [--tokens N]\n");
            return 2;
        }
    }
    try {
        const auto cfg = nemo::load_model_config(model + "/params.json");
        const auto ck = nemo::open_checkpoint(model);
        const auto cat = nemo::build_catalog(cfg, ck);
        auto gpus = nemo::enumerate_gpus();
        if (gpus.empty()) throw std::runtime_error("no GPUs");
        std::vector<sycl::device> devs;
        for (auto& g : gpus) devs.push_back(g.dev);
        sycl::context ctx(devs);

        std::printf("host available before: %.1f GiB\n", nemo::host_mem_available() / double(1ull << 30));
        nemo::ExpertStore store(ctx, cat, ck, mtp);
        const auto& L = store.layout();
        std::printf("slot layout: w1@%llu w1s@%llu w2@%llu w2s@%llu (%llu B)\n", (unsigned long long)L.w1,
                    (unsigned long long)L.w1_scale, (unsigned long long)L.w2, (unsigned long long)L.w2_scale,
                    (unsigned long long)L.bytes);
        const auto st = store.load(threads);
        std::printf("pinned %d layers x %d experts = %.2f GB | malloc_host %.2f s | read %.2f s = %.2f GB/s (%d threads)\n",
                    store.layers(), store.experts_per_layer(), st.bytes / 1e9, st.alloc_seconds, st.seconds,
                    st.bytes / 1e9 / st.seconds, threads);
        std::printf("host available after: %.1f GiB\n", nemo::host_mem_available() / double(1ull << 30));

        // Verify a deterministic sample against fresh reads.
        std::mt19937 rng(1234);
        std::vector<uint8_t> buf(store.slot_bytes());
        int bad = 0;
        for (int k = 0; k < 64; ++k) {
            const int l = int(rng() % store.layers()), e = int(rng() % store.experts_per_layer());
            const auto& ref = l < int(cat.experts.size()) ? cat.experts[l][e] : cat.mtp_experts[e];
            int fd = ::open(ck.shards[ref.shard].c_str(), O_RDONLY);
            ssize_t r = ::pread(fd, buf.data(), buf.size(), off_t(ref.file_offset));
            ::close(fd);
            if (r != ssize_t(buf.size()) || std::memcmp(buf.data(), store.expert(l, e), buf.size()) != 0) ++bad;
        }
        std::printf("verify: %d/64 sampled experts mismatched\n", bad);

        // Full-miss token transfer: 28 layers x top-10 experts.
        const int per_tok = int(cat.experts.size()) * cfg.experts_per_tok;
        const uint64_t tok_bytes = uint64_t(per_tok) * store.slot_bytes();
        std::vector<sycl::queue> qs;
        std::vector<uint8_t*> dst;
        for (auto& d : devs) {
            qs.emplace_back(ctx, d, sycl::property_list{sycl::property::queue::in_order{}});
            dst.push_back(sycl::malloc_device<uint8_t>(tok_bytes, qs.back()));
        }
        auto run = [&](std::vector<int> which) {
            std::vector<double> t;
            for (int tk = 0; tk < tokens; ++tk) {
                const auto t0 = Clock::now();
                for (int g : which)
                    for (int i = 0; i < per_tok; ++i) {
                        const int l = i / cfg.experts_per_tok;
                        const int e = int(rng() % store.experts_per_layer());
                        qs[g].memcpy(dst[g] + uint64_t(i) * store.slot_bytes(), store.expert(l, e), store.slot_bytes());
                    }
                for (int g : which) qs[g].wait();
                t.push_back(secs(t0));
            }
            std::sort(t.begin(), t.end());
            return t[t.size() / 2];
        };
        for (size_t g = 0; g < qs.size(); ++g) {
            const double s = run({int(g)});
            std::printf("GPU%zu full-miss token: %d experts, %.1f MB in %.2f ms = %.2f GB/s\n", g, per_tok, tok_bytes / 1e6,
                        s * 1e3, tok_bytes / 1e9 / s);
        }
        if (qs.size() >= 2) {
            const double s = run({0, 1});
            std::printf("both GPUs, each a full-miss token: %.2f ms = %.2f GB/s aggregate\n", s * 1e3,
                        2 * tok_bytes / 1e9 / s);
        }
        for (size_t g = 0; g < qs.size(); ++g) sycl::free(dst[g], qs[g]);
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
