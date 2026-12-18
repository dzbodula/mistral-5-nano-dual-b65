// Layer placement over 1..4 GPUs (possibly different cards), pure and host-only so it can be tested
// on simulated setups.
//
// Every GPU gets a contiguous block range; the last GPU also holds the LM head (and the MTP head),
// one GPU holds the vision tower. Whatever VRAM is left on a GPU after its dense weights, its share
// of the KV pool (one page = 64 tokens of every attention layer it holds), its GDP state slots and
// workspaces caches routed experts of its own MoE layers (offload policy: KV first, experts last).
// Choice, in order:
//   1. everything fits (else: infeasible, with a report);
//   2. the largest number of uncached experts on any GPU is smallest: equal coverage, and the
//      per-GPU PCIe streaming of a prefill step (each card on its own link) is balanced;
//   3. among layouts within `miss_tolerance` experts of the best: the slowest GPU's per-token time
//      (bytes it reads per token / its bandwidth) is smallest, i.e. a balanced pipeline.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace nemo::layout {

struct Gpu {
    double usable = 0;   // bytes available to the engine (total minus reserve)
    double bw = 600e9;   // VRAM bandwidth, bytes/s (relative weights are what matters)
};

struct Block {
    double dense = 0;     // resident weight bytes (after W8 repack)
    double read = 0;      // bytes read per decoded token (dense weights + active experts)
    double state = 0;     // GDP state slots of all sessions
    int kv_layers = 0;    // attention layers (KV pool share)
    bool moe = false;
};

struct Input {
    std::vector<Gpu> gpus;
    std::vector<Block> blocks;
    double last_fixed = 0;      // LM head + MTP dense etc. on the last GPU
    double last_read = 0;       // per token bytes of those
    int last_kv_layers = 0;     // MTP attention layer
    bool last_moe = false;      // MTP experts count as a MoE layer of the last GPU
    double vision = 0;          // vision tower bytes (0 = no vision)
    double kv_layer_page = 0;   // bytes of one page of one attention layer
    int64_t pool_pages = 0;
    double workspace = 0;       // per GPU
    double slot = 0;            // bytes of one routed expert
    int experts = 512;
    int forced_split = -1;      // 2 GPUs: first block of GPU1 (manual override)
    int miss_tolerance = 32;
};

struct GpuPlan {
    int b0 = 0, b1 = 0;         // blocks [b0, b1)
    int moe_layers = 0;
    double fixed = 0;           // planned bytes before the expert cache
    double cache_slots = 0;     // expert slots (after prefill staging slabs)
    double uncached = 0;        // experts not in VRAM
    double coverage = 1;
    double time = 0;            // per-token read time (s)
    bool vision = false;
};

struct Plan {
    bool ok = false;
    std::string why;
    std::vector<GpuPlan> gpus;
    int vision_gpu = 0;
    double max_uncached = 0, max_time = 0;
    double coverage() const {
        double c = 0, t = 0;
        for (auto& g : gpus) c += g.cache_slots < g.moe_layers * 512.0 ? g.cache_slots : g.moe_layers * 512.0, t += g.moe_layers * 512.0;
        return t > 0 ? c / t : 1.0;
    }
};

// Expert slots that remain for the cache when a GPU with L MoE layers has room for `room` slots:
// below full coverage, batched prefill carves two staging slabs of (uncached experts per layer).
inline double cache_slots(double room, int L, int E) {
    if (L == 0 || room <= 0) return 0;
    if (room >= double(L) * E) return double(L) * E;
    if (L <= 2) return std::max(0.0, room / 3.0);
    // S + 2 (E - S / L) = room  ->  S = (room - 2E) / (1 - 2 / L)
    return std::clamp((room - 2.0 * E) / (1.0 - 2.0 / L), 0.0, double(L) * E);
}

inline GpuPlan eval_gpu(const Input& in, int g, int b0, int b1, bool vis) {
    GpuPlan p;
    p.b0 = b0;
    p.b1 = b1;
    p.vision = vis;
    const bool last = g + 1 == int(in.gpus.size());
    double dense = in.workspace, read = 0;
    int kvl = 0;
    for (int b = b0; b < b1; ++b) {
        const Block& B = in.blocks[size_t(b)];
        dense += B.dense + B.state;
        read += B.read;
        kvl += B.kv_layers;
        p.moe_layers += B.moe ? 1 : 0;
    }
    if (last) {
        dense += in.last_fixed;
        read += in.last_read;
        kvl += in.last_kv_layers;
        p.moe_layers += in.last_moe ? 1 : 0;
    }
    if (vis) dense += in.vision;
    dense += double(kvl) * in.kv_layer_page * double(in.pool_pages);
    p.fixed = dense;
    const double room = (in.gpus[size_t(g)].usable - dense) / in.slot;
    p.cache_slots = room < 0 ? -1 : cache_slots(room, p.moe_layers, in.experts);
    p.uncached = std::max(0.0, double(p.moe_layers) * in.experts - std::max(0.0, p.cache_slots));
    p.coverage = p.moe_layers ? 1.0 - p.uncached / (double(p.moe_layers) * in.experts) : 1.0;
    p.time = read / in.gpus[size_t(g)].bw;
    return p;
}

inline Plan plan(const Input& in) {
    const int N = int(in.gpus.size()), nb = int(in.blocks.size());
    Plan best;
    best.why = "does not fit";
    if (N < 1 || N > nb) return best;
    std::vector<int> cut(size_t(N + 1), 0);
    cut[0] = 0;
    cut[size_t(N)] = nb;
    double best_miss = std::numeric_limits<double>::infinity();
    std::vector<Plan> cands;  // feasible plans (for the tolerance pass)
    double worst_fit = -std::numeric_limits<double>::infinity();
    std::string worst_why;
    auto consider = [&]() {
        for (int v = 0; v < (in.vision > 0 ? N : 1); ++v) {
            Plan p;
            p.vision_gpu = v;
            bool ok = true;
            for (int g = 0; g < N; ++g) {
                GpuPlan gp = eval_gpu(in, g, cut[size_t(g)], cut[size_t(g + 1)], in.vision > 0 && g == v);
                if (gp.cache_slots < 0) {
                    ok = false;
                    const double over = gp.fixed - in.gpus[size_t(g)].usable;
                    if (-over > worst_fit) {
                        worst_fit = -over;
                        worst_why = "GPU" + std::to_string(g) + " short by " + std::to_string(over / 1e9).substr(0, 5) + " GB";
                    }
                }
                p.max_uncached = std::max(p.max_uncached, gp.uncached);
                p.max_time = std::max(p.max_time, gp.time);
                p.gpus.push_back(gp);
            }
            if (!ok) continue;
            p.ok = true;
            best_miss = std::min(best_miss, p.max_uncached);
            cands.push_back(std::move(p));
        }
    };
    if (N == 1) {
        consider();
    } else if (N == 2 && in.forced_split > 0 && in.forced_split < nb) {
        cut[1] = in.forced_split;
        consider();
    } else {
        std::function<void(int, int)> rec = [&](int g, int from) {
            if (g == N) {
                consider();
                return;
            }
            for (int c = from + 1; c <= nb - (N - g); ++c) {
                cut[size_t(g)] = c;
                rec(g + 1, c);
            }
        };
        rec(1, 0);
    }
    if (cands.empty()) {
        best.why = worst_why.empty() ? "does not fit" : worst_why;
        return best;
    }
    const double tol = best_miss + in.miss_tolerance;
    const Plan* pick = nullptr;
    for (const Plan& p : cands)
        if (p.max_uncached <= tol && (!pick || p.max_time < pick->max_time - 1e-12 ||
                                      (std::abs(p.max_time - pick->max_time) <= 1e-12 && p.max_uncached < pick->max_uncached)))
            pick = &p;
    return *pick;
}

}  // namespace nemo::layout
