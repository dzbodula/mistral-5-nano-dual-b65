// VRAM / host-RAM placement planner (docs/design.md, "Memory policy").
//
// Default policy: routed experts live in pinned host RAM. VRAM is filled in this
// order: dense trunk of the GPU's blocks -> (LM head, MTP dense, vision) ->
// KV cache for the requested context -> GDP state -> workspace/driver reserve.
// Whatever remains is that GPU's hot-expert cache. --full-vram additionally
// requires every routed expert of the GPU's layers to fit, else planning fails.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "model/catalog.hpp"
#include "model/config.hpp"

namespace nemo {

struct GpuBudget {
    std::string name;
    uint64_t total_bytes = 0;  // device global memory as reported
    uint64_t free_bytes = 0;   // free memory if known (0 = unknown, use total)
};

struct PlanOptions {
    int64_t context_tokens = 262144;
    bool kv_fp8 = true;
    bool dense_w8 = false;        // repack W8-eligible BF16 matrices (lossy, parity-gated)
    bool include_vision = true;
    bool include_mtp = true;
    bool embeddings_on_gpu = false;
    bool full_vram = false;
    uint64_t workspace_bytes = 768ull << 20;      // activations, prefill chunk buffers, logits
    uint64_t driver_reserve_bytes = 512ull << 20; // L0 context, command lists, fragmentation
    uint64_t host_reserve_bytes = 8ull << 30;     // keep this much host RAM for the OS/apps
    uint64_t host_available_bytes = 0;            // MemAvailable (0 = unknown)
};

struct GpuPlan {
    std::string name;
    uint64_t budget = 0;
    int first_block = 0, last_block = -1;  // inclusive
    int moe_layers = 0;
    bool has_lm_head = false, has_vision = false, has_mtp = false, has_embeddings = false;

    uint64_t dense_bytes = 0;    // mixers + shared + routing + dense FFN + residual + globals
    uint64_t lm_head_bytes = 0;
    uint64_t vision_bytes = 0;
    uint64_t mtp_bytes = 0;
    uint64_t embedding_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t state_bytes = 0;
    uint64_t reserve_bytes = 0;  // workspace + driver
    uint64_t fixed_bytes() const {
        return dense_bytes + lm_head_bytes + vision_bytes + mtp_bytes + embedding_bytes + kv_bytes + state_bytes +
               reserve_bytes;
    }
    int64_t cache_bytes = 0;      // remaining VRAM for the expert cache (negative = does not fit)
    int64_t cache_slots = 0;
    int64_t experts_owned = 0;    // routed experts of this GPU's layers (+ MTP experts if has_mtp)
    double cache_coverage() const { return experts_owned ? double(cache_slots) / double(experts_owned) : 0.0; }
};

struct Plan {
    PlanOptions opts;
    std::vector<GpuPlan> gpus;
    uint64_t expert_slot_bytes = 0;
    uint64_t host_pinned_bytes = 0;  // experts (+ embeddings if on host)
    uint64_t host_other_bytes = 0;   // staging, CPU-expert scratch
    bool ok = true;
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
};

Plan make_plan(const ModelConfig& cfg, const Catalog& cat, const std::vector<GpuBudget>& gpus, const PlanOptions& opts);

std::string format_plan(const ModelConfig& cfg, const Catalog& cat, const Plan& plan);

}  // namespace nemo
